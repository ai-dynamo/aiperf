// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Clock-driven submit/poll/optional-download request lifecycle with
//! provider-neutral protocol parsing.

use std::rc::Rc;

use crate::clock::Clock;
use bytes::Bytes;
use serde_json::Value;

use crate::model::exchange::measure::ErrorDetails;
use crate::model::exchange::measure::ErrorKind;
use crate::model::exchange::measure::RequestRecord;
use crate::model::exchange::measure::Response;
use crate::model::exchange::measure::TraceData;
use crate::transport_http_wire::client::cancellation::{CancelOutcome, race_cancel};
use crate::transport_http_wire::models::RequestConfig;
use crate::transport_http_wire::transport::http_transport::HttpTransport;

/// Name of the `AIPERF_HTTP_VIDEO_DOWNLOAD_MAX_REDIRECTS` env var.
///
/// @env type: integer (0..=100)
/// @env default: const
/// @env description: Maximum redirect hops the video content download follows, mirroring Python AIPerf's `Environment.HTTP.VIDEO_DOWNLOAD_MAX_REDIRECTS` (default 5, `ge=0`, `le=100`). `0` refuses the first 3xx. Read when the endpoint binding builds its polling options; an invalid or out-of-range value fails binding construction rather than silently reverting to the default.
const VIDEO_DOWNLOAD_MAX_REDIRECTS_ENV: &str = "AIPERF_HTTP_VIDEO_DOWNLOAD_MAX_REDIRECTS";
/// The oracle's `Environment.HTTP.VIDEO_DOWNLOAD_MAX_REDIRECTS` default
/// (pinned ea6756d1). A hop budget of zero means the first 3xx fails. The
/// followable statuses are the oracle's `VIDEO_DOWNLOAD_REDIRECT_STATUSES`
/// ({301, 302, 303, 307, 308}); the transport's capture mode only ever hands
/// back a `Location` for those.
const DEFAULT_VIDEO_DOWNLOAD_MAX_REDIRECTS: usize = 5;

/// Read `AIPERF_HTTP_VIDEO_DOWNLOAD_MAX_REDIRECTS`.
///
/// Unset keeps the oracle default (5); a set-but-invalid or out-of-range
/// value is an error, never a silent fallback.
pub fn video_download_max_redirects_from_env() -> Result<usize, crate::env::EnvError> {
    match crate::env::read_raw(VIDEO_DOWNLOAD_MAX_REDIRECTS_ENV)? {
        None => Ok(DEFAULT_VIDEO_DOWNLOAD_MAX_REDIRECTS),
        Some(value) => {
            let invalid = || {
                crate::env::EnvError::new(
                    VIDEO_DOWNLOAD_MAX_REDIRECTS_ENV,
                    "must be an integer from 0 to 100",
                )
            };
            let parsed = crate::env::parse_oracle_int(&value).ok_or_else(invalid)?;
            if parsed > 100 {
                return Err(invalid());
            }
            Ok(parsed as usize)
        }
    }
}

/// Provider-neutral classification of one poll response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PollingState {
    /// The job remains queued or in progress.
    Pending,
    /// The job completed successfully.
    Completed,
    /// The job terminated with a provider failure message.
    Failed(String),
}

/// Provider-specific submit and status response parser.
pub trait PollingProtocol {
    /// Extract the stable job identifier from the submit response.
    fn job_id(&self, submission: &RequestRecord) -> Result<String, ErrorDetails>;
    /// Classify one status response.
    fn state(&self, poll: &RequestRecord) -> Result<PollingState, ErrorDetails>;
    /// Return a provider-supplied content URL from a completed status response.
    fn content_url(&self, poll: &RequestRecord) -> Result<Option<String>, ErrorDetails>;
}

/// OpenAI/SGLang video JSON polling protocol.
#[derive(Debug, Clone, Copy, Default)]
pub struct JsonVideoPollingProtocol;

impl PollingProtocol for JsonVideoPollingProtocol {
    fn job_id(&self, submission: &RequestRecord) -> Result<String, ErrorDetails> {
        let object = response_json(submission)?;
        match object.get("id") {
            Some(Value::String(id)) if !id.is_empty() => Ok(id.clone()),
            Some(Value::Number(id)) => Ok(id.to_string()),
            _ => Err(ErrorDetails::other(format!(
                "video submission returned no job ID: {}",
                Value::Object(object.clone())
            ))),
        }
    }

    fn state(&self, poll: &RequestRecord) -> Result<PollingState, ErrorDetails> {
        let object = response_json(poll)?;
        // The oracle compares the wire status against `VideoJobStatus`, a
        // `CaseInsensitiveStrEnum` (pinned ai-dynamo/aiperf @ 62510dc2b): the comparison normalizes
        // BOTH sides, so "Completed"/"FAILED" are terminal there. An
        // exact-match read here would poll a completed job until the timeout.
        Ok(
            match object
                .get("status")
                .and_then(Value::as_str)
                .map(normalize_job_status)
                .as_deref()
            {
                Some("completed") => PollingState::Completed,
                Some("failed") => PollingState::Failed(provider_error(&object)),
                _ => PollingState::Pending,
            },
        )
    }

    fn content_url(&self, poll: &RequestRecord) -> Result<Option<String>, ErrorDetails> {
        let object = response_json(poll)?;
        match object.get("url") {
            None | Some(Value::Null | Value::Bool(false)) => Ok(None),
            Some(Value::String(value)) if value.is_empty() => Ok(None),
            Some(Value::Number(value)) if value.as_f64() == Some(0.0) => Ok(None),
            Some(Value::Array(value)) if value.is_empty() => Ok(None),
            Some(Value::Object(value)) if value.is_empty() => Ok(None),
            Some(Value::String(value)) => Ok(Some(value.clone())),
            _ => Err(download_url_error()),
        }
    }
}

/// Timeout, cadence, and download controls for one polling lifecycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PollingOptions {
    /// Maximum time from the start of polling through completion.
    pub timeout_ns: i64,
    /// Clock delay between pending polls.
    pub interval_ns: i64,
    /// Fetch completed content bytes when true.
    pub download_content: bool,
    /// Maximum redirect hops the content download follows
    /// (`AIPERF_HTTP_VIDEO_DOWNLOAD_MAX_REDIRECTS`, default 5). `0` refuses
    /// the first 3xx.
    pub max_redirects: usize,
}

/// Aggregated submit/poll result returned to endpoint response parsing.
#[derive(Debug, Clone)]
pub struct PollingResult {
    /// Aggregate request record containing submit and completed status responses.
    pub record: RequestRecord,
    /// Optional downloaded content bytes; intentionally excluded from parsed responses.
    pub downloaded_content: Option<Bytes>,
}

/// Execute a POST submit followed by Clock-paced GET polls and optional content GET.
pub async fn submit_and_poll(
    transport: &HttpTransport,
    clock: Rc<dyn Clock>,
    submit_config: &RequestConfig,
    body: Bytes,
    options: PollingOptions,
    protocol: &dyn PollingProtocol,
) -> PollingResult {
    let mut record = RequestRecord::started(clock.now_ns());
    let downloaded_content = submit_and_poll_into(
        transport,
        clock,
        submit_config,
        body,
        options,
        protocol,
        &mut record,
    )
    .await;
    PollingResult {
        record,
        downloaded_content,
    }
}

/// Execute polling into the operation owner's capture, including interrupted trials.
///
/// The composed HTTP/read-idle future is too large to inline into every caller's
/// stack frame in debug builds. Keep it behind one heap allocation at this public
/// orchestration boundary; callers retain the same `.await` contract.
pub fn submit_and_poll_into<'a>(
    transport: &'a HttpTransport,
    clock: Rc<dyn Clock>,
    submit_config: &'a RequestConfig,
    body: Bytes,
    options: PollingOptions,
    protocol: &'a dyn PollingProtocol,
    aggregate: &'a mut RequestRecord,
) -> impl std::future::Future<Output = Option<Bytes>> + 'a {
    Box::pin(submit_and_poll_into_impl(
        transport,
        clock,
        submit_config,
        body,
        options,
        protocol,
        aggregate,
    ))
}

async fn submit_and_poll_into_impl(
    transport: &HttpTransport,
    clock: Rc<dyn Clock>,
    submit_config: &RequestConfig,
    body: Bytes,
    options: PollingOptions,
    protocol: &dyn PollingProtocol,
    aggregate: &mut RequestRecord,
) -> Option<Bytes> {
    transport
        .send_request_bytes_into_with_start(
            submit_config,
            body,
            false,
            Some(aggregate.start_ns),
            aggregate,
        )
        .await;
    if aggregate.error.is_some() {
        clear_body_eof(aggregate);
        return None;
    }
    let cancellation_deadline_ns = submit_config.cancel_after_ns.and_then(|delay| {
        aggregate
            .trace
            .as_ref()
            .and_then(|trace| trace.request_send_end_ns)
            .map(|sent_ns| sent_ns.saturating_add(delay.max(0)))
    });
    let job_id = match protocol.job_id(aggregate) {
        Ok(job_id) => job_id,
        Err(error) => {
            aggregate.error = Some(error);
            aggregate.end_ns = Some(clock.now_ns());
            clear_body_eof(aggregate);
            return None;
        }
    };
    let poll_url = match append_path(&submit_config.url, &job_id) {
        Ok(url) => url,
        Err(error) => {
            aggregate.error = Some(error);
            aggregate.end_ns = Some(clock.now_ns());
            clear_body_eof(aggregate);
            return None;
        }
    };
    let mut poll_config = submit_config.clone();
    poll_config.url.clone_from(&poll_url);
    poll_config.cancel_after_ns = None;
    let poll_start = clock.now_ns();
    let completed_content_url = loop {
        if cancellation_deadline_ns.is_some_and(|deadline| clock.now_ns() >= deadline) {
            mark_cancelled(
                aggregate,
                clock.now_ns(),
                submit_config.cancel_after_ns.unwrap_or_default(),
            );
            clear_body_eof(aggregate);
            return None;
        }
        let elapsed = clock.now_ns().saturating_sub(poll_start);
        if elapsed >= options.timeout_ns {
            aggregate.error = Some(ErrorDetails {
                kind: ErrorKind::Timeout,
                code: Some(504),
                message: format!("video generation timed out after {}ns", options.timeout_ns),
                cause: None,
                cause_chain: None,
                response_observation: None,
                timeout_deadline: None,
                report_type_override: None,
            });
            aggregate.end_ns = Some(clock.now_ns());
            clear_body_eof(aggregate);
            return None;
        }
        let Some((mut poll, _)) = get_before_deadline(
            transport,
            clock.clone(),
            &poll_config,
            cancellation_deadline_ns,
            true,
            aggregate,
        )
        .await
        else {
            mark_cancelled(
                aggregate,
                clock.now_ns(),
                submit_config.cancel_after_ns.unwrap_or_default(),
            );
            clear_body_eof(aggregate);
            return None;
        };
        if let Some(error) = poll.error.clone() {
            if !merge_terminal_attempt(aggregate, &mut poll) {
                clear_body_eof(aggregate);
                return None;
            }
            aggregate.error = Some(error);
            clear_body_eof(aggregate);
            return None;
        }
        let state = protocol.state(&poll);
        let content_url =
            if options.download_content && matches!(state, Ok(PollingState::Completed)) {
                protocol.content_url(&poll)
            } else {
                Ok(None)
            };
        let merged = match &state {
            Ok(PollingState::Failed(_)) | Err(_) => merge_terminal_attempt(aggregate, &mut poll),
            Ok(PollingState::Completed) => merge_attempt(aggregate, &mut poll, true),
            Ok(PollingState::Pending) => merge_attempt(aggregate, &mut poll, false),
        };
        if !merged {
            clear_body_eof(aggregate);
            return None;
        }
        match state {
            Ok(PollingState::Completed) => break content_url,
            Ok(PollingState::Failed(message)) => {
                aggregate.error = Some(ErrorDetails::other(format!(
                    "video generation failed: {message}"
                )));
                clear_body_eof(aggregate);
                return None;
            }
            Ok(PollingState::Pending) => {
                let remaining = options
                    .timeout_ns
                    .saturating_sub(clock.now_ns().saturating_sub(poll_start));
                let cancellation_remaining = cancellation_deadline_ns
                    .map(|deadline| deadline.saturating_sub(clock.now_ns()).max(0))
                    .unwrap_or(i64::MAX);
                clock
                    .clone()
                    .sleep(
                        options
                            .interval_ns
                            .min(remaining)
                            .min(cancellation_remaining)
                            .max(0),
                    )
                    .await;
            }
            Err(error) => {
                aggregate.error = Some(error);
                clear_body_eof(aggregate);
                return None;
            }
        }
    };
    if options.download_content {
        // URL preparation may have normalized the dispatch host to IDNA. The
        // separately captured authored authority is the credential reference.
        let credential_origin_url = submit_config
            .credential_origin_url
            .as_deref()
            .unwrap_or(&poll_url);
        let mut current_url = match completed_content_url.and_then(|authored| match authored {
            Some(url) => resolve_content_url(&url),
            None => content_fallback_url(&poll_url, credential_origin_url),
        }) {
            Ok(url) => url,
            Err(error) => {
                aggregate.error = Some(error);
                clear_body_eof(aggregate);
                return None;
            }
        };
        let mut hops = 0_usize;
        // The oracle wraps the WHOLE download chain in one
        // `asyncio.timeout(total)`; a per-hop budget would let a five-hop chain
        // run five times the configured total timeout.
        let chain_deadline_ns = transport
            .total_timeout_ns()
            .map(|timeout| clock.now_ns().saturating_add(timeout));
        let download_deadline_ns = match (cancellation_deadline_ns, chain_deadline_ns) {
            (Some(cancel), Some(chain)) => Some(cancel.min(chain)),
            (Some(cancel), None) => Some(cancel),
            (None, Some(chain)) => Some(chain),
            (None, None) => None,
        };
        loop {
            let mut config =
                content_download_config(submit_config, credential_origin_url, current_url.clone());
            // The oracle's per-request rule: auth derives from THAT request's own URL —
            // the content URL's userinfo derives onto its own host, and
            // endpoint credentials never cross a foreign origin. The rule is
            // re-applied at every redirect hop, so a foreign hop keeps only
            // the User-Agent allowlist.
            let derived_secrets = match apply_content_credential_policy(
                &mut config.headers,
                credential_origin_url,
                &config.url,
            ) {
                Ok(secrets) => secrets,
                Err(error) => {
                    aggregate.error = Some(error);
                    clear_body_eof(aggregate);
                    return None;
                }
            };
            config.secret_values = config.secret_values.union(&derived_secrets);
            aggregate.secret_values = aggregate.secret_values.union(&config.secret_values);
            if !same_content_origin(&config.url, credential_origin_url)
                && let Some(policy) = transport.foreign_content_download_refusal()
            {
                aggregate.error = Some(video_download_error(format!(
                    "Failed to download video: foreign content URL refused under {policy}; use a same-origin content URL or omit --download-video-content"
                )));
                clear_body_eof(aggregate);
                return None;
            }
            let Some((mut download, redirect_target)) = get_before_deadline(
                transport,
                clock.clone(),
                &config,
                download_deadline_ns,
                false,
                aggregate,
            )
            .await
            else {
                if cancellation_deadline_ns.is_some_and(|deadline| clock.now_ns() >= deadline) {
                    mark_cancelled(
                        aggregate,
                        clock.now_ns(),
                        submit_config.cancel_after_ns.unwrap_or_default(),
                    );
                } else {
                    // The chain budget expired, which the oracle reports as a
                    // download timeout rather than a cancellation. The dropped
                    // attempt carries no terminal timestamp, so the failure
                    // instant is stamped here: an earlier hop's end must not
                    // stand in for it.
                    let now_ns = clock.now_ns();
                    aggregate.end_ns = Some(now_ns);
                    if let Some(trace) = &mut aggregate.trace {
                        trace.error_timestamp_ns = Some(now_ns);
                    }
                    aggregate.status = None;
                    let mut error = video_download_error(format!(
                        "Failed to download video {job_id}: download timeout exceeded"
                    ));
                    // The oracle's `failure()` default code.
                    error.code = Some(500);
                    aggregate.error = Some(
                        error
                            .redact_secrets(&aggregate.secret_values)
                            .into_redacted(),
                    );
                }
                clear_body_eof(aggregate);
                return None;
            };
            if let Some(location) = redirect_target {
                // The oracle's `_download_video_content` (pinned ea6756d1)
                // follows 301/302/303/307/308 on the content download and
                // re-decides the credential scope at every hop: a foreign hop
                // keeps only the User-Agent allowlist, a same-origin hop keeps
                // the endpoint's credentials. The budget is
                // `Environment.HTTP.VIDEO_DOWNLOAD_MAX_REDIRECTS` (default 5).
                if hops >= options.max_redirects {
                    // Merge the refusing hop first, so its timing and status
                    // reach the aggregate exactly as the invalid-target arm's
                    // do; the oracle stamps its failure record at failure time.
                    if !merge_attempt(aggregate, &mut download, false) {
                        clear_body_eof(aggregate);
                        return None;
                    }
                    let mut error = video_download_error(format!(
                        "Failed to download video {job_id}: redirect limit exceeded"
                    ));
                    // The oracle reports the refusing 3xx as the failure code
                    // and exports no record status on a download failure.
                    error.code = download.status;
                    aggregate.status = None;
                    aggregate.error = Some(
                        error
                            .redact_secrets(&aggregate.secret_values)
                            .into_redacted(),
                    );
                    clear_body_eof(aggregate);
                    return None;
                }
                if !merge_attempt(aggregate, &mut download, false) {
                    clear_body_eof(aggregate);
                    return None;
                }
                current_url = match resolve_redirect_target(&current_url, &location) {
                    Ok(url) => url,
                    Err(mut error) => {
                        // The oracle reports the refusing 3xx as the code for
                        // a redirect-stage validation failure too.
                        error.code = download.status;
                        aggregate.status = None;
                        aggregate.error = Some(error);
                        clear_body_eof(aggregate);
                        return None;
                    }
                };
                hops += 1;
                continue;
            }
            if let Some(error) = download.error.clone() {
                if !merge_terminal_attempt(aggregate, &mut download) {
                    clear_body_eof(aggregate);
                    return None;
                }
                // The oracle carries the observed status as the failure code,
                // falling back to 500 when the attempt never saw one
                // (`failure(..., status if record.error else 500)`).
                let code = download.status.or(error.code).unwrap_or(500);
                // The oracle exports no record status on a download failure.
                aggregate.status = None;
                let mut download_error =
                    video_download_error(download_failure_message(&job_id, &error));
                download_error.code = Some(code);
                aggregate.error = Some(
                    download_error
                        .redact_secrets(&aggregate.secret_values)
                        .into_redacted(),
                );
                clear_body_eof(aggregate);
                return None;
            }
            if !merge_attempt(aggregate, &mut download, false) {
                clear_body_eof(aggregate);
                return None;
            }
            return match download
                .responses
                .into_iter()
                .find_map(|response| match response {
                    Response::Binary(response) => Some(response.raw_bytes),
                    Response::Text(_) | Response::Sse(_) | Response::AwsEventStream(_) => None,
                }) {
                Some(bytes) => Some(bytes),
                None => {
                    aggregate.status = None;
                    let mut error = video_download_error("No binary content returned".to_owned());
                    error.code = Some(500);
                    aggregate.error = Some(error);
                    // The downloaded text body drained successfully, but this
                    // lifecycle failed for want of binary content: it must not
                    // export a successful boundary.
                    clear_body_eof(aggregate);
                    None
                }
            };
        }
    } else {
        None
    }
}

// A dropped wire trial still belongs to the aggregate. This is only a data
// handoff; no observer, count, clock, or transport work runs in Drop.
struct RetainedPollAttempt<'a> {
    aggregate: &'a mut RequestRecord,
    attempt: RequestRecord,
    completed: bool,
}

impl Drop for RetainedPollAttempt<'_> {
    fn drop(&mut self) {
        if !self.completed {
            let _ = merge_partial_attempt(self.aggregate, &mut self.attempt);
        }
    }
}

async fn get_before_deadline(
    transport: &HttpTransport,
    clock: Rc<dyn Clock>,
    config: &RequestConfig,
    deadline_ns: Option<i64>,
    follow_redirects: bool,
    aggregate: &mut RequestRecord,
) -> Option<(RequestRecord, Option<String>)> {
    let mut retained = RetainedPollAttempt {
        aggregate,
        attempt: RequestRecord::started(clock.now_ns()),
        completed: false,
    };
    let request = async {
        if follow_redirects {
            transport
                .get_into(config, true, &mut retained.attempt)
                .await;
            None
        } else {
            transport
                .get_capturing_redirect_into(config, &mut retained.attempt)
                .await
        }
    };
    let captured = match deadline_ns {
        None => request.await,
        Some(deadline_ns) => {
            let remaining_ns = deadline_ns.saturating_sub(clock.now_ns());
            if remaining_ns <= 0 {
                // Dropping `retained` merges this trace-less attempt, which
                // clears an earlier aggregate EOF. Clear directly would borrow
                // `aggregate` while the retained attempt still holds it.
                return None;
            }
            match race_cancel(clock, remaining_ns, request).await {
                CancelOutcome::Completed(captured) => captured,
                CancelOutcome::Cancelled => return None,
            }
        }
    };
    retained.completed = true;
    Some((std::mem::take(&mut retained.attempt), captured))
}

fn mark_cancelled(record: &mut RequestRecord, now_ns: i64, delay_ns: i64) {
    record.end_ns = Some(now_ns);
    record.status = Some(499);
    record.cancellation_ns = Some(now_ns);
    record.error = Some(ErrorDetails::cancelled(format!(
        "RequestCancellationError: polling lifecycle cancelled {delay_ns}ns after submission was sent"
    )));
    if let Some(trace) = &mut record.trace {
        trace.error_timestamp_ns = Some(now_ns);
        // A cancelled lifecycle did not complete a successful body drain as its
        // final act; an earlier attempt's EOF must not stand in for it.
        trace.response_body_eof_ns = None;
    }
}

/// Drop the aggregate's exact body EOF when the enclosing polling lifecycle
/// ends without a successful final body drain.
fn clear_body_eof(record: &mut RequestRecord) {
    if let Some(trace) = &mut record.trace {
        trace.response_body_eof_ns = None;
    }
}

fn response_json(record: &RequestRecord) -> Result<serde_json::Map<String, Value>, ErrorDetails> {
    record
        .responses
        .iter()
        .rev()
        .find_map(|response| match response {
            Response::Text(response) => response.json(),
            Response::Binary(_) | Response::Sse(_) | Response::AwsEventStream(_) => None,
        })
        .and_then(|value| value.as_object().cloned())
        .ok_or_else(|| ErrorDetails::other("polling response did not contain a JSON object"))
}

/// Oracle `CaseInsensitiveStrEnum._normalize_name` (pinned ai-dynamo/aiperf @ 62510dc2b):
/// lowercase, then dashes become
/// underscores. Both `VideoJobStatus` members and the wire string pass
/// through it before equality, so "Completed", "FAILED", and "in-progress"
/// classify exactly as the oracle's enum comparison does.
fn normalize_job_status(status: &str) -> String {
    status.to_lowercase().replace('-', "_")
}

fn provider_error(object: &serde_json::Map<String, Value>) -> String {
    object
        .get("error")
        .and_then(|error| {
            error
                .as_object()
                .and_then(|error| error.get("message"))
                .and_then(Value::as_str)
                .map(str::to_string)
                .or_else(|| error.as_str().map(str::to_string))
        })
        .unwrap_or_else(|| "unknown error".into())
}

fn append_path(base: &str, component: &str) -> Result<String, ErrorDetails> {
    let mut url = url::Url::parse(base)
        .map_err(|error| ErrorDetails::other(format!("invalid polling URL {base:?}: {error}")))?;
    let path = format!(
        "{}/{}",
        url.path().trim_end_matches('/'),
        component.trim_matches('/')
    );
    url.set_path(&path);
    // Retain the authored authority spelling for the oracle's lexical host
    // comparison (Url normalizes Unicode/percent-encoded hosts to DNS names).
    let (_, rest) = base.split_once("://").ok_or_else(download_url_error)?;
    let authority = rest
        .split(['/', '?', '#'])
        .next()
        .ok_or_else(download_url_error)?;
    Ok(format!(
        "{}://{authority}{}",
        url.scheme(),
        &url[url::Position::BeforePath..]
    ))
}

fn resolve_content_url(value: &str) -> Result<String, ErrorDetails> {
    // The oracle's `_validated_video_url` requires the server-selected
    // content URL to be an absolute HTTP(S) URL (pinned ea6756d1): a
    // path-relative or network-path reference is rejected as
    // `Invalid download URL` at `URL validation`, and only a redirect
    // `Location` is resolved against the URL that produced it. The endpoint's
    // own fallback (`{poll_url}/content`) is built separately by
    // `content_fallback_url`, so nothing here joins against the poll URL.
    //
    // An absolute authored URL carries its RAW text forward: `Url`
    // reserialization discards the fully empty `:@` userinfo marker,
    // and the content download's credential policy derives from
    // this string. Validate parseability without
    // reserializing; the dial re-parses downstream. The ambiguous-character
    // rejection runs FIRST: the url crate treats backslash as a path
    // separator for special schemes, so a server-authored `\\B\x` would
    // otherwise be reinterpreted as the network-path `//B/x`.
    if value
        .chars()
        .any(|c| c.is_control() || c.is_whitespace() || c == '\\')
    {
        return Err(download_url_error());
    }
    // The oracle's `_validated_video_url` rejects userinfo outright
    // (`parts.username is not None`), so a server-chosen authority never
    // carries credentials — not even to the endpoint's own host.
    // The raw authority is checked so the fully-empty `:@` marker is caught
    // too (its parsed username is empty).
    if reference_authority(value).is_some_and(|authority| authority.contains('@')) {
        return Err(download_url_error());
    }
    let parsed = url::Url::parse(value).map_err(|_| download_url_error())?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(download_url_error());
    }
    content_origin(value).ok_or_else(download_url_error)?;
    Ok(value.to_string())
}

/// Resolve one content-download redirect target the way the oracle's
/// `_resolve_video_redirect` / `_validated_video_url` pair does (pinned
/// ea6756d1): validate the reference, resolve it against the URL that produced
/// it, and accept only an absolute HTTP(S) target without userinfo.
///
/// The oracle's `_validated_video_url` rejects userinfo outright, so a hop
/// target never carries credentials of its own; the credential scope of the
/// next request is decided from the origin alone.
fn resolve_redirect_target(requested_url: &str, location: &str) -> Result<String, ErrorDetails> {
    // The ambiguous-character rejection runs first: the url crate treats a
    // backslash as a path separator for special schemes, so a server-authored
    // `\\B\x` would otherwise join as the network-path `//B/x` and escape the
    // endpoint's host entirely.
    if location.is_empty()
        || location
            .chars()
            .any(|c| c.is_control() || c.is_whitespace() || c == '\\')
        || has_malformed_percent_escape(location)
        // The oracle's `_validated_video_url` rejects ANY userinfo marker,
        // including the empty `@` form that parses with an empty username.
        || reference_authority(location).is_some_and(|authority| authority.contains('@'))
    {
        return Err(download_url_error());
    }
    let base = url::Url::parse(requested_url).map_err(|_| download_url_error())?;
    // A reference that carries its own authority is validated on its RAW
    // spelling before resolution: `Url` normalizes an encoded host into a
    // different authority, so the encoded-host rejection has to run first.
    // Everything else (a path-relative reference) inherits the already
    // validated authority of the URL that produced the 3xx.
    let target = if url::Url::parse(location).is_ok() {
        content_origin(location).ok_or_else(download_url_error)?;
        url::Url::parse(location).map_err(|_| download_url_error())?
    } else if location.starts_with("//") {
        let composed = format!("{}:{}", base.scheme(), location);
        content_origin(&composed).ok_or_else(download_url_error)?;
        base.join(location).map_err(|_| download_url_error())?
    } else {
        base.join(location).map_err(|_| download_url_error())?
    };
    if !matches!(target.scheme(), "http" | "https")
        || !target.username().is_empty()
        || target.password().is_some()
    {
        return Err(download_url_error());
    }
    content_origin(target.as_str()).ok_or_else(download_url_error)?;
    let mut target = target;
    // The oracle's `_validated_video_url` drops the fragment before the hop.
    target.set_fragment(None);
    Ok(target.to_string())
}

/// Whether a reference contains a `%` that is not a two-hex-digit escape.
///
/// The oracle's `_validate_video_url_reference` rejects malformed encoding
/// outright; the url crate preserves such bytes verbatim in the path and
/// query, so the check has to run on the authored text.
fn has_malformed_percent_escape(reference: &str) -> bool {
    let bytes = reference.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' {
            let escape = bytes.get(index + 1..index + 3);
            let valid = escape.is_some_and(|pair| pair.iter().all(|byte| byte.is_ascii_hexdigit()));
            if !valid {
                return true;
            }
            index += 3;
        } else {
            index += 1;
        }
    }
    false
}

/// The authority a reference carries itself: an absolute or network-path
/// reference has one, a path-relative reference does not.
fn reference_authority(reference: &str) -> Option<&str> {
    let rest = match reference.split_once("://") {
        Some((_, rest)) => rest,
        None => reference.strip_prefix("//")?,
    };
    rest.split(['/', '?', '#']).next()
}

fn content_fallback_url(
    poll_url: &str,
    credential_origin_url: &str,
) -> Result<String, ErrorDetails> {
    content_origin(credential_origin_url).ok_or_else(download_url_error)?;
    let fallback = append_path(poll_url, "content")?;
    let parsed = url::Url::parse(&fallback).map_err(|_| download_url_error())?;
    let (scheme, rest) = credential_origin_url
        .split_once("://")
        .ok_or_else(download_url_error)?;
    let authority = rest
        .split(['/', '?', '#'])
        .next()
        .ok_or_else(download_url_error)?;
    Ok(format!(
        "{scheme}://{authority}{}",
        &parsed[url::Position::BeforePath..]
    ))
}

fn download_url_error() -> ErrorDetails {
    // A server-selected URL can contain credentials; never echo it here.
    video_download_error("Failed to download video: invalid content URL".to_owned())
}

/// The oracle reports every `_download_video_content` failure as a
/// `VideoDownloadError` endpoint report (`ErrorDetails(type="VideoDownloadError")`,
/// pinned ea6756d1), so a cross-stack comparison of the same failure sees the
/// same type.
fn video_download_error(message: String) -> ErrorDetails {
    let mut error = ErrorDetails::other(message);
    error.report_type_override = Some(
        crate::model::exchange::measure::ReportTypeOverride::Endpoint("VideoDownloadError".into()),
    );
    error
}

/// The oracle uses urlsplit, not IDNA-normalized Url::origin. Validate with
/// Url, but compare raw host spelling; suspicious parser differences fail
/// closed. Userinfo does not fail closed — the oracle serves
/// userinfo-bearing content URLs, and derivation (not rejection) is the
/// policy, so the origin comparison strips userinfo to the LAST `@` (the
/// yarl rule) and ignores it. The `%` guard narrows to the host portion so
/// percent-encoded userinfo (`u%C3%A9`) still derives.
fn content_origin(value: &str) -> Option<(String, String, u16)> {
    if value
        .chars()
        .any(|c| c.is_control() || c.is_whitespace() || c == '\\')
    {
        return None;
    }
    let parsed = url::Url::parse(value).ok()?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return None;
    }
    let (scheme, rest) = value.split_once("://")?;
    let authority = rest.split(['/', '?', '#']).next()?;
    let host_port = authority.rsplit('@').next()?;
    // An encoded HOST spelling is not normalized into another authority's
    // credential scope; encoded userinfo is fine (it is not the origin).
    if host_port.contains('%') {
        return None;
    }
    let (host, explicit_port) = if host_port.starts_with('[') {
        let end = host_port.find(']')?;
        let suffix = &host_port[end + 1..];
        let port = if suffix.is_empty() {
            None
        } else {
            Some(suffix.strip_prefix(':')?)
        };
        (&host_port[1..end], port)
    } else {
        match host_port.split_once(':') {
            Some((host, port)) => (host, Some(port)),
            None => (host_port, None),
        }
    };
    if host.is_empty() {
        return None;
    }
    let port = match explicit_port {
        // An explicitly empty port (`https://host:/x`) is not the default port:
        // the oracle's `_validated_video_url` rejects it as an invalid download
        // port, and `Url` serialization would otherwise repair the authority.
        Some("") => return None,
        None => {
            if parsed.scheme() == "https" {
                443
            } else {
                80
            }
        }
        Some(port) if port.bytes().all(|c| c.is_ascii_digit()) => port.parse::<u16>().ok()?,
        _ => return None,
    };
    // Python's `parts.port or default` accidentally treats :0 as default. A
    // real client dials zero; reject it rather than release endpoint credentials.
    if port == 0 {
        return None;
    }
    Some((scheme.to_ascii_lowercase(), host.to_lowercase(), port))
}

fn same_content_origin(value: &str, poll_url: &str) -> bool {
    match (content_origin(value), content_origin(poll_url)) {
        (Some(content), Some(poll)) => content == poll,
        _ => false,
    }
}

fn content_download_config(
    submit: &RequestConfig,
    poll_url: &str,
    content_url: String,
) -> RequestConfig {
    let mut config = if same_content_origin(&content_url, poll_url) {
        submit.clone()
    } else {
        // Never inherit sticky session ownership, endpoint params, routing or
        // signing intent. Never reuse a connection bearing endpoint state.
        // Bypass the ambient proxy: the oracle sends a foreign hop with
        // `trust_env=False`, so an ambient proxy decision must not apply
        // (oracle parity). An explicitly authored `endpoint.proxy` is
        // not ambient and is still applied as authored.
        let mut config = RequestConfig::new(&content_url)
            .reuse(crate::model::exchange::measure::ConnectionReuseStrategy::Never)
            .bypass_ambient_proxy(true);
        config.headers.extend(
            submit
                .headers
                .iter()
                .filter(|(name, _)| name.eq_ignore_ascii_case("user-agent"))
                .map(|(name, value)| (name.clone(), value.clone())),
        );
        config
    };
    config.url = content_url;
    // A server-chosen content or redirect target may already carry its own
    // query — a presigned object URL's signature, for example. Re-appending the
    // endpoint's params would corrupt it, so a URL with a query keeps only its
    // own.
    if config.url.contains('?') {
        config.params = Default::default();
    }
    config.cancel_after_ns = None;
    config
}

/// The credential boundary for server-selected content downloads: the
/// oracle's per-request rule (live-probed by driving its real
/// `_download_video_content`). On a FOREIGN origin the inherited header map
/// reduces to the allowlist (`user-agent`) — the benchmark endpoint's
/// credentials (URL-derived Basic, `--api-key` Bearer, authored header
/// secrets) never cross to a host the server named. A server-chosen content
/// URL or redirect target carrying userinfo is rejected outright at
/// resolution (`resolve_content_url` / `resolve_redirect_target`), matching
/// the oracle's `_validated_video_url`, so no server-supplied credential is
/// ever relayed. The config hygiene composes underneath: the
/// foreign download runs a fresh config (no params, identity headers, or
/// signing intent; never a reused connection), so only
/// User-Agent/Accept/Content-Type cross — LABELED benign divergence from
/// the oracle's foreign download (Host/User-Agent/`Accept: */*`). Redirects
/// are not followed by the transport itself; the download loop re-applies
/// this policy at every hop, so a 3xx never re-delivers the surviving headers
/// to a second host without the foreign-origin reduction running first.
///
/// The same-origin cells are LABELED divergences, not oracle parity — the
/// oracle never holds URL-derived auth in its header map (aiohttp derives
/// per request from THAT request's URL), so: (a) a same-origin content URL
/// without userinfo downloads with NO auth on the oracle while this
/// implementation keeps the endpoint's credentials (deliberate: same-origin
/// only, the conservative direction for usability); (b) a same-origin
/// content URL carrying DIFFERENT userinfo is server-chosen userinfo and is
/// rejected at resolution (matching the oracle's `_validated_video_url`); the
/// same-origin branch keeps a defensive dual-credential conflict refusal for a
/// URL that reaches it anyway. The oracle's `_validated_video_url` requires an
/// absolute HTTP(S) content URL, so path-relative and network-path content
/// references are rejected before this policy runs (`resolve_content_url`),
/// matching the oracle's `Invalid download URL` at `URL validation`; only a
/// redirect `Location` is resolved against the URL that produced it. The
/// equal-credential case stays idempotent (the lowering's binding already
/// attached that same derivation).
fn apply_content_credential_policy(
    headers: &mut crate::model::exchange::headers::HeaderList,
    poll_url: &str,
    content_url: &str,
) -> Result<crate::model::exchange::redact::SecretValues, ErrorDetails> {
    let own_authorization = crate::transport_sdk::url_auth::raw_url_userinfo_basic(content_url)?;
    let mut secrets = Vec::new();
    if let Some(authorization) = &own_authorization {
        secrets.push(authorization.clone());
        if let Some(encoded) = authorization.strip_prefix("Basic ") {
            secrets.push(encoded.to_owned());
        }
    }
    let secrets = crate::model::exchange::redact::SecretValues::new(secrets);
    if same_content_origin(content_url, poll_url) {
        if let Some(authorization) = own_authorization {
            // HTTP header names are case-insensitive but this map is not, so
            // EVERY case-spelling of Authorization is in the conflict set:
            // an equality check against only the first match would let a
            // differently-cased second Authorization ride along to the wire
            let existing: Vec<&String> = headers
                .iter()
                .filter(|(name, _)| name.eq_ignore_ascii_case("authorization"))
                .map(|(_, value)| value)
                .collect();
            // Decide under the borrow, act after it: `true` inserts.
            let decision = match existing.as_slice() {
                [] => Ok(true),
                // The lowering's binding already attached exactly this
                // credential (the default/relative content URL retains the
                // endpoint's userinfo, so its derivation IS the lowered
                // header) — idempotent, not a conflict (the oracle never
                // holds the URL-derived value IN its headers — aiohttp
                // derives per request — so it sees no combination at all).
                [only] if only.as_str() == authorization => Ok(false),
                _ => Err(ErrorDetails::other(
                    "Cannot combine AUTHORIZATION header with AUTH argument or credentials \
                     encoded in URL",
                )),
            };
            drop(existing);
            match decision {
                Ok(true) => {
                    headers.insert("Authorization".to_string(), authorization);
                }
                Ok(false) => {}
                Err(error) => return Err(error),
            }
        }
        return Ok(secrets);
    }
    // Foreign origin: allowlist, matching names case-insensitively (the
    // oracle's allowlist rationale — nothing marks "X-Acme-Token" as a
    // secret, so only a name allowlist is safe).
    headers.retain(|name, _| name.eq_ignore_ascii_case("user-agent"));
    // A server-chosen (foreign) content URL never carries userinfo: it was
    // rejected at resolution. Fail closed if one reaches here anyway rather
    // than relaying credentials the server supplied to a third-party host it
    // also chose (confused-deputy relay; repository security policy). The
    // oracle rejects such a URL outright (`_validated_video_url`).
    if own_authorization.is_some() {
        return Err(download_url_error());
    }
    Ok(secrets)
}

/// Wrap a content-download failure with the job identity. A redirect refusal
/// carries no body diagnostic, so the wrapper must not leave a dangling
/// separator.
fn download_failure_message(job_id: &str, error: &ErrorDetails) -> String {
    if error.message.is_empty() {
        format!("Failed to download video {job_id}")
    } else {
        format!("Failed to download video {job_id}: {}", error.message)
    }
}

/// A merged attempt's response headers must never export a server-selected
/// `Location`.
///
/// The transport's redirect handling replaces `Location` with the shared
/// `REDACTED_VALUE` marker before a record leaves it, because the value can
/// carry a presigned URL's credentials in its query or userinfo. A polling
/// attempt dropped in flight — a cancellation landing between header storage
/// and that redirect handling — never reaches it, so its raw headers are merged
/// here instead. Apply the same redaction at the merge point: the aggregate is
/// the record that is exported.
///
/// Applies to every merged attempt regardless of status. A 2xx can carry a
/// `Location` too (a `201 Created`), and the value is a credential carrier
/// whatever the status; over-redacting a benign header costs readability,
/// while under-redacting leaks a credential into an artifact.
fn redact_merged_location(record: &mut RequestRecord) {
    if let Some(value) = record.response_headers.get_mut("location") {
        *value = crate::model::exchange::redact::REDACTED_VALUE.to_owned();
    }
}

/// Merge a trial dropped while still in flight. Its wire evidence joins the
/// aggregate exactly like a terminal trial's, but a cancelled trial has no
/// terminal status, end time, or final headers, so those scalars move only
/// when the trial actually observed them — an incomplete trial must not
/// erase terminal state that earlier completed trials recorded.
fn merge_partial_attempt(aggregate: &mut RequestRecord, attempt: &mut RequestRecord) -> bool {
    if aggregate.inference_responses().is_none() || attempt.inference_responses().is_none() {
        aggregate.error = Some(ErrorDetails::other(
            "invalid polling inference/raw-evidence partition",
        ));
        return false;
    }
    aggregate.secret_values = aggregate.secret_values.union(&attempt.secret_values);
    if attempt.end_ns.is_some() {
        aggregate.end_ns = attempt.end_ns;
    }
    if attempt.status.is_some() {
        aggregate.status = attempt.status;
    }
    if !attempt.response_headers.is_empty() {
        aggregate
            .response_headers
            .clone_from(&attempt.response_headers);
        redact_merged_location(aggregate);
    }
    aggregate.recv_start_ns = aggregate.recv_start_ns.or(attempt.recv_start_ns);
    match (&mut aggregate.trace, &attempt.trace) {
        (Some(target), Some(source)) => merge_trace(target, source),
        (None, Some(source)) => aggregate.trace = Some(source.clone()),
        // A later attempt with no trace produced no observed body boundary, so
        // an earlier attempt's EOF must not survive as the aggregate's.
        (Some(target), None) => target.response_body_eof_ns = None,
        (None, None) => {}
    }
    let Some(trailing) = aggregate
        .trailing_wire_only_responses
        .checked_add(attempt.responses.len())
    else {
        aggregate.error = Some(ErrorDetails::other("invalid polling raw-evidence suffix"));
        return false;
    };
    aggregate.responses.append(&mut attempt.responses);
    aggregate.trailing_wire_only_responses = trailing;
    true
}

fn merge_terminal_attempt(aggregate: &mut RequestRecord, attempt: &mut RequestRecord) -> bool {
    if !merge_attempt(aggregate, attempt, false) {
        return false;
    }
    let Some(trailing) = aggregate
        .trailing_wire_only_responses
        .checked_add(attempt.responses.len())
    else {
        aggregate.error = Some(ErrorDetails::other("invalid polling raw-evidence suffix"));
        return false;
    };
    aggregate.responses.append(&mut attempt.responses);
    aggregate.trailing_wire_only_responses = trailing;
    true
}

fn merge_attempt(
    aggregate: &mut RequestRecord,
    attempt: &mut RequestRecord,
    keep_responses: bool,
) -> bool {
    if aggregate.inference_responses().is_none()
        || attempt.inference_responses().is_none()
        || keep_responses
            && (aggregate.trailing_wire_only_responses != 0
                || attempt.trailing_wire_only_responses != 0)
    {
        aggregate.error = Some(ErrorDetails::other(
            "invalid polling inference/raw-evidence partition",
        ));
        return false;
    }
    aggregate.secret_values = aggregate.secret_values.union(&attempt.secret_values);
    aggregate.end_ns = attempt.end_ns;
    aggregate.status = attempt.status;
    aggregate
        .response_headers
        .clone_from(&attempt.response_headers);
    redact_merged_location(aggregate);
    aggregate.recv_start_ns = aggregate.recv_start_ns.or(attempt.recv_start_ns);
    if keep_responses {
        aggregate.responses.append(&mut attempt.responses);
    }
    match (&mut aggregate.trace, &attempt.trace) {
        (Some(target), Some(source)) => merge_trace(target, source),
        (None, Some(source)) => aggregate.trace = Some(source.clone()),
        // A later attempt with no trace produced no observed body boundary, so
        // an earlier attempt's EOF must not survive as the aggregate's.
        (Some(target), None) => target.response_body_eof_ns = None,
        (None, None) => {}
    }
    true
}

fn merge_trace(target: &mut TraceData, source: &TraceData) {
    target
        .request_chunks
        .extend_from_slice(&source.request_chunks);
    target
        .response_chunks
        .extend_from_slice(&source.response_chunks);
    target.request_chunks_count = target
        .request_chunks_count
        .saturating_add(source.request_chunks_count);
    target.request_bytes_total = target
        .request_bytes_total
        .saturating_add(source.request_bytes_total);
    target.response_chunks_count = target
        .response_chunks_count
        .saturating_add(source.response_chunks_count);
    target.response_bytes_total = target
        .response_bytes_total
        .saturating_add(source.response_bytes_total);
    target.response_receive_end_ns = source
        .response_receive_end_ns
        .or(target.response_receive_end_ns);
    // The aggregate's exact body EOF belongs to its LAST attempt. Replace it
    // unconditionally: a later poll/download that errored or did not drain to
    // EOF must not keep an earlier successful submit's boundary (which may even
    // precede the aggregate's final retained response).
    target.response_body_eof_ns = source.response_body_eof_ns;
    target.response_status_code = source.response_status_code.or(target.response_status_code);
    target.response_reason = source
        .response_reason
        .clone()
        .or_else(|| target.response_reason.clone());
    target.error_timestamp_ns = source.error_timestamp_ns.or(target.error_timestamp_ns);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::exchange::measure::TextResponse;

    fn record(value: Value) -> RequestRecord {
        let body = Bytes::from(serde_json::to_vec(&value).unwrap());
        RequestRecord {
            responses: vec![Response::Text(TextResponse {
                perf_ns: 2,
                text: String::from_utf8(body.to_vec()).unwrap(),
                body,
                content_type: Some("application/json".into()),
            })],
            ..RequestRecord::started(1)
        }
    }

    #[test]
    fn unset_video_download_max_redirects_uses_the_oracle_default() {
        use aiperf_test_support::isolation::ran_in_child;
        let name = concat!(
            module_path!(),
            "::unset_video_download_max_redirects_uses_the_oracle_default"
        );
        if ran_in_child(name, &[(VIDEO_DOWNLOAD_MAX_REDIRECTS_ENV, None)]) {
            return;
        }
        assert_eq!(
            video_download_max_redirects_from_env().unwrap(),
            DEFAULT_VIDEO_DOWNLOAD_MAX_REDIRECTS
        );
    }

    #[test]
    fn authored_video_download_max_redirects_is_read() {
        use aiperf_test_support::isolation::ran_in_child;
        let name = concat!(
            module_path!(),
            "::authored_video_download_max_redirects_is_read"
        );
        if ran_in_child(name, &[(VIDEO_DOWNLOAD_MAX_REDIRECTS_ENV, Some("0"))]) {
            return;
        }
        assert_eq!(video_download_max_redirects_from_env().unwrap(), 0);
    }

    #[test]
    fn invalid_video_download_max_redirects_fails_instead_of_defaulting() {
        use aiperf_test_support::isolation::ran_in_child;
        let name = concat!(
            module_path!(),
            "::invalid_video_download_max_redirects_fails_instead_of_defaulting"
        );
        if ran_in_child(name, &[(VIDEO_DOWNLOAD_MAX_REDIRECTS_ENV, Some("101"))]) {
            return;
        }
        let error = video_download_max_redirects_from_env()
            .expect_err("an out-of-range value is not a settings value");
        assert_eq!(error.var(), VIDEO_DOWNLOAD_MAX_REDIRECTS_ENV);
    }

    #[test]
    fn content_download_never_crosses_credentials_to_a_foreign_origin() {
        use crate::model::exchange::headers::HeaderList;
        let poll = "http://u:p@endpoint.example:8443/v1/videos/job-1";
        let authed_headers = || {
            HeaderList::from([
                ("Authorization".to_string(), "Basic dTpw".to_string()),
                ("X-Acme-Token".to_string(), "secret".to_string()),
                (
                    "User-Agent".to_string(),
                    "aiperf-transport-http/0".to_string(),
                ),
                ("Content-Type".to_string(), "application/json".to_string()),
            ])
        };

        // Same origin keeps the request's headers — a LABELED divergence:
        // the oracle derives per request from the content URL (no userinfo
        // there → no auth on its download); keeping the endpoint's
        // credentials on the same origin is deliberate (conservative,
        // same-origin only).
        let mut headers = authed_headers();
        apply_content_credential_policy(
            &mut headers,
            poll,
            "http://endpoint.example:8443/media/content.mp4",
        )
        .unwrap();
        assert_eq!(
            headers.get("Authorization").map(String::as_str),
            Some("Basic dTpw"),
            "same-origin content keeps the derived auth"
        );
        assert!(headers.contains_key("X-Acme-Token"));

        // Foreign origin: only user-agent survives — neither the URL-derived
        // Basic nor an authored secret nor a Bearer may cross (the oracle's
        // allowlist; closes the pre-existing Bearer variant too).
        let mut headers = authed_headers();
        apply_content_credential_policy(
            &mut headers,
            poll,
            "http://cdn.example:9000/media/content.mp4",
        )
        .unwrap();
        assert_eq!(
            headers.keys().cloned().collect::<Vec<_>>(),
            ["User-Agent".to_string()],
            "foreign-origin content receives only the allowlist"
        );

        // A foreign content URL carrying its own userinfo is REJECTED at
        // resolution: a server-chosen authority must never relay credentials
        // to a host the server also chose (the oracle's
        // `_validated_video_url`).
        assert!(
            resolve_content_url("http://v:q@cdn.example:9000/media/content.mp4").is_err(),
            "a foreign content URL with userinfo must be refused"
        );
        // And the policy itself fails closed if such a URL reaches it anyway.
        let mut headers = authed_headers();
        let error = apply_content_credential_policy(
            &mut headers,
            poll,
            "http://v:q@cdn.example:9000/media/content.mp4",
        )
        .unwrap_err();
        assert!(
            error.message.contains("invalid content URL"),
            "the credential relay fails closed: {error:?}"
        );
        assert!(!headers.contains_key("Authorization"));
        assert!(!headers.contains_key("X-Acme-Token"));

        // Same origin + content URL carrying the SAME credentials the
        // lowering already attached (the default `…/content` append retains
        // the endpoint's userinfo): idempotent — no conflict, header
        // unchanged. The trap: a strict
        // conflict-on-any-existing-Authorization would fail EVERY default
        // download against a credentialed endpoint.
        let mut headers = authed_headers();
        apply_content_credential_policy(
            &mut headers,
            poll,
            "http://u:p@endpoint.example:8443/v1/videos/job-1/content",
        )
        .unwrap();
        assert_eq!(
            headers.get("Authorization").map(String::as_str),
            Some("Basic dTpw"),
            "the same credential already attached is idempotent, not a conflict"
        );

        // The oracle's `_validated_video_url` requires an absolute HTTP(S)
        // content URL, so a network-path reference is rejected before the
        // credential policy runs (`Invalid download URL`, `URL validation`).
        let error = resolve_content_url("//:@cdn.example:9000/x").unwrap_err();
        assert_eq!(
            error.message, "Failed to download video: invalid content URL",
            "a network-path content reference is not absolute"
        );

        // A foreign content URL carrying the fully-empty `:@` marker is
        // server-chosen userinfo and is rejected, matching the
        // oracle's `_validated_video_url`.
        assert!(
            resolve_content_url("http://:@cdn.example:9000/x").is_err(),
            "the foreign content URL's `:@` marker must be refused"
        );

        // Same origin + the content URL's own derivation attached already
        // under ONE spelling, but a DIFFERENTLY-CASED second Authorization
        // also present: HTTP header names are case-insensitive, so two
        // spellings on one request are a conflict regardless of the first
        // match's equality (recheck blocker, d0f4bb82).
        let mut headers = authed_headers();
        headers.insert("authorization".to_string(), "Bearer other".to_string());
        let error = apply_content_credential_policy(
            &mut headers,
            poll,
            "http://u:p@endpoint.example:8443/v1/videos/job-1/content",
        )
        .unwrap_err();
        assert!(
            error
                .message
                .contains("Cannot combine AUTHORIZATION header"),
            "dual-spelling Authorization must refuse: {error:?}"
        );

        // Same origin + content URL userinfo while headers carry DIFFERENT
        // auth: refuse. This is a defensive path — resolution already rejects
        // server-chosen userinfo (matching the oracle's `_validated_video_url`)
        // — and it keeps the dual-credential refusal for a URL that reaches it.
        let mut headers = authed_headers();
        let error = apply_content_credential_policy(
            &mut headers,
            poll,
            "http://v:q@endpoint.example:8443/media/content.mp4",
        )
        .unwrap_err();
        assert!(
            error
                .message
                .contains("Cannot combine AUTHORIZATION header"),
            "{error:?}"
        );

        // An unparseable reference is never same-origin: fail closed (strip).
        let mut headers = authed_headers();
        apply_content_credential_policy(&mut headers, "not a url", "http://cdn.example/x").unwrap();
        assert!(!headers.contains_key("Authorization"));
    }

    #[test]
    fn video_protocol_extracts_id_states_and_content_url() {
        let protocol = JsonVideoPollingProtocol;
        assert_eq!(
            protocol
                .job_id(&record(serde_json::json!({"id":"video-1"})))
                .unwrap(),
            "video-1"
        );
        assert_eq!(
            protocol
                .state(&record(serde_json::json!({"status":"queued"})))
                .unwrap(),
            PollingState::Pending
        );
        assert_eq!(
            protocol
                .state(&record(serde_json::json!({"status":"completed"})))
                .unwrap(),
            PollingState::Completed
        );
        assert_eq!(
            protocol
                .state(&record(
                    serde_json::json!({"status":"failed","error":{"message":"boom"}})
                ))
                .unwrap(),
            PollingState::Failed("boom".into())
        );
        assert_eq!(
            protocol
                .content_url(&record(serde_json::json!({"url":"/content"})))
                .unwrap(),
            Some("/content".into())
        );
    }

    #[test]
    fn video_protocol_state_matches_oracle_case_insensitive_enum() {
        // The oracle compares `status == VideoJobStatus.COMPLETED` /
        // `== VideoJobStatus.FAILED` (pinned ai-dynamo/aiperf @ 62510dc2b) where VideoJobStatus is a
        // CaseInsensitiveStrEnum: normalization lowercases and maps dashes to
        // underscores, so a server
        // answering "Completed" completes there instead of polling to the
        // timeout.
        let protocol = JsonVideoPollingProtocol;
        for status in ["Completed", "COMPLETED", "cOmPlEtEd"] {
            assert_eq!(
                protocol
                    .state(&record(serde_json::json!({"status": status})))
                    .unwrap(),
                PollingState::Completed,
                "{status:?} must classify as terminal-completed"
            );
        }
        for status in ["Failed", "FAILED"] {
            assert_eq!(
                protocol
                    .state(&record(
                        serde_json::json!({"status": status, "error": {"message": "boom"}})
                    ))
                    .unwrap(),
                PollingState::Failed("boom".into()),
                "{status:?} must classify as terminal-failed"
            );
        }
        // Dash/underscore normalization reproduces the oracle's non-terminal
        // read of "in-progress" (== VideoJobStatus.IN_PROGRESS after
        // normalization), and near-miss spellings stay pending on both sides.
        for status in [
            "in-progress",
            "In_Progress",
            "IN-PROGRESS",
            "queued",
            "complete",
        ] {
            assert_eq!(
                protocol
                    .state(&record(serde_json::json!({"status": status})))
                    .unwrap(),
                PollingState::Pending,
                "{status:?} must stay pending"
            );
        }
        assert_eq!(
            normalize_job_status("In-Progress"),
            "in_progress",
            "the helper reproduces _normalize_name exactly"
        );
    }

    #[test]
    fn polling_urls_append_without_corrupting_query() {
        assert_eq!(
            append_path("http://host/v1/videos?api=1", "id").unwrap(),
            "http://host/v1/videos/id?api=1"
        );
        // The oracle's `_validated_video_url` requires an absolute HTTP(S)
        // content URL, so a path-relative reference is rejected as
        // `Invalid download URL` at `URL validation`.
        let error = resolve_content_url("/v1/videos/id/content").unwrap_err();
        assert_eq!(
            error.message, "Failed to download video: invalid content URL",
            "a path-relative content reference is not absolute"
        );
        assert_eq!(
            append_path("http://bücher.example/v1/videos", "id").unwrap(),
            "http://bücher.example/v1/videos/id"
        );
    }

    #[test]
    fn content_origin_matches_oracle_without_idna_normalization() {
        for (a, b) in [
            ("https://EXAMPLE.com/a", "https://example.com:443/b"),
            ("HTTP://example.com:80/a", "http://example.com/b"),
            ("https://[::1]:443/a", "https://[::1]/b"),
        ] {
            assert!(same_content_origin(a, b), "{a} vs {b}");
        }
        for (a, b) in [
            ("https://example.com:8443/a", "https://example.com/b"),
            ("http://example.com:443/a", "https://example.com/b"),
            (
                "https://bücher.example/a",
                "https://xn--bcher-kva.example/b",
            ),
            ("https://example.com./a", "https://example.com/b"),
            ("https://example.com:0/a", "https://example.com/b"),
            ("https://example.com:0/a", "https://example.com:0/b"),
            ("https://example.com:notaport/a", "https://example.com/b"),
            ("https://example.com/a", "https://example.com:notaport/b"),
            ("/content", "https://example.com/b"),
        ] {
            assert!(!same_content_origin(a, b), "{a} vs {b}");
        }
        // Userinfo plays no part in the origin comparison.
        for (a, b) in [
            ("https://u:p@example.com/a", "https://example.com/b"),
            ("https://u%C3%A9:p@example.com/a", "https://EXAMPLE.com/b"),
            ("https://:@example.com/a", "https://example.com/b"),
        ] {
            assert!(same_content_origin(a, b), "{a} vs {b}");
        }
        // The oracle's `_validated_video_url` requires an absolute HTTP(S)
        // content URL: network-path and path-relative references are
        // rejected. A userinfo-bearing absolute URL still carries its raw
        // text forward for derivation (userinfo rejection is handled separately). The
        // port-0 and unparseable-port rejections survive.
        for value in ["//example.com/content", "content", "/content"] {
            let error = resolve_content_url(value).unwrap_err();
            assert_eq!(
                error.message, "Failed to download video: invalid content URL",
                "{value:?} is not an absolute HTTP(S) URL"
            );
        }
        assert_eq!(
            // A server-chosen authority carrying userinfo is rejected outright
            // (the oracle's `_validated_video_url`).
            resolve_content_url("https://user:secret@example.com/content")
                .unwrap_err()
                .message,
            "Failed to download video: invalid content URL"
        );
        for value in [
            "https://example.com:0/secret?token=x",
            "https://example.com:notaport/secret",
        ] {
            let error = resolve_content_url(value).unwrap_err();
            assert_eq!(
                error.message,
                "Failed to download video: invalid content URL"
            );
        }
    }

    #[test]
    fn content_resolution_rejects_ambiguous_spellings() {
        // Guard pins: with the `%` guard narrowed to the host,
        // the ambiguous-spelling classes still fail closed — encoded host,
        // control characters, whitespace, and backslash (the url crate
        // treats `\` as a path separator for special schemes, so the hostile
        // `\\B\x` shape must be rejected BEFORE classification rather than
        // joined into a network-path escape to host B).
        for value in [
            "https://ex%61mple.com/x",
            "https://example.com/x\ty",
            "https://example.com/x\u{1}y",
            "https://example.com\\x",
            "\\\\B\\x",
        ] {
            let error = resolve_content_url(value).unwrap_err();
            assert_eq!(
                error.message, "Failed to download video: invalid content URL",
                "{value:?} must fail closed"
            );
        }
    }

    #[test]
    fn redirect_targets_resolve_like_the_oracle_and_reject_userinfo() {
        // Oracle `_resolve_video_redirect` + `_validated_video_url` (pinned
        // ea6756d1): a relative reference resolves against the URL that
        // produced the 3xx, an absolute one is validated as written, and a
        // target that carries userinfo is refused outright.
        let requested = "http://a.example:9000/v1/videos/j1/content";
        assert_eq!(
            resolve_redirect_target(requested, "/real.mp4").unwrap(),
            "http://a.example:9000/real.mp4"
        );
        assert_eq!(
            resolve_redirect_target(requested, "//cdn.example:9000/x").unwrap(),
            "http://cdn.example:9000/x"
        );
        assert_eq!(
            resolve_redirect_target(requested, "https://cdn.example/x#frag").unwrap(),
            "https://cdn.example/x",
            "the oracle drops the fragment before the hop"
        );
        for value in [
            "",
            "https://u:p@cdn.example/x",
            "https://@cdn.example/x",
            "//@cdn.example/x",
            "https://example.com\\x",
            "https://example.com/x\ty",
            "ftp://cdn.example/x",
            "https://ex%61mple.com/x",
            "/100%",
            "/x?sig=%zz",
            // An explicitly empty port is not the default port: the oracle's
            // `_validated_video_url` rejects it as an invalid download port.
            "https://cdn.example:/object.mp4",
            "//cdn.example:/object.mp4",
        ] {
            let error = resolve_redirect_target(requested, value).unwrap_err();
            assert_eq!(
                error.message, "Failed to download video: invalid content URL",
                "{value:?} must fail closed"
            );
        }
    }

    #[test]
    fn resolve_content_url_requires_an_absolute_http_url() {
        // The oracle's `_validated_video_url` requires an absolute HTTP(S)
        // content URL: a bare filename or path-relative reference is
        // rejected rather than joined onto the poll URL.
        for value in ["clip.mp4", "/v1/videos/clip.mp4", "//cdn.example/x"] {
            let error = resolve_content_url(value).unwrap_err();
            assert_eq!(
                error.message, "Failed to download video: invalid content URL",
                "{value:?} is not an absolute HTTP(S) URL"
            );
        }
        // An absolute authored URL carries its raw text forward, but a
        // server-chosen authority carrying userinfo is rejected (the oracle's `_validated_video_url`).
        let error = resolve_content_url("http://u:p@authored-a.example:9000/v1/videos/clip.mp4")
            .unwrap_err();
        assert_eq!(
            error.message, "Failed to download video: invalid content URL",
            "a userinfo-bearing content URL must be refused"
        );
        // A hostile path-escapes-host shape never leaves the endpoint: the
        // backslash guard refuses before the url crate's `\`-as-`/` rule can
        // reinterpret `\\B\x` as the network-path `//B/x`.
        let error = resolve_content_url("\\\\B\\x").unwrap_err();
        assert_eq!(
            error.message, "Failed to download video: invalid content URL",
            "the hostile shape is refused — the download stays on A"
        );
    }

    #[test]
    fn falsey_content_urls_fall_back_but_truthy_nonstrings_fail() {
        for value in [
            Value::Null,
            serde_json::json!(false),
            serde_json::json!(""),
            serde_json::json!(0),
            serde_json::json!(0.0),
            serde_json::json!([]),
            serde_json::json!({}),
        ] {
            assert_eq!(
                JsonVideoPollingProtocol
                    .content_url(&record(serde_json::json!({"url":value})))
                    .unwrap(),
                None
            );
        }
        for value in [
            serde_json::json!(true),
            serde_json::json!(1),
            serde_json::json!(["x"]),
            serde_json::json!({"x":1}),
        ] {
            assert!(
                JsonVideoPollingProtocol
                    .content_url(&record(serde_json::json!({"url":value})))
                    .is_err()
            );
        }
    }

    #[test]
    fn foreign_content_config_clears_all_credential_and_identity_sources() {
        use crate::transport_http_wire::sigv4::SigV4Request;
        let submit = RequestConfig::new("https://example.com/v1/videos")
            .header("authorization", "Bearer test-key")
            .header("X-Acme-Token", "test-token")
            .header("Cookie", "session=test")
            .header("uSeR-aGeNt", "custom-agent")
            .param("token", "test-query")
            .request_id("request")
            .correlation_id("session")
            .parent_correlation_id("parent")
            .reuse(crate::model::exchange::measure::ConnectionReuseStrategy::StickyUserSessions)
            .sigv4(SigV4Request::explicit("us-west-2", "sagemaker", None).unwrap());
        let foreign = content_download_config(
            &submit,
            "https://example.com/v1/videos/id",
            "https://runtime.sagemaker.us-west-2.amazonaws.com/content".into(),
        );
        assert_eq!(foreign.headers.len(), 1);
        assert_eq!(foreign.headers["uSeR-aGeNt"], "custom-agent");
        assert!(foreign.params.is_empty());
        assert!(
            foreign.request_id.is_none()
                && foreign.correlation_id.is_none()
                && foreign.parent_correlation_id.is_none()
        );
        assert!(foreign.sigv4.is_none() && foreign.sagemaker.is_none());
        assert_eq!(
            foreign.reuse,
            crate::model::exchange::measure::ConnectionReuseStrategy::Never
        );
        // A foreign hop bypasses the ambient proxy: the oracle sends it with
        // `trust_env=False`, so an ambient proxy decision must not
        // apply. An explicitly authored `endpoint.proxy` is still honored.
        assert!(
            foreign.bypass_ambient_proxy,
            "a foreign content hop must bypass the ambient proxy"
        );
        let policy = crate::transport_http_wire::transport::headers::HeaderPolicy {
            env_error: None,
            user_agent: "default-agent".to_owned(),
            session_header: Some("X-Custom-Session".to_owned()),
            session_affinity: true,
            x_session_id: true,
            x_smg_routing_key: true,
            dynamo_session_id: true,
        };
        let authored =
            crate::transport_http_wire::client::wire_headers::HeaderDict::from_header_list(
                &foreign.headers,
            )
            .expect("authored headers convert");
        let headers = policy
            .compose(&foreign, &authored, false, 0)
            .expect("header composition succeeds");
        assert!(headers.iter().map(|(name, _)| name).all(|name| matches!(
            name.as_str().to_ascii_lowercase().as_str(),
            "user-agent" | "accept" | "content-type"
        )));
        let same = content_download_config(
            &submit,
            "https://example.com/v1/videos/id",
            "https://example.com:443/content".into(),
        );
        assert_eq!(same.headers, submit.headers);
        assert_eq!(same.request_id, submit.request_id);
        assert_eq!(same.correlation_id, submit.correlation_id);
        assert!(same.sigv4.is_some());
        assert_eq!(same.reuse, submit.reuse);
        // A same-origin hop keeps the endpoint's ambient-proxy decision.
        assert!(
            !same.bypass_ambient_proxy,
            "a same-origin content hop dials normally"
        );
    }

    /// A server-chosen content or redirect target that already carries a query
    /// (a presigned signature) must keep only its own query; re-appending the
    /// endpoint's params would corrupt it.
    #[test]
    fn a_content_url_with_its_own_query_keeps_only_that_query() {
        let submit =
            RequestConfig::new("https://example.com/v1/videos").param("api-version", "2024-01-01");
        let signed = content_download_config(
            &submit,
            "https://example.com/v1/videos/id",
            "https://example.com/blob?sig=abc".into(),
        );
        assert!(
            signed.params.is_empty(),
            "the presigned query must not gain endpoint params"
        );
        let plain = content_download_config(
            &submit,
            "https://example.com/v1/videos/id",
            "https://example.com/blob".into(),
        );
        assert_eq!(plain.params, submit.params);
    }
}

#[cfg(test)]
mod url_selection_golden_tests {
    //! Oracle-golden consumer for the video-content same-origin gate:
    //! `tests/fixtures/url_selection_oracle_62510dc2b.json` is
    //! captured from the oracle's `_same_origin` by a golden generator.

    use super::same_content_origin;

    /// Per-case native dispositions for documented divergences. A listed case must NOT match
    /// the
    /// oracle outcome.
    const NATIVE_DISPOSITIONS: &[(&str, bool)] = &[
        // Two scheme-less strings parse to the same empty origin tuple on the
        // oracle; the native origin read rejects non-http(s) URLs outright
        // (fail-closed: no credential sharing outside http(s)).
        ("relative_urls_compare_equal", false),
        // Python's `parts.port or default` treats an explicit :0 as the
        // default port; the native read rejects port 0 outright.
        ("port_zero_is_default_on_oracle", false),
    ];

    #[test]
    fn same_content_origin_matches_oracle_goldens() {
        // Parsed as a bare Value: this crate carries serde_json but not serde.
        let golden: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/transport_http_wire/fixtures/url_selection_oracle_62510dc2b.json"
        ))
        .expect("golden parses");
        let cases = golden["origin_cases"]
            .as_array()
            .expect("origin_cases array");
        // The full ordered inventory is pinned, so dropping a matching case
        // fails here rather than silently narrowing coverage.
        let expected_names: Vec<&str> = [
            "identical",
            "default_port_normalized",
            "scheme_mismatch_same_port",
            "explicit_default_port_vs_other",
            "unparseable_port_is_foreign",
            "both_unparseable_not_same",
            "relative_urls_compare_equal",
            "userinfo_stripped_to_host",
            "port_zero_is_default_on_oracle",
        ]
        .into_iter()
        .collect();
        let actual: Vec<&str> = cases
            .iter()
            .map(|case| case["name"].as_str().expect("case name"))
            .collect();
        assert_eq!(actual, expected_names, "origin case inventory drifted");
        let expected: Vec<&str> = NATIVE_DISPOSITIONS.iter().map(|(name, _)| *name).collect();
        let mut dispositioned = Vec::new();
        for case in cases {
            let name = case["name"].as_str().expect("case name");
            let url = case["input"]["url"].as_str().expect("url");
            let reference = case["input"]["reference"].as_str().expect("reference");
            let outcome = case["outcome"].as_bool().expect("outcome");
            let native = same_content_origin(url, reference);
            match NATIVE_DISPOSITIONS.iter().find(|(n, _)| *n == name) {
                Some((_, expected_native)) => {
                    dispositioned.push(name);
                    assert_eq!(
                        native, *expected_native,
                        "{name}: dispositioned native outcome"
                    );
                    assert_ne!(
                        native, outcome,
                        "{name}: a dispositioned case must not match the oracle"
                    );
                }
                None => assert_eq!(native, outcome, "{name}: outcome mismatch"),
            }
        }
        assert_eq!(
            dispositioned, expected,
            "every origin disposition must be exercised"
        );
    }
}

#[cfg(test)]
mod body_eof_merge_tests {
    use super::*;

    /// The aggregate carries the LAST attempt's exact body EOF only:
    /// a later non-draining attempt must not keep an earlier submit's boundary.
    #[test]
    fn merge_trace_takes_only_the_last_attempts_exact_body_eof() {
        let mut target = TraceData {
            response_body_eof_ns: Some(10),
            ..Default::default()
        };
        let later_success = TraceData {
            response_body_eof_ns: Some(100),
            ..Default::default()
        };
        merge_trace(&mut target, &later_success);
        assert_eq!(target.response_body_eof_ns, Some(100));

        merge_trace(&mut target, &TraceData::default());
        assert_eq!(
            target.response_body_eof_ns, None,
            "a later failed/incomplete attempt must not retain an earlier submit EOF"
        );
    }

    fn aggregate_with_eof(eof_ns: i64) -> RequestRecord {
        RequestRecord {
            trace: Some(TraceData {
                response_body_eof_ns: Some(eof_ns),
                ..Default::default()
            }),
            ..RequestRecord::started(0)
        }
    }

    /// A later attempt with no trace at all produced no observed body boundary,
    /// so the aggregate must not keep an earlier EOF.
    #[test]
    fn trace_less_attempt_clears_the_aggregate_eof() {
        let mut aggregate = aggregate_with_eof(10);
        let mut attempt = RequestRecord::started(5);
        assert!(merge_attempt(&mut aggregate, &mut attempt, false));
        assert_eq!(
            aggregate.trace.unwrap().response_body_eof_ns,
            None,
            "a trace-less later attempt must clear the aggregate EOF"
        );

        let mut aggregate = aggregate_with_eof(10);
        let mut attempt = RequestRecord::started(5);
        assert!(merge_partial_attempt(&mut aggregate, &mut attempt));
        assert_eq!(aggregate.trace.unwrap().response_body_eof_ns, None);
    }

    /// A cancelled polling lifecycle did not finish with a successful drain.
    #[test]
    fn cancellation_clears_the_aggregate_eof() {
        let mut record = aggregate_with_eof(10);
        mark_cancelled(&mut record, 20, 5);
        assert!(record.error.is_some());
        assert_eq!(
            record.trace.unwrap().response_body_eof_ns,
            None,
            "cancellation must not export an earlier successful EOF"
        );
    }

    /// An attempt dropped before the transport's redirect handling reaches a
    /// record still holds the raw `Location`, which can carry a presigned URL.
    /// The merge is the last redaction opportunity for that record.
    #[test]
    fn partial_merge_redacts_a_server_selected_location() {
        let mut aggregate = RequestRecord::started(0);
        let mut attempt = RequestRecord::started(5);
        attempt.response_headers.insert(
            "location".to_owned(),
            "https://bucket.example/object?X-Amz-Signature=leaked".to_owned(),
        );
        attempt
            .response_headers
            .insert("content-type".to_owned(), "application/json".to_owned());
        assert!(merge_partial_attempt(&mut aggregate, &mut attempt));
        assert_eq!(aggregate.response_headers["location"], "<redacted>");
        // Non-credential headers are untouched.
        assert_eq!(
            aggregate.response_headers["content-type"],
            "application/json"
        );
    }

    /// The terminal merge path is idempotent over an already-redacted value and
    /// closes the same window for any attempt that reached it unredacted.
    #[test]
    fn terminal_merge_redacts_a_server_selected_location() {
        let mut aggregate = RequestRecord::started(0);
        let mut attempt = RequestRecord::started(5);
        attempt.response_headers.insert(
            "location".to_owned(),
            "https://bucket.example/object?X-Amz-Signature=leaked".to_owned(),
        );
        assert!(merge_attempt(&mut aggregate, &mut attempt, false));
        assert_eq!(aggregate.response_headers["location"], "<redacted>");
    }

    /// A redirect download failure carries no body diagnostic; the wrapper must
    /// not leave a dangling separator.
    #[test]
    fn download_failure_wrap_omits_an_empty_diagnostic() {
        assert_eq!(
            download_failure_message("job", &ErrorDetails::http(302, "")),
            "Failed to download video job"
        );
        assert_eq!(
            download_failure_message("job", &ErrorDetails::http(500, "boom")),
            "Failed to download video job: boom"
        );
    }
}
