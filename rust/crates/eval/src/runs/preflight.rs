// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Non-scored endpoint admission for the Harbor-style eval preparation pipeline.
//! Credential admission is side-effect-free. The separate endpoint probe sends
//! at most one models request and one inference request, never invokes a tool,
//! never attaches a recorder, trajectory, or suite denominator. Harbor runs a
//! benchmark without an endpoint gate and lets trials fail per-trial, so only
//! credential, reachability and inference-probe failures refuse the run; an
//! unreadable or model-missing models listing and a missing stream content type
//! are labelled warnings recorded in the report, with the inference probe as
//! the readiness signal.

use crate::capture::endpoint_profile::{CredentialError, check_api_key_env};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::num::NonZeroU32;
use std::path::Path;
use std::rc::Rc;
use std::task::{Context, Poll};

use aiperf_core::clock::Clock;
use aiperf_core::endpoints::chat_chunk::ChatChunk;
use aiperf_core::endpoints::models::{ModelEndpoint, RequestInfo, Turn};
use aiperf_core::endpoints::openai::ChatToolCallAssembler;
use aiperf_core::endpoints::openai::chat_json::{ChatJsonError, ChatJsonProjector};
use aiperf_core::endpoints::profile_validation::PreparedEndpointProfile;
use aiperf_core::endpoints::{
    ChatEndpoint, Endpoint, EndpointConfig, EndpointType, MessagesEndpoint, ReadinessPolicy,
    ResponsesEndpoint,
};
use aiperf_core::model::agent::spec::AgentPresetId;
use aiperf_core::model::agent::spec::AgentProgram;
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::headers::HeaderList;
use aiperf_core::model::exchange::measure::ErrorDetails;
use aiperf_core::model::exchange::measure::ErrorKind;
use aiperf_core::model::exchange::measure::FailureClass;
use aiperf_core::model::exchange::measure::FinishReason;
use aiperf_core::model::exchange::measure::ReportTypeOverride;
use aiperf_core::model::exchange::measure::RequestRecord;
use aiperf_core::model::exchange::measure::Response;
use aiperf_core::model::exchange::measure::SseMessage;
use aiperf_core::model::exchange::query::QueryParams;
use aiperf_core::transport_http_wire::client::http_client::{SseMessageFilter, SseResponsePolicy};
use aiperf_core::transport_http_wire::models::RequestConfig;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
use aiperf_core::transport_http_wire::transport::url::build_url;
use serde::Serialize;
use serde_json::{Value, json};

use crate::capture::run_config::EndpointProfileConfig;

const PROBE_MAX_TOKENS: u32 = 256;
const PROBE_TIMEOUT_NS: i64 = 60_000_000_000;
/// Per-read idle bound on the probe's response stream: a healthy endpoint
/// delivers response chunks promptly, so a longer silence is a stalled
/// stream, not a slow reply.
const PROBE_READ_IDLE_NS: i64 = 30_000_000_000;
/// Whole-probe backstop on the injected clock: the listing and the inference
/// probe each run under their own absolute 60 s client deadline with bounded
/// connect backoff, so a probe still unresolved past this bound is stalled
/// below its own deadlines and must error rather than hang the run.
const PROBE_BACKSTOP_NS: i64 = 2 * PROBE_TIMEOUT_NS + 30_000_000_000;
/// The preflight stage in flight, named by the backstop error's message.
const STAGE_PREPARE: &str = "preparing the preflight request";
const STAGE_LISTING: &str = "listing the served models";
const STAGE_PROBE: &str = "awaiting the inference probe response";
const MAX_BODY_BYTES: usize = 1024 * 1024;
const MAX_FRAME_BYTES: usize = 64 * 1024;
const MAX_ERROR_BYTES: u64 = 4096;
const DISPLAY_MARKER: &str = " (control/hidden characters removed)";
const REDACTED_DIAGNOSTIC: &str = "<redacted provider diagnostic>";

/// Protected summary: no URLs, model names, headers, provider bodies, tool
/// arguments, or credential values are retained. The probe cap applies only
/// to this non-scoring request, not to the agent's opportunity.
#[derive(Clone, Debug, Serialize)]
pub struct PreflightReport {
    schema: &'static str,
    non_scoring: bool,
    probe_max_output_tokens: Option<u32>,
    models_checked: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    models_check_reason: Option<&'static str>,
    probe_attempted: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    probe_status: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    probe_content_type: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    probe_frame_count: Option<usize>,
    streamed: bool,
    tool_call_received: Option<bool>,
    tool_names_in_catalog: Option<bool>,
    tool_arguments_valid: Option<bool>,
    probe_truncated: bool,
    usage_reported: Option<bool>,
    error_code: Option<&'static str>,
}

impl Default for PreflightReport {
    fn default() -> Self {
        Self {
            schema: "aiperf.eval.preflight/1",
            non_scoring: true,
            probe_max_output_tokens: Some(PROBE_MAX_TOKENS),
            models_checked: false,
            models_check_reason: None,
            probe_attempted: false,
            probe_status: None,
            probe_content_type: None,
            probe_frame_count: None,
            streamed: false,
            tool_call_received: None,
            tool_names_in_catalog: None,
            tool_arguments_valid: None,
            probe_truncated: false,
            usage_reported: None,
            error_code: None,
        }
    }
}

impl PreflightReport {
    /// Whether a complete, syntactically valid tool call arrived.
    /// Check catalog membership and arguments separately before claiming native
    /// validity. Missing or invalid sampled calls are warnings, not proof that
    /// tools are unsupported.
    pub fn has_tool_call(&self) -> bool {
        self.tool_call_received == Some(true)
    }

    /// Whether all received tool names belong to the selected native catalog.
    /// Missing calls and unknown names are distinct nonfatal observations.
    pub fn has_catalog_tool_names(&self) -> bool {
        self.tool_names_in_catalog == Some(true)
    }

    /// Whether every received tool call has a known name and arguments satisfying
    /// its real preset schema. Missing calls and invalid calls remain warnings;
    /// validation never executes a command.
    pub fn has_valid_tool_arguments(&self) -> bool {
        self.tool_arguments_valid == Some(true)
    }

    /// The non-scoring probe exhausted its own 256-token ceiling. Its result is
    /// inconclusive, not a malformed-stream refusal or a scored-agent cap.
    pub fn is_probe_truncated(&self) -> bool {
        self.probe_truncated
    }

    /// Whether the provider reported both prompt and completion token usage.
    /// Missing usage is unknown, never zero-filled or presented as free.
    pub fn has_usage(&self) -> bool {
        self.usage_reported == Some(true)
    }

    /// The probe observations that make its result inconclusive, as static
    /// Protected-summary phrases (no provider text), in report order. Empty
    /// when every sampled check passed. Callers warning on an inconclusive
    /// probe name these rather than restating the checks.
    pub fn inconclusive_reasons(&self) -> Vec<&'static str> {
        let mut reasons = Vec::new();
        if !self.models_checked {
            match self.models_check_reason {
                Some("models_listing_http_error") => reasons.push(
                    "the models listing returned an HTTP error, so served-model readiness is unverified",
                ),
                Some("models_listing_unreadable") => reasons.push(
                    "the models listing failed or was not JSON data[].id, so served-model readiness is unverified",
                ),
                Some("model_absent_from_served_listing") => reasons.push(
                    "the requested model was absent from the models listing (a filtered or paginated listing is inconclusive)",
                ),
                _ => {}
            }
        }
        if !self.has_valid_tool_arguments() {
            reasons.push(if self.has_tool_call() {
                "a sampled tool call's name or arguments failed the native catalog"
            } else {
                "no syntactically valid tool call arrived"
            });
        }
        if !self.has_usage() {
            reasons.push("the provider did not report both prompt and completion token usage");
        }
        if self.is_probe_truncated() {
            reasons.push("the probe exhausted its own 256-token ceiling");
        }
        if self.streamed && matches!(self.probe_content_type, Some("missing" | "other")) {
            reasons.push(
                "the endpoint answered the streaming probe without an SSE content type; the body still carried a valid stream",
            );
        }
        reasons
    }

    /// Write `preflight.json` to an existing owner-private job directory, using
    /// the suite's create-new, no-follow, 0600 and fsync artifact boundary.
    /// The caller owns the directory and can persist either success or failure.
    pub fn write(&self, job_dir: &Path) -> anyhow::Result<()> {
        aiperf_core::fsio::artifact_file::write_create_new(
            &job_dir.join("preflight.json"),
            &serde_json::to_vec_pretty(self)?,
        )
    }
}

/// A redacted admission error with a persistable Protected failure summary.
#[derive(Debug, thiserror::Error)]
#[error("{message}")]
pub struct PreflightError {
    message: String,
    report: Box<PreflightReport>,
}

impl PreflightError {
    /// The summary contains only stage booleans and a static error code.
    pub fn report(&self) -> &PreflightReport {
        &self.report
    }
}

fn fail(
    mut report: PreflightReport,
    code: &'static str,
    message: impl Into<String>,
) -> PreflightError {
    report.error_code = Some(code);
    PreflightError {
        message: message.into(),
        report: Box::new(report),
    }
}

/// Admit one native agent endpoint profile before image preparation. This
/// resolves only the explicitly named key, checks the Chat models listing
/// once, then sends ONE labelled non-scoring tool-calling request. There are no
/// readiness retries, inference fallback, implicit model selection, or tools
/// executed. The models listing is only a labelled warning when it is
/// unreadable or omits the requested model (a gateway may filter or paginate
/// it); the inference probe is the readiness signal, and only credential,
/// reachability and probe failures refuse the run. Each exchange runs under
/// its own absolute client deadline with a bounded read-idle stall bound, and
/// a whole-probe backstop guarantees the admission always resolves.
/// `--prepare-only` callers must skip this API entirely.
pub async fn probe_endpoint(
    profile: &EndpointProfileConfig,
    preset: AgentPresetId,
    clock: Rc<dyn Clock>,
) -> Result<PreflightReport, PreflightError> {
    crate::capture::run_config::validate_profile("eval", profile, false).map_err(|error| {
        fail(
            PreflightReport::default(),
            "E-PRE-CONFIG",
            error.to_string(),
        )
    })?;
    let credential_env = profile
        .bearer_token_env
        .as_deref()
        .or(profile.api_key_env.as_deref());
    check_api_key_env(credential_env).map_err(|error| {
        let code = match &error {
            CredentialError::Unset { .. }
            | CredentialError::NotUnicode { .. }
            | CredentialError::ProviderUnavailable => "E-KEYUNSET",
            CredentialError::Assignment | CredentialError::InvalidName => "E-KEYNAME",
        };
        fail(PreflightReport::default(), code, error.to_string())
    })?;
    let prepared =
        crate::capture::endpoint_profile::prepare_endpoint_profile(profile).map_err(|_| {
            fail(
                PreflightReport::default(),
                "E-PRE-CONFIG",
                "invalid endpoint profile for preflight",
            )
        })?;
    probe_prepared(&prepared, credential_env, preset, clock).await
}

async fn probe_prepared(
    prepared: &PreparedEndpointProfile,
    key_env: Option<&str>,
    preset: AgentPresetId,
    clock: Rc<dyn Clock>,
) -> Result<PreflightReport, PreflightError> {
    let raw = &prepared.profile.config;
    let secrets = raw.secret_values();
    // The stage in flight when the backstop fires. The per-request client
    // deadlines bound each exchange and the read-idle bound a silent stream,
    // but a stall below those must still resolve: the probe never hangs a run.
    let stage = Rc::new(Cell::new(STAGE_PREPARE));
    // The accumulated report at each stage boundary: the backstop fires only
    // while a stage's exchange is in flight, so the snapshot taken as a stage
    // begins carries every completed observation into a backstop error.
    let snapshot = Rc::new(std::cell::RefCell::new(PreflightReport::default()));
    let backstop_clock = clock.clone();
    let started_ns = backstop_clock.now_ns();
    let result = {
        let stage = stage.clone();
        let snapshot = snapshot.clone();
        aiperf_core::clock::timeout(&backstop_clock, PROBE_BACKSTOP_NS, async move {
            // Boxed: the whole probe state machine is large and would otherwise
            // be polled from the caller's stack frame.
            Box::pin(async {
        let probe_started_ns = clock.now_ns();
        let probe_clock = clock.clone();
        let mut report = PreflightReport::default();
        let raw = &prepared.profile.config;
        if (!raw.streaming && prepared.profile.endpoint_id.as_str() != "chat")
            || !matches!(
                preset,
                AgentPresetId::AiperfShellV1 | AgentPresetId::AiperfShellEditorV1
            )
            || !matches!(
                prepared.profile.endpoint_id.as_str(),
                "chat" | "responses" | "messages"
            )
        {
            return Err(fail(
                report,
                "E-PRE-CONFIG",
                "preflight requires a native aiperf-shell preset and supported agent endpoint",
            ));
        }
        if raw.urls.len() != 1 {
            return Err(fail(
                report,
                "E-PRE-CONFIG",
                "preflight requires exactly one endpoint URL",
            ));
        }
        let url = url::Url::parse(&raw.urls[0]).map_err(|_| {
            fail(
                report.clone(),
                "E-PRE-CONFIG",
                "invalid endpoint URL for preflight",
            )
        })?;
        if !matches!(url.scheme(), "http" | "https")
            || url.host_str().is_none()
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
        {
            return Err(fail(
                report,
                "E-PRE-CONFIG",
                "preflight endpoint URL must be HTTP(S), without credentials, query, or fragment",
            ));
        }
        let secret = raw.api_key.as_deref();
        let host = display_name(url.host_str().unwrap_or("endpoint"), secret);
        let model = display_name(&prepared.model, secret);
        let quoted_model = if let Some(name) = model.strip_suffix(DISPLAY_MARKER) {
            format!("\"{name}\"{DISPLAY_MARKER}")
        } else {
            format!("\"{model}\"")
        };
        let endpoint_id = prepared.profile.endpoint_id.as_str();
        let endpoint: &dyn Endpoint = match endpoint_id {
            "responses" => &ResponsesEndpoint,
            "messages" => &MessagesEndpoint,
            _ => &ChatEndpoint,
        };
        let endpoint_type = match endpoint_id {
            "responses" => EndpointType::Responses,
            "messages" => EndpointType::Messages,
            _ => EndpointType::Chat,
        };
        let mut config = EndpointConfig::from_raw(endpoint_type, raw.clone());
        let listing_config = probe_client_config(&prepared.profile.client);
        let transport =
            HttpTransport::new(clock.clone(), listing_config.clone()).with_raw_capture(false);
        // Non-streaming Chat probes are bounded semantically by the
        // complete-JSON projector, not a client wire ceiling. Only the
        // preflight-added bound is lifted: a user-authored client body cap
        // remains authoritative for the probe, and the models listing above
        // keeps its own bound regardless.
        let probe_transport = if raw.streaming {
            None
        } else {
            let mut config = listing_config;
            config.max_response_body_bytes = prepared.profile.client.max_response_body_bytes;
            Some(HttpTransport::new(clock, config).with_raw_capture(false))
        };
        // Only Chat declares models readiness; Responses/Messages are admitted
        // by the real inference probe below, never a guessed listing route.
        if endpoint_id == "chat" {
            config.wait_for_model_mode = "models".to_owned();
            let ReadinessPolicy::Request(readiness) = ChatEndpoint
                .readiness_policy(&config, &prepared.model)
                .map_err(|_| {
                    fail(
                        report.clone(),
                        "E-PRE-CONFIG",
                        "cannot prepare endpoint models request",
                    )
                })?
            else {
                return Err(fail(
                    report,
                    "E-PRE-CONFIG",
                    "endpoint has no models readiness request",
                ));
            };
            // Native dispatch accepts a full descriptor path as well as an API base.
            // Remove that suffix only for the sibling models route; preserve prefixes.
            let mut models_base = url.clone();
            if let Some(path) = ChatEndpoint.descriptor().endpoint_path
                && let Some(prefix) = url.path().trim_end_matches('/').strip_suffix(path)
            {
                models_base.set_path(prefix);
            }
            let request = endpoint_request(
                models_base.as_str(),
                &readiness.path,
                readiness.headers,
                &report,
            )?;
            stage.set(STAGE_LISTING);
            *snapshot.borrow_mut() = report.clone();
            tracing::info!("endpoint preflight: listing the served models");
            let listing = transport.get_without_redirects(&request).await;
            tracing::info!(status = ?listing.status, "endpoint preflight: models listing returned");
            // Credential and reachability failures stay hard refusals:
            // credentials are a security boundary, and an endpoint the
            // transport cannot reach fails the inference probe the same way.
            // Every other listing outcome is inconclusive — a gateway may
            // filter, paginate or omit the listing while completions still
            // work — so it degrades to a labelled models_check_reason and the
            // inference probe below remains the readiness signal (Harbor runs
            // without an endpoint gate and lets trials fail per-trial).
            if matches!(listing.status, Some(401) | Some(403) | None) {
                check_status(
                    &listing,
                    key_env,
                    &quoted_model,
                    &host,
                    secret,
                    &report,
                    None,
                )?;
            }
            if listing.status != Some(200) {
                report.models_check_reason = Some("models_listing_http_error");
            } else if let Some(reason) =
                models_listing_inconclusive_reason(&listing, &prepared.model)
            {
                report.models_check_reason = Some(reason);
            } else {
                report.models_checked = true;
            }
        } else {
            report.models_check_reason = Some("endpoint_has_no_models_readiness_contract");
            if endpoint_id == "responses" {
                // Codex rejects generation caps; the probe remains bounded by its
                // timeout and response-byte envelope, not a fictional token cap.
                report.probe_max_output_tokens = raw
                    .extra
                    .as_ref()
                    .and_then(|extra| extra.get("max_output_tokens"))
                    .and_then(Value::as_u64)
                    .and_then(|cap| u32::try_from(cap).ok());
            }
        }
        if let Some(key) = config.extra.as_ref().and_then(|extra| {
            extra.keys().find(|key| {
                matches!(
                    key.as_str(),
                    "messages"
                        | "tools"
                        | "model"
                        | "stream"
                        | "max_tokens"
                        | "max_completion_tokens"
                )
            })
        }) {
            return Err(fail(
                report,
                "E-PRE-CONFIG",
                format!(
                    "reserved preflight field override: {}",
                    display_name(key, secret)
                ),
            ));
        }
        let (body, validators) = probe_body(&config, &prepared.model, preset).map_err(|_| {
            fail(
                report.clone(),
                "E-PRE-CONFIG",
                "cannot format native tool-calling preflight request",
            )
        })?;
        let body = if endpoint_id == "chat" {
            body
        } else {
            let mut value: Value = serde_json::from_slice(&body)
                .map_err(|_| fail(report.clone(), "E-PRE-CONFIG", "invalid probe envelope"))?;
            if endpoint_id == "responses"
                && let Some(object) = value.as_object_mut()
            {
                object.remove("max_completion_tokens");
                object.remove("max_tokens");
            }
            let value = if endpoint_id == "responses" {
                ResponsesEndpoint.format_agent_payload_for_backend(
                    value,
                    ResponsesEndpoint::uses_codex_instructions(&config.urls),
                )
            } else {
                endpoint.format_agent_payload(value)
            }
            .map_err(|_| {
                fail(
                    report.clone(),
                    "E-PRE-CONFIG",
                    "cannot lower provider probe envelope",
                )
            })?;
            bytes::Bytes::from(serde_json::to_vec(&value).map_err(|_| {
                fail(
                    report.clone(),
                    "E-PRE-CONFIG",
                    "cannot serialize probe envelope",
                )
            })?)
        };
        let request = endpoint_request(
            &raw.urls[0],
            raw.path
                .as_deref()
                .or(endpoint.descriptor().endpoint_path)
                .unwrap_or(""),
            endpoint.format_headers(&config).map_err(|error| {
                fail(
                    report.clone(),
                    "E-PRE-CONFIG",
                    format!("endpoint header preparation refused: {error}"),
                )
            })?,
            &report,
        )?;
        let mut filter = ProbeFilter::new().map_err(|_| {
            fail(
                report.clone(),
                "E-PRE-CONFIG",
                "cannot initialize tool-call preflight decoder",
            )
        })?;
        filter.endpoint_id = endpoint_id.to_owned();
        filter.streaming = raw.streaming;
        filter.json = (!raw.streaming).then(|| ChatJsonProjector::new(MAX_BODY_BYTES));
        report.probe_attempted = true;
        stage.set(STAGE_PROBE);
        *snapshot.borrow_mut() = report.clone();
        tracing::info!("endpoint preflight: sending the inference probe");
        let probe_transport = probe_transport.as_ref().unwrap_or(&transport);
        let response = probe_transport
            .send_request_bytes_with_sse_filter_without_redirects(
                &request,
                body,
                raw.streaming,
                &mut filter,
            )
            .await;
        tracing::info!(status = ?response.status, "endpoint preflight: inference probe returned");
        tracing::debug!(frames = filter.frame_count, "endpoint preflight: probe frame count");
        report.probe_status = response.status;
        report.probe_frame_count = Some(filter.frame_count);
        report.probe_content_type = Some(match response.response_headers.get("content-type") {
            None => "missing",
            Some(value)
                if value
                    .split(';')
                    .next()
                    .is_some_and(|mime| mime.trim().eq_ignore_ascii_case("text/event-stream")) =>
            {
                "text/event-stream"
            }
            Some(_) => "other",
        });
        check_status(
            &response,
            key_env,
            &quoted_model,
            &host,
            secret,
            &report,
            Some(endpoint_id),
        )?;
        let content_type = report.probe_content_type.unwrap_or("missing");
        // A gateway or buffering proxy can answer the streaming probe without
        // an SSE content type while the body still carries the dialect's
        // stream. When the bounded decoder accepted a complete stream, the
        // content type degrades to a labelled warning (recorded through
        // probe_content_type and inconclusive_reasons) instead of a refusal;
        // E-PRE-STREAM remains for bodies the probe genuinely could not
        // interpret as the dialect's stream.
        if raw.streaming
            && content_type != "text/event-stream"
            && !(filter.frame_count > 0 && filter.assembler.has_valid_stream_terminal())
        {
            return Err(fail(
                report,
                "E-PRE-STREAM",
                format!("the endpoint did not stream (got {})", content_type),
            ));
        }
        report.streamed = raw.streaming;
        if response.error.is_some() {
            // The response head already succeeded here, so a Timeout kind is a
            // mid-stream stall: the read-idle bound is the probe's only
            // body-phase timer (the request/total deadlines do not cover a
            // silent SSE body).
            let stream_stalled = raw.streaming
                && response
                    .error
                    .as_ref()
                    .is_some_and(|error| error.kind == ErrorKind::Timeout);
            return Err(fail(
                report,
                if raw.streaming {
                    "E-PRE-STREAM"
                } else {
                    "E-PRE-JSON"
                },
                if stream_stalled {
                    format!(
                        "endpoint preflight stream stalled after {} s: no data arrived within the {} s read-idle bound; check for a buffering proxy or a hung provider",
                        (probe_clock.now_ns() - probe_started_ns) / 1_000_000_000,
                        PROBE_READ_IDLE_NS / 1_000_000_000
                    )
                } else if raw.streaming {
                    "the endpoint returned an incomplete, malformed, or oversized SSE stream"
                        .to_owned()
                } else {
                    "the endpoint returned incomplete, malformed, or oversized Chat JSON".to_owned()
                },
            ));
        }
        if !raw.streaming {
            // The projected semantic tree is the probe's only response input;
            // raw body bytes are neither buffered nor re-parsed on success.
            let value = filter.projected.take().ok_or_else(|| {
                fail(
                    report.clone(),
                    "E-PRE-JSON",
                    "the endpoint returned malformed or oversized Chat JSON",
                )
            })?;
            filter.has_usage = value.get("usage").is_some_and(|usage| {
                usage.get("prompt_tokens").and_then(Value::as_u64).is_some()
                    && usage
                        .get("completion_tokens")
                        .and_then(Value::as_u64)
                        .is_some()
            });
            filter.assembler.push_complete_chat(&value).map_err(|_| {
                fail(
                    report.clone(),
                    "E-PRE-JSON",
                    "the endpoint returned malformed Chat JSON",
                )
            })?;
            report.probe_frame_count = Some(1);
        }
        report.usage_reported = Some(filter.has_usage);
        let valid_stream_terminal = filter.assembler.has_valid_stream_terminal();
        let assembled = filter.assembler.finish_capture();
        if assembled.finish == Some(FinishReason::Length)
            && valid_stream_terminal
            && !matches!(
                assembled.failure,
                Some(aiperf_core::model::exchange::measure::DispatchFailure::CaptureOverflow { .. })
            )
        {
            report.probe_truncated = true;
            return Ok(report);
        }
        let message = assembled
            .message
            .filter(|_| assembled.failure.is_none())
            .ok_or_else(|| {
                fail(
                    report.clone(),
                    if raw.streaming {
                        "E-PRE-STREAM"
                    } else {
                        "E-PRE-JSON"
                    },
                    if raw.streaming {
                        "the endpoint returned an incomplete, malformed, or oversized SSE stream"
                    } else {
                        "the endpoint returned incomplete, malformed, or oversized Chat JSON"
                    },
                )
            })?;
        report.tool_call_received = Some(!message.tool_calls.is_empty());
        if report.has_tool_call() {
            report.tool_names_in_catalog = Some(
                message
                    .tool_calls
                    .iter()
                    .all(|call| validators.contains_key(&call.function.name)),
            );
            report.tool_arguments_valid = Some(message.tool_calls.iter().all(|call| {
                serde_json::from_str::<Value>(&call.function.arguments)
                    .ok()
                    .is_some_and(|args| {
                        validators
                            .get(&call.function.name)
                            .is_some_and(|validator| validator.is_valid(&args))
                    })
            }));
        }
        Ok(report)
    })
    .await
        })
        .await
    };
    let result = result.unwrap_or_else(|_| {
        // The dropped probe future's stage-boundary snapshot: completed
        // observations (a successful models listing, a started probe)
        // survive into the backstop error instead of resetting to a default.
        let mut report = snapshot.borrow().clone();
        report.probe_attempted = stage.get() == STAGE_PROBE;
        Err(fail(
            report,
            "E-PRE-TRANSPORT",
            format!(
                "endpoint preflight did not finish within its {} s backstop while {} ({} s elapsed); no completed exchange was observed — check the endpoint URL, DNS resolution, and proxy environment",
                PROBE_BACKSTOP_NS / 1_000_000_000,
                stage.get(),
                (backstop_clock.now_ns() - started_ns) / 1_000_000_000,
            ),
        ))
    });
    result.map_err(|mut error: PreflightError| {
        error.message = secrets.redact_text(&error.message);
        error
    })
}

fn endpoint_request(
    base: &str,
    path: &str,
    headers: HeaderList,
    report: &PreflightReport,
) -> Result<RequestConfig, PreflightError> {
    let url = build_url(base, path, &QueryParams::new()).map_err(|_| {
        fail(
            report.clone(),
            "E-PRE-CONFIG",
            "invalid endpoint URL for preflight",
        )
    })?;
    let mut request = RequestConfig::new(url);
    request.headers = headers;
    Ok(request)
}

fn probe_body(
    config: &EndpointConfig,
    model: &str,
    preset: AgentPresetId,
) -> anyhow::Result<(bytes::Bytes, BTreeMap<String, jsonschema::Validator>)> {
    let spec = aiperf_workloads::agent::presets::resolve(
        preset,
        1,
        "non-scored endpoint preflight",
        false,
    )?;
    let AgentProgram::ToolLoop(program) = &spec.program;
    let tools = aiperf_core::model::agent::request_wire::tools_wire(&program.tools)?;
    // Use the real chat formatter (including stream usage and token vocabulary).
    // Only this labelled non-scoring probe has a small generation ceiling.
    let mut config = config.clone();
    // The native request always requests usage; do not allow a probe-only
    // suppression to make the capability summary misleading.
    if config.streaming {
        config
            .extra
            .get_or_insert_default()
            .insert("stream_options".into(), json!({"include_usage":true}));
    } else if let Some(extra) = &mut config.extra {
        extra.remove("stream_options");
    }
    let request = RequestInfo {
        model_endpoint: ModelEndpoint {
            primary_model_name: model.to_owned(),
            endpoint: config,
        },
        turns: vec![Turn {
            max_tokens: Some(PROBE_MAX_TOKENS),
            raw_tools: Some(serde_json::from_slice(&tools)?),
            raw_messages: Some(vec![
                json!({"role":"system","content":program.prompt.system}),
                json!({"role":"user","content":"This is a non-scored endpoint preflight. Return one bash tool call with command printf preflight. Do not answer with prose. No tool will be executed."}),
            ]),
            ..Turn::default()
        }],
        system_message: None,
        user_context_message: None,
        credit_phase: CreditPhase::Profiling,
        x_request_id: None,
        x_correlation_id: None,
        conversation_id: None,
    };
    Ok((
        ChatEndpoint
            .format_payload(&request)?
            .materialize_standalone()?,
        program
            .tools
            .entries()
            .iter()
            .map(|tool| {
                let schema: Value = serde_json::from_slice(&tool.parameters)?;
                let validator = jsonschema::options()
                    .with_retriever(DenySchemaRetrieval)
                    .build(&schema)
                    .map_err(|_| anyhow::anyhow!("invalid native preflight tool schema"))?;
                Ok((tool.name.clone(), validator))
            })
            .collect::<anyhow::Result<_>>()?,
    ))
}

fn probe_client_config(
    config: &aiperf_core::transport_http_wire::config::ClientConfig,
) -> aiperf_core::transport_http_wire::config::ClientConfig {
    let mut config = config.clone();
    // A single transient connect failure (a listener mid-restart, a slow
    // resolver) must not refuse the whole run: two pre-send retries ride the
    // transport's clock-driven linear backoff, and `total_timeout_ns` remains
    // the one absolute deadline across both requests, so the worst case stays
    // bounded at about two minutes.
    config.max_connect_retries = 2;
    config.connect_retry_backoff_ns = 500_000_000;
    config.total_timeout_ns = Some(PROBE_TIMEOUT_NS);
    // A stream that opens and then delivers nothing is a stall, not a slow
    // reply: bound the gap between body reads. The bound is body-only — a
    // probe whose head takes longer than this still fits its own 60 s total
    // budget, which is the deadline that bounds the head wait here.
    config.read_idle_timeout_ns = Some(PROBE_READ_IDLE_NS);
    config.head_idle_timeout_ns = None;
    config.max_response_body_bytes = Some(MAX_BODY_BYTES as u64);
    config.collect_trace_chunks = false;
    config
}

// Preset schemas are local definitions. Feature unification must never turn a
// schema compile into file or network acquisition, matching native admission.
#[derive(Debug)]
struct DenySchemaRetrieval;
impl jsonschema::Retrieve for DenySchemaRetrieval {
    fn retrieve(
        &self,
        _: &jsonschema::Uri<String>,
    ) -> Result<Value, Box<dyn std::error::Error + Send + Sync>> {
        Err("external schema retrieval is disabled".into())
    }
}

/// Verify the chat models listing body against the exact requested model.
/// `None` means the listing verified the model; otherwise the returned static
/// Protected reason marks the listing check inconclusive — no provider text is
/// retained — and the inference probe remains the readiness signal.
fn models_listing_inconclusive_reason(
    listing: &RequestRecord,
    model: &str,
) -> Option<&'static str> {
    if listing.error.is_some()
        || listing
            .responses
            .iter()
            .any(|response| matches!(response, Response::Binary(_)))
    {
        return Some("models_listing_unreadable");
    }
    let listing_json = listing
        .responses
        .iter()
        .find_map(|response| match response {
            Response::Text(text) => text.json(),
            _ => None,
        });
    let ids = listing_json
        .as_ref()
        .and_then(|value| value.get("data").and_then(Value::as_array))
        .and_then(|data| {
            data.iter()
                .map(|entry| entry.get("id").and_then(Value::as_str))
                .collect::<Option<Vec<_>>>()
        });
    match ids {
        Some(ids) if ids.contains(&model) => None,
        Some(_) => Some("model_absent_from_served_listing"),
        None => Some("models_listing_unreadable"),
    }
}

fn check_status(
    record: &RequestRecord,
    variable: Option<&str>,
    quoted_model: &str,
    host: &str,
    secret: Option<&str>,
    report: &PreflightReport,
    probe_endpoint_id: Option<&str>,
) -> Result<(), PreflightError> {
    match record.status {
        Some(200) => Ok(()),
        Some(401) => Err(fail(
            report.clone(),
            "E-PRE-AUTH",
            match variable {
                Some(variable) => format!("the endpoint refused the credential from ${variable} (HTTP 401)"),
                None => "the endpoint requires authentication (HTTP 401); export a key and pass --api-key-env VAR".to_owned(),
            },
        )),
        Some(404) if probe_endpoint_id.is_some() => Err(fail(
            report.clone(),
            "E-PRE-HTTP",
            if probe_endpoint_id == Some("chat") {
                if report.models_checked {
                    format!("chat completions returned HTTP 404 at {host} after model listing; check the endpoint route")
                } else {
                    format!("chat completions returned HTTP 404 at {host}; check the endpoint route and model {quoted_model}")
                }
            } else {
                format!("provider inference returned HTTP 404 at {host}; check the selected endpoint route and model")
            },
        )),
        Some(403) if !matches!(probe_endpoint_id, Some("chat")) => Err(fail(
            report.clone(), "E-PRE-AUTH", "the provider refused the credential or account authority (HTTP 403)"
        )),
        Some(400) if probe_endpoint_id.is_some() => {
            if probe_endpoint_id != Some("chat") {
                return Err(fail(report.clone(), "E-PRE-TOOLS",
                    "the provider rejected the tool-calling request (HTTP 400); check the selected endpoint dialect, model, and provider tool policy"));
            }
            // Non-2xx bodies belong to the typed HTTP failure, not inference
            // response frames. Failed/bounded reads carry a different error kind
            // and must keep the conservative fallback rather than expose details.
            let excerpt = record
                .error
                .as_ref()
                .filter(|error| error.kind == ErrorKind::Http && error.code == Some(400))
                .map(|error| error.message.as_str())
                .unwrap_or("response body unavailable or exceeded the preflight bound");
            Err(fail(
                report.clone(),
                "E-PRE-TOOLS",
                format!(
                    "the endpoint rejected a tool-calling request (HTTP 400: {}); native SWE agents need OpenAI tool calling — on vLLM start with --enable-auto-tool-choice --tool-call-parser <parser>",
                    sanitized(excerpt, secret)
                ),
            ))
        }
        Some(status) => Err(fail(
            report.clone(),
            "E-PRE-HTTP",
            format!("endpoint preflight failed (HTTP {status})"),
        )),
        None => Err(fail(
            report.clone(),
            "E-PRE-TRANSPORT",
            transport_cause(record.error.as_ref()),
        )),
    }
}

/// The E-PRE-TRANSPORT diagnostic names the distinct observed cause. The
/// original sentence stays as the lead (the CLI's failed-preflight e2e pins
/// it) and the parenthetical carries the split; no provider text is included.
fn transport_cause(error: Option<&ErrorDetails>) -> &'static str {
    match error {
        Some(error) if error.kind == ErrorKind::Connect => match &error.report_type_override {
            Some(ReportTypeOverride::Class(FailureClass::Dns)) => {
                "endpoint preflight could not connect or timed out (DNS resolution failed for the endpoint host)"
            }
            Some(ReportTypeOverride::Class(FailureClass::Certificate | FailureClass::Tls)) => {
                "endpoint preflight could not connect or timed out (the TLS handshake with the endpoint failed; check the URL scheme and certificate)"
            }
            _ => {
                "endpoint preflight could not connect or timed out (the endpoint refused the connection or is unreachable)"
            }
        },
        Some(error) if matches!(error.kind, ErrorKind::Timeout | ErrorKind::SendTimeout) => {
            "endpoint preflight could not connect or timed out (the endpoint did not answer before the 60 s preflight deadline)"
        }
        _ => "endpoint preflight could not connect or timed out",
    }
}

fn redact_exact(text: &str, secret: Option<&str>) -> String {
    // Normalize before matching: display cleanup must never reconstruct a key.
    let mut text = aiperf_core::fsio::text::strip_display_controls(text);
    if let Some(secret) = secret.filter(|secret| !secret.is_empty()) {
        let normalized = aiperf_core::fsio::text::strip_display_controls(secret);
        for spelling in [secret, normalized.as_str()]
            .into_iter()
            .filter(|s| !s.is_empty())
        {
            text = text.replace(spelling, "<redacted>");
            if let Ok(quoted) = serde_json::to_string(spelling) {
                text = text.replace(&quoted[1..quoted.len() - 1], "<redacted>");
            }
        }
    }
    text
}

fn display_name(text: &str, secret: Option<&str>) -> String {
    marked_display(text, &redact_exact(text, secret))
}

fn marked_display(original: &str, safe: &str) -> String {
    if aiperf_core::fsio::text::strip_display_controls(original) != original {
        let name: String = safe.chars().take(200 - DISPLAY_MARKER.len()).collect();
        format!("{name}{DISPLAY_MARKER}")
    } else {
        bounded_display(safe)
    }
}

fn sanitized(text: &str, secret: Option<&str>) -> String {
    let text = redact_exact(text, secret);
    // Provider diagnostics are untrusted. Credential-looking fields or bearer
    // values suppress the excerpt entirely, including unknown echoed secrets.
    let lower = text.to_ascii_lowercase();
    if [
        "bearer",
        "authorization",
        "api_key",
        "api-key",
        "apikey",
        "password",
        "secret",
        "\"token\"",
        "token=",
        "token:",
        "access_token",
        "session_token",
        "refresh_token",
        "credential",
        "sk-",
        "nvapi-",
    ]
    .iter()
    .any(|word| lower.contains(word))
    {
        return REDACTED_DIAGNOSTIC.to_owned();
    }
    bounded_display(&text)
}

fn bounded_display(text: &str) -> String {
    text.chars().take(200).collect()
}

struct ProbeFilter {
    streaming: bool,
    assembler: ChatToolCallAssembler,
    endpoint_id: String,
    json: Option<ChatJsonProjector>,
    projected: Option<Value>,
    has_prompt_usage: bool,
    has_completion_usage: bool,
    has_usage: bool,
    frame_count: usize,
}

impl ProbeFilter {
    fn new() -> aiperf_core::endpoints::models::EndpointResult<Self> {
        let cap = NonZeroU32::new(MAX_BODY_BYTES as u32).ok_or_else(|| {
            aiperf_core::endpoints::models::EndpointError::InvalidConfig(
                "invalid preflight capture bound".into(),
            )
        })?;
        Ok(Self {
            streaming: true,
            assembler: ChatToolCallAssembler::for_capture(cap, cap, None, false),
            endpoint_id: "chat".into(),
            json: None,
            projected: None,
            has_prompt_usage: false,
            has_completion_usage: false,
            has_usage: false,
            frame_count: 0,
        })
    }
}

impl SseMessageFilter for ProbeFilter {
    fn response_policy(&self) -> SseResponsePolicy {
        if !self.streaming {
            // Complete Chat JSON is projected semantically: modeled content is
            // bounded by the probe envelope, irrelevant wire metadata carries no
            // byte ceiling, and only the error-body authority bound applies here.
            return SseResponsePolicy::ProjectedJson {
                max_error_body_bytes: MAX_ERROR_BYTES,
                max_retained_body_bytes: None,
            };
        }
        SseResponsePolicy::Required {
            max_error_body_bytes: MAX_ERROR_BYTES,
            max_frame_bytes: MAX_FRAME_BYTES,
            // The probe validates decoded frames and the stream terminal
            // itself, so a gateway that omits the content type is still
            // decoded and labelled rather than refused unread.
            allows_missing_content_type: true,
        }
    }
    fn on_json_chunk(&mut self, bytes: &[u8]) -> Result<(), ErrorDetails> {
        self.json
            .as_mut()
            .ok_or(ChatJsonError::Malformed)
            .and_then(|json| json.push(bytes))
            .map_err(|error| ErrorDetails::other(error.to_string()))
    }
    fn finish_json(&mut self, _perf_ns: i64) -> Result<(), ErrorDetails> {
        match self
            .json
            .take()
            .ok_or(ChatJsonError::Malformed)
            .and_then(ChatJsonProjector::finish)
        {
            Ok(value) => {
                self.projected = Some(value);
                Ok(())
            }
            Err(error) => Err(ErrorDetails::other(error.to_string())),
        }
    }
    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), ErrorDetails>> {
        Poll::Ready(Ok(()))
    }
    fn start_send(&mut self, _: i64, message: &SseMessage) -> Result<bool, ErrorDetails> {
        let Some(data) = message.data() else {
            return Ok(false);
        };
        if data == "[DONE]" {
            return Ok(false);
        }
        let value: Value = serde_json::from_str(&data)
            .map_err(|_| ErrorDetails::sse("invalid preflight JSON frame"))?;
        self.frame_count += 1;
        tracing::debug!(
            frames = self.frame_count,
            "endpoint preflight: stream frame received"
        );
        if self.endpoint_id != "chat" {
            let usage = match self.endpoint_id.as_str() {
                "responses" => value
                    .get("response")
                    .and_then(|response| response.get("usage")),
                "messages" => value
                    .get("message")
                    .and_then(|message| message.get("usage"))
                    .or_else(|| value.get("usage")),
                _ => None,
            };
            if let Some(usage) = usage {
                self.has_prompt_usage |=
                    usage.get("input_tokens").and_then(Value::as_u64).is_some();
                self.has_completion_usage |=
                    usage.get("output_tokens").and_then(Value::as_u64).is_some();
                self.has_usage = self.has_prompt_usage && self.has_completion_usage;
            }
            self.assembler
                .push_provider_frame(&self.endpoint_id, &value)
                .map_err(|_| ErrorDetails::sse("invalid provider preflight stream"))?;
            return Ok(false);
        }
        // The typed Usage DTO defaults absent counts to zero. Check presence
        // before decoding, so missing provider usage remains unknown here.
        self.has_usage |= value.get("usage").is_some_and(|usage| {
            usage.get("prompt_tokens").and_then(Value::as_u64).is_some()
                && usage
                    .get("completion_tokens")
                    .and_then(Value::as_u64)
                    .is_some()
        });
        let frame: ChatChunk = serde_json::from_value(value)
            .map_err(|_| ErrorDetails::sse("invalid preflight JSON frame"))?;
        self.assembler
            .push_chunk(&frame)
            .map_err(|_| ErrorDetails::sse("invalid preflight tool-call stream"))?;
        Ok(false)
    }
}

/// Integration-only observations of this crate's original transport and report owner.
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod integration_support;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn display_names_mark_new_format_controls_without_reconstructing_secrets() {
        for character in ['\u{00ad}', '\u{0600}', '\u{fff9}'] {
            let authored = format!("model{character}host");
            assert_eq!(
                display_name(&authored, None),
                format!("modelhost{DISPLAY_MARKER}")
            );
            assert_eq!(
                display_name(&authored, Some("modelhost")),
                format!("<redacted>{DISPLAY_MARKER}")
            );
        }
        assert_eq!(display_name("ordinary-model", None), "ordinary-model");
    }

    #[test]
    fn preflight_http_400_diagnostic_requires_matching_typed_error() {
        let message = |error: Option<ErrorDetails>| {
            let record = RequestRecord {
                status: Some(400),
                error,
                ..RequestRecord::default()
            };
            check_status(
                &record,
                None,
                "probe-model",
                "probe-host",
                Some("canary-private-value"),
                &PreflightReport::default(),
                Some("chat"),
            )
            .unwrap_err()
            .to_string()
        };
        let accepted = message(Some(ErrorDetails::http(
            400,
            "rejected header value canary-private-value",
        )));
        assert!(accepted.contains("rejected header value <redacted>"));
        assert!(!accepted.contains("canary-private-value"));

        let mut wrong_kind = ErrorDetails::http(400, "untrusted diagnostic canary");
        wrong_kind.kind = ErrorKind::Sse;
        let mut missing_code = ErrorDetails::http(400, "untrusted diagnostic canary");
        missing_code.code = None;
        for error in [
            None,
            Some(wrong_kind),
            Some(missing_code),
            Some(ErrorDetails::http(401, "untrusted diagnostic canary")),
            Some(ErrorDetails::other("untrusted diagnostic canary")),
        ] {
            let rejected = message(error);
            assert!(rejected.contains("response body unavailable or exceeded the preflight bound"));
            assert!(!rejected.contains("untrusted diagnostic canary"));
        }
    }

    #[test]
    fn preflight_key_error_codes_distinguish_name_from_presence() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        for (name, code) in [
            ("A=B".to_owned(), "E-KEYNAME"),
            ("bad-name".to_owned(), "E-KEYNAME"),
            (
                format!("AIPERF_HS4_UNSET_{}", std::process::id()),
                "E-KEYUNSET",
            ),
        ] {
            let profile: EndpointProfileConfig = serde_json::from_value(json!({"type":"chat","urls":["not a URL"],"model":"m","streaming":true,"api_key_env":name})).unwrap();
            let error = runtime
                .block_on(tokio::task::LocalSet::new().run_until(probe_endpoint(
                    &profile,
                    AgentPresetId::AiperfShellV1,
                    Rc::new(aiperf_core::clock::SimClock::new()),
                )))
                .unwrap_err();
            assert_eq!(error.report.error_code, Some(code));
            assert!(!error.report.probe_attempted);
            assert!(!error.report.models_checked);
        }
    }

    #[test]
    fn preflight_policy_literal_caps_and_retries_are_pinned() {
        let policy =
            probe_client_config(&aiperf_core::transport_http_wire::config::ClientConfig::default());
        assert_eq!(policy.total_timeout_ns, Some(60_000_000_000));
        // Two pre-send connect retries under the one absolute 60 s deadline;
        // connect timeouts are never retried by the transport.
        assert_eq!(policy.max_connect_retries, 2);
        assert_eq!(policy.connect_retry_backoff_ns, 500_000_000);
        // A silent stream stalls out at the read-idle bound, and the
        // whole-probe backstop bounds both exchanges plus backoff.
        assert_eq!(policy.read_idle_timeout_ns, Some(30_000_000_000));
        assert_eq!(
            policy.head_idle_timeout_ns, None,
            "the probe's head wait stays under its 60 s total budget"
        );
        assert_eq!(PROBE_BACKSTOP_NS, 150_000_000_000);
        assert_eq!(policy.max_response_body_bytes, Some(1_048_576));
        assert_eq!(PROBE_MAX_TOKENS, 256);
        let SseResponsePolicy::Required {
            max_error_body_bytes,
            max_frame_bytes,
            ..
        } = ProbeFilter::new().unwrap().response_policy()
        else {
            panic!("SSE must be required")
        };
        assert_eq!(max_error_body_bytes, 4096);
        assert_eq!(max_frame_bytes, 65_536);
    }

    #[test]
    fn transport_failures_name_the_distinct_cause() {
        let connect = |class: FailureClass| {
            ErrorDetails {
                kind: ErrorKind::Connect,
                ..ErrorDetails::other("connect failed")
            }
            .classified(class)
        };
        for (error, phrase) in [
            (
                connect(FailureClass::Connector),
                "the endpoint refused the connection or is unreachable",
            ),
            (connect(FailureClass::Dns), "DNS resolution failed"),
            (connect(FailureClass::Tls), "TLS handshake"),
            (
                ErrorDetails::timeout(),
                "did not answer before the 60 s preflight deadline",
            ),
            (
                ErrorDetails::send_timeout(),
                "did not answer before the 60 s preflight deadline",
            ),
        ] {
            let message = transport_cause(Some(&error));
            assert!(
                message.starts_with("endpoint preflight could not connect or timed out"),
                "{message}"
            );
            assert!(message.contains(phrase), "{message}");
        }
        assert_eq!(
            transport_cause(None),
            "endpoint preflight could not connect or timed out"
        );
        assert_eq!(
            transport_cause(Some(&ErrorDetails::other("fixture"))),
            "endpoint preflight could not connect or timed out"
        );
    }

    #[test]
    fn inconclusive_reasons_name_each_failed_check() {
        let mut report = PreflightReport {
            probe_attempted: true,
            ..PreflightReport::default()
        };
        assert_eq!(
            report.inconclusive_reasons(),
            [
                "no syntactically valid tool call arrived",
                "the provider did not report both prompt and completion token usage",
            ]
        );
        report.tool_call_received = Some(true);
        report.tool_names_in_catalog = Some(true);
        report.tool_arguments_valid = Some(false);
        assert_eq!(
            report.inconclusive_reasons(),
            [
                "a sampled tool call's name or arguments failed the native catalog",
                "the provider did not report both prompt and completion token usage",
            ]
        );
        report.tool_arguments_valid = Some(true);
        report.usage_reported = Some(true);
        assert!(report.inconclusive_reasons().is_empty());
        report.probe_truncated = true;
        assert_eq!(
            report.inconclusive_reasons(),
            ["the probe exhausted its own 256-token ceiling"]
        );
        report.models_check_reason = Some("model_absent_from_served_listing");
        assert_eq!(
            report.inconclusive_reasons(),
            [
                "the requested model was absent from the models listing (a filtered or paginated listing is inconclusive)",
                "the probe exhausted its own 256-token ceiling",
            ]
        );
        // The by-design non-chat reason is not an inconclusive observation.
        report.models_check_reason = Some("endpoint_has_no_models_readiness_contract");
        report.streamed = true;
        report.probe_content_type = Some("missing");
        assert_eq!(
            report.inconclusive_reasons(),
            [
                "the probe exhausted its own 256-token ceiling",
                "the endpoint answered the streaming probe without an SSE content type; the body still carried a valid stream",
            ]
        );
    }

    #[test]
    fn preflight_writer_refuses_symlink() {
        #[cfg(unix)]
        {
            let directory = tempfile::tempdir().unwrap();
            let target = directory.path().join("target");
            std::fs::write(&target, "keep").unwrap();
            std::os::unix::fs::symlink(&target, directory.path().join("preflight.json")).unwrap();
            assert!(PreflightReport::default().write(directory.path()).is_err());
            assert_eq!(std::fs::read_to_string(target).unwrap(), "keep");
        }
    }
}
