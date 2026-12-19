// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Clock-injected server-metrics HTTP source.
//!
//! JSON rejection, OpenMetrics-to-classic parser fallback, the one-shot
//! `/prometheus/metrics` compatibility path, and terminal incompatibility
//! classification are implemented here. The runtime drives this source
//! sequentially.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

use aiperf_core::clock::Clock;
use aiperf_core::model::exchange::measure::ErrorKind;
use aiperf_core::model::exchange::measure::Response;
use aiperf_core::model::exchange::redact::redact_url;
use aiperf_core::transport_http_wire::transport::url::{
    append_url_path_suffix, replace_url_path_suffix, split_url_query,
};
use async_trait::async_trait;
use url::Url;

use crate::server_metrics::MetricsFetcher;
use crate::server_metrics::parser::{MetricsParseError, MetricsTextParser, PrometheusTextParser};
use aiperf_core::model::metrics::server_metrics::ServerMetricsRecord;

const JSON_CONTENT_TYPE_PREFIX: &str = "application/json";
const OPENMETRICS_CONTENT_TYPE_PREFIX: &str = "application/openmetrics-text";
static NEXT_SOURCE_ID: AtomicU64 = AtomicU64::new(1);

/// Whether one scrape is cadence-driven, a mandatory phase barrier, or a
/// source's first activation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServerMetricsScrapeMode {
    /// Sequential continuous scrape within an active phase.
    Continuous,
    /// Synchronous phase start/end scrape.
    Boundary,
    /// A source's first scrape at activation, which doubles as the
    /// reachability probe.
    Activation,
}

/// Successful scrape disposition, keeping an empty exposition distinct from disablement.
#[derive(Debug, Clone, PartialEq)]
pub enum ServerMetricsScrapeOutcome {
    /// One supported non-empty Prometheus snapshot.
    Record(ServerMetricsRecord),
    /// A valid empty or unsupported-only exposition; the source remains active.
    Empty,
    /// The source is terminally incompatible.
    Disabled,
}

/// One server-metrics fetch or decode failure.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ServerMetricsError {
    /// Underlying HTTP transport failed.
    #[error("server metrics transport failed: {0}")]
    Transport(String),
    /// Endpoint returned a non-success status.
    #[error("server metrics endpoint returned HTTP {0}")]
    HttpStatus(u16),
    /// Successful response omitted a text body.
    #[error("server metrics endpoint returned no text body")]
    MissingBody,
    /// Body was structurally not Prometheus exposition.
    #[error("{0}")]
    Incompatible(String),
    /// Prometheus exposition was malformed.
    #[error("{}", render_parse_error(*line, message))]
    Parse {
        /// One-based line, or zero for a body-level error.
        line: usize,
        /// Parser detail.
        message: String,
    },
}

fn render_parse_error(line: usize, message: &str) -> String {
    if line == 0 {
        message.to_string()
    } else {
        format!("invalid metrics at line {line}: {message}")
    }
}

impl ServerMetricsError {
    /// Whether this source is permanently incompatible with Prometheus scraping.
    pub fn is_incompatible(&self) -> bool {
        matches!(self, Self::Incompatible(_))
    }
}

impl From<MetricsParseError> for ServerMetricsError {
    fn from(error: MetricsParseError) -> Self {
        Self::Parse {
            line: error.line,
            message: error.message,
        }
    }
}

/// Object-safe source seam for HTTP, replay, or injected server telemetry.
#[async_trait(?Send)]
pub trait ServerMetricsSource {
    /// Current credential-free source identifier.
    fn endpoint_url(&self) -> String;

    /// Collect and parse one complete snapshot.
    async fn scrape(
        &self,
        mode: ServerMetricsScrapeMode,
    ) -> Result<ServerMetricsScrapeOutcome, ServerMetricsError>;
}

struct SourceState {
    endpoint_url: String,
    display_url: String,
    fallback_attempted: bool,
    disabled: bool,
    last_body: Option<String>,
}

/// Prometheus/OpenMetrics source backed by an injected [`MetricsFetcher`].
pub struct PrometheusHttpSource {
    clock: Rc<dyn Clock>,
    fetcher: Rc<dyn MetricsFetcher>,
    parser: Rc<dyn MetricsTextParser>,
    state: RefCell<SourceState>,
}

impl PrometheusHttpSource {
    /// Build a source with the native exposition parser.
    pub fn new(
        clock: Rc<dyn Clock>,
        fetcher: Rc<dyn MetricsFetcher>,
        endpoint_url: impl Into<String>,
    ) -> Self {
        let endpoint_url = endpoint_url.into();
        let source_origin = redact_log_origin(&normalize_metrics_url(&endpoint_url));
        let source_id = NEXT_SOURCE_ID.fetch_add(1, Ordering::Relaxed);
        Self::with_parser(
            clock,
            fetcher,
            endpoint_url,
            Rc::new(PrometheusTextParser::with_source_identity(
                source_origin,
                source_id,
            )),
        )
    }

    /// Build a source with an injected parser implementation.
    pub fn with_parser(
        clock: Rc<dyn Clock>,
        fetcher: Rc<dyn MetricsFetcher>,
        endpoint_url: impl Into<String>,
        parser: Rc<dyn MetricsTextParser>,
    ) -> Self {
        let endpoint_url = normalize_metrics_url(&endpoint_url.into());
        let display_url = redact_url(&endpoint_url);
        Self {
            clock,
            fetcher,
            parser,
            state: RefCell::new(SourceState {
                endpoint_url,
                display_url,
                fallback_attempted: false,
                disabled: false,
                last_body: None,
            }),
        }
    }

    async fn fetch(
        &self,
        endpoint_url: &str,
        display_url: &str,
        mode: ServerMetricsScrapeMode,
    ) -> Result<(Option<ServerMetricsRecord>, String), ServerMetricsError> {
        let record = self.fetcher.fetch(endpoint_url).await;
        let status = record.status;
        let secrets = record.secret_values.clone();
        let mut status_echo_body = None;
        if let Some(error) = record.error {
            // The transport keeps a non-2xx body in its Http-coded error,
            // not responses. A matching status echo is not a failure by
            // itself. Post-activation the
            // oracle's `raise_for_status` fails only on >= 400, so a terminal
            // 3xx the transport did not follow is still a valid answer. But a
            // followable status (301/302/303/307/308) that still carries a
            // Location header is a transport refusal or an exhausted redirect
            // chain — the oracle raises there (TooManyRedirects and friends),
            // never returns it — so it stays a Transport error with the
            // refusal reason. Genuine transport failures carry no status and
            // stay Transport.
            let refusal = matches!(status, Some(301 | 302 | 303 | 307 | 308))
                && record.response_headers.contains_key("location");
            let status_echo = error.kind == ErrorKind::Http
                && status.is_some()
                && error.code == status
                && !refusal;
            if !status_echo {
                return Err(ServerMetricsError::Transport(error.message));
            }
            status_echo_body = Some(error.message);
        }
        let status = status.ok_or(ServerMetricsError::MissingBody)?;
        // Activation is the oracle's reachability probe, answered only by
        // exactly 200 (`status == 200`);
        // after activation the oracle's scrape calls
        // `response.raise_for_status()`, which fails only on >= 400.
        let acceptable = match mode {
            ServerMetricsScrapeMode::Activation => status == 200,
            ServerMetricsScrapeMode::Continuous | ServerMetricsScrapeMode::Boundary => status < 400,
        };
        if !acceptable {
            return Err(ServerMetricsError::HttpStatus(status));
        }
        let content_type = record.response_headers.get("content-type");
        let normalized_content_type = content_type.map(|value| value.to_ascii_lowercase());
        if normalized_content_type
            .as_deref()
            .is_some_and(|value| value.starts_with(JSON_CONTENT_TYPE_PREFIX))
        {
            return Err(ServerMetricsError::Incompatible(format!(
                "endpoint {display_url:?} returned non-Prometheus content-type {:?}; expected text/plain",
                secrets.redact_text(content_type.map(String::as_str).unwrap_or_default())
            )));
        }
        let body = record
            .responses
            .into_iter()
            .find_map(|response| match response {
                Response::Text(response) => Some(response.text),
                Response::Binary(_) | Response::Sse(_) | Response::AwsEventStream(_) => None,
            })
            .or(status_echo_body)
            .ok_or(ServerMetricsError::MissingBody)?;
        if body.trim().is_empty() {
            return Ok((None, body));
        }
        let metrics = if normalized_content_type
            .as_deref()
            .is_some_and(|value| value.starts_with(OPENMETRICS_CONTENT_TYPE_PREFIX))
        {
            self.parser
                .parse_openmetrics(&body)
                .or_else(|_| self.parser.parse_classic(&body))
        } else {
            self.parser.parse_classic(&body)
        }
        .map_err(|mut error| {
            error.message = secrets.redact_text(&error.message);
            ServerMetricsError::from(error)
        })?;
        if metrics.is_empty() {
            return Ok((None, body));
        }
        let timestamp_ns = record.recv_start_ns.unwrap_or_else(|| self.clock.now_ns());
        let endpoint_latency_ns = record
            .end_ns
            .map(|end_ns| (end_ns - record.start_ns).max(0));
        Ok((
            Some(ServerMetricsRecord {
                endpoint_url: display_url.to_string(),
                timestamp_ns,
                endpoint_latency_ns,
                request_sent_ns: Some(record.start_ns),
                first_byte_ns: record.recv_start_ns,
                is_duplicate: false,
                benchmark_phase: None,
                phase_index: None,
                profiling_index: None,
                phase_name: None,
                phase_kind: None,
                metrics,
            }),
            body,
        ))
    }

    fn should_try_fallback(state: &SourceState) -> bool {
        // The eligibility rule is about the endpoint *path*: a query-bearing
        // endpoint (`/metrics?tenant=blue`) is the same `/metrics` endpoint.
        // Testing the whole URL's suffix would read the operator's query as
        // the path and silently disable collection instead of trying
        // `/prometheus/metrics`.
        let (path, _) = split_url_query(&state.endpoint_url);
        !state.fallback_attempted
            && path.ends_with("/metrics")
            && !path.ends_with("/prometheus/metrics")
    }

    async fn fallback(
        &self,
        original_url: &str,
        original_display: &str,
        mode: ServerMetricsScrapeMode,
    ) -> Result<(Option<ServerMetricsRecord>, String, String, String), ServerMetricsError> {
        // Swap the path suffix and keep the operator's query after it; a
        // trailing `format!("{original_url}/prometheus/metrics")` would append
        // after the `?` and request the wrong target.
        let candidate_url =
            replace_url_path_suffix(original_url, "/metrics", "/prometheus/metrics");
        let candidate_display = redact_url(&candidate_url);
        // The reachability probe has already answered for the primary URL by
        // the time the fallback runs (Incompatible requires a passed status
        // gate); this leg is content negotiation, which the oracle performs
        // under `raise_for_status`, so it uses post-activation semantics.
        let mode = match mode {
            ServerMetricsScrapeMode::Activation => ServerMetricsScrapeMode::Boundary,
            other => other,
        };
        match self.fetch(&candidate_url, &candidate_display, mode).await {
            Ok((record, body)) => Ok((record, body, candidate_url, candidate_display)),
            Err(error) => Err(ServerMetricsError::Incompatible(format!(
                "Prometheus fallback {candidate_display:?} also failed ({error}); original endpoint {original_display:?} returned non-Prometheus content"
            ))),
        }
    }

    fn commit_response(
        state: &mut SourceState,
        active_url: String,
        active_display: String,
        body: String,
    ) -> bool {
        if state.endpoint_url != active_url {
            state.last_body = None;
        }
        let duplicate = state.last_body.as_ref().is_some_and(|last| last == &body);
        state.endpoint_url = active_url;
        state.display_url = active_display;
        state.last_body = Some(body);
        duplicate
    }
}

#[async_trait(?Send)]
impl ServerMetricsSource for PrometheusHttpSource {
    fn endpoint_url(&self) -> String {
        self.state.borrow().display_url.clone()
    }

    async fn scrape(
        &self,
        mode: ServerMetricsScrapeMode,
    ) -> Result<ServerMetricsScrapeOutcome, ServerMetricsError> {
        let (endpoint_url, display_url, disabled, should_try_fallback) = {
            let state = self.state.borrow();
            (
                state.endpoint_url.clone(),
                state.display_url.clone(),
                state.disabled,
                Self::should_try_fallback(&state),
            )
        };
        if disabled {
            return Ok(ServerMetricsScrapeOutcome::Disabled);
        }

        let fetched = match self.fetch(&endpoint_url, &display_url, mode).await {
            Ok((record, body)) => Ok((record, body, endpoint_url, display_url)),
            Err(ServerMetricsError::Incompatible(_)) if should_try_fallback => {
                self.state.borrow_mut().fallback_attempted = true;
                self.fallback(&endpoint_url, &display_url, mode).await
            }
            Err(error @ ServerMetricsError::Incompatible(_)) => Err(error),
            Err(error) => return Err(error),
        };

        let (record, body, active_url, active_display) = match fetched {
            Ok(value) => value,
            Err(error) => {
                self.state.borrow_mut().disabled = true;
                return Err(error);
            }
        };
        let mut state = self.state.borrow_mut();
        let duplicate = Self::commit_response(&mut state, active_url, active_display.clone(), body);
        let Some(mut record) = record else {
            return Ok(ServerMetricsScrapeOutcome::Empty);
        };
        record.endpoint_url = active_display;
        record.is_duplicate = duplicate;
        Ok(ServerMetricsScrapeOutcome::Record(record))
    }
}

/// Normalize a server-metrics URL exactly once.
pub fn normalize_metrics_url(value: &str) -> String {
    let with_scheme = if let Some(endpoint) = value.strip_prefix("grpc://") {
        format!("http://{endpoint}")
    } else if let Some(endpoint) = value.strip_prefix("grpcs://") {
        format!("https://{endpoint}")
    } else if value.starts_with("http://") || value.starts_with("https://") {
        value.to_string()
    } else {
        format!("http://{value}")
    };
    // A base URL may carry a query string — Azure-style endpoints require
    // `?api-version=…` on every request. The shared
    // [`append_url_path_suffix`] puts `/metrics` in the path and re-attaches
    // the operator's query verbatim; appending after the `?` would bury the
    // path inside the query, so the scrape asks for `/` and the server's
    // metrics are silently unavailable.
    append_url_path_suffix(&with_scheme, "/metrics")
}

fn redact_log_origin(endpoint_url: &str) -> String {
    let Ok(parsed) = Url::parse(endpoint_url) else {
        return "<invalid-metrics-origin>".to_string();
    };
    if !matches!(parsed.scheme(), "http" | "https") || !parsed.has_host() {
        return "<invalid-metrics-origin>".to_string();
    }
    parsed.origin().ascii_serialization()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server_metrics::frozen_clock::FrozenClock;
    use aiperf_core::model::exchange::measure::ErrorDetails;
    use aiperf_core::model::exchange::measure::RequestRecord;
    use aiperf_core::model::exchange::measure::TextResponse;
    use tokio::task::LocalSet;

    struct FixtureResponse {
        /// The exact URL the source must hand the transport, query included.
        ///
        /// Exact equality, not a suffix match: a suffix match accepts
        /// `http://host/wrong/metrics?api-version=…` for an expected
        /// `/metrics?api-version=…`, so the test could not fail on a wrong
        /// path.
        url: &'static str,
        status: u16,
        content_type: &'static str,
        body: &'static str,
    }

    /// Scripted [`MetricsFetcher`] asserting the exact request sequence, so
    /// fallback routing and auto-disable stay observable without a socket.
    struct MockFetcher {
        responses: RefCell<std::collections::VecDeque<FixtureResponse>>,
    }

    impl MockFetcher {
        fn new(responses: Vec<FixtureResponse>) -> Rc<Self> {
            Rc::new(Self {
                responses: RefCell::new(responses.into_iter().collect()),
            })
        }
    }

    #[async_trait(?Send)]
    impl MetricsFetcher for MockFetcher {
        async fn fetch(&self, url: &str) -> RequestRecord {
            let expected = self
                .responses
                .borrow_mut()
                .pop_front()
                .expect("unexpected extra scrape request");
            assert_eq!(
                url, expected.url,
                "the source must request the exact expected URL"
            );
            let mut record = RequestRecord::started(0);
            record.status = Some(expected.status);
            record.recv_start_ns = Some(1);
            record.end_ns = Some(2);
            record.response_headers.insert(
                "content-type".to_string(),
                expected.content_type.to_string(),
            );
            record.responses.push(Response::Text(TextResponse {
                perf_ns: 1,
                text: expected.body.to_string(),
                body: Default::default(),
                content_type: Some(expected.content_type.to_string()),
            }));
            record
        }
    }

    fn source_for(fetcher: Rc<MockFetcher>) -> PrometheusHttpSource {
        let clock: Rc<dyn Clock> = FrozenClock::new();
        PrometheusHttpSource::new(clock, fetcher, "http://host/metrics")
    }

    #[test]
    fn metrics_urls_normalize_and_credentials_never_reach_display() {
        assert_eq!(
            normalize_metrics_url("localhost:9400/"),
            "http://localhost:9400/metrics"
        );
        assert_eq!(
            normalize_metrics_url("http://host/v1/chat/completions"),
            "http://host/v1/chat/completions/metrics"
        );
        assert_eq!(
            normalize_metrics_url("grpc://host:9000"),
            "http://host:9000/metrics"
        );
        assert_eq!(
            normalize_metrics_url("grpcs://host:9000"),
            "https://host:9000/metrics"
        );
        // A query string stays a query string: `/metrics` is appended to the
        // path, never to the query. Appending it after the `?` asks the server
        // for `/` with a query value of `…/metrics`, so the scrape returns no
        // exposition and server metrics are silently unavailable.
        assert_eq!(
            normalize_metrics_url("http://host/?api-version=2024-01-01"),
            "http://host/metrics?api-version=2024-01-01"
        );
        assert_eq!(
            normalize_metrics_url("http://host/openai?api-version=2024-01-01"),
            "http://host/openai/metrics?api-version=2024-01-01"
        );
        assert_eq!(
            normalize_metrics_url("http://host/metrics?api-version=2024-01-01"),
            "http://host/metrics?api-version=2024-01-01"
        );
        assert_eq!(
            normalize_metrics_url("grpc://host:9000?tenant=blue"),
            "http://host:9000/metrics?tenant=blue"
        );
        assert_eq!(
            normalize_metrics_url("http://[::1]:9443/v1?tenant=blue"),
            "http://[::1]:9443/v1/metrics?tenant=blue"
        );
        assert_eq!(
            normalize_metrics_url("http://user:pw@host:8000/v1?tenant=blue"),
            "http://user:pw@host:8000/v1/metrics?tenant=blue"
        );
        // A fragment is never sent, so it is dropped rather than re-attached.
        assert_eq!(
            normalize_metrics_url("http://host/?api-version=1#frag"),
            "http://host/metrics?api-version=1"
        );
        assert_eq!(
            normalize_metrics_url("http://host/v1#frag"),
            "http://host/v1/metrics"
        );
        assert_eq!(
            redact_url("https://user:secret@host/metrics"),
            "https://<redacted>@host/metrics"
        );
        // The string redactor still redacts what the url crate refuses to
        // parse — the malformed-URL case is exactly where credentials leak.
        let redacted = redact_url("http://user:secret@host:99999/metrics?api_key=k");
        assert!(!redacted.contains("secret"), "{redacted}");
        assert!(!redacted.contains("api_key=k"), "{redacted}");
        assert!(redacted.contains("<redacted>@host:99999"), "{redacted}");
        assert!(redacted.contains("api_key=<redacted>"), "{redacted}");
        assert_eq!(
            redact_log_origin(
                "https://user:secret@host/api-key-secret/metrics?token=private#fragment"
            ),
            "https://host"
        );
        assert_eq!(
            redact_log_origin("https://user:secret@[::1]:9443/api-key-secret/metrics"),
            "https://[::1]:9443"
        );
        assert_eq!(redact_log_origin("not a url"), "<invalid-metrics-origin>");
    }

    #[test]
    fn empty_queries_and_fragments_normalize_idempotently() {
        for (authored, expected) in [
            ("http://host?", "http://host/metrics?"),
            ("http://host/#", "http://host/metrics"),
            ("http://host/?#", "http://host/metrics?"),
            ("http://host/metrics?#fragment", "http://host/metrics?"),
            ("http://host/#fragment?tenant=blue", "http://host/metrics"),
            ("grpc://host:9000?", "http://host:9000/metrics?"),
        ] {
            assert_eq!(normalize_metrics_url(authored), expected);
            assert_eq!(normalize_metrics_url(expected), expected);
        }
    }

    #[test]
    fn fallback_is_one_shot_and_never_recurses() {
        let state_for = |endpoint_url: &str| SourceState {
            endpoint_url: endpoint_url.to_string(),
            display_url: endpoint_url.to_string(),
            fallback_attempted: false,
            disabled: false,
            last_body: None,
        };
        assert!(PrometheusHttpSource::should_try_fallback(&state_for(
            "http://host/metrics"
        )));
        // The operator's query is not part of the endpoint path: a
        // query-bearing `/metrics` is still eligible.
        assert!(PrometheusHttpSource::should_try_fallback(&state_for(
            "http://host/metrics?tenant=blue"
        )));
        assert!(!PrometheusHttpSource::should_try_fallback(&state_for(
            "http://host/prometheus/metrics"
        )));
        // A query-bearing `/prometheus/metrics` is still the fallback endpoint.
        assert!(!PrometheusHttpSource::should_try_fallback(&state_for(
            "http://host/prometheus/metrics?tenant=blue"
        )));
        // A non-metrics path stays ineligible.
        assert!(!PrometheusHttpSource::should_try_fallback(&state_for(
            "http://host/other?tenant=blue"
        )));
        // One-shot: a source that already tried the fallback never tries again.
        let attempted = SourceState {
            fallback_attempted: true,
            ..state_for("http://host/metrics")
        };
        assert!(!PrometheusHttpSource::should_try_fallback(&attempted));
    }

    #[test]
    fn swapping_to_fallback_resets_body_deduplication() {
        let mut state = SourceState {
            endpoint_url: "http://host/metrics".to_string(),
            display_url: "http://host/metrics".to_string(),
            fallback_attempted: true,
            disabled: false,
            last_body: Some("same body".to_string()),
        };

        assert!(!PrometheusHttpSource::commit_response(
            &mut state,
            "http://host/prometheus/metrics".to_string(),
            "http://host/prometheus/metrics".to_string(),
            "same body".to_string(),
        ));
        assert!(PrometheusHttpSource::commit_response(
            &mut state,
            "http://host/prometheus/metrics".to_string(),
            "http://host/prometheus/metrics".to_string(),
            "same body".to_string(),
        ));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn activation_requires_exactly_200() {
        LocalSet::new()
            .run_until(async {
                // The oracle's reachability probe returns `status == 200`: a
                // 204 at activation is unreachable, and the caller drops the
                // source.
                let source = source_for(MockFetcher::new(vec![FixtureResponse {
                    url: "http://host/metrics",
                    status: 204,
                    content_type: "text/plain",
                    body: "",
                }]));
                let error = source
                    .scrape(ServerMetricsScrapeMode::Activation)
                    .await
                    .expect_err("204 is not reachable at activation");
                assert_eq!(error, ServerMetricsError::HttpStatus(204));

                let source = source_for(MockFetcher::new(vec![FixtureResponse {
                    url: "http://host/metrics",
                    status: 200,
                    content_type: "text/plain",
                    body: "# TYPE up gauge\nup 1\n",
                }]));
                let outcome = source
                    .scrape(ServerMetricsScrapeMode::Activation)
                    .await
                    .expect("200 activates the source");
                assert!(matches!(outcome, ServerMetricsScrapeOutcome::Record(_)));
            })
            .await;
    }

    /// A `--url` carrying a query string (Azure-style `?api-version=…`) must
    /// still scrape `/metrics`: the endpoint path belongs in the path, and the
    /// operator's query is carried verbatim after it. `MockFetcher` asserts the
    /// exact URL the source hands the transport, so a path buried in the query
    /// fails here rather than silently returning an empty scrape.
    #[tokio::test(flavor = "current_thread")]
    async fn a_query_bearing_endpoint_scrapes_the_metrics_path() {
        LocalSet::new()
            .run_until(async {
                let source = PrometheusHttpSource::new(
                    FrozenClock::new() as Rc<dyn Clock>,
                    MockFetcher::new(vec![FixtureResponse {
                        url: "http://host/metrics?api-version=2024-01-01",
                        status: 200,
                        content_type: "text/plain",
                        body: "# TYPE up gauge\nup 1\n",
                    }]),
                    "http://host/?api-version=2024-01-01",
                );
                let outcome = source
                    .scrape(ServerMetricsScrapeMode::Activation)
                    .await
                    .expect("the query-bearing endpoint activates");
                assert!(matches!(outcome, ServerMetricsScrapeOutcome::Record(_)));
            })
            .await;
    }

    /// A query-bearing endpoint whose primary `/metrics` answer is not
    /// Prometheus must still try the `/prometheus/metrics` fallback, carrying
    /// the operator's query after the swapped path.
    ///
    /// Fallback eligibility is about the endpoint *path*, not the whole URL's
    /// suffix: `…/metrics?tenant=blue` is still a metrics endpoint, so a 200
    /// non-Prometheus primary response tries
    /// `…/prometheus/metrics?tenant=blue` instead of disabling collection.
    #[tokio::test(flavor = "current_thread")]
    async fn a_query_bearing_endpoint_still_tries_the_prometheus_fallback() {
        LocalSet::new()
            .run_until(async {
                let openmetrics =
                    "# TYPE vllm:prompt_tokens counter\nvllm:prompt_tokens_total 12\n# EOF\n";
                let fetcher = MockFetcher::new(vec![
                    FixtureResponse {
                        url: "http://host/metrics?tenant=blue",
                        status: 200,
                        content_type: "application/json",
                        body: "[{\"iteration_stats\":1}]",
                    },
                    FixtureResponse {
                        url: "http://host/prometheus/metrics?tenant=blue",
                        status: 200,
                        content_type: "application/openmetrics-text; version=1.0.0",
                        body: openmetrics,
                    },
                ]);
                let source = PrometheusHttpSource::new(
                    FrozenClock::new() as Rc<dyn Clock>,
                    fetcher.clone(),
                    "http://host/metrics?tenant=blue",
                );

                let outcome = source
                    .scrape(ServerMetricsScrapeMode::Boundary)
                    .await
                    .expect("the query-bearing endpoint falls back");
                let ServerMetricsScrapeOutcome::Record(record) = outcome else {
                    panic!("expected the fallback record")
                };
                assert_eq!(
                    record.endpoint_url,
                    "http://host/prometheus/metrics?tenant=blue"
                );
                assert_eq!(
                    source.endpoint_url(),
                    "http://host/prometheus/metrics?tenant=blue"
                );
                assert!(fetcher.responses.borrow().is_empty());
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn active_sources_keep_empty_queries_and_commit_fallback_targets() {
        for (authored, primary, fallback) in [
            (
                "http://host/?#fragment",
                "http://host/metrics?",
                "http://host/prometheus/metrics?",
            ),
            (
                "http://host/#fragment",
                "http://host/metrics",
                "http://host/prometheus/metrics",
            ),
        ] {
            let fetcher = MockFetcher::new(vec![
                FixtureResponse {
                    url: primary,
                    status: 200,
                    content_type: "text/plain",
                    body: "# TYPE up gauge\nup 1\n",
                },
                FixtureResponse {
                    url: primary,
                    status: 200,
                    content_type: "application/json",
                    body: "{}",
                },
                FixtureResponse {
                    url: fallback,
                    status: 200,
                    content_type: "text/plain",
                    body: "# TYPE up gauge\nup 2\n",
                },
                FixtureResponse {
                    url: fallback,
                    status: 200,
                    content_type: "text/plain",
                    body: "# TYPE up gauge\nup 3\n",
                },
            ]);
            let source = PrometheusHttpSource::new(
                FrozenClock::new() as Rc<dyn Clock>,
                fetcher.clone(),
                authored,
            );
            for (mode, expected) in [
                (ServerMetricsScrapeMode::Activation, primary),
                (ServerMetricsScrapeMode::Continuous, fallback),
                (ServerMetricsScrapeMode::Boundary, fallback),
            ] {
                let outcome = source.scrape(mode).await.unwrap();
                let ServerMetricsScrapeOutcome::Record(record) = outcome else {
                    panic!("expected a supported metrics snapshot");
                };
                assert_eq!(record.endpoint_url, expected);
                assert_eq!(source.endpoint_url(), expected);
            }
            assert!(fetcher.responses.borrow().is_empty());
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn post_activation_scrapes_accept_below_400() {
        // raise_for_status parity: after activation the oracle's scrape fails
        // only on >= 400, so a terminal 3xx or 204 stays a valid (empty)
        // exposition while a 404 still errors.
        LocalSet::new()
            .run_until(async {
                for (mode, status) in [
                    (ServerMetricsScrapeMode::Continuous, 204),
                    (ServerMetricsScrapeMode::Boundary, 302),
                ] {
                    let source = source_for(MockFetcher::new(vec![FixtureResponse {
                        url: "http://host/metrics",
                        status,
                        content_type: "text/plain",
                        body: "",
                    }]));
                    let outcome = source
                        .scrape(mode)
                        .await
                        .expect("post-activation scrapes accept status < 400");
                    assert_eq!(outcome, ServerMetricsScrapeOutcome::Empty);
                }

                let source = source_for(MockFetcher::new(vec![FixtureResponse {
                    url: "http://host/metrics",
                    status: 404,
                    content_type: "text/plain",
                    body: "",
                }]));
                let error = source
                    .scrape(ServerMetricsScrapeMode::Continuous)
                    .await
                    .expect_err("404 fails post-activation scrapes");
                assert_eq!(error, ServerMetricsError::HttpStatus(404));
            })
            .await;
    }

    /// A fetcher returning one scripted record with an optional transport
    /// error. The real transport echoes every non-2xx response as an
    /// Http-coded record error carrying the status; the MockFetcher above
    /// scripts responses field-by-field; `EchoFetcher` below scripts the error case.
    struct EchoFetcher {
        status: Option<u16>,
        error: Option<ErrorDetails>,
        body: &'static str,
    }

    #[async_trait(?Send)]
    impl MetricsFetcher for EchoFetcher {
        async fn fetch(&self, _url: &str) -> RequestRecord {
            let mut record = RequestRecord::started(0);
            record.status = self.status;
            if let Some(error) = &self.error {
                // The HTTP transport keeps non-2xx bodies only in the typed error.
                record.error = Some(error.clone());
            } else {
                record.responses.push(Response::Text(TextResponse {
                    perf_ns: 1,
                    text: self.body.to_string(),
                    body: Default::default(),
                    content_type: Some("text/plain".to_string()),
                }));
            }
            record
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn status_echo_errors_do_not_mask_the_status_gate() {
        LocalSet::new()
            .run_until(async {
                let clock: Rc<dyn Clock> = FrozenClock::new();
                let source_with = |status, error| {
                    PrometheusHttpSource::new(
                        clock.clone(),
                        Rc::new(EchoFetcher {
                            status,
                            error,
                            body: "",
                        }),
                        "http://host/metrics",
                    )
                };
                // A terminal 3xx without Location is a valid post-activation
                // answer; followable redirect refusals remain transport errors.
                for mode in [
                    ServerMetricsScrapeMode::Continuous,
                    ServerMetricsScrapeMode::Boundary,
                ] {
                    let outcome = source_with(Some(302), Some(ErrorDetails::http(302, "")))
                        .scrape(mode)
                        .await
                        .expect("a terminal 3xx passes the cadence status gate");
                    assert_eq!(outcome, ServerMetricsScrapeOutcome::Empty);
                    let outcome = source_with(
                        Some(302),
                        Some(ErrorDetails::http(302, "# TYPE up gauge\nup 1\n")),
                    )
                    .scrape(mode)
                    .await
                    .expect("a terminal 3xx keeps its typed exposition body");
                    assert!(matches!(outcome, ServerMetricsScrapeOutcome::Record(_)));
                }
                // At activation the same response is not 200, so the source
                // is refused.
                let error = source_with(Some(302), Some(ErrorDetails::http(302, "")))
                    .scrape(ServerMetricsScrapeMode::Activation)
                    .await
                    .expect_err("a terminal 3xx is not reachable");
                assert_eq!(error, ServerMetricsError::HttpStatus(302));
                // A >= 400 echo reaches the status gate as HttpStatus, not a
                // bare Transport with the body as the message.
                let error = source_with(Some(404), Some(ErrorDetails::http(404, "not found")))
                    .scrape(ServerMetricsScrapeMode::Continuous)
                    .await
                    .expect_err("404 fails the cadence status gate");
                assert_eq!(error, ServerMetricsError::HttpStatus(404));
                // Missing status, wrong error kind and mismatched HTTP codes
                // must never turn an error message into exposition text.
                for (status, error) in [
                    (None, ErrorDetails::other("connect refused")),
                    (Some(302), ErrorDetails::other("# TYPE up gauge\nup 1\n")),
                    (
                        Some(302),
                        ErrorDetails::http(301, "# TYPE up gauge\nup 1\n"),
                    ),
                ] {
                    let error = source_with(status, Some(error))
                        .scrape(ServerMetricsScrapeMode::Continuous)
                        .await
                        .expect_err("unmatched failures stay transport errors");
                    assert!(matches!(error, ServerMetricsError::Transport(_)));
                }
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn trt_json_routes_once_to_vllm_openmetrics_fallback() {
        LocalSet::new()
            .run_until(async {
                let openmetrics =
                    "# TYPE vllm:prompt_tokens counter\nvllm:prompt_tokens_total 12\n# EOF\n";
                let fetcher = MockFetcher::new(vec![
                    FixtureResponse {
                        url: "http://host/metrics",
                        status: 200,
                        content_type: "application/json",
                        body: "[{\"iteration_stats\":1}]",
                    },
                    FixtureResponse {
                        url: "http://host/prometheus/metrics",
                        status: 200,
                        content_type: "application/openmetrics-text; version=1.0.0",
                        body: openmetrics,
                    },
                ]);
                let source = source_for(fetcher);

                let outcome = source
                    .scrape(ServerMetricsScrapeMode::Boundary)
                    .await
                    .unwrap();

                let ServerMetricsScrapeOutcome::Record(record) = outcome else {
                    panic!("fallback record")
                };
                assert!(record.endpoint_url.ends_with("/prometheus/metrics"));
                assert_eq!(
                    record.metrics["vllm:prompt_tokens"].metric_type,
                    aiperf_core::model::metrics::server_metrics::PrometheusMetricType::Counter
                );
                assert!(source.endpoint_url().ends_with("/prometheus/metrics"));
            })
            .await;
    }

    /// End-to-end parity check: a scrape whose histogram body
    /// carries one non-finite bucket for a given label set must have that
    /// *whole* label set dropped from the record the source hands back to
    /// the runtime, while a distinct, fully-finite label set on the same
    /// family survives. Exercises the real `fetch` -> `parse_classic` path
    /// (not just the parser in isolation), matching Python's
    /// `_process_histogram_family` tainted-label-set semantics.
    #[tokio::test(flavor = "current_thread")]
    async fn scrape_drops_whole_tainted_histogram_label_set_keeps_others() {
        LocalSet::new()
            .run_until(async {
                let body = concat!(
                    "# TYPE request_latency_seconds histogram\n",
                    "request_latency_seconds_bucket{le=\"0.1\",model=\"a\"} 1\n",
                    "request_latency_seconds_bucket{le=\"+Inf\",model=\"a\"} NaN\n",
                    "request_latency_seconds_sum{model=\"a\"} 1.0\n",
                    "request_latency_seconds_count{model=\"a\"} 1\n",
                    "request_latency_seconds_bucket{le=\"0.1\",model=\"b\"} 2\n",
                    "request_latency_seconds_bucket{le=\"+Inf\",model=\"b\"} 3\n",
                    "request_latency_seconds_sum{model=\"b\"} 0.5\n",
                    "request_latency_seconds_count{model=\"b\"} 3\n",
                );
                let fetcher = MockFetcher::new(vec![FixtureResponse {
                    url: "http://host/metrics",
                    status: 200,
                    content_type: "text/plain",
                    body,
                }]);
                let source = source_for(fetcher);

                let outcome = source
                    .scrape(ServerMetricsScrapeMode::Boundary)
                    .await
                    .unwrap();

                let ServerMetricsScrapeOutcome::Record(record) = outcome else {
                    panic!("expected a record with the model=\"b\" label set intact")
                };
                let family = &record.metrics["request_latency_seconds"];
                assert_eq!(
                    family.samples.len(),
                    1,
                    "tainted model=\"a\" label set must be dropped entirely, \
                     leaving only model=\"b\": {:?}",
                    family.samples
                );
                assert_eq!(
                    family.samples[0].labels().get("model").map(String::as_str),
                    Some("b")
                );
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn malformed_scrape_does_not_disable_endpoint_or_attempt_fallback() {
        LocalSet::new()
            .run_until(async {
                let fetcher = MockFetcher::new(vec![
                    FixtureResponse {
                        url: "http://host/metrics",
                        status: 200,
                        content_type: "text/plain",
                        body: "metric{bad=unquoted} 1",
                    },
                    FixtureResponse {
                        url: "http://host/metrics",
                        status: 200,
                        content_type: "text/plain",
                        body: "metric 2\n",
                    },
                ]);
                let source = source_for(fetcher.clone());
                assert!(matches!(
                    source.scrape(ServerMetricsScrapeMode::Continuous).await,
                    Err(ServerMetricsError::Parse { .. })
                ));
                assert!(!source.state.borrow().disabled);
                assert!(!source.state.borrow().fallback_attempted);
                assert!(matches!(
                    source
                        .scrape(ServerMetricsScrapeMode::Continuous)
                        .await
                        .unwrap(),
                    ServerMetricsScrapeOutcome::Record(_)
                ));
                assert!(fetcher.responses.borrow().is_empty());
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn failed_trt_fallback_auto_disables_without_a_third_request() {
        LocalSet::new()
            .run_until(async {
                let fetcher = MockFetcher::new(vec![
                    FixtureResponse {
                        url: "http://host/metrics",
                        status: 200,
                        content_type: "application/json",
                        body: "[{\"iteration_stats\":1}]",
                    },
                    FixtureResponse {
                        url: "http://host/prometheus/metrics",
                        status: 404,
                        content_type: "text/plain",
                        body: "missing",
                    },
                ]);
                let source = source_for(fetcher);

                let error = source
                    .scrape(ServerMetricsScrapeMode::Continuous)
                    .await
                    .unwrap_err();
                assert!(error.is_incompatible());
                assert_eq!(
                    source
                        .scrape(ServerMetricsScrapeMode::Continuous)
                        .await
                        .unwrap(),
                    ServerMetricsScrapeOutcome::Disabled
                );
            })
            .await;
    }
}
