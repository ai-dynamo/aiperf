// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Clock-injected telemetry-source seam and DCGM HTTP implementation.
//!
//! Typed response metadata and DCGM's fetch/decode flow are implemented here.
//! Every successful scrape is retained so cadence observations remain complete
//! when the exporter body is stable between exporter updates.

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use crate::server_metrics::MetricsFetcher;
use aiperf_core::clock::Clock;
use aiperf_core::config::model::telemetry::DEFAULT_DCGM_ENDPOINTS;
use aiperf_core::model::exchange::measure::{ErrorKind, Response};
use aiperf_core::model::exchange::redact::{
    is_sensitive_query_parameter_name, redact_diagnostic, redact_url,
};
use aiperf_core::model::report::report_output::ReportGpuTelemetryStatus;
use aiperf_core::transport_http_wire::transport::url::append_url_path_suffix;
use async_trait::async_trait;
use url::Url;

use crate::gpu_telemetry::model::GpuScrape;
use crate::gpu_telemetry::parser::{DcgmPrometheusDecoder, GpuTelemetryDecoder};

/// Whether a scrape is cadence-driven or a mandatory phase barrier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuScrapeMode {
    /// Cadence scrape.
    Continuous,
    /// Synchronous phase-boundary scrape.
    Boundary,
}

/// GPU telemetry collection or decoding failure.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GpuTelemetryError {
    /// Underlying transport failed before a usable response arrived.
    #[error("GPU telemetry transport failed: {message}")]
    Transport {
        /// Fetcher detail, potentially containing the credentialed scrape URL.
        message: String,
        /// Structured failure class used to decide whether detail can be shown.
        kind: ErrorKind,
        /// Optional wrapped transport cause, subject to the same redaction gate.
        cause: Option<String>,
    },
    /// Endpoint returned a non-success status.
    #[error("GPU telemetry endpoint returned HTTP {0}")]
    HttpStatus(u16),
    /// Successful response did not carry a text body.
    #[error("GPU telemetry endpoint returned no text body")]
    MissingBody,
    /// Successful response is a terminal non-Prometheus representation.
    #[error("GPU telemetry endpoint is incompatible: {0}")]
    IncompatibleEndpoint(String),
    /// A telemetry source violated the scrape contract.
    #[error("GPU telemetry source violated its contract: {0}")]
    Protocol(String),
    /// Dedicated source worker violated its process, thread, or wire contract.
    #[error("GPU telemetry worker failed: {0}")]
    Worker(String),
    /// Dedicated source worker has shut down or disconnected permanently.
    #[error("GPU telemetry worker is unavailable: {0}")]
    WorkerDisconnected(String),
    /// Prometheus exposition was malformed.
    #[error("invalid DCGM metrics at line {line}: {message}")]
    Parse {
        /// One-based source line.
        line: usize,
        /// Parser detail.
        message: String,
    },
    /// Phase boundary timestamps were reversed.
    #[error("GPU telemetry boundary ends before it starts ({end_ns} < {start_ns})")]
    InvalidBoundary {
        /// Start snapshot timestamp.
        start_ns: i64,
        /// End snapshot timestamp.
        end_ns: i64,
    },
    /// Grace must be within the oracle's nonnegative 60-second limit.
    #[error("GPU final scrape grace must be between 0 and 60000000000 ns, got {0}")]
    InvalidGrace(i64),
}

impl GpuTelemetryError {
    /// Stable classification that never includes URL credentials or response text.
    pub fn reason_code(&self) -> &'static str {
        match self {
            Self::Transport { .. } => "transport_failed",
            Self::HttpStatus(_) => "http_status",
            Self::MissingBody => "missing_body",
            Self::IncompatibleEndpoint(_) => "incompatible_endpoint",
            Self::Protocol(_) => "source_protocol",
            Self::Worker(_) => "worker_failed",
            Self::WorkerDisconnected(_) => "worker_disconnected",
            Self::Parse { .. } => "parse_failed",
            Self::InvalidBoundary { .. } => "invalid_boundary",
            Self::InvalidGrace(_) => "invalid_grace",
        }
    }

    /// Whether periodic scheduling must stop for this collector.
    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            Self::IncompatibleEndpoint(_) | Self::WorkerDisconnected(_)
        )
    }

    /// Return useful diagnostic text only when its credential carriers are
    /// structurally classifiable. Otherwise return the stable reason code.
    pub fn redacted_detail(&self, endpoint_url: &str) -> String {
        match self {
            Self::Transport {
                message,
                kind,
                cause,
            } if matches!(
                kind,
                ErrorKind::Connect | ErrorKind::Timeout | ErrorKind::SendTimeout
            ) && endpoint_supports_redacted_diagnostics(endpoint_url) =>
            {
                redact_transport_details(message, cause.as_deref())
                    .unwrap_or_else(|| self.reason_code().to_string())
            }
            Self::Transport { .. }
            | Self::Protocol(_)
            | Self::Worker(_)
            | Self::WorkerDisconnected(_)
            | Self::IncompatibleEndpoint(_)
            | Self::Parse { .. } => self.reason_code().to_string(),
            Self::HttpStatus(_)
            | Self::MissingBody
            | Self::InvalidBoundary { .. }
            | Self::InvalidGrace(_) => self.to_string(),
        }
    }
}

/// Object-safe extension point for DCGM, NVML, AMDSMI, or replay sources.
#[async_trait(?Send)]
pub trait GpuTelemetrySource {
    /// Credential-free source identifier used in reports.
    fn endpoint_url(&self) -> &str;

    /// Collects one scrape.
    ///
    /// Sources return a scrape or a typed error. `None` remains reserved for
    /// compatibility with optional source implementations and is not emitted by
    /// the native DCGM, NVML, or AMD SMI sources.
    async fn scrape(&self, mode: GpuScrapeMode) -> Result<Option<GpuScrape>, GpuTelemetryError>;

    /// Checks whether the source is available before profiling starts.
    async fn probe_reachability(&self) -> Result<bool, GpuTelemetryError> {
        self.scrape(GpuScrapeMode::Boundary)
            .await
            .map(|scrape| scrape.is_some())
    }

    /// Releases source-owned process or device resources.
    async fn shutdown(&self) -> Result<(), GpuTelemetryError> {
        Ok(())
    }
}

/// DCGM Prometheus source backed by an injected [`MetricsFetcher`].
pub struct DcgmTelemetrySource {
    clock: Rc<dyn Clock>,
    fetcher: Rc<dyn MetricsFetcher>,
    /// Full scrape target including any credentials; never surfaced in artifacts.
    scrape_url: String,
    display_url: String,
    decoder: Rc<dyn GpuTelemetryDecoder>,
}

impl DcgmTelemetrySource {
    /// Builds a DCGM source with the native Prometheus decoder.
    pub fn new(
        clock: Rc<dyn Clock>,
        fetcher: Rc<dyn MetricsFetcher>,
        endpoint_url: impl Into<String>,
        source_index: usize,
    ) -> Self {
        Self::with_decoder(
            clock,
            fetcher,
            endpoint_url,
            source_index,
            Rc::new(DcgmPrometheusDecoder::new()),
        )
    }

    /// Builds a DCGM source with an injected decoder implementation.
    pub fn with_decoder(
        clock: Rc<dyn Clock>,
        fetcher: Rc<dyn MetricsFetcher>,
        endpoint_url: impl Into<String>,
        source_index: usize,
        decoder: Rc<dyn GpuTelemetryDecoder>,
    ) -> Self {
        let endpoint_url = endpoint_url.into();
        let display_url = redacted_dcgm_endpoint(&endpoint_url, source_index);
        let endpoint_url = normalize_metrics_url(endpoint_url);
        Self {
            clock,
            fetcher,
            scrape_url: endpoint_url,
            display_url,
            decoder,
        }
    }
}

#[async_trait(?Send)]
impl GpuTelemetrySource for DcgmTelemetrySource {
    fn endpoint_url(&self) -> &str {
        &self.display_url
    }

    async fn probe_reachability(&self) -> Result<bool, GpuTelemetryError> {
        let record = self.fetcher.fetch(&self.scrape_url).await;
        if let Some(error) = record.error {
            return Err(GpuTelemetryError::Transport {
                message: error.message,
                kind: error.kind,
                cause: error.cause,
            });
        }
        let status = record.status.ok_or(GpuTelemetryError::MissingBody)?;
        if status != 200 {
            return Err(GpuTelemetryError::HttpStatus(status));
        }
        Ok(true)
    }

    async fn scrape(&self, _mode: GpuScrapeMode) -> Result<Option<GpuScrape>, GpuTelemetryError> {
        let record = self.fetcher.fetch(&self.scrape_url).await;
        if let Some(error) = record.error {
            return Err(GpuTelemetryError::Transport {
                message: error.message,
                kind: error.kind,
                cause: error.cause,
            });
        }
        let status = record.status.ok_or(GpuTelemetryError::MissingBody)?;
        if !(200..300).contains(&status) {
            return Err(GpuTelemetryError::HttpStatus(status));
        }
        let response = record
            .responses
            .into_iter()
            .find_map(|response| match response {
                Response::Text(response) => Some(response),
                Response::Binary(_) | Response::Sse(_) | Response::AwsEventStream(_) => None,
            })
            .ok_or(GpuTelemetryError::MissingBody)?;
        if response
            .content_type
            .as_deref()
            .is_some_and(|content_type| {
                content_type
                    .split(';')
                    .next()
                    .is_some_and(|value| value.trim().eq_ignore_ascii_case("application/json"))
            })
        {
            return Err(GpuTelemetryError::IncompatibleEndpoint(
                "expected Prometheus text but received application/json".to_owned(),
            ));
        }
        let timestamp_ns = self.clock.now_ns();
        self.decoder
            .decode(&self.display_url, timestamp_ns, &response.text)
            .map(Some)
    }
}

fn normalize_metrics_url(endpoint_url: String) -> String {
    // A base URL may carry a query string — Azure-style endpoints require
    // `?api-version=…` on every request. The shared
    // [`append_url_path_suffix`] puts `/metrics` in the path and re-attaches
    // the operator's query verbatim; appending after the `?` would bury the
    // path inside the query, so the scrape asks for `/` and the collector's
    // metrics are silently unavailable.
    append_url_path_suffix(&endpoint_url, "/metrics")
}

/// Normalize a DCGM scrape target and return its public credential-free
/// identity, including the native ordinal only when the fallback requires it.
pub fn redacted_dcgm_endpoint(endpoint_url: &str, source_index: usize) -> String {
    let endpoint_url = normalize_metrics_url(endpoint_url.to_string());
    let endpoint_without_fragment = endpoint_url
        .split_once('#')
        .map_or(endpoint_url.as_str(), |(url, _)| url);
    redact_endpoint_url(&format!(
        "{endpoint_without_fragment}#gpu-source-{source_index}"
    ))
}

/// Credential-free source identity. Established ordinary metric paths use the
/// oracle's redacted full URL; every other HTTP path keeps the native origin
/// plus opaque ordinal fallback.
pub fn redact_endpoint_url(endpoint_url: &str) -> String {
    if matches!(
        endpoint_url,
        "<invalid telemetry endpoint>" | "<telemetry endpoint too long>"
    ) {
        return endpoint_url.to_string();
    }
    let Some((display, _)) = classify_endpoint_url(endpoint_url) else {
        return "<invalid telemetry endpoint>".to_string();
    };
    if display.len() > 256 {
        "<telemetry endpoint too long>".to_string()
    } else {
        display
    }
}

/// Return the display identity and whether its path is safe for oracle-style
/// output. The raw path is classified before `Url` can normalize `..` segments.
fn classify_endpoint_url(endpoint_url: &str) -> Option<(String, bool)> {
    let parsed = Url::parse(endpoint_url).ok()?;
    let without_fragment = endpoint_url
        .split_once('#')
        .map_or(endpoint_url, |(url, _)| url);
    match parsed.scheme() {
        "http" | "https" if parsed.has_host() => {
            let is_ordinary = !without_fragment.chars().any(char::is_control)
                && !without_fragment.contains('\\')
                && has_valid_percent_encoding(without_fragment)
                && has_only_classifiable_query_parameters(&parsed)
                && is_ordinary_metrics_path(raw_url_path(without_fragment)?);
            if is_ordinary {
                let display = redact_url(without_fragment);
                if display.len() <= 256 {
                    return Some((display, true));
                }
            }
            let source_id = parsed
                .fragment()
                .filter(|fragment| {
                    fragment.strip_prefix("gpu-source-").is_some_and(|ordinal| {
                        !ordinal.is_empty() && ordinal.bytes().all(|byte| byte.is_ascii_digit())
                    })
                })
                .map_or(String::new(), |fragment| format!("#{fragment}"));
            Some((
                format!("{}{source_id}", parsed.origin().ascii_serialization()),
                false,
            ))
        }
        "pynvml" | "amdsmi"
            if parsed.host_str() == Some("localhost")
                && matches!(parsed.path(), "" | "/")
                && parsed.query().is_none() =>
        {
            Some((format!("{}://localhost", parsed.scheme()), true))
        }
        _ => None,
    }
}

fn raw_url_path(endpoint_url: &str) -> Option<&str> {
    let authority_start = endpoint_url.find("://")? + 3;
    let after_authority = &endpoint_url[authority_start..];
    let Some(path_start) = after_authority.find(['/', '?']) else {
        return Some("");
    };
    if after_authority.as_bytes()[path_start] == b'?' {
        return Some("");
    }
    let path = &after_authority[path_start..];
    let path_end = path.find('?').unwrap_or(path.len());
    Some(&path[..path_end])
}

/// Reject credential-shaped query names the shared redactor does not mask.
/// The shared predicate performs the same single percent decode as `redact_url`.
/// Any other encoded name fails closed rather than being decoded a second time.
fn has_only_classifiable_query_parameters(parsed: &Url) -> bool {
    const CREDENTIAL_MARKERS: &[&str] = &[
        "auth",
        "bearer",
        "credential",
        "jwt",
        "key",
        "pass",
        "passwd",
        "password",
        "pwd",
        "secret",
        "session",
        "sig",
        "token",
    ];
    parsed.query().into_iter().all(|query| {
        if query.contains(';') || query.to_ascii_lowercase().contains("%3b") {
            return false;
        }
        query.split('&').all(|parameter| {
            let name = parameter
                .split_once('=')
                .map_or(parameter, |(name, _)| name);
            let lowercase = name.to_ascii_lowercase();
            if matches!(lowercase.as_str(), "password" | "passwd") {
                return false;
            }
            if is_sensitive_query_parameter_name(name) {
                return true;
            }
            if name.contains('%') {
                return false;
            }
            !CREDENTIAL_MARKERS
                .iter()
                .any(|marker| lowercase.contains(marker))
        })
    })
}

fn has_valid_percent_encoding(value: &str) -> bool {
    let bytes = value.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' {
            if index + 2 >= bytes.len()
                || !bytes[index + 1].is_ascii_hexdigit()
                || !bytes[index + 2].is_ascii_hexdigit()
            {
                return false;
            }
            index += 3;
        } else {
            index += 1;
        }
    }
    true
}

/// Only a conventional ASCII path ending in `/metrics` is established as
/// ordinary. Credential-shaped, encoded, dotted, empty, or non-ASCII segments
/// fail closed because URL redaction deliberately does not rewrite paths.
fn is_ordinary_metrics_path(path: &str) -> bool {
    if path.len() > 160 || !path.ends_with("/metrics") {
        return false;
    }
    const CREDENTIAL_MARKERS: &[&str] = &[
        "auth",
        "credential",
        "key",
        "passwd",
        "password",
        "secret",
        "sig",
        "token",
    ];
    let mut segments = path.split('/').skip(1).peekable();
    while let Some(segment) = segments.next() {
        let is_metrics_leaf = segments.peek().is_none() && segment == "metrics";
        if !is_metrics_leaf
            && (segment.is_empty()
                || matches!(segment, "." | "..")
                || !segment.bytes().all(|byte| {
                    byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~')
                }))
        {
            return false;
        }
        let lowercase = segment.to_ascii_lowercase();
        if CREDENTIAL_MARKERS
            .iter()
            .any(|marker| lowercase.contains(marker))
        {
            return false;
        }
    }
    true
}

fn endpoint_supports_redacted_diagnostics(endpoint_url: &str) -> bool {
    classify_endpoint_url(endpoint_url)
        .is_some_and(|(display, is_ordinary)| is_ordinary && display.len() <= 256)
}

/// Whether a label is exactly a credential-free identity emitted by this
/// module, rather than a path-bearing label from a weaker redaction boundary.
pub fn is_redacted_telemetry_endpoint(endpoint_url: &str) -> bool {
    classify_endpoint_url(endpoint_url)
        .is_some_and(|(display, _)| display == endpoint_url && display.len() <= 256)
}

/// Preserve a bounded transport message only when every URL-shaped token is an
/// ordinary HTTP telemetry URL. Other URL/path shapes and malformed text keep
/// the caller's reason-code fallback rather than risking path credentials.
fn redact_transport_message(message: &str) -> Option<String> {
    if message.is_empty() || message.len() > 2048 || message.chars().any(char::is_control) {
        return None;
    }
    let mut redacted_tokens = Vec::new();
    for token in message.split_whitespace() {
        let scheme_at = token.find("http://").or_else(|| token.find("https://"));
        if let Some(scheme_at) = scheme_at {
            let prefix = &token[..scheme_at];
            if prefix.contains(['/', '?', '#', '@']) {
                return None;
            }
            let candidate = &token[scheme_at..];
            if Url::parse(candidate).ok()?.fragment().is_some() {
                return None;
            }
            let (display, is_ordinary) = classify_endpoint_url(candidate)?;
            if !is_ordinary {
                return None;
            }
            redacted_tokens.push(format!("{}{}", &token[..scheme_at], display));
        } else if token.contains("://")
            || token.contains(['/', '?', '#'])
            || (token.contains('@') && redact_url(token) == token)
        {
            return None;
        } else {
            redacted_tokens.push(redact_url(token));
        }
    }
    Some(redact_diagnostic(redacted_tokens.join(" ")))
}

fn redact_transport_details(message: &str, cause: Option<&str>) -> Option<String> {
    let message = redact_transport_message(message)?;
    let Some(cause) = cause else {
        return Some(message);
    };
    let cause = redact_transport_message(cause).unwrap_or_else(|| "transport_failed".to_string());
    Some(format!("{message}; cause: {cause}"))
}

/// Whether a configured endpoint is an unreachable implicit default in a
/// status without occurrence metadata. Implicit default configure misses are
/// intentionally not recorded as failures, while authored configure misses are
/// retained. A retained configure failure therefore distinguishes an authored
/// URL identical to a default from an implicit miss: the authored failure stays
/// visible, while the implicit default remains hidden.
pub fn is_implicit_default_unreachable(status: &ReportGpuTelemetryStatus, redacted: &str) -> bool {
    is_default_dcgm_endpoint(redacted)
        && !status
            .endpoints_reachable
            .iter()
            .any(|endpoint| endpoint == redacted)
        && !status
            .failures
            .iter()
            .any(|failure| failure.endpoint == redacted && failure.stage == "configure")
}

fn endpoint_occurrences(endpoints: &[String]) -> BTreeMap<&str, usize> {
    let mut counts = BTreeMap::new();
    for endpoint in endpoints {
        *counts.entry(endpoint.as_str()).or_default() += 1;
    }
    counts
}

fn consume_occurrence(counts: &mut BTreeMap<&str, usize>, endpoint: &str) -> bool {
    counts.get_mut(endpoint).is_some_and(|remaining| {
        if *remaining == 0 {
            false
        } else {
            *remaining -= 1;
            true
        }
    })
}

/// Project configured endpoints in the oracle's display order: authored
/// sources first, then reachable implicit defaults. Occurrence metadata from
/// `implicit_dcgm_endpoints` is preferred; older payloads fall back to textual
/// default classification with first-occurrence semantics.
pub fn dcgm_display_order(status: &ReportGpuTelemetryStatus) -> Vec<String> {
    let configured_counts = endpoint_occurrences(&status.endpoints_configured);
    let reachable_counts = endpoint_occurrences(&status.endpoints_reachable);
    let mut implicit_counts = endpoint_occurrences(&status.implicit_dcgm_endpoints);
    let implicit_unreachable = endpoint_occurrences(&status.implicit_dcgm_unreachable);
    let has_occurrence_metadata = !implicit_counts.is_empty() || !implicit_unreachable.is_empty();
    let mut configure_failures = BTreeMap::<&str, usize>::new();
    for failure in status
        .failures
        .iter()
        .filter(|failure| failure.stage == "configure")
    {
        let remaining = configure_failures
            .entry(failure.endpoint.as_str())
            .or_default();
        *remaining = remaining.saturating_add(failure.count);
    }

    // Runtime configure removes implicit misses and their retained-implicit
    // metadata together. A hand-built or older current-schema payload may still
    // contain those misses. Only consume a miss actually present in this
    // configured list; reachable and authored-failure occurrences must remain.
    let mut implicit_misses_present = BTreeMap::new();
    for (endpoint, misses) in &implicit_unreachable {
        let configured = configured_counts.get(endpoint).copied().unwrap_or(0);
        let reachable = reachable_counts.get(endpoint).copied().unwrap_or(0);
        let authored_failures = configure_failures.get(endpoint).copied().unwrap_or(0);
        implicit_misses_present.insert(
            *endpoint,
            configured
                .saturating_sub(reachable.saturating_add(authored_failures))
                .min(*misses),
        );
    }

    let mut textual_seen = BTreeSet::new();
    let mut authored = Vec::new();
    let mut reachable_defaults = Vec::new();
    for endpoint in &status.endpoints_configured {
        let implicit = if has_occurrence_metadata {
            consume_occurrence(&mut implicit_counts, endpoint)
        } else if reachable_counts.contains_key(endpoint.as_str()) {
            is_default_dcgm_endpoint(endpoint) && textual_seen.insert(endpoint)
        } else {
            is_implicit_default_unreachable(status, endpoint) && textual_seen.insert(endpoint)
        };
        if !implicit {
            authored.push(endpoint.clone());
            continue;
        }
        if has_occurrence_metadata && consume_occurrence(&mut implicit_misses_present, endpoint) {
            continue;
        }
        if reachable_counts.contains_key(endpoint.as_str()) {
            reachable_defaults.push(endpoint.clone());
        }
    }
    authored.extend(reachable_defaults);
    authored
}

/// True when a redacted endpoint ([`redact_endpoint_url`] output) names one of
/// the runtime's default DCGM sources rather than an authored
/// `--gpu-telemetry` URL. The oracle's console display rule shows authored
/// endpoints always but default endpoints only when reachable
/// (`_compute_endpoints_for_display`), and the redacted form is the only
/// identity the report carries. An explicit `https://` scheme or a non-default
/// port never matches: those name authored sources.
pub fn is_default_dcgm_endpoint(redacted: &str) -> bool {
    let (base, fragment) = redacted
        .split_once('#')
        .map_or((redacted, None), |(base, fragment)| (base, Some(fragment)));
    let Some(rest) = base.strip_prefix("http://") else {
        return false;
    };
    let authority = rest.strip_suffix("/metrics").unwrap_or(rest);
    let Some(default_index) = DEFAULT_DCGM_ENDPOINTS
        .iter()
        .position(|default| *default == authority)
    else {
        return false;
    };
    // The lowering places actual defaults at authoring indices 0 and 1. An
    // ordinal fallback from a later authored source must not become a default
    // merely because redaction removed its credential-bearing path.
    fragment.is_none_or(|fragment| fragment == format!("gpu-source-{default_index}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_telemetry::frozen_clock::FrozenClock;
    use aiperf_core::model::exchange::measure::RequestRecord;
    use aiperf_core::model::exchange::measure::TextResponse;
    use std::cell::Cell;
    use tokio::task::LocalSet;

    #[test]
    fn default_dcgm_endpoint_classification_uses_the_redacted_form() {
        // Bare `http://localhost:940{0,1}` or the matching default ordinal
        // names a runtime default; anything else is an authored source.
        assert!(is_default_dcgm_endpoint("http://localhost:9400"));
        assert!(is_default_dcgm_endpoint(
            "http://localhost:9400#gpu-source-0"
        ));
        assert!(is_default_dcgm_endpoint(
            "http://localhost:9401#gpu-source-1"
        ));
        // An explicit `https://` scheme or another host/port is authored.
        assert!(!is_default_dcgm_endpoint(
            "https://localhost:9400#gpu-source-0"
        ));
        assert!(!is_default_dcgm_endpoint("http://dcgm:9400#gpu-source-0"));
        assert!(!is_default_dcgm_endpoint("http://localhost:9500"));
        // Local-collector sentinels are never DCGM defaults.
        assert!(!is_default_dcgm_endpoint("pynvml://localhost"));
        assert!(!is_default_dcgm_endpoint("amdsmi://localhost"));
        assert!(is_default_dcgm_endpoint("http://localhost:9400/metrics"));
        assert!(is_default_dcgm_endpoint(
            "http://localhost:9401/metrics#gpu-source-1"
        ));
        assert!(!is_default_dcgm_endpoint(
            "http://localhost:9400#gpu-source-2"
        ));
        assert!(!is_default_dcgm_endpoint(
            "http://localhost:9401#gpu-source-0"
        ));
        // Redaction sentinels and non-default paths fail closed.
        assert!(!is_default_dcgm_endpoint("<invalid telemetry endpoint>"));
        assert!(!is_default_dcgm_endpoint(
            "http://localhost:9400/other/metrics"
        ));
    }

    #[test]
    fn implicit_default_unreachable_is_distinct_from_authored_default_failure() {
        let endpoint = "http://localhost:9400/metrics";
        let implicit = ReportGpuTelemetryStatus {
            endpoints_configured: vec![endpoint.to_string()],
            ..Default::default()
        };
        assert!(is_implicit_default_unreachable(&implicit, endpoint));
        let mut authored = implicit;
        authored.failures.push(
            aiperf_core::model::report::report_output::ReportGpuTelemetryFailure {
                endpoint: endpoint.to_string(),
                stage: "configure".to_string(),
                reason: "source_unavailable".to_string(),
                count: 1,
                phase_index: None,
            },
        );
        assert!(!is_implicit_default_unreachable(&authored, endpoint));
        let mut reachable = authored;
        reachable.endpoints_reachable.push(endpoint.to_string());
        assert!(!is_implicit_default_unreachable(&reachable, endpoint));
        assert!(!is_implicit_default_unreachable(
            &reachable,
            "http://authored.invalid:9400/metrics"
        ));
    }

    #[test]
    fn display_order_puts_authored_before_reachable_implicit_defaults() {
        let default = "http://localhost:9400/metrics";
        let authored = "http://gpu-node:9500/metrics";
        let status = ReportGpuTelemetryStatus {
            endpoints_configured: vec![default.to_string(), authored.to_string()],
            endpoints_reachable: vec![default.to_string(), authored.to_string()],
            implicit_dcgm_endpoints: vec![default.to_string()],
            ..Default::default()
        };
        assert_eq!(
            dcgm_display_order(&status),
            vec![authored, default],
            "defaults-first lowering must not hide authored-first display"
        );

        let mixed = ReportGpuTelemetryStatus {
            endpoints_configured: vec![default.to_string(), default.to_string()],
            endpoints_reachable: vec![default.to_string()],
            implicit_dcgm_endpoints: vec![default.to_string()],
            implicit_dcgm_unreachable: vec![default.to_string()],
            ..Default::default()
        };
        assert_eq!(
            dcgm_display_order(&mixed),
            vec![default],
            "only the authored reachable occurrence remains after the implicit miss"
        );
    }

    #[test]
    fn display_order_preserves_authored_occurrence_after_implicit_miss_was_filtered() {
        let default = "http://localhost:9400/metrics";
        let other_authored = "http://gpu-node:9500/metrics";
        for authored_reachable in [true, false] {
            let status = ReportGpuTelemetryStatus {
                enabled: authored_reachable,
                endpoints_configured: vec![default.to_string(), other_authored.to_string()],
                endpoints_reachable: if authored_reachable {
                    vec![default.to_string(), other_authored.to_string()]
                } else {
                    vec![other_authored.to_string()]
                },
                failures: if authored_reachable {
                    Vec::new()
                } else {
                    vec![
                        aiperf_core::model::report::report_output::ReportGpuTelemetryFailure {
                            endpoint: default.to_string(),
                            stage: "configure".to_string(),
                            reason: "source_unavailable".to_string(),
                            count: 1,
                            phase_index: None,
                        },
                    ]
                },
                // Configure already removed the implicit miss and its retained
                // occurrence metadata; only the authored default remains.
                implicit_dcgm_endpoints: Vec::new(),
                implicit_dcgm_unreachable: vec![default.to_string()],
                ..Default::default()
            };
            assert_eq!(
                dcgm_display_order(&status),
                vec![default, other_authored],
                "authored default must not be consumed as the filtered implicit miss"
            );
        }
    }

    #[test]
    fn worker_merge_retains_implicit_occurrences_and_native_metadata() {
        let default = "http://localhost:9400/metrics";
        let missed = ReportGpuTelemetryStatus {
            implicit_dcgm_unreachable: vec![default.to_string()],
            ..Default::default()
        };
        let reachable = ReportGpuTelemetryStatus {
            enabled: true,
            endpoints_configured: vec![default.to_string()],
            endpoints_reachable: vec![default.to_string()],
            implicit_dcgm_endpoints: vec![default.to_string()],
            ..Default::default()
        };
        let mut merged = missed.clone();
        merged.merge(&reachable);
        let mut reverse = reachable;
        reverse.merge(&missed);
        assert_eq!(merged, reverse);
        assert_eq!(merged.implicit_dcgm_endpoints, vec![default]);
        assert_eq!(merged.implicit_dcgm_unreachable, vec![default]);
        assert_eq!(dcgm_display_order(&merged), vec![default]);
        let json = serde_json::to_value(&merged).unwrap();
        assert_eq!(
            json["implicit_dcgm_endpoints"],
            serde_json::json!([default])
        );
        assert_eq!(
            json["implicit_dcgm_unreachable"],
            serde_json::json!([default])
        );
    }

    #[test]
    fn report_endpoint_strips_credentials_and_query() {
        let display = redact_endpoint_url(
            "http://user:password@127.0.0.1:9400/token=path-secret/metrics?token=query-secret#fragment",
        );
        assert_eq!(display, "http://127.0.0.1:9400");
        assert_eq!(
            redact_endpoint_url("pynvml://localhost"),
            "pynvml://localhost"
        );
        assert_eq!(
            redact_endpoint_url("amdsmi://localhost"),
            "amdsmi://localhost"
        );
        assert_eq!(
            redact_endpoint_url("http://127.0.0.1:9400/#gpu-source-17"),
            "http://127.0.0.1:9400#gpu-source-17"
        );
        assert_eq!(
            GpuTelemetryError::Transport {
                message: "token=secret".to_string(),
                kind: ErrorKind::Other,
                cause: None,
            }
            .reason_code(),
            "transport_failed"
        );
        assert_eq!(
            redact_endpoint_url("not a URL"),
            "<invalid telemetry endpoint>"
        );
    }

    /// Fixed-body [`MetricsFetcher`] counting scrapes, so retention of an
    /// unchanged exporter body stays observable without a socket.
    struct MockFetcher {
        body: &'static str,
        calls: Cell<usize>,
    }

    #[async_trait(?Send)]
    impl MetricsFetcher for MockFetcher {
        async fn fetch(&self, url: &str) -> RequestRecord {
            assert!(url.ends_with("/metrics"), "unexpected scrape URL {url}");
            self.calls.set(self.calls.get() + 1);
            let mut record = RequestRecord::started(0);
            record.status = Some(200);
            record.recv_start_ns = Some(1);
            record.end_ns = Some(2);
            record
                .response_headers
                .insert("content-type".to_string(), "text/plain".to_string());
            record.responses.push(Response::Text(TextResponse {
                perf_ns: 1,
                text: self.body.to_string(),
                body: Default::default(),
                content_type: Some("text/plain".to_string()),
            }));
            record
        }
    }

    struct JsonFetcher;

    #[async_trait(?Send)]
    impl MetricsFetcher for JsonFetcher {
        async fn fetch(&self, _url: &str) -> RequestRecord {
            let mut record = RequestRecord::started(0);
            record.status = Some(200);
            record.responses.push(Response::Text(TextResponse {
                perf_ns: 1,
                text: "{}".to_owned(),
                body: Default::default(),
                content_type: Some("application/json; charset=utf-8".to_owned()),
            }));
            record
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn json_content_type_is_a_terminal_incompatible_endpoint() {
        let source = DcgmTelemetrySource::new(
            FrozenClock::new(),
            Rc::new(JsonFetcher),
            "http://host:9400",
            0,
        );
        let error = source.scrape(GpuScrapeMode::Continuous).await.unwrap_err();
        assert!(matches!(error, GpuTelemetryError::IncompatibleEndpoint(_)));
        assert!(error.is_terminal());
        assert_eq!(error.reason_code(), "incompatible_endpoint");
    }

    #[test]
    fn endpoint_normalization_and_redaction_are_artifact_safe() {
        assert_eq!(
            normalize_metrics_url("http://host:9400/".to_string()),
            "http://host:9400/metrics"
        );
        // A query string stays after the path. The engine's input lowering
        // already normalized the sidecar URL, so this second pass must be
        // idempotent on a query-bearing URL instead of appending a second
        // `/metrics` into the query value.
        assert_eq!(
            normalize_metrics_url("http://host:9400/metrics?api-version=2024-01-01".to_string()),
            "http://host:9400/metrics?api-version=2024-01-01"
        );
        assert_eq!(
            normalize_metrics_url("http://host:9400/?api-version=2024-01-01".to_string()),
            "http://host:9400/metrics?api-version=2024-01-01"
        );
        assert_eq!(
            normalize_metrics_url("http://host:9400/v1?tenant=blue".to_string()),
            "http://host:9400/v1/metrics?tenant=blue"
        );
        assert_eq!(
            redact_endpoint_url("http://user:secret@host:9400/metrics"),
            "http://<redacted>@host:9400/metrics"
        );
        assert_eq!(
            redact_endpoint_url(
                "http://user:secret@host:9400/metrics?token=query-secret&tenant=blue#gpu-source-4"
            ),
            "http://<redacted>@host:9400/metrics?token=<redacted>&tenant=blue"
        );
        assert_eq!(
            redact_endpoint_url("http://host:9400/dcgm2/metrics"),
            "http://host:9400/dcgm2/metrics"
        );
    }

    #[test]
    fn same_origin_sources_have_distinct_secret_free_identities() {
        let clock = FrozenClock::new();
        let fetcher = Rc::new(MockFetcher {
            body: "",
            calls: Cell::new(0),
        });
        let first = DcgmTelemetrySource::new(
            clock.clone(),
            fetcher.clone(),
            "http://user:password@host:9400/token=path-secret/metrics?token=query-secret",
            3,
        );
        let second =
            DcgmTelemetrySource::new(clock, fetcher, "http://host:9400/another/metrics", 4);
        assert_eq!(first.endpoint_url(), "http://host:9400#gpu-source-3");
        assert_eq!(second.endpoint_url(), "http://host:9400/another/metrics");
        assert_eq!(
            redact_endpoint_url(first.endpoint_url()),
            first.endpoint_url()
        );
    }

    #[test]
    fn ordinary_sources_publish_oracle_spelling_and_safe_diagnostics() {
        let clock = FrozenClock::new();
        let fetcher = Rc::new(MockFetcher {
            body: "",
            calls: Cell::new(0),
        });
        let plain =
            DcgmTelemetrySource::new(clock.clone(), fetcher.clone(), "http://localhost:9400", 0);
        let first = DcgmTelemetrySource::new(
            clock.clone(),
            fetcher.clone(),
            "http://ops:one@node-a:9401/metrics?token=one&tenant=blue",
            1,
        );
        let second = DcgmTelemetrySource::new(
            clock,
            fetcher,
            "http://ops:two@node-a:9401/metrics?token=two&tenant=blue",
            2,
        );
        assert_eq!(plain.endpoint_url(), "http://localhost:9400/metrics");
        assert_eq!(
            first.endpoint_url(),
            "http://<redacted>@node-a:9401/metrics?token=<redacted>&tenant=blue"
        );
        assert_eq!(first.endpoint_url(), second.endpoint_url());
        assert!(is_redacted_telemetry_endpoint(first.endpoint_url()));
        assert!(!is_redacted_telemetry_endpoint(
            "http://host:9400/tenant-key/metrics"
        ));

        let error = GpuTelemetryError::Transport {
            message: "503, url=http://ops:three@node-a:9401/metrics?token=three&tenant=blue"
                .to_string(),
            kind: ErrorKind::Connect,
            cause: Some("inner url=http://ops:cause-secret@node-a:9401/metrics".to_string()),
        };
        assert_eq!(
            error.redacted_detail(first.endpoint_url()),
            "503, url=http://<redacted>@node-a:9401/metrics?token=<redacted>&tenant=blue; cause: inner url=http://<redacted>@node-a:9401/metrics"
        );
    }

    #[test]
    fn ambiguous_source_and_error_text_keep_reason_code_fallbacks() {
        let endpoint = redact_endpoint_url(
            "http://user:password@host:9400/token=path-secret/metrics#gpu-source-3",
        );
        assert_eq!(endpoint, "http://host:9400#gpu-source-3");
        let path_error = GpuTelemetryError::Transport {
            message: "connect to http://host:9400/token=path-secret/metrics failed".to_string(),
            kind: ErrorKind::Connect,
            cause: None,
        };
        assert_eq!(path_error.redacted_detail(&endpoint), "transport_failed");
        let malformed = GpuTelemetryError::Transport {
            message: "connect to http://host:9400/metrics?broken=%zz failed".to_string(),
            kind: ErrorKind::Connect,
            cause: None,
        };
        assert_eq!(
            malformed.redacted_detail("http://host:9400/metrics"),
            "transport_failed"
        );
        let fragment = GpuTelemetryError::Transport {
            message: "connect to http://host:9400/metrics#fragment-secret failed".to_string(),
            kind: ErrorKind::Connect,
            cause: None,
        };
        assert_eq!(
            fragment.redacted_detail("http://host:9400/metrics"),
            "transport_failed"
        );
        let prefixed_url = GpuTelemetryError::Transport {
            message: "bad ftp://host/hunter2,http://host/metrics".to_string(),
            kind: ErrorKind::Connect,
            cause: None,
        };
        assert_eq!(
            prefixed_url.redacted_detail("http://host:9400/metrics"),
            "transport_failed"
        );
        let response_text = GpuTelemetryError::Transport {
            message: "endpoint returned an arbitrary credential".to_string(),
            kind: ErrorKind::Http,
            cause: None,
        };
        assert_eq!(
            response_text.redacted_detail("http://host:9400/metrics"),
            "transport_failed"
        );
    }

    #[test]
    fn long_and_control_bearing_sources_keep_distinct_bounded_fallbacks() {
        let long_query = "x".repeat(300);
        let first =
            redacted_dcgm_endpoint(&format!("http://host:9400/metrics?tenant={long_query}"), 7);
        assert_eq!(first, "http://host:9400#gpu-source-7");
        assert_eq!(redact_endpoint_url(&first), first);
        assert!(is_redacted_telemetry_endpoint(&first));

        let controlled = redacted_dcgm_endpoint(
            "http://host:9400/metrics?tenant=blue\nGPU Telemetry: forged",
            8,
        );
        assert_eq!(controlled, "http://host:9400#gpu-source-8");
        assert!(!controlled.contains('\n'));
        assert_eq!(
            redact_endpoint_url("<telemetry endpoint too long>"),
            "<telemetry endpoint too long>"
        );
    }

    #[test]
    fn credential_shaped_query_names_and_backslashes_fail_closed() {
        for (index, query_name) in [
            "api_token",
            "private_token",
            "access_key",
            "auth",
            "bearer",
            "jwt",
            "pass",
            "password",
            "pwd",
            "session",
            "%61pi_token",
            "%2574oken",
            "%2570assword",
        ]
        .into_iter()
        .enumerate()
        {
            let display = redacted_dcgm_endpoint(
                &format!("http://host:9400/metrics?{query_name}=query-secret"),
                index,
            );
            assert_eq!(display, format!("http://host:9400#gpu-source-{index}"));
            assert!(!display.contains("query-secret"));
        }
        let backslash = redacted_dcgm_endpoint("http://host:9400\\token=path-secret/metrics", 9);
        assert_eq!(backslash, "http://host:9400#gpu-source-9");
        assert!(!backslash.contains("path-secret"));
        let semicolon = redacted_dcgm_endpoint(
            "http://host:9400/metrics?tenant=blue;token=query-secret",
            10,
        );
        assert_eq!(semicolon, "http://host:9400#gpu-source-10");
        assert!(!semicolon.contains("query-secret"));
        for (index, encoded) in ["%3B", "%3b"].into_iter().enumerate() {
            let display = redacted_dcgm_endpoint(
                &format!("http://host:9400/metrics?tenant=blue{encoded}token%3Dquery-secret"),
                11 + index,
            );
            assert_eq!(
                display,
                format!("http://host:9400#gpu-source-{}", 11 + index)
            );
            assert!(!display.contains("query-secret"));
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn dcgm_configuration_probe_checks_http_status_not_metrics_body() {
        LocalSet::new()
            .run_until(async {
                let fetcher = Rc::new(MockFetcher {
                    body: "not prometheus exposition\n",
                    calls: Cell::new(0),
                });
                let source = DcgmTelemetrySource::new(
                    FrozenClock::new(),
                    fetcher.clone(),
                    "http://host:9400",
                    0,
                );
                assert!(source.probe_reachability().await.unwrap());
                assert!(source.scrape(GpuScrapeMode::Boundary).await.is_err());
                assert_eq!(fetcher.calls.get(), 2);
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn continuous_scrapes_retain_identical_successful_bodies() {
        LocalSet::new()
            .run_until(async {
                let fetcher = Rc::new(MockFetcher {
                    body: "DCGM_FI_DEV_POWER_USAGE{gpu=\"0\",UUID=\"GPU-a\",modelName=\"H100\"} 250\n",
                    calls: Cell::new(0),
                });
                let clock: Rc<dyn Clock> = FrozenClock::new();
                let source = DcgmTelemetrySource::new(
                    clock,
                    fetcher.clone(),
                    "http://host:9400",
                    0,
                );

                let first = source.scrape(GpuScrapeMode::Continuous).await.unwrap();
                let second = source.scrape(GpuScrapeMode::Continuous).await.unwrap();

                assert_eq!(first.unwrap().records.len(), 1);
                assert_eq!(second.unwrap().records.len(), 1);
                assert_eq!(fetcher.calls.get(), 2);
            })
            .await;
    }
}
