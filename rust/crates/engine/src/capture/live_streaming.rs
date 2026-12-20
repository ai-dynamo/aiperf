// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared native live-results mapping and phase aggregation.

use aiperf_workloads::timing::PhaseStats;
#[cfg(any(feature = "otel", test))]
use anyhow::{Context, Result, anyhow, ensure};
#[cfg(any(feature = "otel", test))]
use std::collections::BTreeMap;

use aiperf_core::model::metrics::captured::CapturedRecord;
#[cfg(any(feature = "otel", test))]
use aiperf_workloads::scheduling::endpoint_plan::CanonicalEndpointPlan;

/// Whether a lowered policy activates the native OTLP record or phase stream.
pub fn has_native_otel_stream(
    spec: &aiperf_core::protocol::protocol_dto::OTelStreamingSpec,
) -> bool {
    spec.metrics_url.is_some() && (spec.stream_metrics_enabled || spec.stream_timing_enabled)
}

/// Terminal/progress consumer seam for optional live result extensions.
pub trait LiveResultsSink {
    /// Publish one Rust-computed terminal request record without blocking.
    fn emit_record(&self, record: &CapturedRecord);

    /// Publish one terminal ingest before a fold-and-drop capture releases it.
    fn emit_ingest(&self, _record: &aiperf_core::model::metrics::RecordIngest) {}

    /// Publish one exact native phase snapshot without blocking. The observation
    /// is relative to `run_origin_ns`; phase timestamps retain the raw clock
    /// domain from [`PhaseStats`].
    fn emit_phase(&self, stats: &PhaseStats, observed_at_ns: i64, run_origin_ns: i64);
}

fn sum_optional(values: impl Iterator<Item = Option<u64>>) -> Option<u64> {
    values.flatten().reduce(u64::saturating_add)
}

/// Series identity for worker-reported monotonic counters: reuses the
/// `(worker, phase_index, phase_id, phase_kind, metric_name)` tuple that
/// keys the coordinator's own aggregate series.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CounterSeriesKey {
    worker_id: usize,
    phase_index: usize,
    /// Shared per-merge handle: every key in one snapshot refers to the same
    /// phase name, so the text is allocated once and reference-counted instead
    /// of rebuilt per worker per metric.
    phase_id: std::sync::Arc<str>,
    phase_kind: &'static str,
    metric_name: &'static str,
}

/// Tracks each worker/series' last-accepted monotonic counter value so a
/// regressed sample (stale/reordered snapshot, worker restart) can be
/// rejected instead of corrupting the aggregate, while warning at most once
/// per series.
#[derive(Default)]
pub struct CounterRegressionTracker {
    previous: std::collections::HashMap<CounterSeriesKey, u64>,
    warned: std::collections::HashSet<CounterSeriesKey>,
}

impl CounterRegressionTracker {
    /// Returns `value` if it is a valid (non-regressing) sample for this
    /// series, updating the tracked previous value; otherwise returns the
    /// prior accepted value and warns the first time this series regresses.
    fn accept(
        &mut self,
        worker_id: usize,
        phase_index: usize,
        phase_id: &std::sync::Arc<str>,
        phase_kind: &'static str,
        metric_name: &'static str,
        value: u64,
    ) -> u64 {
        let key = CounterSeriesKey {
            worker_id,
            phase_index,
            phase_id: std::sync::Arc::clone(phase_id),
            phase_kind,
            metric_name,
        };
        if let Some(&previous) = self.previous.get(&key)
            && value < previous
        {
            if self.warned.insert(key) {
                tracing::warn!(
                    worker = worker_id,
                    phase_index,
                    phase_id = phase_id.as_ref(),
                    phase_kind,
                    metric = metric_name,
                    previous_value = previous,
                    regressed_value = value,
                    "worker counter regressed; keeping prior value for this series"
                );
            }
            return previous;
        }
        self.previous.insert(key, value);
        value
    }
}

pub fn merge_phase_snapshots(
    snapshots: &[Option<(PhaseStats, i64)>],
    fallback: &PhaseStats,
    fallback_observed_at_ns: i64,
    regressions: &mut CounterRegressionTracker,
) -> (PhaseStats, i64) {
    let observed = snapshots
        .iter()
        .enumerate()
        .filter_map(|(worker_id, slot)| {
            slot.as_ref()
                .map(|(stats, observed_at_ns)| (worker_id, stats, *observed_at_ns))
        })
        .collect::<Vec<_>>();
    let Some(&(_, latest, observed_at_ns)) = observed
        .iter()
        .max_by_key(|(_, _, observed_at_ns)| *observed_at_ns)
    else {
        return (fallback.clone(), fallback_observed_at_ns);
    };
    let phase_index = latest.phase_index;
    // One shared handle for every key this merge produces.
    let phase_id: std::sync::Arc<str> = std::sync::Arc::from(latest.phase_id.as_str());
    let phase_kind = match latest.kind {
        aiperf_workloads::timing::PhaseKind::Warmup => "warmup",
        aiperf_workloads::timing::PhaseKind::Profiling => "profiling",
    };
    let stats = observed
        .iter()
        .map(|(worker_id, stats, _)| (*worker_id, *stats))
        .collect::<Vec<_>>();
    let mut counter =
        |metric_name: &'static str, values: &mut dyn Iterator<Item = (usize, u64)>| -> u64 {
            values
                .map(|(worker_id, value)| {
                    regressions.accept(
                        worker_id,
                        phase_index,
                        &phase_id,
                        phase_kind,
                        metric_name,
                        value,
                    )
                })
                .sum()
        };
    let mut merged = latest.clone();
    merged.start_ns = stats.iter().filter_map(|(_, stats)| stats.start_ns).min();
    merged.sent_end_ns = stats
        .iter()
        .filter_map(|(_, stats)| stats.sent_end_ns)
        .max();
    merged.requests_end_ns = stats
        .iter()
        .filter_map(|(_, stats)| stats.requests_end_ns)
        .max();
    merged.total_expected_requests =
        sum_optional(stats.iter().map(|(_, stats)| stats.total_expected_requests));
    merged.expected_num_sessions =
        sum_optional(stats.iter().map(|(_, stats)| stats.expected_num_sessions));
    merged.expected_duration_ns = stats
        .iter()
        .filter_map(|(_, stats)| stats.expected_duration_ns)
        .max();
    merged.requests_sent = counter(
        "requests_sent",
        &mut stats
            .iter()
            .map(|(worker_id, stats)| (*worker_id, stats.requests_sent)),
    );
    merged.requests_completed = counter(
        "requests_completed",
        &mut stats
            .iter()
            .map(|(worker_id, stats)| (*worker_id, stats.requests_completed)),
    );
    merged.requests_cancelled = counter(
        "requests_cancelled",
        &mut stats
            .iter()
            .map(|(worker_id, stats)| (*worker_id, stats.requests_cancelled)),
    );
    merged.request_errors = counter(
        "request_errors",
        &mut stats
            .iter()
            .map(|(worker_id, stats)| (*worker_id, stats.request_errors)),
    );
    merged.sent_sessions = counter(
        "sent_sessions",
        &mut stats
            .iter()
            .map(|(worker_id, stats)| (*worker_id, stats.sent_sessions)),
    );
    merged.completed_sessions = counter(
        "completed_sessions",
        &mut stats
            .iter()
            .map(|(worker_id, stats)| (*worker_id, stats.completed_sessions)),
    );
    merged.cancelled_sessions = counter(
        "cancelled_sessions",
        &mut stats
            .iter()
            .map(|(worker_id, stats)| (*worker_id, stats.cancelled_sessions)),
    );
    merged.total_session_turns = counter(
        "total_session_turns",
        &mut stats
            .iter()
            .map(|(worker_id, stats)| (*worker_id, stats.total_session_turns)),
    );
    merged.in_flight_requests = stats
        .iter()
        .map(|(_, stats)| stats.in_flight_requests)
        .sum();
    merged.in_flight_sessions = stats
        .iter()
        .map(|(_, stats)| stats.in_flight_sessions)
        .sum();
    merged.in_flight_prefills = stats
        .iter()
        .map(|(_, stats)| stats.in_flight_prefills)
        .sum();
    merged.pending_branch_work = stats
        .iter()
        .map(|(_, stats)| stats.pending_branch_work)
        .sum();
    merged.stuck_session_slots_released = counter(
        "stuck_session_slots_released",
        &mut stats
            .iter()
            .map(|(worker_id, stats)| (*worker_id, stats.stuck_session_slots_released)),
    );
    merged.stuck_prefill_slots_released = counter(
        "stuck_prefill_slots_released",
        &mut stats
            .iter()
            .map(|(worker_id, stats)| (*worker_id, stats.stuck_prefill_slots_released)),
    );
    let worker_stats = stats.iter().map(|(_, stats)| *stats).collect::<Vec<_>>();
    merged.final_requests_sent =
        sum_optional(worker_stats.iter().map(|stats| stats.final_requests_sent));
    merged.final_requests_completed = sum_optional(
        worker_stats
            .iter()
            .map(|stats| stats.final_requests_completed),
    );
    merged.final_requests_cancelled = sum_optional(
        worker_stats
            .iter()
            .map(|stats| stats.final_requests_cancelled),
    );
    merged.final_request_errors =
        sum_optional(worker_stats.iter().map(|stats| stats.final_request_errors));
    merged.final_sent_sessions =
        sum_optional(worker_stats.iter().map(|stats| stats.final_sent_sessions));
    merged.final_completed_sessions = sum_optional(
        worker_stats
            .iter()
            .map(|stats| stats.final_completed_sessions),
    );
    merged.final_cancelled_sessions = sum_optional(
        worker_stats
            .iter()
            .map(|stats| stats.final_cancelled_sessions),
    );
    merged.timeout_triggered = worker_stats.iter().any(|stats| stats.timeout_triggered);
    merged.grace_period_timeout_triggered = worker_stats
        .iter()
        .any(|stats| stats.grace_period_timeout_triggered);
    merged.cancel_drain_timeout_triggered = worker_stats
        .iter()
        .any(|stats| stats.cancel_drain_timeout_triggered);
    merged.forced_completion = worker_stats.iter().any(|stats| stats.forced_completion);
    merged.was_cancelled = worker_stats.iter().any(|stats| stats.was_cancelled);
    (merged, observed_at_ns)
}

#[cfg(feature = "otel")]
pub fn native_otel_phase_snapshot(
    stats: &PhaseStats,
    observed_at_ns: i64,
    run_origin_ns: i64,
) -> aiperf_results::export::otel::stream::LivePhaseSnapshot {
    let phase_kind = match stats.kind {
        aiperf_workloads::timing::PhaseKind::Warmup => "warmup",
        aiperf_workloads::timing::PhaseKind::Profiling => "profiling",
    };
    aiperf_results::export::otel::stream::LivePhaseSnapshot {
        phase_index: stats.phase_index,
        phase_id: stats.phase_id.clone(),
        phase_kind: phase_kind.to_string(),
        expected_requests: stats.total_expected_requests,
        expected_sessions: stats.expected_num_sessions,
        expected_duration_seconds: stats
            .expected_duration_ns
            .map(|duration| duration as f64 / 1_000_000_000.0),
        observed_at_ns,
        start_ns: stats
            .start_ns
            .map(|start_ns| start_ns.saturating_sub(run_origin_ns)),
        requests_sent: stats.requests_sent,
        requests_completed: stats.requests_completed,
        requests_cancelled: stats.requests_cancelled,
        request_errors: stats.request_errors,
        sessions_sent: stats.sent_sessions,
        sessions_completed: stats.completed_sessions,
        sessions_cancelled: stats.cancelled_sessions,
        session_turns: stats.total_session_turns,
        in_flight_requests: stats.in_flight_requests,
        in_flight_sessions: stats.in_flight_sessions,
        timeout_triggered: stats.timeout_triggered,
        grace_timeout_triggered: stats.grace_period_timeout_triggered,
        was_cancelled: stats.was_cancelled,
    }
}

/// Redact the credential-bearing userinfo of a URL-shaped value before it is
/// echoed into a diagnostic message.
///
/// [`aiperf_core::model::exchange::redact::redact_url`] is the oracle-parity redactor and runs
/// last. It deliberately leaves a `scheme:////user:pass@host` value untouched —
/// its userinfo segment is bounded by `/`, so a leading `//` defeats the match,
/// and the oracle's redaction regex it ports has the identical gap. A refusal
/// that names the refused value must not carry a credential in *any* shape, so
/// the userinfo of a slash-led authority is collapsed here first.
#[cfg(any(feature = "otel", test))]
fn redact_otel_url(url: &str) -> String {
    match authority_userinfo_span(url) {
        Some((start, at)) => {
            let mut collapsed = String::with_capacity(url.len());
            collapsed.push_str(&url[..start]);
            collapsed.push_str(aiperf_core::model::exchange::redact::REDACTED_VALUE);
            collapsed.push_str(&url[at..]);
            aiperf_core::model::exchange::redact::redact_url(&collapsed)
        }
        None => aiperf_core::model::exchange::redact::redact_url(url),
    }
}

/// The byte span of the userinfo in a URL-shaped value's authority, when the
/// authority is led by slashes (`scheme:////user:pass@host`, `//user:pass@host`).
///
/// The authority runs from after the scheme separator (or the start) past any
/// leading slashes to the first `/`, `?`, or `#`. Per the WHATWG URL Standard
/// the userinfo delimiter is the *last* `@` in that authority, so a userinfo
/// that itself contains `@` (an email-shaped username, or a password
/// containing `@`) collapses whole — matching `redact_error_detail`'s
/// documented last-`@` convention. A `@` after the first path separator
/// (`host/path@x`) is not userinfo and yields `None`.
#[cfg(any(feature = "otel", test))]
fn authority_userinfo_span(url: &str) -> Option<(usize, usize)> {
    let authority_start = url.find("://").map_or(0, |index| index + 3);
    let after_slashes = authority_start
        + url[authority_start..]
            .bytes()
            .take_while(|byte| *byte == b'/')
            .count();
    let authority = &url[after_slashes..];
    let authority_end = authority.find(['/', '?', '#']).unwrap_or(authority.len());
    let at = authority[..authority_end].rfind('@')?;
    (at > 0).then_some((after_slashes, after_slashes + at))
}

#[cfg(any(feature = "otel", test))]
pub fn native_otel_endpoint(metrics_url: &str) -> Result<url::Url> {
    // Python parity (`_normalize_otel_metrics_url` in the oracle):
    // surrounding whitespace is
    // stripped, and a scheme-less `host[:port]` value defaults to `http://`.
    // Without the default a bare `localhost:4317` parses as the scheme
    // `localhost` and is refused, so `--otel-url localhost:4317` must name the
    // same endpoint as `--otel-url http://localhost:4317`.
    let trimmed = metrics_url.trim();
    ensure!(
        !trimmed.is_empty(),
        "native OTLP metrics URL must not be empty"
    );
    // A URL never legitimately carries raw *interior* whitespace or a control
    // character. WHATWG parsing removes ASCII tab, newline, and carriage
    // return before parsing, so `collector:4318\n@evil.example` would resolve
    // to the userinfo `collector:4318` and the host `evil.example` — an
    // authority the author never named. The oracle's `urlparse` strips the same
    // characters and reaches the same redirected host, so refusing here is a
    // deliberate fail-closed deviation from byte-for-byte parity: ambiguous hostile input must be rejected. Surrounding whitespace was
    // already trimmed above, so this only refuses characters a user cannot
    // have intended.
    // The refusal messages below redact through `redact_otel_url`, which applies
    // `aiperf_core::model::exchange::redact::redact_url` and additionally collapses the userinfo
    // of a slash-led authority. The shared helper alone leaves a
    // `scheme:////user:pass@host` value unredacted: its userinfo segment is
    // bounded by `/`, so a leading `//` defeats the match — the oracle's
    // redaction regex it ports has the identical gap. A diagnostic that names
    // the refused value must not carry a credential in *any* shape, so the
    // runtime redacts here rather than deferring to a CLI boundary that does not
    // redact this path.
    ensure!(
        !trimmed
            .chars()
            .any(|character| character.is_ascii_whitespace() || character.is_control()),
        "native OTLP metrics URL must not contain whitespace or control characters: {:?}",
        redact_otel_url(metrics_url)
    );
    // The authority must be non-empty. The oracle refuses a value whose
    // `urlparse` netloc is empty, but WHATWG normalization hides that case:
    // `//host:4318` becomes `http:////host:4318` and collapses to
    // `http://host:4318`, and an explicitly schemed `http:////host:4318`
    // collapses the same way. Neither is a bare `host[:port]` and the oracle
    // rejects both, so refusing keeps Rust from newly accepting an endpoint the
    // oracle rejects. The authority is the text after the scheme separator up
    // to the first `/`, `?`, or `#` — the same span `urlparse` calls netloc.
    let after_scheme = trimmed
        .split_once("://")
        .map_or(trimmed, |(_scheme, rest)| rest);
    let authority = after_scheme
        .split(['/', '?', '#'])
        .next()
        .unwrap_or_default();
    ensure!(
        !authority.is_empty(),
        "native OTLP metrics URL must name a host: {:?}",
        redact_otel_url(metrics_url)
    );
    let candidate = if trimmed.contains("://") {
        trimmed.to_owned()
    } else {
        format!("http://{trimmed}")
    };
    let mut endpoint = url::Url::parse(&candidate)
        // The echo names the unparseable input for the operator, redacted so a
        // credential-bearing URL cannot reach stderr.
        .with_context(|| {
            format!(
                "parsing native OTLP metrics URL {:?}",
                redact_otel_url(metrics_url)
            )
        })?;
    ensure!(
        matches!(endpoint.scheme(), "http" | "https"),
        "native OTLP metrics URL scheme must be http or https"
    );
    ensure!(
        endpoint.fragment().is_none(),
        "native OTLP metrics URL must not contain a fragment"
    );

    let segments: Vec<String> = endpoint
        .path_segments()
        .map(|segments| segments.map(str::to_owned).collect())
        .unwrap_or_default();
    let nonempty: Vec<&str> = segments
        .iter()
        .map(String::as_str)
        .filter(|segment| !segment.is_empty())
        .collect();
    let already_terminated = matches!(nonempty[..], [.., "v1", "metrics"]);

    if !already_terminated {
        let mut path_segments = endpoint
            .path_segments_mut()
            .map_err(|()| anyhow!("native OTLP metrics URL cannot be a base for path segments"))?;
        path_segments.pop_if_empty();
        path_segments.extend(["v1", "metrics"]);
    }

    Ok(endpoint)
}

#[allow(
    dead_code,
    reason = "documented even when the otel feature is disabled"
)]
/// Name of the environment variable backing the OTLP `max_batch_records`
/// delivery setting when it is not authored in YAML.
///
/// @env type: usize
/// @env default: const
/// @env description: Maximum queued OTLP metric records merged before an active-run export. Read only when `otel.max_batch_records` is not authored in YAML; an authored value always wins without ever reading this variable, so an invalid shadowed value is never parsed. A parse or range error names this variable, not the YAML field, when the value came from here.
const OTEL_MAX_BATCH_RECORDS_ENV: &str = "AIPERF_OTEL_MAX_BATCH_RECORDS";
/// Default maximum number of queued OTLP metric records merged before export.
pub const DEFAULT_OTEL_MAX_BATCH_RECORDS: usize = 500;
#[allow(
    dead_code,
    reason = "documented even when the otel feature is disabled"
)]
/// Name of the environment variable backing the OTLP `flush_interval_seconds`
/// delivery setting when it is not authored in YAML.
///
/// @env type: f64 seconds
/// @env default: const
/// @env description: Interval in seconds between periodic OTLP metrics flushes; accepted range is 0.1-60 seconds. Read only when `otel.flush_interval_seconds` is not authored in YAML; an authored value always wins without ever reading this variable. A parse or range error names this variable, not the YAML field, when the value came from here.
const OTEL_FLUSH_INTERVAL_SECONDS_ENV: &str = "AIPERF_OTEL_FLUSH_INTERVAL_SECONDS";
/// Default interval, in seconds, between periodic OTLP metric flushes.
pub const DEFAULT_OTEL_FLUSH_INTERVAL_SECONDS: f64 = 2.0;
#[allow(
    dead_code,
    reason = "documented even when the otel feature is disabled"
)]
/// Name of the environment variable backing the OTLP `request_timeout_seconds`
/// delivery setting when it is not authored in YAML.
///
/// @env type: f64 seconds
/// @env default: const
/// @env description: Timeout in seconds for one OTLP collector HTTP request; accepted range is 0.1-300 seconds. Read only when `otel.request_timeout_seconds` is not authored in YAML; an authored value always wins without ever reading this variable. A parse or range error names this variable, not the YAML field, when the value came from here.
const OTEL_REQUEST_TIMEOUT_SECONDS_ENV: &str = "AIPERF_OTEL_REQUEST_TIMEOUT_SECONDS";
/// Default timeout, in seconds, for one OTLP collector HTTP request.
pub const DEFAULT_OTEL_REQUEST_TIMEOUT_SECONDS: f64 = 10.0;

/// Where a resolved OTEL delivery setting's value came from: the YAML field
/// name if authored, or the environment variable name if read from the
/// environment. Named so a range or parse error reports
/// the source the user can actually inspect instead of always naming the
/// YAML field.
#[cfg(feature = "otel")]
enum OtelSettingSource {
    Field(&'static str),
    EnvVar(&'static str),
}

#[cfg(feature = "otel")]
impl OtelSettingSource {
    fn name(&self) -> &'static str {
        match self {
            Self::Field(name) | Self::EnvVar(name) => name,
        }
    }
}

/// Resolve an authored-or-environment-or-default `usize` delivery setting.
///
/// An authored value wins without ever reading `env_var`, so an invalid
/// shadowed environment value is never parsed. Returns the source
/// alongside the value so a downstream range check can name the environment
/// variable, not the YAML field, when the value came from there.
#[cfg(feature = "otel")]
fn resolve_otel_usize_setting(
    authored: Option<usize>,
    field: &'static str,
    env_var: &'static str,
    default: usize,
) -> Result<(usize, OtelSettingSource)> {
    if let Some(value) = authored {
        return Ok((value, OtelSettingSource::Field(field)));
    }
    match aiperf_core::env::read_raw(env_var)? {
        Some(raw) => raw
            .trim()
            .parse::<usize>()
            .with_context(|| format!("{env_var} must be a positive integer"))
            .map(|value| (value, OtelSettingSource::EnvVar(env_var))),
        None => Ok((default, OtelSettingSource::Field(field))),
    }
}

/// Resolve an authored-or-environment-or-default `f64` delivery setting.
///
/// An authored value wins without ever reading `env_var`, so an invalid
/// shadowed environment value is never parsed. Returns the source
/// alongside the value so a downstream range check can name the environment
/// variable, not the YAML field, when the value came from there.
#[cfg(feature = "otel")]
fn resolve_otel_f64_setting(
    authored: Option<f64>,
    field: &'static str,
    env_var: &'static str,
    default: f64,
) -> Result<(f64, OtelSettingSource)> {
    if let Some(value) = authored {
        return Ok((value, OtelSettingSource::Field(field)));
    }
    match aiperf_core::env::read_raw(env_var)? {
        Some(raw) => raw
            .trim()
            .parse::<f64>()
            .with_context(|| format!("{env_var} must be a number"))
            .map(|value| (value, OtelSettingSource::EnvVar(env_var))),
        None => Ok((default, OtelSettingSource::Field(field))),
    }
}

#[cfg(feature = "otel")]
pub fn native_otel_delivery_policy(
    spec: &aiperf_core::protocol::protocol_dto::OTelStreamingSpec,
) -> Result<aiperf_results::export::otel::stream::OtelDeliveryPolicy> {
    // Accepted ranges: flush interval 0.1-60 s, request timeout
    // 0.1-300 s. The ceiling is load-bearing — an interval longer than the run
    // would accept cleanly and then silently never flush.
    fn seconds_to_ns(source: &OtelSettingSource, seconds: f64, max_seconds: f64) -> Result<i64> {
        let field = source.name();
        ensure!(
            seconds.is_finite() && (0.1..=max_seconds).contains(&seconds),
            "{field} must be finite and between 0.1 and {max_seconds} seconds"
        );
        Ok((seconds * 1_000_000_000.0).round() as i64)
    }

    let (max_batch_records, _) = resolve_otel_usize_setting(
        spec.max_batch_records,
        "otel.max_batch_records",
        OTEL_MAX_BATCH_RECORDS_ENV,
        DEFAULT_OTEL_MAX_BATCH_RECORDS,
    )?;
    let (flush_interval_seconds, flush_source) = resolve_otel_f64_setting(
        spec.flush_interval_seconds,
        "otel.flush_interval_seconds",
        OTEL_FLUSH_INTERVAL_SECONDS_ENV,
        DEFAULT_OTEL_FLUSH_INTERVAL_SECONDS,
    )?;
    let (request_timeout_seconds, timeout_source) = resolve_otel_f64_setting(
        spec.request_timeout_seconds,
        "otel.request_timeout_seconds",
        OTEL_REQUEST_TIMEOUT_SECONDS_ENV,
        DEFAULT_OTEL_REQUEST_TIMEOUT_SECONDS,
    )?;

    aiperf_results::export::otel::stream::OtelDeliveryPolicy::new(
        max_batch_records,
        seconds_to_ns(&flush_source, flush_interval_seconds, 60.0)?,
        seconds_to_ns(&timeout_source, request_timeout_seconds, 300.0)?,
    )
}

#[cfg(any(feature = "otel", test))]
pub struct LiveEndpointConfig<'a> {
    pub endpoint_id: &'a str,
    pub urls: &'a [String],
}

#[cfg(any(feature = "otel", test))]
pub fn live_endpoint_config(endpoint: &CanonicalEndpointPlan) -> Result<LiveEndpointConfig<'_>> {
    let aiperf_workloads::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(profiles) =
        endpoint;
    let profile =
        aiperf_workloads::scheduling::endpoint_plan::default_prepared_endpoint_profile(profiles)?;
    Ok(LiveEndpointConfig {
        endpoint_id: profile.endpoint_id.as_str(),
        urls: &profile.config.urls,
    })
}

/// Resource-attribute keys aiperf's native OTLP resource identity always
/// generates. The direct-run wire boundary rejects an authored `--otel-resource-attributes`
/// key colliding with any of these before a run is ever resolved; this
/// constant is shared between that check and the defensive fallback below so
/// the two cannot drift.
#[cfg(any(feature = "otel", test))]
pub const RESERVED_OTEL_RESOURCE_ATTRIBUTE_KEYS: &[&str] = &[
    "service.name",
    "service.instance.id",
    "aiperf.benchmark.id",
    "aiperf.endpoint.type",
    "aiperf.model.name",
    "aiperf.worker_group.id",
    "aiperf.worker_group.count",
];

/// Build generated native OTLP resource identity without allowing custom overrides.
#[cfg(any(feature = "otel", test))]
pub fn native_otel_resource_attributes<'a>(
    benchmark_id: &str,
    endpoint_type: &str,
    model_names: impl IntoIterator<Item = &'a str>,
    worker_group: Option<(u32, u32)>,
    custom_attributes: &BTreeMap<String, String>,
) -> BTreeMap<String, String> {
    let mut attributes = BTreeMap::from([
        ("service.name".to_string(), "aiperf".to_string()),
        ("aiperf.benchmark.id".to_string(), benchmark_id.to_string()),
        (
            "aiperf.endpoint.type".to_string(),
            endpoint_type.to_string(),
        ),
    ]);
    // The oracle names the first configured model on the resource of a
    // multi-model run (`get_model_names()[0]`). Request-derived points still
    // carry the model each request actually used.
    if let Some(model) = model_names.into_iter().next() {
        attributes.insert("aiperf.model.name".to_string(), model.to_string());
    }
    match worker_group {
        Some((id, count)) => {
            attributes.insert(
                "service.instance.id".to_string(),
                format!("{benchmark_id}/worker-group-{id}"),
            );
            attributes.insert("aiperf.worker_group.id".to_string(), id.to_string());
            attributes.insert("aiperf.worker_group.count".to_string(), count.to_string());
        }
        None => {
            attributes.insert(
                "service.instance.id".to_string(),
                format!("{benchmark_id}/local"),
            );
        }
    }
    for (key, value) in custom_attributes {
        // Config resolution rejects a reserved-key collision before a run is
        // resolved at the direct-run boundary; this is a defensive fallback for
        // paths that build a `NativeWorkloadPlan` without going through full
        // config resolution (e.g. tests), so generated identity can never be
        // overridden even there.
        if RESERVED_OTEL_RESOURCE_ATTRIBUTE_KEYS.contains(&key.as_str()) {
            tracing::warn!(
                key = %key,
                "dropping authored OTLP resource attribute that collides with a reserved key; \
                 config resolution should have rejected this before the run started"
            );
            continue;
        }
        attributes.insert(key.clone(), value.clone());
    }
    attributes
}

/// Provider hosts matched on a DNS label boundary, ported from
/// `_PROVIDER_HOST_PATTERNS` in the Python AIPerf `genai_semconv` strategy.
///
/// The Python original searches unanchored, so `evilapi.openai.com` matches its
/// `api\.openai\.com$` pattern; requiring a label boundary here refuses that
/// lookalike while accepting every host the original meant to cover.
#[cfg(any(feature = "otel", test))]
const PROVIDER_HOSTS: &[(&str, &str)] = &[
    ("api.openai.com", "openai"),
    ("api.anthropic.com", "anthropic"),
    ("api.deepseek.com", "deepseek"),
    ("api.mistral.ai", "mistral_ai"),
    ("api.cohere.ai", "cohere"),
    ("api.cohere.com", "cohere"),
    ("api.x.ai", "x_ai"),
    ("api.groq.com", "groq"),
    ("api.perplexity.ai", "perplexity"),
    ("generativelanguage.googleapis.com", "gcp.gemini"),
];

/// Provider host suffixes whose Python patterns lead with a wildcard, matched
/// verbatim against the tail of the host.
#[cfg(any(feature = "otel", test))]
const PROVIDER_HOST_SUFFIXES: &[(&str, &str)] = &[
    ("-aiplatform.googleapis.com", "gcp.vertex_ai"),
    (".openai.azure.com", "azure.ai.openai"),
    (".services.ai.azure.com", "azure.ai.inference"),
    (".ibm.com", "ibm.watsonx.ai"),
];

/// The regional AWS Bedrock host, the one pattern with an interior wildcard.
#[cfg(any(feature = "otel", test))]
const BEDROCK_HOST_PREFIX: &str = "bedrock-runtime.";
#[cfg(any(feature = "otel", test))]
const BEDROCK_HOST_SUFFIX: &str = ".amazonaws.com";

/// The `_OTHER` fallback for an endpoint URL whose host matches no known provider.
#[cfg(any(feature = "otel", test))]
const PROVIDER_OTHER_SENTINEL: &str = "_OTHER";

/// Infer `gen_ai.provider.name` from the resolved endpoint URLs' hostnames.
///
/// Mirrors `infer_provider_name`'s host-inference path in the Python AIPerf
/// `genai_semconv` strategy; the
/// explicit `--gen-ai-provider` override path is handled by the caller.
#[cfg(any(feature = "otel", test))]
fn infer_provider_from_hostname(endpoint_urls: &[String]) -> &'static str {
    for url in endpoint_urls {
        let Some(host) = url::Url::parse(url)
            .ok()
            .and_then(|parsed| parsed.host_str().map(str::to_ascii_lowercase))
        else {
            continue;
        };
        for (name, provider) in PROVIDER_HOSTS {
            if host == *name || host.ends_with(&format!(".{name}")) {
                return provider;
            }
        }
        for (suffix, provider) in PROVIDER_HOST_SUFFIXES {
            if host.ends_with(suffix) {
                return provider;
            }
        }
        if host.starts_with(BEDROCK_HOST_PREFIX) && host.ends_with(BEDROCK_HOST_SUFFIX) {
            return "aws.bedrock";
        }
    }
    PROVIDER_OTHER_SENTINEL
}

#[cfg(any(feature = "otel", test))]
pub fn native_otel_metric_attributes(
    resource_attributes: &BTreeMap<String, String>,
    spec: &aiperf_core::protocol::protocol_dto::OTelStreamingSpec,
    endpoint_urls: &[String],
) -> BTreeMap<String, String> {
    let endpoint_type = resource_attributes
        .get("aiperf.endpoint.type")
        .map(String::as_str)
        .unwrap_or_default();
    let operation_name = match endpoint_type {
        "completions" => "text_completion",
        "embeddings" => "embeddings",
        _ => "chat",
    };
    let mut attributes = BTreeMap::from([(
        "gen_ai.operation.name".to_string(),
        operation_name.to_string(),
    )]);
    let provider = spec
        .gen_ai_provider
        .clone()
        .unwrap_or_else(|| infer_provider_from_hostname(endpoint_urls).to_string());
    attributes.insert("gen_ai.provider.name".to_string(), provider);
    attributes
}

#[cfg(test)]
mod tests;
