// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Narrow read-only projection of a finalized report, shared by all exporter plugins.

use crate::model::report::report_output::{
    ReportStats, SummarySeries, finite_guarded, summary_series,
};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use crate::model::report::accuracy_output::AccuracyAnalysis;
use crate::model::report::metric_tag::MetricTagId;
use crate::model::report::report_output::{
    BranchStats, MetricEntry, ReportError, ReportSteadyState, ReportStreamingPlane, ReportSummary,
};

/// Read-only accessors an exporter needs from a finalized report.
pub trait ReportView: std::fmt::Debug {
    /// AIPerf package version that produced the report.
    fn aiperf_version(&self) -> &str;

    /// Run-level timing, cancellation, endpoint, and server-metrics facts.
    fn run_summary(&self) -> &ReportSummary;

    /// One profiling metric entry, absent when the run produced none.
    fn metric(&self, tag: MetricTagId) -> Option<&MetricEntry>;

    /// Names of every profiling metric present, in stable report order.
    fn metric_names(&self) -> Vec<Arc<str>>;

    /// Profiling metric names in their resolved emission order. Consumers
    /// performing a stable display sort use this order to break ties, rather
    /// than the storage map's key order or a catalog's declaration order.
    fn ordered_metric_names(&self) -> Vec<Arc<str>> {
        self.metric_names()
    }

    /// Profiling metrics keyed by stable report name.
    fn metrics(&self) -> &BTreeMap<String, MetricEntry>;

    /// Warmup metrics when a warmup phase was retained.
    fn warmup_metrics(&self) -> Option<&BTreeMap<String, MetricEntry>>;

    /// AgentX's all-admitted effective latency, computed before Native masking.
    /// Absence is not permission to substitute the Native success population.
    fn agentx_effective_latency(&self) -> Option<&ReportStats> {
        None
    }

    /// The same AgentX view restricted to retained warmup records.
    fn agentx_warmup_effective_latency(&self) -> Option<&ReportStats> {
        None
    }

    /// Profiling server telemetry keyed by Prometheus family name.
    fn server_metrics(&self) -> &BTreeMap<String, MetricEntry>;

    /// Warmup server telemetry keyed by Prometheus family name.
    fn warmup_server_metrics(&self) -> &BTreeMap<String, MetricEntry>;

    /// Optional accuracy analysis.
    fn accuracy(&self) -> Option<&AccuracyAnalysis>;

    /// The accuracy grading engine and its recorded identity, when the run was accuracy-graded through the native evaluator.
    fn grader_engine(
        &self,
    ) -> Option<&crate::model::report::report_output::GraderEngineReportInfo> {
        None
    }

    /// Native per-record accuracy artifact rows, unavailable for external evaluators.
    fn accuracy_export_records(
        &self,
    ) -> Option<&[crate::model::report::accuracy_output::AccuracyExportRecord]> {
        None
    }

    /// Grouped run errors.
    fn errors(&self) -> &[ReportError];

    /// Optional closed-loop steady-state summary.
    fn steady_state(&self) -> Option<&ReportSteadyState>;

    /// Optional streaming-plane stage metrics.
    fn streaming(&self) -> Option<&ReportStreamingPlane> {
        None
    }

    /// DAG branch orchestration counters, present only on DAG-shaped runs.
    fn branch_stats(&self) -> Option<&BranchStats> {
        None
    }

    /// Exact pooled speculative-decode acceptance counts.
    fn pooled_spec_decode_acceptance_histogram(&self) -> Option<&BTreeMap<u64, u128>>;

    /// Profiling AGENTIC_REPLAY context-overflow records kept out of every metric
    /// (the skip-path side channel exported as `skipped_context_overflow_count`).
    fn skipped_context_overflow_count(&self) -> u64;

    /// The pinned reference's metric filters this report's metrics were
    /// computed under, which select the reference's metric emission order.
    /// `None` when the report does not know them; exporters then fall back to a
    /// stable stand-in order.
    fn reference_metric_filters(&self) -> Option<ReferenceMetricFilters> {
        None
    }
}

/// The pinned reference's metric filters for a run
/// (`BaseMetricsProcessor.get_filters`): a disallowed-flag mask whose bit `i`
/// is dimension `i` of `aiperf_results::metrics`'s captured reference order tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ReferenceMetricFilters(pub u16);

/// Outcome-failure code of a run that fails `--plan-fidelity-gate`.
pub const PLAN_FIDELITY_GATE_FAILED: &str = "plan_fidelity_gate_failed";

/// Outcome-failure code of a run whose profiling phase fails its AgentX
/// scenario's `minimum_profile_metric_coverage_ratio`.
pub const INSUFFICIENT_PROFILE_METRIC_COVERAGE: &str = "insufficient_profile_metric_coverage";

/// Diagnostic for a finalized report that fails the request-success guard.
#[derive(Debug, thiserror::Error)]
#[error("{code}: {message}")]
pub struct RequestOutcomeFailure {
    /// Stable terminal diagnostic code.
    pub code: &'static str,
    // Private so consumers cannot accidentally designate raw text as trusted
    // report guidance. Only this owner appends the report pointer after every
    // untrusted component has received its final redaction pass.
    message: String,
}

/// Apply `fsio::text::strip_display_controls` semantics while retaining the
/// LF/tab structure diagnostic redaction uses as field boundaries.
fn strip_failure_controls(value: &str) -> String {
    value
        .chars()
        .filter(|character| {
            matches!(character, '\n' | '\t')
                || (!character.is_control()
                    && !crate::fsio::text::is_terminal_format_character(*character))
        })
        .collect()
}

impl RequestOutcomeFailure {
    /// Construct a failure from an untrusted diagnostic, with no trusted suffix.
    pub fn new(code: &'static str, message: impl AsRef<str>) -> Self {
        // Strip display controls before secret matching so cleanup cannot
        // reassemble a credential split by an invisible character. Preserve
        // ordinary LF/tab diagnostic structure.
        let flattened = strip_failure_controls(message.as_ref());
        Self {
            code,
            message: crate::model::exchange::redact::redact_diagnostic(flattened),
        }
    }

    /// Sanitized guidance, including any structurally composed report pointer.
    ///
    /// Consumers must not scan this composed text again: a separator-free
    /// authorization/cookie span could swallow its counts, later causes, and
    /// pointer. This is not an exemption for a textual `Details:` substring.
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Whether the oracle returns before its post-run `ExporterManager` for
    /// this request tally.
    ///
    /// The guard covers both an empty profiling result list and a non-empty
    /// list with zero successes and at least one error, including policy
    /// cancellations. Native still commits its authoritative report and keeps
    /// streaming record artifacts for diagnosis; only the final summary,
    /// console, telemetry-sink exporters and readiness publication are skipped.
    pub fn skips_oracle_result_export(&self) -> bool {
        matches!(
            self.code,
            "no_requests_completed"
                | "all_requests_cancelled"
                | "all_requests_failed"
                | "all_requests_failed_or_cancelled"
        )
    }
}

/// Log a run's grouped request failures at normal verbosity.
///
/// The native report's error groups are the authoritative classified summary
/// — the same sanitized code/type/message the JSON report and jsonl carry —
/// so the run log must show them for mixed-success runs too, where no
/// all-failed guidance is ever composed. `role` names the emitting surface
/// (the native coordinator's authoritative report vs the distributed
/// controller's merged report): a local distributed run interleaves every
/// role's lines in one log file, and worker slices also emit their own
/// groups, so the field keeps the merged line identifiable. Messages are
/// already sanitized at classification; nothing is re-derived here.
pub fn log_request_error_summary(
    role: &str,
    errors: &[crate::model::report::report_output::ReportError],
) {
    for error in errors {
        // The message is provider-controlled text and the redactor keeps
        // readable line structure (LF/tab), but a log line must be one line:
        // a hostile body's line breaks would otherwise forge log entries.
        // Flatten the way the guidance bounds its causes — control bytes and
        // the terminal format set (Cf/Zl/Zp, which `is_control` misses) become
        // spaces — before the event is emitted.
        let message: String = error
            .message
            .chars()
            .map(|ch| {
                if ch.is_control() || crate::fsio::text::is_terminal_format_character(ch) {
                    ' '
                } else {
                    ch
                }
            })
            .collect();
        tracing::warn!(
            // Every producer of `ReportError.message` sanitises it at
            // construction, so a second redaction pass here would only
            // re-derive it — and it is not idempotent across a flattened
            // header list, where it swallows the later causes.
            // `tracing` stringifies the field identifier, so this must stay a
            // literal; `oracle_log::ALREADY_REDACTED_FIELD` carries the same
            // spelling for the formatter.
            already_redacted = true,
            role,
            code = error
                .code
                .map(u64::from)
                .map_or_else(|| "N/A".to_owned(), |code| code.to_string()),
            error_type = %error.error_type,
            count = error.count,
            error_message = %message,
            "request error group"
        );
    }
}

/// The profiling success and error request counts (the `request_count` and
/// `error_request_count` totals). An absent or unreadable counter contributes
/// zero, but never erases the report's structured failure groups.
pub fn request_record_counts(report: &dyn ReportView) -> (u64, u64) {
    let read = |name| counter_total(report, name).unwrap_or(0.0).max(0.0) as u64;
    let (grouped_failures, cancellations) = grouped_request_error_counts(report);
    let grouped_errors = grouped_failures.saturating_add(cancellations);
    (
        read("request_count"),
        read("error_request_count").max(grouped_errors),
    )
}

/// Whether a structured group describes a failed or cancelled inference
/// request rather than a run-level diagnostic. Request error types are
/// producer-controlled, so the known run diagnostics are excluded by name.
fn is_request_error_group(error: &ReportError) -> bool {
    !matches!(
        error.error_type.as_str(),
        "ProfileMetricCoverageValidationError" | "request_checkpoint_incomplete"
    )
}

/// Non-cancellation failures and policy cancellations in the structured groups.
/// Saturating addition keeps a degraded peer report from wrapping its tally.
fn grouped_request_error_counts(report: &dyn ReportView) -> (u64, u64) {
    report
        .errors()
        .iter()
        .filter(|error| is_request_error_group(error))
        .fold((0_u64, 0_u64), |mut totals, error| {
            let count = error.count as u64;
            if error.error_type == "RequestCancellationError" {
                totals.1 = totals.1.saturating_add(count);
            } else {
                totals.0 = totals.0.saturating_add(count);
            }
            totals
        })
}

/// Read one report counter's total from its summary series.
///
/// `report_inference_series` (`aiperf_results::metrics`) always emits the
/// unlabeled aggregate as one series among possibly several per-model/
/// per-endpoint *breakdowns of that same total* — summing every series
/// unconditionally therefore double-counts (verified: an all-cancelled run
/// reported `error_request_count` series `[{labels: None, total: 20.0},
/// {labels: {"model": ...}, total: 20.0}]`, both describing the same 20
/// requests, which a naive per-series sum turned into 40). `summary_series`
/// (`crate::model::report`) is the shared selection rule the exporters already use
/// for exactly this: the sole series, or the unique unlabeled aggregate.
///
/// A non-finite total, or a series set with no unambiguous aggregate to
/// select, makes the counter unreadable rather than silently dropping its
/// contribution. The caller supplies its own absent/degraded policy; structured
/// error groups remain independent evidence of requests.
fn counter_total(report: &dyn ReportView, name: &str) -> Option<f64> {
    let entry = report.metrics().get(name)?;
    let series = match summary_series(&entry.series) {
        SummarySeries::Selected(series) => series,
        SummarySeries::Empty | SummarySeries::NoAggregate | SummarySeries::Ambiguous => {
            return None;
        }
    };
    match &series.stats {
        ReportStats::Counter(counter) => finite_guarded(counter.total),
        ReportStats::Scalar(scalar) => finite_guarded(scalar.value),
        _ => None,
    }
}

/// Classify a completed run's request tally against the zero-success guard.
///
/// Metric-coverage validation errors take precedence, even when requests succeeded.
/// Otherwise `None` means the run recorded a success or deliberately admitted zero
/// traces (for example, a fully verified replay resume). A failure carries a stable
/// diagnostic code plus a human-readable message, because "zero successes" is not
/// one shape: no
/// requests were ever recorded (`code = "no_requests_completed"` — e.g. a
/// duration-bounded phase whose deadline elapsed before any request
/// completed; the phase runner cancels every in-flight request without
/// recording it, so this is distinct from the cancellation case below),
/// every recorded outcome was a policy cancellation
/// (`"all_requests_cancelled"`), a mix of cancellations and other failures
/// (`"all_requests_failed_or_cancelled"`), or every recorded outcome failed
/// for a reason other than policy cancellation (`"all_requests_failed"`).
///
/// Native diagnostic divergence, not Python parity: at the pinned oracle @ 62510dc2b2,
/// the oracle has one zero-success tally guard:
/// `successful_request_count == 0 && error_request_count > 0`, with the
/// all-failed message for every error type, including policy cancellation.
/// Its preceding no-results guard is separate. The native guard deliberately
/// retains four diagnostic codes and richer mixed-failure guidance; native
/// cancellation disposition and distributed deferral also consume these codes.
/// Do not infer oracle equivalence
/// from a shared nonzero exit status.
pub fn classify_request_outcome(
    report: &dyn ReportView,
    report_path: &Path,
) -> Option<RequestOutcomeFailure> {
    if let Some(error) = report
        .errors()
        .iter()
        .find(|error| error.error_type == "ProfileMetricCoverageValidationError")
    {
        return Some(RequestOutcomeFailure::new(
            "profile_metric_coverage_validation_failed",
            &error.message,
        ));
    }
    let successes = counter_total(report, "request_count").unwrap_or(0.0);
    if successes >= 1.0 {
        return None;
    }
    // A run that admitted zero traces by design (a replay resume whose
    // checkpoint already verified every recorded trial) is complete, not
    // a zero-success failure.
    if report.run_summary().admitted_zero_traces {
        return None;
    }
    let (grouped_failures, cancellations) = grouped_request_error_counts(report);
    let total_errors = counter_total(report, "error_request_count")
        .unwrap_or(0.0)
        .max(0.0) as u64;
    // Structured groups remain evidence of failure even when the aggregate
    // counter is absent, ambiguous, or non-finite. Never turn such failures
    // into a pure cancellation by subtracting from an unreadable counter.
    let errors = total_errors
        .saturating_sub(cancellations)
        .max(grouped_failures);

    let (code, message) = match (errors, cancellations) {
        (0, 0) => (
            "no_requests_completed",
            "No inference requests completed before the run ended. A \
             duration-bounded phase may have elapsed before any request \
             finished, or a required component may have failed before any \
             record could be collected — see prior log output and the \
             persisted report for the run's configuration."
                .to_owned(),
        ),
        (0, cancelled) => (
            "all_requests_cancelled",
            format!(
                "All {cancelled} inference request(s) were cancelled before \
                 completing. No successful responses were collected — check the \
                 configured cancellation policy and phase duration/schedule."
            ),
        ),
        (failed, 0) => (
            "all_requests_failed",
            format!(
                "All {failed} inference request(s) failed. No successful \
                 responses were collected — check the server URL, endpoint \
                 path, and response format. See prior log output for \
                 per-request error details."
            ),
        ),
        (failed, cancelled) => (
            "all_requests_failed_or_cancelled",
            format!(
                "No inference requests succeeded: {failed} request(s) failed and \
                 {cancelled} request(s) were cancelled before completing."
            ),
        ),
    };
    // Pure all-failed primary guidance is the oracle's controller reason.
    // Per-request structured causes remain in the persisted report; do not
    // append native cause vocabulary to this externally visible primary field.
    let message = if errors > 0 && cancellations > 0 {
        format!("{message} {}", failure_detail_guidance(report, report_path))
    } else {
        message
    };
    Some(RequestOutcomeFailure { code, message })
}

/// Bound inline evidence while keeping the committed native report discoverable.
/// Use the report's structured groups, never reconstruct details from anyhow
/// text. Each cause is sanitized before the trusted counts, later causes, and
/// the absolute report pointer are appended, and terminal
/// producers never rescan the composed text.
fn failure_detail_guidance(report: &dyn ReportView, report_path: &Path) -> String {
    fn bounded(value: &str, limit: usize) -> String {
        let normalized = strip_failure_controls(value);
        let redacted = crate::model::exchange::redact::redact_error_detail(&normalized);
        let mut chars = redacted.chars().map(|ch| {
            if ch.is_control() || crate::fsio::text::is_terminal_format_character(ch) {
                ' '
            } else {
                ch
            }
        });
        let mut text: String = chars.by_ref().take(limit).collect();
        if chars.next().is_some() {
            text.push_str("...");
        }
        text
    }
    let mut groups: Vec<_> = report
        .errors()
        .iter()
        .filter(|error| error.error_type != "RequestCancellationError")
        .collect();
    groups.sort_by(|left, right| {
        right
            .count
            .cmp(&left.count)
            .then_with(|| left.code.cmp(&right.code))
            .then_with(|| left.error_type.cmp(&right.error_type))
            .then_with(|| left.message.cmp(&right.message))
    });
    let causes: Vec<_> = groups
        .into_iter()
        .take(3)
        .map(|error| {
            let code = error
                .code
                .map(|code| format!(" [code {code}]"))
                .unwrap_or_default();
            format!(
                "{}{code}: {} ({} request(s))",
                bounded(&error.error_type, 80),
                bounded(&error.message, 240),
                error.count
            )
        })
        .collect();
    let causes = if causes.is_empty() {
        "No structured transport detail was available.".to_owned()
    } else {
        format!("Top cause(s): {}.", causes.join("; "))
    };
    match std::path::absolute(report_path).map(sanitized_report_pointer) {
        Ok(pointer) => format!("{causes} Details: {pointer}"),
        Err(_) => format!(
            "{causes} Details artifact path could not be resolved; see the configured artifact directory."
        ),
    }
}

/// Sanitize the artifact pointer independently, before it is composed into the
/// guidance.
///
/// The pointer names this run's own report, but the artifact directory is
/// caller-authored and its validation rejects only empty paths — a directory
/// spelling can itself carry credential-shaped substrings (`api_key=…`) or
/// control bytes. Terminal producers never rescan the composed text, so the
/// pointer must not be the one composed component that bypasses the shared
/// sanitizer. Locatability, not byte fidelity of the user's spelling, is the
/// contract: strip control characters and the terminal format set (Cf/Zl/Zp)
/// outright and run the shared error-detail redaction (credential shapes, URL
/// queries) over what remains.
fn sanitized_report_pointer(path: std::path::PathBuf) -> String {
    let text = path.display().to_string();
    let stripped = crate::fsio::text::strip_display_controls(&text);
    // The diagnostic projection, not the stricter error-detail one: paths are
    // not URLs — Windows' canonical long-path form (`\\?\C:\...`), UNC
    // prefixes (`\\?\UNC\server\share\...`), and ordinary `#`/`?` bytes
    // must all survive, while the credential shapes (`api_key=`, `password=`,
    // `token=`, `Authorization:`, `Cookie:`) are still redacted by the shared
    // secret-field pass both projections run.
    crate::model::exchange::redact::redact_diagnostic(&stripped)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pointer sanitizer must keep real path shapes intact — a Windows
    /// canonical long path, a UNC prefix, and ordinary `#`/`?` bytes are all
    /// paths, not URL queries — while still redacting credential shapes and
    /// stripping control bytes from the caller-authored directory spelling.
    #[test]
    fn sanitized_report_pointer_keeps_path_shapes_and_redacts_credentials() {
        for (path, expected) in [
            ("\\\\?\\C:\\Users\\me\\runs\\art\\aiperf-v2.json", None),
            ("\\\\?\\UNC\\server\\share\\art\\aiperf-v2.json", None),
            ("/home/me/runs/run#1/aiperf-v2.json", None),
            ("/home/me/runs/run?1/aiperf-v2.json", None),
            (
                "/tmp/runs/api_key=TEST_ONLY_SECRET/aiperf-v2.json",
                Some("/tmp/runs/api_key="),
            ),
            (
                "/tmp/runs/password=hunter2/aiperf-v2.json",
                Some("/tmp/runs/password="),
            ),
            (
                "/tmp/runs/token=abc123xyz/aiperf-v2.json",
                Some("/tmp/runs/token="),
            ),
        ] {
            let sanitized = sanitized_report_pointer(std::path::PathBuf::from(path));
            match expected {
                None => assert_eq!(sanitized, path, "path shape must survive verbatim"),
                Some(prefix) => {
                    assert!(
                        sanitized.starts_with(prefix),
                        "credential value must be redacted: {sanitized}"
                    );
                    assert!(
                        !sanitized.contains("TEST_ONLY_SECRET")
                            && !sanitized.contains("hunter2")
                            && !sanitized.contains("abc123xyz"),
                        "credential leaked through the pointer: {sanitized}"
                    );
                }
            }
        }
        let sanitized = sanitized_report_pointer(std::path::PathBuf::from(
            "/tmp/run\u{1}con\u{7}trol\u{202e}\u{2028}/aiperf-v2.json",
        ));
        assert_eq!(sanitized, "/tmp/runcontrol/aiperf-v2.json");
        assert!(
            !sanitized
                .chars()
                .any(|ch| ch.is_control() || crate::fsio::text::is_terminal_format_character(ch)),
            "control and format bytes must not survive the pointer: {sanitized}"
        );
    }

    #[test]
    fn new_failure_guidance_strips_display_controls_before_secret_matching() {
        const FAKE_CANARY: &str = "FAKE_FAILURE_GUIDANCE_CANARY";
        let failure = RequestOutcomeFailure::new(
            "all_requests_failed",
            format!("next\u{2028}line\u{2029}\nkeep-tab\tand-text\napi_\u{202e}key={FAKE_CANARY}"),
        );

        assert!(!failure.message().contains(FAKE_CANARY));
        assert!(
            !failure
                .message()
                .chars()
                .any(crate::fsio::text::is_terminal_format_character),
            "Cf/Zl/Zp must not survive new failure guidance: {:?}",
            failure.message()
        );
        assert!(failure.message().contains("nextline"));
        assert!(failure.message().contains("keep-tab\tand-text"));

        for (label, control) in [
            ("BEL", '\u{7}'),
            ("ESC", '\u{1b}'),
            ("CR", '\r'),
            ("DEL", '\u{7f}'),
            ("NUL", '\u{0}'),
            ("C1", '\u{85}'),
        ] {
            let failure = RequestOutcomeFailure::new(
                "all_requests_failed",
                format!("api_{control}key={FAKE_CANARY}"),
            );
            assert!(
                !failure.message().contains(FAKE_CANARY),
                "{label} split the key and leaked the fake canary: {:?}",
                failure.message()
            );
            assert!(
                failure.message().chars().all(|character| {
                    matches!(character, '\n' | '\t')
                        || (!character.is_control()
                            && !crate::fsio::text::is_terminal_format_character(character))
                }),
                "{label} survived new failure guidance: {:?}",
                failure.message()
            );
        }
    }

    #[test]
    fn mixed_failure_detail_guidance_normalizes_controls_before_redaction() {
        const FAKE_CANARY: &str = "FAKE_DETAIL_GUIDANCE_CANARY";
        for (label, control) in [
            ("BEL", '\u{7}'),
            ("ESC", '\u{1b}'),
            ("CR", '\r'),
            ("DEL", '\u{7f}'),
            ("NUL", '\u{0}'),
            ("C1", '\u{85}'),
            ("Cf", '\u{202e}'),
            ("Zl", '\u{2028}'),
            ("Zp", '\u{2029}'),
        ] {
            let mut report = crate::model::metrics::NativeReport::new(
                &crate::model::metrics::AccumulatorSummary::new(),
                None,
            );
            report.errors = vec![
                ReportError {
                    projection_parts: Vec::new(),
                    code: None,
                    error_type: "ConnectionError".to_owned(),
                    message: format!("api_{control}key={FAKE_CANARY}"),
                    cause: None,
                    cause_chain: None,
                    count: 1,
                },
                ReportError {
                    projection_parts: Vec::new(),
                    code: Some(499),
                    error_type: "RequestCancellationError".to_owned(),
                    message: "cancelled by policy".to_owned(),
                    cause: None,
                    cause_chain: None,
                    count: 1,
                },
            ];
            let failure = classify_request_outcome(&report, Path::new("aiperf-v2.json"))
                .expect("one failure and one cancellation require detailed guidance");
            assert!(
                !failure.message().contains(FAKE_CANARY),
                "{label} leaked through direct failure guidance: {:?}",
                failure.message()
            );
            assert!(failure.message().contains("1 request(s) failed"));
            assert!(failure.message().contains("1 request(s) were cancelled"));
            assert!(failure.message().contains("Details:"));
        }
    }
}
