// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed, deterministic native-v2 report construction.
//!
//! This module is IO-free. It translates an accumulator summary into the
//! metrics-first, type-specific-series representation; application-layer
//! exporters decide where to write it.

pub(crate) use crate::model::report::report_output::BranchStats;
pub(crate) use crate::model::report::report_output::EvaluatorReportInfo;
pub(crate) use crate::model::report::report_output::MetricEntry;
pub(crate) use crate::model::report::report_output::MetricSeries;
pub(crate) use crate::model::report::report_output::NATIVE_REPORT_SCHEMA_VERSION;
pub(crate) use crate::model::report::report_output::ReportCounterStats;
pub(crate) use crate::model::report::report_output::ReportDiagnostic;
pub(crate) use crate::model::report::report_output::ReportDistributionStats;
pub(crate) use crate::model::report::report_output::ReportError;
pub(crate) use crate::model::report::report_output::ReportHistogramStats;
pub(crate) use crate::model::report::report_output::ReportMetadataError;
pub(crate) use crate::model::report::report_output::ReportPairRunFacts;
pub(crate) use crate::model::report::report_output::ReportRatioStats;
pub(crate) use crate::model::report::report_output::ReportRun;
pub(crate) use crate::model::report::report_output::ReportRunInfo;
pub(crate) use crate::model::report::report_output::ReportRunMetadata;
pub(crate) use crate::model::report::report_output::ReportScalarStats;
pub(crate) use crate::model::report::report_output::ReportStats;
pub(crate) use crate::model::report::report_output::ReportSteadyState;
pub(crate) use crate::model::report::report_output::ReportStreamingPlane;
pub(crate) use crate::model::report::report_output::ReportSummary;
pub(crate) use crate::model::report::report_output::ReportTimeslice;
pub(crate) use crate::model::report::report_output::ReportValue;

use crate::model::metrics::capabilities::{MetricSource, Producer};
use crate::model::metrics::catalog::{
    AggregationKind, MetricConsoleGroup, MetricFlags, MetricType, spec_for,
};
use crate::model::metrics::steady_state::SteadyStateOutcome;
use crate::model::metrics::{
    AccumulatorSummary, AccuracyAnalysis, AccuracyRecord, MetricResult, MetricResultData,
    MetricValue, SidecarMetric, SidecarStats,
};
use crate::model::report::metric_tag::MetricTagId;
use crate::model::report::report_view::ReferenceMetricFilters;
use serde::Deserialize as DeriveDeserialize;
use serde::Serialize as DeriveSerialize;
use std::collections::BTreeMap;
use std::sync::Arc;

/// Builds a report-shaped steady-state block from a detector outcome.
pub fn report_steady_state_from_outcome(outcome: &SteadyStateOutcome) -> ReportSteadyState {
    ReportSteadyState {
        window_start_ns: outcome.window.start_ns,
        window_end_ns: outcome.window.end_ns,
        duration_s: outcome.window.duration_ns() as f64 / 1e9,
        threshold_concurrency: outcome.window.threshold,
        peak_concurrency: outcome.window.peak_concurrency,
        short_window: outcome.short_window,
        warning: outcome.warning(),
        metrics: build_metric_map(&outcome.summary),
    }
}

/// Content-server media-fetch drain accounting, retained alongside the
/// media-fetch distributions. Observed totals only — no samples or timings
/// are synthesized for the report.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, DeriveSerialize, DeriveDeserialize)]
pub struct MediaFetchCounters {
    /// Fetches successfully joined to a request, complete or not.
    pub total_fetches: u64,
    /// Joined fetches that reached their terminal end and feed the
    /// distributions. Required: an absent value is unknown, not 0.
    pub completed_fetches: u64,
    /// Joined fetches aborted or truncated before completion. Excluded from the
    /// completed-fetch distributions. Required for the same reason.
    pub incomplete_fetches: u64,
    /// Records excluded because they carried no parseable tag.
    pub unmatched: u64,
    /// Fetches whose negative `time_to_media_fetch` was clamped to 0.
    pub negative_ttmf: u64,
}

/// Runtime facts supplied to a [`Reporter`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RunOutcome {
    /// Run identity.
    pub run: ReportRunInfo,
    /// Summary metadata; missing timestamps/duration are filled from metrics.
    pub summary: ReportSummary,
    /// Optional warmup accumulator output.
    pub warmup: Option<AccumulatorSummary>,
    /// Profiling inference-server Prometheus series, kept outside request metrics.
    pub server_metrics: BTreeMap<String, SidecarMetric>,
    /// Warmup inference-server Prometheus series.
    pub warmup_server_metrics: BTreeMap<String, SidecarMetric>,
    /// Content-server media-fetch distributions (time_to_media_fetch, serving
    /// latency, bytes, count), keyed by metric name. Empty unless a content
    /// server served tagged media.
    pub media_metrics: BTreeMap<String, SidecarMetric>,
    /// Content-server media-fetch drain accounting. Present when the media
    /// sidecar wiring ran and its drain completed (even with zero fetches).
    /// Drain failure prevents report commit rather than substituting zero.
    pub media_counters: Option<MediaFetchCounters>,
    /// Optional accuracy/analyzer output.
    pub accuracy: Option<AccuracyAnalysis>,
    /// Full per-request grading records in deterministic workload order.
    pub accuracy_records: Vec<AccuracyRecord>,
    /// Exact external evaluator identity for accuracy runs.
    pub evaluator: Option<EvaluatorReportInfo>,
    /// Grouped run errors.
    pub errors: Vec<ReportError>,
    /// Closed-loop steady-state summary. Present only when steady-state
    /// windowing is enabled and a concurrency target is configured.
    pub steady_state: Option<SteadyStateOutcome>,
    /// Streaming-plane stage metrics. Absent unless the run used the streaming
    /// plane.
    pub streaming: Option<ReportStreamingPlane>,
    /// DAG branch orchestration counters. Present only on DAG-shaped
    /// (dag_jsonl) profiling runs; absent elsewhere, matching the oracle's
    /// profiling-only `branch_stats` attachment.
    pub branch_stats: Option<BranchStats>,
}

/// Borrowed inputs for one IO-free native-v2 report build.
#[derive(Debug, Clone, Copy)]
pub struct NativeReportInput<'a> {
    /// Profiling accumulator summary.
    pub metrics: &'a AccumulatorSummary,
    /// Runtime facts and additive mode-specific outcomes.
    pub outcome: &'a RunOutcome,
}

/// Summary-to-report extension seam.
pub trait Reporter {
    /// Typed report produced by this reporter.
    type Output;

    /// Builds a report without performing IO.
    fn report(&self, input: NativeReportInput<'_>) -> Self::Output;
}

/// Native-v2 metrics-first reporter.
#[derive(Debug, Clone, Copy, Default)]
pub struct NativeReporter;

impl Reporter for NativeReporter {
    type Output = NativeReport;

    fn report(&self, input: NativeReportInput<'_>) -> Self::Output {
        let NativeReportInput { metrics, outcome } = input;
        let mut run_summary = outcome.summary.clone();
        // Persisted URLs are the serialization boundary for credentials: the
        // pipeline keeps raw endpoint URLs for dispatch and series identity,
        // but the committed report never persists query or userinfo
        // credentials. `redact_url` rewrites only credential parts,
        // so already-clean URLs pass through unchanged.
        for url in run_summary
            .endpoints_configured
            .iter_mut()
            .chain(run_summary.endpoints_successful.iter_mut())
        {
            *url = crate::model::exchange::redact::redact_url(url);
        }
        // Successful records date the run; with none (every request errored or
        // was cancelled) Python still emits both times, so fall back to the span
        // of every ingested record in the summarized context.
        let record_span = metrics.record_span_ns();
        if run_summary.start_time.is_none() {
            run_summary.start_time = metrics
                .finite_value(MetricTagId::MinRequestTimestamp)
                .map(|value| value as i64)
                .or(record_span.map(|(start, _)| start));
        }
        if run_summary.end_time.is_none() {
            run_summary.end_time = metrics
                .finite_value(MetricTagId::MaxResponseTimestamp)
                .map(|value| value as i64)
                .or(record_span.map(|(_, end)| end));
        }
        if run_summary.duration_s.is_none() {
            run_summary.duration_s = metrics.finite_value(MetricTagId::BenchmarkDuration);
        }
        NativeReport {
            schema_version: NATIVE_REPORT_SCHEMA_VERSION,
            aiperf_version: env!("CARGO_PKG_VERSION").to_string(),
            run: ReportRun::unfinalized(outcome.run.clone()),
            summary: run_summary,
            metrics: build_profiling_metric_map(metrics),
            pooled_spec_decode_acceptance_histogram: metrics
                .pooled_spec_decode_acceptance_histogram()
                .cloned(),
            profile_metric_coverage: Vec::new(),
            phase_records: None,
            skipped_context_overflow_count: metrics.skipped_context_overflow_count(),
            warmup_metrics: outcome.warmup.as_ref().map(build_warmup_metric_map),
            server_metrics: build_sidecar_map(&outcome.server_metrics),
            warmup_server_metrics: build_sidecar_map(&outcome.warmup_server_metrics),
            media_metrics: build_sidecar_map(&outcome.media_metrics),
            media_counters: outcome.media_counters,
            accuracy: outcome.accuracy.clone(),
            accuracy_records: outcome.accuracy_records.clone(),
            accuracy_export_records: None,
            evaluator: outcome.evaluator.clone(),
            errors: outcome.errors.clone(),
            steady_state: outcome
                .steady_state
                .as_ref()
                .map(report_steady_state_from_outcome),
            streaming: outcome.streaming.clone(),
            branch_stats: outcome.branch_stats,
            // Every result path's absences, not just the aggregate's: a
            // per-series or per-slice derivation that failed is named here with
            // the scope that failed it.
            diagnostics: metrics
                .all_diagnostics()
                .into_iter()
                .map(|diagnostic| ReportDiagnostic {
                    metric: diagnostic.metric.to_string(),
                    reason: diagnostic.reason.to_string(),
                    scope: diagnostic.scope.as_str().map(str::to_string),
                })
                .collect(),
            reference_metric_filters: metrics.reference_metric_filters(),
            agentx_effective_latency: metrics
                .agentx_effective_latency()
                .and_then(MetricResult::distribution)
                .map(|stats| ReportStats::Distribution(report_distribution(stats, false))),
            agentx_warmup_effective_latency: outcome.warmup.as_ref().and_then(|metrics| {
                metrics
                    .agentx_effective_latency()
                    .and_then(MetricResult::distribution)
                    .map(|stats| ReportStats::Distribution(report_distribution(stats, false)))
            }),
        }
    }
}

/// Typed results for one concrete named phase.
///
/// The native report retains metric maps and grouped errors; API projections
/// lower those facts to their own list and error-summary shapes without reading
/// the phase's exported artifacts back from disk.
#[derive(Debug, Clone, PartialEq, DeriveSerialize)]
pub struct PhaseProfileResults {
    /// Absolute authored phase position.
    pub phase_index: Option<usize>,
    /// Position among profiling phases; `None` for warmup.
    pub profiling_index: Option<usize>,
    /// Authored phase name.
    pub phase_name: String,
    /// `warmup` or `profiling`.
    pub phase_kind: String,
    /// Phase-scoped metrics keyed by stable name.
    pub records: BTreeMap<String, MetricEntry>,
    /// Wall-clock phase start.
    pub start_ns: Option<i64>,
    /// Wall-clock final request end.
    pub end_ns: Option<i64>,
    /// Baseline START publish time when separately observed.
    pub baseline_start_ns: Option<i64>,
    /// Baseline END publish time when separately observed.
    pub baseline_end_ns: Option<i64>,
    /// Whether this phase was cancelled.
    pub was_cancelled: bool,
    /// Successful records in this phase.
    pub successful_request_count: u64,
    /// Errored records in this phase.
    pub error_request_count: u64,
    /// Grouped inference errors scoped to this phase.
    pub error_summary: Vec<ReportError>,
    /// Canonical phase GPU telemetry data, when present.
    pub telemetry_results: Option<serde_json::Value>,
    /// Canonical phase server-metrics data, when present.
    pub server_metrics_results: Option<serde_json::Value>,
    /// Non-fatal GPU telemetry warnings.
    pub telemetry_warnings: Vec<String>,
    /// Non-fatal server-metrics warnings.
    pub server_metrics_warnings: Vec<String>,
    /// Phase-scoped DAG branch counters.
    pub branch_stats: Option<BranchStats>,
}

/// Native version-2 unified report shape.
#[derive(Debug, Clone, PartialEq, DeriveSerialize)]
pub struct NativeReport {
    /// Native report schema version.
    pub schema_version: &'static str,
    /// AIPerf package version.
    pub aiperf_version: String,
    /// Run identity.
    pub run: ReportRun,
    /// Run-level summary metadata.
    pub summary: ReportSummary,
    /// Profiling metrics keyed by stable name.
    pub metrics: BTreeMap<String, MetricEntry>,
    /// Exact accepted-draft bucket counts pooled across the selected profiling phase.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pooled_spec_decode_acceptance_histogram: Option<BTreeMap<u64, u128>>,
    /// Per-profiling-phase latency-signal coverage against a scenario's
    /// `minimum_profile_metric_coverage_ratio` (Python `ProfileResults.metric_duration_coverage`).
    /// Empty when no scenario coverage check applies.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub profile_metric_coverage: Vec<crate::model::metrics::window::ProfileMetricDurationCoverage>,
    /// Concrete per-phase results, present only for a multi-phase run.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub phase_records: Option<Vec<PhaseProfileResults>>,
    /// Profiling skip-path context-overflow records (see
    /// [`crate::model::metrics::RecordIngest::context_overflow_skip`]).
    #[serde(
        skip_serializing_if = "crate::model::metrics::accumulator::is_zero",
        default
    )]
    pub skipped_context_overflow_count: u64,
    /// Warmup metrics using the same representation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warmup_metrics: Option<BTreeMap<String, MetricEntry>>,
    /// Profiling server telemetry keyed by original Prometheus family name.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub server_metrics: BTreeMap<String, MetricEntry>,
    /// Warmup server telemetry keyed by original Prometheus family name.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub warmup_server_metrics: BTreeMap<String, MetricEntry>,
    /// Content-server media-fetch metrics keyed by metric name.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub media_metrics: BTreeMap<String, MetricEntry>,
    /// Content-server media-fetch drain accounting. Absent unless the media
    /// sidecar wiring ran.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub media_counters: Option<MediaFetchCounters>,
    /// Optional accuracy analysis.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub accuracy: Option<AccuracyAnalysis>,
    /// Full per-request grading records. Empty outside accuracy mode.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub accuracy_records: Vec<AccuracyRecord>,
    /// Native-only artifact rows kept outside the native-v2 serialized report.
    #[serde(skip)]
    pub accuracy_export_records:
        Option<Vec<crate::model::report::accuracy_output::AccuracyExportRecord>>,
    /// Exact canonical evaluator identity. Absent outside accuracy mode.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evaluator: Option<EvaluatorReportInfo>,
    /// Grouped run errors.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub errors: Vec<ReportError>,
    /// Closed-loop steady-state summary. Absent unless steady-state windowing is
    /// enabled and a concurrency target is configured.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steady_state: Option<ReportSteadyState>,
    /// Streaming-plane stage metrics. Absent for non-streaming runs, so the
    /// serialized shape is identical whether or not the feature is compiled.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub streaming: Option<ReportStreamingPlane>,
    /// DAG branch orchestration counters. Absent for non-DAG runs, matching
    /// the oracle's `exclude_none` export.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub branch_stats: Option<BranchStats>,
    /// Derived metrics that could not be computed and why.
    /// Absent when all derivations succeeded, which is the steady state of most runs.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub diagnostics: Vec<ReportDiagnostic>,
    /// The pinned reference's metric filters the profiling metrics were
    /// computed under; selects the reference's metric emission order in
    /// exports. Runtime-only, outside the native-v2 serialized report.
    #[serde(skip)]
    pub reference_metric_filters: Option<ReferenceMetricFilters>,
    /// AgentX's all-admitted profiling distribution; not a native-v2 metric.
    #[serde(skip)]
    pub agentx_effective_latency: Option<ReportStats>,
    /// AgentX's all-admitted warmup distribution; not a native-v2 metric.
    #[serde(skip)]
    pub agentx_warmup_effective_latency: Option<ReportStats>,
}

impl NativeReport {
    /// Builds a native report from metrics and optional accuracy analysis.
    pub fn new(metrics: &AccumulatorSummary, accuracy: Option<AccuracyAnalysis>) -> Self {
        NativeReporter.report(NativeReportInput {
            metrics,
            outcome: &RunOutcome {
                accuracy,
                ..RunOutcome::default()
            },
        })
    }

    /// Builds a native report with explicit run metadata.
    pub fn from_outcome(metrics: &AccumulatorSummary, outcome: &RunOutcome) -> Self {
        Self::from_input(NativeReportInput { metrics, outcome })
    }

    /// Builds a native report from profiling metrics and runtime facts.
    pub fn from_input(input: NativeReportInput<'_>) -> Self {
        NativeReporter.report(input)
    }

    /// Stamp coordinator-owned run metadata and pair-owned typed facts exactly
    /// once before the sole native-v2 serialization.
    ///
    /// This operates on the report model, never on serialized JSON. A second
    /// call is rejected so no downstream exporter can replace the executable
    /// identity or reinterpret pair facts after coordinator finalization.
    pub fn finalize_run(
        mut self,
        run_metadata: ReportRunMetadata,
        facts: ReportPairRunFacts,
    ) -> Result<Self, ReportMetadataError> {
        self.run.finalize(run_metadata, facts)?;
        Ok(self)
    }

    /// Redact exact known secret values from every endpoint URL the report
    /// persists.
    ///
    /// Report construction applies only structural URL redaction (query and
    /// userinfo credentials). A credential restored into the endpoint path
    /// from a secret slot is invisible to that pass, so the writer applies the
    /// restored inventory with the same `SecretValues::redact_url` the
    /// exported endpoint config copies use. Summary metadata keys and series
    /// URLs go through the same function so they stay string-equal. An empty
    /// inventory is a no-op.
    ///
    /// Series are rewritten in place, not merged: their distribution stats
    /// cannot be recombined. When two endpoints differ only by a secret span,
    /// a metric can carry two series with the same `endpoint_url` and labels.
    /// A series list sorted by `endpoint_url` before redaction is stably
    /// re-sorted afterwards, so the aggregate series stays first and the
    /// collapsed series sit next to each other.
    pub fn redact_secret_values(&mut self, secrets: &crate::model::exchange::redact::SecretValues) {
        if secrets.is_empty() {
            return;
        }
        self.summary.redact_secret_values(secrets);
        for phase in self.phase_records.iter_mut().flatten() {
            for document in phase
                .telemetry_results
                .iter_mut()
                .chain(phase.server_metrics_results.iter_mut())
            {
                redact_rendered_endpoint_json(document, secrets);
            }
        }
        let maps = [
            &mut self.metrics,
            &mut self.server_metrics,
            &mut self.warmup_server_metrics,
            &mut self.media_metrics,
        ]
        .into_iter()
        .chain(self.warmup_metrics.as_mut())
        .chain(
            self.phase_records
                .iter_mut()
                .flatten()
                .map(|phase| &mut phase.records),
        );
        for entry in maps.flat_map(|map| map.values_mut()) {
            let sorted_by_url = entry
                .series
                .is_sorted_by(|left, right| left.endpoint_url <= right.endpoint_url);
            for series in &mut entry.series {
                if let Some(url) = series.endpoint_url.as_mut() {
                    *url = secrets.redact_url(url);
                }
            }
            if sorted_by_url {
                entry
                    .series
                    .sort_by(|left, right| left.endpoint_url.cmp(&right.endpoint_url));
            }
        }
    }
}

/// Redact a pre-rendered phase observability document (GPU telemetry or
/// server metrics) carrying endpoint URLs as values and as object keys.
///
/// URL-shaped strings go through `SecretValues::redact_url`, matching the
/// series and summary spelling. Other strings, such as the scheme-less
/// display keys of the server-metrics document, go through the same
/// percent-decoded component matching, so `a%3Db` is caught as `a=b`.
///
/// Members whose keys collide after redaction are merged the way the summary
/// merges them: objects member by member, endpoint `info` statistics through
/// [`ReportServerMetricsEndpointInfo::absorb`], arrays as a union. A string
/// array that redaction changed is deduplicated, like the summary lists.
///
/// [`ReportServerMetricsEndpointInfo::absorb`]: crate::model::report::report_output::ReportServerMetricsEndpointInfo
fn redact_rendered_endpoint_json(
    value: &mut serde_json::Value,
    secrets: &crate::model::exchange::redact::SecretValues,
) {
    let redact = |text: &str| {
        if text.contains("://") {
            secrets.redact_url(text)
        } else {
            secrets.redact_url_component(text, false)
        }
    };
    match value {
        serde_json::Value::String(text) => *text = redact(text),
        serde_json::Value::Array(items) => {
            let mut changed_strings = false;
            for item in items.iter_mut() {
                if let serde_json::Value::String(text) = item {
                    let redacted = redact(text);
                    changed_strings |= redacted != *text;
                    *text = redacted;
                } else {
                    redact_rendered_endpoint_json(item, secrets);
                }
            }
            if changed_strings && items.iter().all(serde_json::Value::is_string) {
                let mut seen = std::collections::BTreeSet::new();
                items.retain(|item| seen.insert(item.as_str().unwrap_or_default().to_owned()));
            }
        }
        serde_json::Value::Object(members) => {
            let original = std::mem::take(members);
            for (key, mut child) in original {
                redact_rendered_endpoint_json(&mut child, secrets);
                match members.entry(redact(&key)) {
                    serde_json::map::Entry::Vacant(slot) => {
                        slot.insert(child);
                    }
                    serde_json::map::Entry::Occupied(mut slot) => {
                        merge_rendered_endpoint_json(slot.get_mut(), child);
                    }
                }
            }
        }
        serde_json::Value::Number(_) | serde_json::Value::Bool(_) | serde_json::Value::Null => {}
    }
}

/// Merge a rendered member into the one already stored under the same
/// redacted key. Endpoint `info` objects combine their statistics; other
/// objects merge member by member; arrays take the union; for conflicting
/// scalars the first value is kept.
fn merge_rendered_endpoint_json(target: &mut serde_json::Value, incoming: serde_json::Value) {
    use crate::model::report::report_output::ReportServerMetricsEndpointInfo;
    use serde_json::Value;
    match (target, incoming) {
        (Value::Object(target), Value::Object(incoming)) => {
            let as_info = |members: &serde_json::Map<String, Value>| {
                serde_json::from_value::<ReportServerMetricsEndpointInfo>(Value::Object(
                    members.clone(),
                ))
                .ok()
            };
            if let (Some(mut merged), Some(other)) = (as_info(target), as_info(&incoming)) {
                merged.absorb(&other);
                if let Ok(Value::Object(rendered)) = serde_json::to_value(&merged) {
                    let mut sorted: Vec<_> = rendered.into_iter().collect();
                    sorted.sort_by(|left, right| left.0.cmp(&right.0));
                    *target = sorted.into_iter().collect();
                    return;
                }
            }
            for (key, child) in incoming {
                match target.entry(key) {
                    serde_json::map::Entry::Vacant(slot) => {
                        slot.insert(child);
                    }
                    serde_json::map::Entry::Occupied(mut slot) => {
                        merge_rendered_endpoint_json(slot.get_mut(), child);
                    }
                }
            }
        }
        (Value::Array(target), Value::Array(incoming)) => {
            for item in incoming {
                if !target.contains(&item) {
                    target.push(item);
                }
            }
        }
        _ => {}
    }
}

impl crate::model::report::report_view::ReportView for NativeReport {
    fn aiperf_version(&self) -> &str {
        &self.aiperf_version
    }

    fn run_summary(&self) -> &ReportSummary {
        &self.summary
    }

    fn metric(&self, tag: crate::model::report::metric_tag::MetricTagId) -> Option<&MetricEntry> {
        self.metrics.get(tag.as_str())
    }

    fn metric_names(&self) -> Vec<Arc<str>> {
        self.metrics
            .keys()
            .map(|name| Arc::<str>::from(name.as_str()))
            .collect()
    }

    fn ordered_metric_names(&self) -> Vec<Arc<str>> {
        let order = crate::model::metrics::export_order::MetricExportOrder::summary_for(
            self.reference_metric_filters,
        );
        let mut names = self.metric_names();
        names.sort_by_key(|name| order.rank(name));
        names
    }

    fn metrics(&self) -> &BTreeMap<String, MetricEntry> {
        &self.metrics
    }

    fn warmup_metrics(&self) -> Option<&BTreeMap<String, MetricEntry>> {
        self.warmup_metrics.as_ref()
    }

    fn server_metrics(&self) -> &BTreeMap<String, MetricEntry> {
        &self.server_metrics
    }

    fn warmup_server_metrics(&self) -> &BTreeMap<String, MetricEntry> {
        &self.warmup_server_metrics
    }

    fn accuracy(&self) -> Option<&AccuracyAnalysis> {
        self.accuracy.as_ref()
    }

    fn grader_engine(
        &self,
    ) -> Option<&crate::model::report::report_output::GraderEngineReportInfo> {
        self.evaluator.as_ref()?.grader_engine.as_ref()
    }

    fn accuracy_export_records(
        &self,
    ) -> Option<&[crate::model::report::accuracy_output::AccuracyExportRecord]> {
        self.accuracy_export_records.as_deref()
    }

    fn errors(&self) -> &[ReportError] {
        &self.errors
    }

    fn steady_state(&self) -> Option<&ReportSteadyState> {
        self.steady_state.as_ref()
    }

    fn streaming(&self) -> Option<&ReportStreamingPlane> {
        self.streaming.as_ref()
    }

    fn branch_stats(&self) -> Option<&BranchStats> {
        self.branch_stats.as_ref()
    }

    fn pooled_spec_decode_acceptance_histogram(&self) -> Option<&BTreeMap<u64, u128>> {
        self.pooled_spec_decode_acceptance_histogram.as_ref()
    }

    fn skipped_context_overflow_count(&self) -> u64 {
        self.skipped_context_overflow_count
    }

    fn reference_metric_filters(&self) -> Option<ReferenceMetricFilters> {
        self.reference_metric_filters
    }

    fn agentx_effective_latency(&self) -> Option<&ReportStats> {
        self.agentx_effective_latency.as_ref()
    }

    fn agentx_warmup_effective_latency(&self) -> Option<&ReportStats> {
        self.agentx_warmup_effective_latency.as_ref()
    }
}

/// Warmup metric map with the skip-path count appended as `context_overflow_count`
/// (see [`crate::model::metrics::RecordIngest::context_overflow_skip`]).
fn build_warmup_metric_map(summary: &AccumulatorSummary) -> BTreeMap<String, MetricEntry> {
    let skipped = summary.skipped_context_overflow_count();
    if skipped == 0 {
        return build_metric_map(summary);
    }
    let mut summary = summary.clone();
    summary.insert_finite(MetricTagId::ContextOverflowCount, skipped as f64);
    build_metric_map(&summary)
}

/// Profiling metric map with the skip-path count folded into
/// `context_overflow_count` — the native report's half of the oracle's
/// `MetricsJsonExporter` merge (see
/// [`crate::model::metrics::RecordIngest::context_overflow_skip`]). An
/// in-metric overflow count the same run classified adds, matching the
/// additive merge.
fn build_profiling_metric_map(summary: &AccumulatorSummary) -> BTreeMap<String, MetricEntry> {
    let skipped = summary.skipped_context_overflow_count();
    if skipped == 0 {
        return build_metric_map(summary);
    }
    let mut summary = summary.clone();
    let total = summary
        .finite_value(MetricTagId::ContextOverflowCount)
        .unwrap_or(0.0)
        + skipped as f64;
    summary.insert_finite(MetricTagId::ContextOverflowCount, total);
    build_metric_map(&summary)
}

fn build_metric_map(summary: &AccumulatorSummary) -> BTreeMap<String, MetricEntry> {
    let mut metrics = summary
        .results()
        .filter_map(|(name, result)| {
            let stats = report_stats(result, summary.result_map())?;
            let spec = spec_for(result.source_tag?);
            let series = report_inference_series(summary, name, stats.clone());
            Some((
                name.to_string(),
                MetricEntry {
                    metric_type: stats_type(&stats),
                    unit: result.unit.clone(),
                    group: console_group_name(spec.console_group),
                    higher_is_better: spec.flags.contains(MetricFlags::LARGER_IS_BETTER),
                    series,
                },
            ))
        })
        .collect::<BTreeMap<_, _>>();
    for (name, metric) in summary.sidecar_metrics() {
        metrics
            .entry(name.clone())
            .or_insert_with(|| report_sidecar_metric(metric));
    }
    metrics
}

fn report_inference_series(
    summary: &AccumulatorSummary,
    name: &str,
    aggregate_stats: ReportStats,
) -> Vec<MetricSeries> {
    let mut series = vec![MetricSeries {
        labels: None,
        endpoint_url: None,
        stats: aggregate_stats,
        timeslices: report_inference_timeslices(summary.timeslices(), name),
    }];
    series.extend(summary.inference_series().iter().filter_map(|inference| {
        let result = inference.result_by_name(name)?;
        let stats = report_stats(result, inference.result_map())?;
        let dimensions = inference.dimensions();
        let labels = dimensions
            .model
            .as_ref()
            .map(|model| BTreeMap::from([("model".to_string(), model.clone())]));
        Some(MetricSeries {
            labels,
            // Serialization-boundary credential redaction: the
            // selected URL the transport reports can carry query or userinfo
            // credentials that may never persist.
            endpoint_url: dimensions
                .endpoint_url
                .as_deref()
                .map(crate::model::exchange::redact::redact_url),
            stats,
            timeslices: report_inference_timeslices(inference.timeslices(), name),
        })
    }));
    series
}

fn report_inference_timeslices(
    timeslices: &[crate::model::metrics::MetricTimeslice],
    name: &str,
) -> Vec<ReportTimeslice> {
    timeslices
        .iter()
        .filter_map(|timeslice| {
            let slice_result = timeslice.metrics.get(name)?;
            Some(ReportTimeslice {
                start_ns: timeslice.start_ns,
                end_ns: timeslice.end_ns,
                complete: timeslice.complete.unwrap_or(true),
                stats: report_stats(slice_result, &timeslice.metrics)?,
            })
        })
        .collect()
}

fn build_sidecar_map(metrics: &BTreeMap<String, SidecarMetric>) -> BTreeMap<String, MetricEntry> {
    metrics
        .iter()
        .map(|(name, metric)| (name.clone(), report_sidecar_metric(metric)))
        .collect()
}

fn report_sidecar_metric(metric: &SidecarMetric) -> MetricEntry {
    let series = metric
        .series
        .iter()
        .map(|series| MetricSeries {
            labels: series.labels.clone(),
            // Telemetry source endpoints are credential-free by construction;
            // routing them through the same serialization boundary keeps the
            // guarantee uniform and is idempotent.
            endpoint_url: series
                .endpoint_url
                .as_deref()
                .map(crate::model::exchange::redact::redact_url),
            stats: report_sidecar_stats(&series.stats),
            timeslices: series
                .timeslices
                .iter()
                .map(|slice| ReportTimeslice {
                    start_ns: slice.start_ns,
                    end_ns: slice.end_ns,
                    complete: slice.complete,
                    stats: report_sidecar_stats(&slice.stats),
                })
                .collect(),
        })
        .collect::<Vec<_>>();
    let metric_type = series
        .first()
        .map(|series| stats_type(&series.stats))
        .unwrap_or("distribution");
    MetricEntry {
        metric_type,
        unit: metric
            .unit
            .map_or_else(String::new, |unit| unit.as_str().to_string()),
        group: console_group_name(metric.console_group),
        higher_is_better: metric.higher_is_better,
        series,
    }
}

fn report_sidecar_stats(stats: &SidecarStats) -> ReportStats {
    match stats {
        SidecarStats::Gauge(stats) => ReportStats::Distribution(report_distribution(stats, false)),
        SidecarStats::Counter {
            total,
            rate,
            rate_avg,
            rate_min,
            rate_max,
            rate_std,
        } => ReportStats::Counter(ReportCounterStats {
            // Native-v2 requires the `total` slot, but the retained oracle's
            // overall server-metrics `CounterStats.total` is optional. When the
            // boundary reports no value (`MetricValue::Absent` — `from_f64`
            // erases a non-finite delta to absence) the honest native-v2
            // projection is `ReportValue::Absent`, not a fabricated
            // `NonFinite(NaN)`: nothing was measured, and the CSV sink must
            // leave the cell blank rather than claim `nan`.
            total: report_value(*total).unwrap_or(ReportValue::Absent),
            rate: rate.and_then(report_value),
            rate_avg: rate_avg.and_then(report_value),
            rate_min: rate_min.and_then(report_value),
            rate_max: rate_max.and_then(report_value),
            rate_std: rate_std.and_then(report_value),
        }),
        SidecarStats::Histogram {
            count,
            sum,
            avg,
            count_rate,
            sum_rate,
            percentiles,
            buckets,
        } => ReportStats::Histogram(ReportHistogramStats {
            count: *count,
            // Native-v2 requires `sum`; the retained oracle's overall
            // server-metrics `HistogramStats.sum` is optional. See the counter
            // branch above for the absent-value projection.
            sum: report_value(*sum).unwrap_or(ReportValue::Absent),
            avg: avg.and_then(report_value),
            count_rate: count_rate.and_then(report_value),
            sum_rate: sum_rate.and_then(report_value),
            percentiles: percentiles
                .iter()
                .filter_map(|(percentile, value)| {
                    report_value(*value).map(|value| (format!("p{percentile}"), value))
                })
                .collect(),
            buckets: buckets.clone(),
        }),
    }
}

fn report_distribution(
    stats: &crate::model::metrics::DistributionStats,
    adjusted: bool,
) -> ReportDistributionStats {
    ReportDistributionStats {
        count: (stats.count > 0).then_some(stats.count),
        avg: report_value(stats.avg),
        min: report_value(stats.min),
        max: report_value(stats.max),
        // A non-finite standard deviation never becomes a `Finite` payload:
        // `Finite` values are trusted as-is downstream (`console_txt::value_f64`
        // prints them verbatim), so the value itself rides in `NonFinite`.
        // An error-adjusted distribution always carries the `std` slot — the
        // oracle's projection does not drop it — so `None` there is not
        // "absent": the kernel reports `None` for an adjusted sample set that
        // contains `+inf` because `inf - inf` is `NaN`, which is the standard
        // deviation the oracle computes. Reconstruct it as that non-finite
        // value rather than omitting the key (the golden
        // `native_v2.json` pins
        // `"std": null` for exactly this case).
        std: match stats.std {
            Some(value) if value.is_finite() => Some(ReportValue::Finite(value)),
            Some(value) if adjusted => Some(ReportValue::NonFinite(value)),
            None if adjusted => Some(ReportValue::NonFinite(f64::NAN)),
            _ => None,
        },
        sum: report_value(stats.sum),
        percentiles: stats
            .percentiles
            .iter()
            .filter_map(|(percentile, value)| {
                report_value(*value).map(|value| (format!("p{percentile}"), value))
            })
            .collect(),
    }
}

/// Render a sweep-curve result, omitting count (a sweep has no per-record
/// observations) and `std` (a one-point or uniform curve is a fact, not a
/// missing computation).  Adjusted rendering never applies to sweeps.
fn report_distribution_sweep(stats: &crate::model::metrics::SweepStats) -> ReportDistributionStats {
    ReportDistributionStats {
        count: None,
        avg: report_value(stats.avg),
        min: report_value(stats.min),
        max: report_value(stats.max),
        std: stats
            .std
            .filter(|value| value.is_finite())
            .map(ReportValue::Finite),
        sum: None,
        percentiles: stats
            .percentiles
            .iter()
            .filter_map(|(percentile, value)| {
                report_value(*value).map(|value| (format!("p{percentile}"), value))
            })
            .collect(),
    }
}

fn report_stats(
    result: &MetricResult,
    all_results: &BTreeMap<String, MetricResult>,
) -> Option<ReportStats> {
    match &result.data {
        MetricResultData::Distribution(stats) => {
            let adjusted = result.is_adjusted;
            Some(ReportStats::Distribution(report_distribution(
                stats, adjusted,
            )))
        }
        MetricResultData::SweepCurve(stats) => {
            // Sweep curves render the same way as distributions in the
            // report — they have avg/min/max/percentiles — but they carry
            // no count or sum, so adjusted (nearest-rank) rendering is
            // moot.  The `is_adjusted` flag is always false for sweeps.
            Some(ReportStats::Distribution(report_distribution_sweep(stats)))
        }
        MetricResultData::Scalar { value } => {
            let value = report_value(*value)?;
            let spec = spec_for(result.source_tag?);
            if spec.kind == MetricType::Aggregate && spec.aggregation == Some(AggregationKind::Sum)
            {
                let rate = counter_rate(spec.tag)
                    .and_then(|tag| all_results.get(tag.as_str()))
                    .and_then(|result| report_value(result.representative_value()));
                Some(ReportStats::Counter(ReportCounterStats {
                    total: value,
                    rate,
                    rate_avg: None,
                    rate_min: None,
                    rate_max: None,
                    rate_std: None,
                }))
            } else {
                // Oracle parity: the accumulator's
                // standard scalar constructor sets `count=1`, and the typed
                // projection carries it so MLflow-class consumers publish
                // `{tag}.count`; the energy-efficiency analyzer builds its
                // GPU-telemetry-injected results with `count=None`
                // (`_result`), so no count is
                // synthesized for those tags.
                let count = match spec.source {
                    MetricSource::Injected(Producer::GpuTelemetry) => None,
                    _ => Some(1),
                };
                Some(ReportStats::Scalar(ReportScalarStats { value, count }))
            }
        }
        MetricResultData::Ratio(stats) => Some(ReportStats::Ratio(ReportRatioStats {
            count: stats.count,
            sum: stats.sum,
            avg: report_value(stats.avg)?,
            current: report_value(stats.current)?,
        })),
    }
}

fn report_value(value: MetricValue) -> Option<ReportValue> {
    match value {
        MetricValue::Finite(value) if value.is_finite() => Some(ReportValue::Finite(value)),
        MetricValue::PosInf => Some(ReportValue::NonFinite(f64::INFINITY)),
        MetricValue::Finite(_) | MetricValue::Absent => None,
    }
}

fn counter_rate(tag: MetricTagId) -> Option<MetricTagId> {
    match tag {
        MetricTagId::RequestCount => Some(MetricTagId::RequestThroughput),
        MetricTagId::GoodRequestCount => Some(MetricTagId::Goodput),
        _ => None,
    }
}

fn stats_type(stats: &ReportStats) -> &'static str {
    match stats {
        ReportStats::Distribution(_) => "distribution",
        ReportStats::Scalar(_) => "scalar",
        ReportStats::Counter(_) => "counter",
        ReportStats::Histogram(_) => "histogram",
        ReportStats::Ratio(_) => "ratio",
    }
}

fn console_group_name(group: MetricConsoleGroup) -> &'static str {
    match group {
        MetricConsoleGroup::None => "none",
        MetricConsoleGroup::Default => "default",
        MetricConsoleGroup::Usage => "usage",
        MetricConsoleGroup::Cache => "cache",
        MetricConsoleGroup::Prediction => "prediction",
        MetricConsoleGroup::Audio => "audio",
        MetricConsoleGroup::Reasoning => "reasoning",
        MetricConsoleGroup::SpecDecode => "spec_decode",
        MetricConsoleGroup::Effective => "effective",
        MetricConsoleGroup::Active => "active",
        MetricConsoleGroup::GpuPowerEfficiencyNvidia => "gpu_power_efficiency_nvidia",
        MetricConsoleGroup::GpuPowerEfficiencyAmd => "gpu_power_efficiency_amd",
    }
}

#[cfg(test)]
mod nonfinite_projection_tests {
    use super::*;
    use crate::model::metrics::DistributionStats;

    fn distribution(std: Option<f64>) -> DistributionStats {
        DistributionStats {
            tag: "adj_request_latency".to_owned(),
            avg: MetricValue::PosInf,
            min: MetricValue::Finite(10.0),
            max: MetricValue::PosInf,
            std,
            sum: MetricValue::PosInf,
            count: 2,
            percentiles: BTreeMap::new(),
        }
    }

    #[test]
    fn adjusted_distribution_keeps_the_std_key_when_the_kernel_reports_none() {
        // The kernel reports `std = None` for an adjusted sample set holding
        // `+inf` because `inf - inf` is `NaN`. The adjusted shape still carries
        // the slot, so it must project as a non-finite value (JSON `null`, key
        // present) rather than being omitted. The native-v2 golden
        // `native_v2.json` pins
        // `"std": null` for exactly this input.
        let projected = report_distribution(&distribution(None), true);
        assert!(matches!(
            projected.std,
            Some(ReportValue::NonFinite(value)) if value.is_nan()
        ));
        let value = serde_json::to_value(&projected).unwrap();
        assert_eq!(value.get("std"), Some(&serde_json::Value::Null));

        // An unadjusted distribution has no such slot: absence is omission.
        let unadjusted = report_distribution(&distribution(None), false);
        assert_eq!(unadjusted.std, None);
        let value = serde_json::to_value(&unadjusted).unwrap();
        assert!(value.get("std").is_none());
    }

    #[test]
    fn adjusted_distribution_carries_a_present_nonfinite_std() {
        let projected = report_distribution(&distribution(Some(f64::NAN)), true);
        assert!(matches!(
            projected.std,
            Some(ReportValue::NonFinite(value)) if value.is_nan()
        ));
    }

    #[test]
    fn absent_counter_total_and_histogram_sum_are_absent_not_nonfinite() {
        let counter = report_sidecar_stats(&SidecarStats::Counter {
            total: MetricValue::Absent,
            rate: None,
            rate_avg: None,
            rate_min: None,
            rate_max: None,
            rate_std: None,
        });
        let ReportStats::Counter(counter) = counter else {
            panic!("counter")
        };
        assert_eq!(counter.total, ReportValue::Absent);
        // A blank CSV cell, not a fabricated `nan`.
        assert_eq!(
            crate::model::report::report_output::nonfinite_passthrough(counter.total),
            None
        );

        let histogram = report_sidecar_stats(&SidecarStats::Histogram {
            count: 0,
            sum: MetricValue::Absent,
            avg: None,
            count_rate: None,
            sum_rate: None,
            percentiles: BTreeMap::new(),
            buckets: BTreeMap::new(),
        });
        let ReportStats::Histogram(histogram) = histogram else {
            panic!("histogram")
        };
        assert_eq!(histogram.sum, ReportValue::Absent);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AccumulatorSummary, MediaFetchCounters, MetricTagId, ReportStats, ReportValue,
        build_profiling_metric_map,
    };

    /// The skip path keeps classified overflows out of the metric columns; the
    /// native report folds the profiling side-channel total into
    /// `context_overflow_count`, the merge `MetricsJsonExporter` performs.
    #[test]
    fn profiling_metric_map_folds_skipped_overflows_into_context_overflow_count() {
        let total = |metrics: &std::collections::BTreeMap<String, super::MetricEntry>| {
            let entry = metrics
                .get("context_overflow_count")
                .expect("the fold produces a context_overflow_count entry");
            let [series] = entry.series.as_slice() else {
                panic!("one aggregate series: {entry:?}");
            };
            let ReportStats::Counter(stats) = &series.stats else {
                panic!("a count is counter-shaped: {entry:?}");
            };
            let ReportValue::Finite(total) = stats.total else {
                panic!("the folded total is finite: {entry:?}");
            };
            total
        };

        let metrics = build_profiling_metric_map(&AccumulatorSummary {
            skipped_context_overflow_count: 2,
            ..AccumulatorSummary::new()
        });
        assert_eq!(total(&metrics), 2.0);

        // An in-metric overflow count the same run classified adds rather
        // than being replaced.
        let mut summary = AccumulatorSummary::new();
        summary.insert_finite(MetricTagId::ContextOverflowCount, 1.0);
        summary.skipped_context_overflow_count = 2;
        let metrics = build_profiling_metric_map(&summary);
        assert_eq!(total(&metrics), 3.0);

        // Nothing skipped, nothing folded.
        let metrics = build_profiling_metric_map(&AccumulatorSummary::new());
        assert!(!metrics.contains_key("context_overflow_count"));
    }

    /// A secret restored into the endpoint path survives structural URL
    /// redaction, so the per-endpoint series and summary endpoint lists must
    /// go through the restored inventory before the report is persisted.
    #[test]
    fn restored_secret_in_endpoint_path_never_reaches_a_persisted_endpoint_url() {
        const SECRET: &str = "tenant-path-secret-7f3a";
        let url = format!("http://127.0.0.1:8000/v1/{SECRET}/chat?mode=profile");
        let mut series_metrics = AccumulatorSummary::new();
        series_metrics.insert_finite(MetricTagId::RequestCount, 1.0);
        let mut summary = AccumulatorSummary::new();
        summary.insert_finite(MetricTagId::RequestCount, 1.0);
        summary
            .inference_series
            .push(crate::model::metrics::InferenceMetricSeriesSummary {
                dimensions: crate::model::metrics::ModelEndpoint {
                    endpoint_url: Some(url.clone()),
                    model: Some("m".to_owned()),
                },
                results: series_metrics.results.clone(),
                timeslices: Vec::new(),
                diagnostics: Vec::new(),
            });
        let outcome = super::RunOutcome {
            summary: crate::model::report::report_output::ReportSummary {
                endpoints_configured: vec![url.clone()],
                endpoints_successful: vec![url.clone()],
                ..Default::default()
            },
            warmup: Some(summary.clone()),
            ..Default::default()
        };
        let mut report = super::NativeReport::from_outcome(&summary, &outcome);
        let persisted = |report: &super::NativeReport| {
            serde_json::to_string(&(&report.metrics, &report.warmup_metrics, &report.summary))
                .unwrap()
        };
        assert!(
            persisted(&report).contains(SECRET),
            "precondition: structural redaction alone keeps the path secret"
        );

        report.redact_secret_values(&crate::model::exchange::redact::SecretValues::new([
            SECRET.to_owned()
        ]));

        let persisted = persisted(&report);
        assert!(!persisted.contains(SECRET), "{persisted}");
        let series = &report.metrics["request_count"].series;
        assert_eq!(series.len(), 2, "aggregate plus one endpoint series");
        let redacted = series[1].endpoint_url.as_deref().unwrap();
        assert!(
            redacted.starts_with("http://127.0.0.1:8000/v1/")
                && redacted.ends_with("/chat?mode=profile"),
            "only the secret span is replaced: {redacted}"
        );
        assert_eq!(report.summary.endpoints_configured, [redacted]);
        assert_eq!(report.summary.endpoints_successful, [redacted]);
    }

    /// Summary metadata (server-metrics lists and `endpoint_info` keys, GPU
    /// telemetry sources and failures) and pre-rendered phase documents carry
    /// the same endpoint URLs as the series. They go through the same
    /// redaction, stay string-equal to the series URL, and endpoints differing
    /// only by a secret collapse into one entry.
    #[test]
    fn restored_secret_never_reaches_summary_metadata_or_phase_documents() {
        use crate::model::report::report_output::{
            ReportGpuTelemetryFailure, ReportGpuTelemetryStatus, ReportServerMetricsEndpointInfo,
            ReportServerMetricsMetadata, ReportSummary,
        };
        const SECRET_A: &str = "tenant-path-secret-a91c";
        const SECRET_B: &str = "tenant-path-secret-b20d";
        let url = |secret: &str| format!("http://127.0.0.1:8000/{secret}/metrics");
        let info = |fetches: usize| ReportServerMetricsEndpointInfo {
            total_fetches: fetches,
            first_fetch_ns: 10,
            last_fetch_ns: 20,
            avg_fetch_latency_ms: 1.0,
            unique_updates: fetches,
            first_update_ns: 10,
            last_update_ns: 20,
            duration_seconds: 0.0,
            avg_update_interval_ms: 5.0,
            median_update_interval_ms: Some(5.0),
        };
        let mut report = super::NativeReport::from_outcome(
            &AccumulatorSummary::new(),
            &super::RunOutcome {
                summary: ReportSummary {
                    endpoints_configured: vec![url(SECRET_A), url(SECRET_B)],
                    server_metrics: Some(ReportServerMetricsMetadata {
                        endpoints_configured: vec![url(SECRET_A), url(SECRET_B)],
                        endpoints_successful: vec![url(SECRET_A)],
                        endpoint_info: std::collections::BTreeMap::from([
                            (url(SECRET_A), info(2)),
                            (url(SECRET_B), info(3)),
                        ]),
                        ..Default::default()
                    }),
                    gpu_telemetry: Some(ReportGpuTelemetryStatus {
                        enabled: true,
                        endpoints_configured: vec![url(SECRET_A), url(SECRET_B)],
                        endpoints_reachable: vec![url(SECRET_A)],
                        failures: vec![
                            ReportGpuTelemetryFailure::once(url(SECRET_A), "fetch", "timeout"),
                            ReportGpuTelemetryFailure::once(url(SECRET_B), "fetch", "timeout"),
                        ],
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                ..Default::default()
            },
        );
        report.phase_records = Some(vec![super::PhaseProfileResults {
            phase_index: Some(0),
            profiling_index: Some(0),
            phase_name: "profiling".to_owned(),
            phase_kind: "profiling".to_owned(),
            records: std::collections::BTreeMap::new(),
            start_ns: None,
            end_ns: None,
            baseline_start_ns: None,
            baseline_end_ns: None,
            was_cancelled: false,
            successful_request_count: 0,
            error_request_count: 0,
            error_summary: Vec::new(),
            telemetry_results: Some(serde_json::json!({
                "endpoints": { url(SECRET_A): { "endpoint_url": url(SECRET_A) } },
            })),
            server_metrics_results: Some(serde_json::json!({
                "endpoint_info": {
                    url(SECRET_A): serde_json::to_value(info(2)).unwrap(),
                    url(SECRET_B): serde_json::to_value(info(3)).unwrap(),
                },
                "endpoint_summaries": {
                    "127.0.0.1:8000/tenant%3Dpath/metrics": { "endpoint_url": "x" },
                },
                "endpoints_successful": [url(SECRET_A), url(SECRET_B)],
                "note": format!("bare {SECRET_B}"),
            })),
            telemetry_warnings: Vec::new(),
            server_metrics_warnings: Vec::new(),
            branch_stats: None,
        }]);

        // `tenant=path` appears percent-encoded in a scheme-less display key.
        report.redact_secret_values(&crate::model::exchange::redact::SecretValues::new([
            SECRET_A.to_owned(),
            SECRET_B.to_owned(),
            "tenant=path".to_owned(),
        ]));

        let persisted = serde_json::to_string(&(&report.summary, &report.phase_records)).unwrap();
        assert!(
            !persisted.contains(SECRET_A)
                && !persisted.contains(SECRET_B)
                && !persisted.contains("tenant%3Dpath"),
            "{persisted}"
        );
        let redacted = crate::model::exchange::redact::SecretValues::new([SECRET_A.to_owned()])
            .redact_url(&url(SECRET_A));
        assert_eq!(
            report.summary.endpoints_configured,
            std::slice::from_ref(&redacted)
        );
        let server = report.summary.server_metrics.as_ref().unwrap();
        assert_eq!(server.endpoints_configured, std::slice::from_ref(&redacted));
        assert_eq!(server.endpoints_successful, std::slice::from_ref(&redacted));
        assert_eq!(
            server.endpoint_info.keys().collect::<Vec<_>>(),
            [&redacted],
            "keys stay string-equal to the redacted series URL"
        );
        let merged = &server.endpoint_info[&redacted];
        assert_eq!(merged.total_fetches, 5);
        assert_eq!(merged.unique_updates, 5);
        assert_eq!(merged.median_update_interval_ms, None);
        assert!(
            (merged.avg_update_interval_ms - merged.duration_seconds * 1_000.0 / 4.0).abs() < 1e-9,
            "the interval mean follows the merged span: {merged:?}"
        );
        let gpu = report.summary.gpu_telemetry.as_ref().unwrap();
        assert_eq!(gpu.endpoints_configured, std::slice::from_ref(&redacted));
        assert_eq!(gpu.endpoints_reachable, std::slice::from_ref(&redacted));
        assert_eq!(gpu.failures.len(), 1, "{:?}", gpu.failures);
        assert_eq!(gpu.failures[0].endpoint, redacted);
        assert_eq!(gpu.failures[0].count, 2);
        let phase = &report.phase_records.as_ref().unwrap()[0];
        let telemetry = phase.telemetry_results.as_ref().unwrap();
        assert_eq!(
            telemetry["endpoints"][&redacted]["endpoint_url"],
            redacted.as_str()
        );
        let server_doc = phase.server_metrics_results.as_ref().unwrap();
        let phase_info = server_doc["endpoint_info"].as_object().unwrap();
        assert_eq!(
            phase_info.keys().collect::<Vec<_>>(),
            [&redacted],
            "colliding phase keys merge like the summary instead of gaining a suffix"
        );
        assert_eq!(
            phase_info[&redacted],
            serde_json::to_value(merged).unwrap(),
            "the phase info merges with the same statistics as the summary"
        );
        assert_eq!(
            server_doc["endpoints_successful"],
            serde_json::json!([redacted])
        );
    }

    /// Series are rewritten in place: two endpoints that differ only by a
    /// secret keep two series, re-sorted by URL behind the aggregate series.
    #[test]
    fn redacted_series_stay_sorted_by_endpoint_url() {
        const SECRET: &str = "zz-tenant-secret";
        let mut summary = AccumulatorSummary::new();
        summary.insert_finite(MetricTagId::RequestCount, 3.0);
        for path in ["a", SECRET, "b"] {
            let mut endpoint = AccumulatorSummary::new();
            endpoint.insert_finite(MetricTagId::RequestCount, 1.0);
            summary
                .inference_series
                .push(crate::model::metrics::InferenceMetricSeriesSummary {
                    dimensions: crate::model::metrics::ModelEndpoint {
                        endpoint_url: Some(format!("http://h/{path}/chat")),
                        model: None,
                    },
                    results: endpoint.results.clone(),
                    timeslices: Vec::new(),
                    diagnostics: Vec::new(),
                });
        }
        summary.inference_series.sort_by(|left, right| {
            left.dimensions
                .endpoint_url
                .cmp(&right.dimensions.endpoint_url)
        });
        let mut report = super::NativeReport::from_outcome(&summary, &super::RunOutcome::default());
        assert_eq!(report.metrics["request_count"].series.len(), 4);
        report.redact_secret_values(&crate::model::exchange::redact::SecretValues::new([
            SECRET.to_owned()
        ]));
        let urls: Vec<_> = report.metrics["request_count"]
            .series
            .iter()
            .map(|series| series.endpoint_url.clone())
            .collect();
        let mut sorted = urls.clone();
        sorted.sort();
        assert_eq!(urls, sorted);
        assert_eq!(urls[0], None, "the aggregate series stays first");
        assert_eq!(urls.len(), 4);
    }

    #[test]
    fn media_counters_without_completion_accounting_are_rejected_instead_of_defaulting_to_zero() {
        // A counters object lacking the completion-accounting fields. Missing counts mean unknown;
        // decoding them as completed=0/incomplete=0 would also contradict the
        // nonzero total.
        let missing = r#"{"total_fetches":3,"unmatched":1,"negative_ttmf":2}"#;
        let error = serde_json::from_str::<MediaFetchCounters>(missing)
            .expect_err("counters without completion accounting must not decode");
        assert!(
            error.to_string().contains("completed_fetches"),
            "unexpected decode error: {error}"
        );
    }
}
