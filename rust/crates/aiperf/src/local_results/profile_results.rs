// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Conversion from the native-v2 report to the oracle results API model.
//!
//! Oracle authority: `src/aiperf/common/models/record_models.py` at
//! `beb0322c40eb3297f11f4723a2670897cb3bac03` (`MetricResult`,
//! `TimesliceResult`, `ProfileResults`, and `ProcessRecordsResult`),
//! `src/aiperf/common/models/export_models.py` (`JsonMetricResult`), and
//! `src/aiperf/common/models/error_models.py` (`ErrorDetailsCount`).

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use aiperf_core::model::metrics::capabilities::MetricSource;
use aiperf_core::model::metrics::catalog::{CATALOG, MetricType};
use aiperf_core::model::report::report_output::{
    BranchStats, MetricEntry, MetricSeries, ReportCounterStats, ReportDistributionStats,
    ReportError, ReportHistogramStats, ReportRatioStats, ReportScalarStats, ReportStats,
    ReportSummary, ReportTimeslice, ReportValue, SummarySeries, summary_series,
};
use aiperf_core::model::report::report_view::{ReportView, request_record_counts};
use serde::Deserialize;
use serde_json::{Map, Value};

const PERCENTILE_LABELS: [&str; 9] = ["p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99"];

/// Runtime facts that are deliberately absent from the serialized native-v2
/// report (`ReportSummary` fields marked `#[serde(skip)]`).
#[derive(Clone, Debug, Default)]
pub(crate) struct RuntimeResultsMetadata<'a> {
    pub run_origin_utc_ns: Option<i64>,
    pub incomplete_reason: Option<&'a str>,
    pub cancelled: bool,
    pub processing_diagnostics: &'a [aiperf_core::protocol::runner_v2::DiagnosticV2],
    pub visibility: aiperf_core::model::report::export_config::MetricVisibility,
    /// Authorized artifact root used only when the native report has no typed phases.
    pub artifact_root: Option<&'a Path>,
    /// Profile-results validation diagnostics for `fatal_errors`.
    pub fatal_errors: &'a [aiperf_core::protocol::runner_v2::DiagnosticV2],
    /// Runtime submission invalid reasons from the scenario envelope.
    pub runtime_submission_invalid_reasons: &'a [String],
}

#[derive(Debug, Deserialize)]
struct NativeReport {
    #[serde(rename = "summary")]
    native_summary: NativeSummary,
    #[serde(skip)]
    summary: ReportSummary,
    #[serde(deserialize_with = "deserialize_metrics")]
    metrics: BTreeMap<String, MetricEntry>,
    #[serde(default, deserialize_with = "deserialize_optional_metrics")]
    warmup_metrics: Option<BTreeMap<String, MetricEntry>>,
    #[serde(default, deserialize_with = "deserialize_errors")]
    errors: Vec<ReportError>,
    #[serde(default)]
    branch_stats: Option<BranchStats>,
    #[serde(default)]
    accuracy: Option<aiperf_core::model::report::accuracy_output::AccuracyAnalysis>,
    #[serde(default)]
    diagnostics: Vec<aiperf_core::model::report::report_output::ReportDiagnostic>,
    #[serde(default)]
    skipped_context_overflow_count: u64,
    #[serde(default)]
    profile_metric_coverage: Vec<aiperf_core::model::metrics::ProfileMetricDurationCoverage>,
    #[serde(default)]
    phase_records: Option<Vec<NativePhase>>,
    #[serde(default)]
    pooled_spec_decode_acceptance_histogram: Option<BTreeMap<u64, u128>>,
}

#[derive(Debug, Deserialize)]
struct NativePhase {
    phase_index: Option<usize>,
    profiling_index: Option<usize>,
    phase_name: String,
    phase_kind: String,
    #[serde(deserialize_with = "deserialize_metrics")]
    records: BTreeMap<String, MetricEntry>,
    start_ns: Option<i64>,
    end_ns: Option<i64>,
    baseline_start_ns: Option<i64>,
    baseline_end_ns: Option<i64>,
    was_cancelled: bool,
    successful_request_count: u64,
    error_request_count: u64,
    #[serde(deserialize_with = "deserialize_errors")]
    error_summary: Vec<ReportError>,
    telemetry_results: Option<Value>,
    server_metrics_results: Option<Value>,
    telemetry_warnings: Vec<String>,
    server_metrics_warnings: Vec<String>,
    branch_stats: Option<BranchStats>,
}

#[derive(Debug, Deserialize)]
struct NativeSummary {
    #[serde(default)]
    start_time: Option<i64>,
    #[serde(default)]
    end_time: Option<i64>,
    #[serde(default)]
    conversations_ended_on_truncation: Option<u64>,
    #[serde(default)]
    turns_skipped_on_truncation: Option<u64>,
}

#[derive(Deserialize)]
struct NativeMetric {
    #[serde(rename = "type")]
    metric_type: String,
    unit: String,
    #[serde(default)]
    higher_is_better: bool,
    series: Vec<NativeSeries>,
}

impl NativeMetric {
    fn into_entry(self) -> Result<MetricEntry, String> {
        let metric_type = match self.metric_type.as_str() {
            "distribution" => NativeMetricType::Distribution,
            "scalar" => NativeMetricType::Scalar,
            "counter" => NativeMetricType::Counter,
            "histogram" => NativeMetricType::Histogram,
            "ratio" => NativeMetricType::Ratio,
            other => return Err(format!("unknown native metric type {other:?}")),
        };
        let series = self
            .series
            .into_iter()
            .map(|series| series.into_series(metric_type))
            .collect();
        Ok(MetricEntry {
            metric_type: metric_type.as_str(),
            unit: self.unit,
            // Grouping is presentation-only and never used by this adapter.
            group: "none",
            higher_is_better: self.higher_is_better,
            series,
        })
    }
}

/// The native metric types the report adapter converts.
#[derive(Clone, Copy)]
enum NativeMetricType {
    Distribution,
    Scalar,
    Counter,
    Histogram,
    Ratio,
}

impl NativeMetricType {
    fn as_str(self) -> &'static str {
        match self {
            Self::Distribution => "distribution",
            Self::Scalar => "scalar",
            Self::Counter => "counter",
            Self::Histogram => "histogram",
            Self::Ratio => "ratio",
        }
    }
}

#[derive(Deserialize)]
struct NativeSeries {
    #[serde(default)]
    labels: Option<BTreeMap<String, String>>,
    #[serde(default)]
    endpoint_url: Option<String>,
    stats: NativeStats,
    #[serde(default)]
    timeslices: Vec<NativeTimeslice>,
}

impl NativeSeries {
    fn into_series(self, metric_type: NativeMetricType) -> MetricSeries {
        MetricSeries {
            labels: self.labels,
            endpoint_url: self.endpoint_url,
            stats: self.stats.into_report_stats(metric_type),
            timeslices: self
                .timeslices
                .into_iter()
                .map(|slice| slice.into_timeslice(metric_type))
                .collect(),
        }
    }
}

#[derive(Deserialize)]
struct NativeTimeslice {
    start_ns: i64,
    end_ns: i64,
    complete: bool,
    stats: NativeStats,
}

impl NativeTimeslice {
    fn into_timeslice(self, metric_type: NativeMetricType) -> ReportTimeslice {
        ReportTimeslice {
            start_ns: self.start_ns,
            end_ns: self.end_ns,
            complete: self.complete,
            stats: self.stats.into_report_stats(metric_type),
        }
    }
}

#[derive(Default, Deserialize)]
struct NativeStats {
    #[serde(default)]
    count: Option<u64>,
    #[serde(default)]
    avg: Option<f64>,
    #[serde(default)]
    min: Option<f64>,
    #[serde(default)]
    max: Option<f64>,
    #[serde(default)]
    std: Option<f64>,
    #[serde(default)]
    sum: Option<serde_json::Number>,
    #[serde(default)]
    percentiles: BTreeMap<String, Option<f64>>,
    #[serde(default)]
    value: Option<f64>,
    #[serde(default)]
    total: Option<f64>,
    #[serde(default)]
    current: Option<f64>,
    #[serde(default)]
    buckets: BTreeMap<String, u64>,
}

impl NativeStats {
    fn into_report_stats(self, metric_type: NativeMetricType) -> ReportStats {
        match metric_type {
            NativeMetricType::Distribution => ReportStats::Distribution(ReportDistributionStats {
                count: self.count.map(|count| count as usize),
                avg: report_value(self.avg),
                min: report_value(self.min),
                max: report_value(self.max),
                std: report_value(self.std),
                sum: report_number_value(self.sum),
                percentiles: report_percentiles(self.percentiles),
            }),
            NativeMetricType::Scalar => ReportStats::Scalar(ReportScalarStats {
                value: required_report_value(self.value),
                // Runtime scalar provenance is intentionally not serialized.
                count: None,
            }),
            NativeMetricType::Counter => ReportStats::Counter(ReportCounterStats {
                total: required_report_value(self.total),
                rate: None,
                rate_avg: None,
                rate_min: None,
                rate_max: None,
                rate_std: None,
            }),
            NativeMetricType::Histogram => ReportStats::Histogram(ReportHistogramStats {
                count: self.count.unwrap_or(0),
                sum: required_report_number_value(self.sum),
                avg: report_value(self.avg),
                count_rate: None,
                sum_rate: None,
                percentiles: report_percentiles(self.percentiles),
                buckets: self.buckets,
            }),
            NativeMetricType::Ratio => ReportStats::Ratio(ReportRatioStats {
                count: self.count.unwrap_or(0),
                sum: self
                    .sum
                    .and_then(|sum| sum.as_u64().or_else(|| sum.as_f64().map(|sum| sum as u64)))
                    .unwrap_or(0),
                avg: required_report_value(self.avg),
                current: required_report_value(self.current),
            }),
        }
    }
}

fn report_value(value: Option<f64>) -> Option<ReportValue> {
    value.map(ReportValue::Finite)
}

fn report_number_value(value: Option<serde_json::Number>) -> Option<ReportValue> {
    value
        .and_then(|value| value.as_f64())
        .map(ReportValue::Finite)
}

fn required_report_number_value(value: Option<serde_json::Number>) -> ReportValue {
    report_number_value(value).unwrap_or(ReportValue::Absent)
}

fn required_report_value(value: Option<f64>) -> ReportValue {
    value.map_or(ReportValue::Absent, ReportValue::Finite)
}

fn report_percentiles(values: BTreeMap<String, Option<f64>>) -> BTreeMap<String, ReportValue> {
    values
        .into_iter()
        .filter_map(|(label, value)| value.map(|value| (label, ReportValue::Finite(value))))
        .collect()
}

#[derive(Deserialize)]
struct NativeError {
    #[serde(default)]
    code: Option<u16>,
    #[serde(rename = "type")]
    error_type: String,
    message: String,
    #[serde(default)]
    cause: Option<String>,
    #[serde(default)]
    cause_chain: Option<Vec<String>>,
    #[serde(default)]
    count: usize,
}

impl NativeError {
    fn into_error(self) -> ReportError {
        ReportError {
            code: self.code,
            error_type: self.error_type,
            message: self.message,
            cause: self.cause,
            cause_chain: self.cause_chain,
            count: self.count,
            projection_parts: Vec::new(),
        }
    }
}

fn deserialize_errors<'de, D>(deserializer: D) -> Result<Vec<ReportError>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Vec::<NativeError>::deserialize(deserializer)?
        .into_iter()
        .map(NativeError::into_error)
        .collect())
}

fn deserialize_metrics<'de, D>(deserializer: D) -> Result<BTreeMap<String, MetricEntry>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let native = BTreeMap::<String, NativeMetric>::deserialize(deserializer)?;
    native
        .into_iter()
        .map(|(tag, metric)| metric.into_entry().map(|entry| (tag, entry)))
        .collect::<Result<_, _>>()
        .map_err(serde::de::Error::custom)
}

fn deserialize_optional_metrics<'de, D>(
    deserializer: D,
) -> Result<Option<BTreeMap<String, MetricEntry>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let native = Option::<BTreeMap<String, NativeMetric>>::deserialize(deserializer)?;
    native
        .map(|metrics| {
            metrics
                .into_iter()
                .map(|(tag, metric)| metric.into_entry().map(|entry| (tag, entry)))
                .collect::<Result<_, _>>()
                .map_err(serde::de::Error::custom)
        })
        .transpose()
}

impl ReportView for NativeReport {
    fn aiperf_version(&self) -> &str {
        env!("CARGO_PKG_VERSION")
    }

    fn run_summary(&self) -> &ReportSummary {
        &self.summary
    }

    fn metric(
        &self,
        tag: aiperf_core::model::report::metric_tag::MetricTagId,
    ) -> Option<&MetricEntry> {
        self.metrics.get(tag.as_str())
    }

    fn metric_names(&self) -> Vec<Arc<str>> {
        self.metrics
            .keys()
            .map(|name| Arc::from(name.as_str()))
            .collect()
    }

    fn metrics(&self) -> &BTreeMap<String, MetricEntry> {
        &self.metrics
    }

    fn warmup_metrics(&self) -> Option<&BTreeMap<String, MetricEntry>> {
        self.warmup_metrics.as_ref()
    }

    fn server_metrics(&self) -> &BTreeMap<String, MetricEntry> {
        empty_metrics()
    }

    fn warmup_server_metrics(&self) -> &BTreeMap<String, MetricEntry> {
        empty_metrics()
    }

    fn accuracy(&self) -> Option<&aiperf_core::model::report::accuracy_output::AccuracyAnalysis> {
        self.accuracy.as_ref()
    }

    fn steady_state(
        &self,
    ) -> Option<&aiperf_core::model::report::report_output::ReportSteadyState> {
        None
    }

    fn errors(&self) -> &[ReportError] {
        &self.errors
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
}

/// Terminal diagnostic codes that report a post-report artifact, telemetry or
/// publication failure: the `ProcessRecordsResult.errors` class. Request,
/// coverage and preparation failures have their own fields or no committed
/// report, so they are deliberately not listed.
const ARTIFACT_PROCESSING_CODES: &[&str] = &[
    "export_failed",
    "server_metrics_collection_stopped",
    "reporting_failed",
    "report_commit_failed",
    "results_ready_marker_failed",
    "request_checkpoint_retire_failed",
];

fn empty_metrics() -> &'static BTreeMap<String, MetricEntry> {
    static EMPTY: OnceLock<BTreeMap<String, MetricEntry>> = OnceLock::new();
    EMPTY.get_or_init(BTreeMap::new)
}

/// Convert a borrowed native-v2 report and runtime-only summary facts into
/// `ProcessRecordsResult`. The JSON report never supplies epoch origin or
/// degradation reason; those come from `ObservedTerminal` via `ResultsService`.
/// A virtual clock has no epoch origin, so its absolute timestamps are null.
pub(crate) fn process_records_result(
    report: &Value,
    runtime: RuntimeResultsMetadata<'_>,
) -> Result<Value, String> {
    let mut native = NativeReport::deserialize(report)
        .map_err(|error| format!("native result report shape is invalid: {error}"))?;
    native.summary = ReportSummary {
        start_time: native.native_summary.start_time,
        end_time: native.native_summary.end_time,
        was_cancelled: runtime.cancelled,
        run_origin_utc_ns: runtime.run_origin_utc_ns,
        incomplete_reason: runtime.incomplete_reason.map(str::to_owned),
        conversations_ended_on_truncation: native.native_summary.conversations_ended_on_truncation,
        turns_skipped_on_truncation: native.native_summary.turns_skipped_on_truncation,
        ..ReportSummary::default()
    };
    let start_time = native
        .summary
        .start_time
        .ok_or_else(|| "native result report has no start_time".to_owned())?;
    let end_time = native
        .summary
        .end_time
        .ok_or_else(|| "native result report has no end_time".to_owned())?;
    // `ReportSummary::run_origin_utc_ns` dates run-relative values through the
    // runtime origin, never directly as epoch timestamps. A virtual clock has
    // no UTC anchor, so its API fields are honestly null rather than rejected
    // or relabelled as epoch time.
    let start_ns = runtime
        .run_origin_utc_ns
        .map(|origin| origin.saturating_add(start_time));
    let end_ns = runtime
        .run_origin_utc_ns
        .map(|origin| origin.saturating_add(end_time));
    // `ReportSummary::effective_incomplete_reason` gives recorded degradation
    // precedence over cancellation.
    let incomplete_reason = native
        .summary
        .effective_incomplete_reason()
        .map(str::to_owned);
    let is_complete = incomplete_reason.is_none();
    let (successful_request_count, error_request_count) = request_record_counts(&native);
    let completed = successful_request_count
        .saturating_add(error_request_count)
        .saturating_add(native.skipped_context_overflow_count);
    let error_summary = native
        .errors
        .iter()
        .filter(|error| error.error_type != "ProfileMetricCoverageValidationError")
        .map(|error| {
            serde_json::json!({
                "error_details": error_details(error),
                "count": error.count,
            })
        })
        .collect::<Vec<_>>();
    let mut errors = native
        .diagnostics
        .iter()
        .map(|diagnostic| {
            error_details_with(
                "MetricDerivationError",
                &diagnostic.reason,
                serde_json::json!({
                    "metric": diagnostic.metric.as_str(),
                    "scope": diagnostic.scope.as_deref(),
                }),
            )
        })
        .collect::<Vec<_>>();
    errors.extend(
        runtime
            .processing_diagnostics
            .iter()
            .filter(|diagnostic| ARTIFACT_PROCESSING_CODES.contains(&diagnostic.code.as_str()))
            .map(|diagnostic| {
                error_details_with(&diagnostic.code, &diagnostic.message, Value::Null)
            }),
    );
    let coverage_messages =
        aiperf_engine::kernel::profile_metric_coverage::profile_metric_coverage_failures(
            &native.profile_metric_coverage,
        )
        .unwrap_or_default();
    let has_insufficient_coverage = !coverage_messages.is_empty();
    let mut fatal_errors = native
        .profile_metric_coverage
        .iter()
        .filter(|coverage| !coverage.passed())
        .zip(coverage_messages)
        .map(|(coverage, message)| {
            error_details_with(
                "ProfileMetricCoverageError",
                &message,
                serde_json::to_value(coverage).unwrap_or(Value::Null),
            )
        })
        .collect::<Vec<_>>();
    let has_coverage_validation = native
        .errors
        .iter()
        .any(|error| error.error_type == "ProfileMetricCoverageValidationError");
    fatal_errors.extend(
        native
            .errors
            .iter()
            .filter(|error| error.error_type == "ProfileMetricCoverageValidationError")
            .map(error_details),
    );
    // Native per-phase coverage records are authoritative. A distributed
    // terminal carries their messages joined into one aggregate diagnostic, so
    // exact string deduplication would append a second copy of every phase.
    if fatal_errors.is_empty() {
        for diagnostic in runtime.fatal_errors {
            let Some(error) = fatal_diagnostic(diagnostic) else {
                continue;
            };
            let duplicate = fatal_errors.iter().any(|existing| {
                existing["type"] == error["type"] && existing["message"] == error["message"]
            });
            if !duplicate {
                fatal_errors.push(error);
            }
        }
    }
    let mut runtime_submission_invalid_reasons = Vec::new();
    if has_insufficient_coverage {
        runtime_submission_invalid_reasons.push("insufficient_profile_metric_coverage".to_owned());
    }
    if has_coverage_validation {
        runtime_submission_invalid_reasons
            .push("profile_metric_coverage_validation_failed".to_owned());
    }
    for reason in runtime.runtime_submission_invalid_reasons {
        if !runtime_submission_invalid_reasons.contains(reason) {
            runtime_submission_invalid_reasons.push(reason.clone());
        }
    }
    let mut records = metric_results(&native.metrics, runtime.visibility);
    records.extend(
        aiperf_core::model::report::accuracy_rows::accuracy_metric_rows(&native)
            .into_iter()
            .map(|(tag, stats)| accuracy_metric_result(&tag, &stats)),
    );
    let phase_records = match native.phase_records.as_ref() {
        Some(phases) => Some(
            phases
                .iter()
                .map(|phase| {
                    phase_profile_result(phase, runtime.run_origin_utc_ns, runtime.visibility)
                })
                .collect::<Vec<_>>(),
        ),
        None => match runtime.artifact_root {
            Some(root) => match phase_records(root, runtime.run_origin_utc_ns) {
                Ok(Some((records, diagnostics))) => {
                    errors.extend(diagnostics);
                    Some(records)
                }
                Ok(None) => None,
                Err(error) => {
                    // A committed root report remains available even when its
                    // optional phase projection is missing or inconsistent.
                    errors.push(error_details_with(
                        "export_failed",
                        &format!("phase artifact reconstruction failed: {error}"),
                        Value::Null,
                    ));
                    None
                }
            },
            None => None,
        },
    };
    let profile_results = serde_json::json!({
        "records": records,
        "warmup_records": native.warmup_metrics.as_ref().map(|metrics| metric_results(metrics, runtime.visibility)),
        "timeslices": timeslice_results(&native.metrics, runtime.run_origin_utc_ns, runtime.visibility),
        "total_expected": Value::Null,
        "completed": completed,
        "start_ns": start_ns,
        "end_ns": end_ns,
        "was_cancelled": native.summary.was_cancelled,
        "is_complete": is_complete,
        "incomplete_reason": incomplete_reason,
        "successful_request_count": successful_request_count,
        "error_request_count": error_request_count,
        "error_summary": error_summary,
        "branch_stats": native.branch_stats,
        "conversations_ended_on_truncation": native.native_summary.conversations_ended_on_truncation,
        "turns_skipped_on_truncation": native.native_summary.turns_skipped_on_truncation,
        "context_overflow_count": native.skipped_context_overflow_count,
        "metric_duration_coverage": native.profile_metric_coverage,
        "runtime_submission_invalid_reasons": runtime_submission_invalid_reasons,
        "phase_records": phase_records,
        "pooled_spec_decode_acceptance_histogram": native.pooled_spec_decode_acceptance_histogram,
    });
    Ok(serde_json::json!({
        "results": profile_results,
        "errors": errors,
        "fatal_errors": fatal_errors,
    }))
}

#[derive(Deserialize)]
struct PhaseManifest {
    phases: Vec<PhaseManifestEntry>,
}

#[derive(Deserialize)]
struct PhaseManifestEntry {
    #[serde(default)]
    phase_index: Option<usize>,
    #[serde(default)]
    profiling_index: Option<usize>,
    phase_name: String,
    phase_kind: String,
    #[serde(default)]
    start_ns: Option<i64>,
    #[serde(default)]
    end_ns: Option<i64>,
    #[serde(default)]
    was_cancelled: bool,
    #[serde(default)]
    successful_request_count: u64,
    #[serde(default)]
    error_request_count: u64,
    #[serde(default)]
    error_summary: Vec<Value>,
    /// Omitted when the phase's metrics export failed: the oracle still
    /// indexes the phase, which keeps its identity with no metric records
    /// instead of failing the whole status.
    #[serde(default)]
    metrics_json: Option<String>,
    /// Present only in the engine's setup-time manifest
    /// (`aiperf_engine::kernel::phase_manifest`), written before any phase
    /// runs and replaced by the post-run manifest once phase artifacts exist.
    #[serde(default)]
    exclude_from_results: Option<bool>,
    #[serde(default)]
    gpu_telemetry_json: Option<String>,
    #[serde(default)]
    server_metrics_json: Option<String>,
}

type PhaseRecords = (Vec<Value>, Vec<Value>);

fn phase_records(
    root: &Path,
    run_origin_utc_ns: Option<i64>,
) -> Result<Option<PhaseRecords>, String> {
    let manifest = match read_json_artifact(root, "phase_manifest.json") {
        Ok(manifest) => manifest,
        Err(super::ArchiveError::Missing(_)) => return Ok(None),
        Err(error) => return Err(error.to_string()),
    };
    let manifest: PhaseManifest = serde_json::from_value(manifest)
        .map_err(|error| format!("phase manifest is invalid: {error}"))?;
    // A surviving setup-time manifest names authored phases, not executed
    // ones; presenting them would invent phase results the run never built.
    if manifest.phases.is_empty()
        || manifest
            .phases
            .iter()
            .any(|phase| phase.exclude_from_results.is_some())
    {
        return Ok(None);
    }
    let mut records = Vec::new();
    let mut diagnostics = Vec::new();
    for phase in manifest.phases {
        let phase_name = phase.phase_name.clone();
        match phase_record(root, phase, run_origin_utc_ns) {
            Ok(record) => records.push(record),
            Err(error) => diagnostics.push(error_details_with(
                "export_failed",
                &format!("phase artifact reconstruction failed for {phase_name}: {error}"),
                Value::Null,
            )),
        }
    }
    Ok(Some((records, diagnostics)))
}

fn phase_record(
    root: &Path,
    phase: PhaseManifestEntry,
    run_origin_utc_ns: Option<i64>,
) -> Result<Value, String> {
    let report = phase
        .metrics_json
        .as_deref()
        .map(|path| read_json_artifact(root, path).map_err(|error| error.to_string()))
        .transpose()?;
    let records = report
        .as_ref()
        .map(phase_metric_results)
        .unwrap_or_default();
    let telemetry_results = phase
        .gpu_telemetry_json
        .as_deref()
        .map(|path| optional_json_artifact(root, path))
        .transpose()?
        .flatten();
    let server_metrics_results = phase
        .server_metrics_json
        .as_deref()
        .map(|path| optional_json_artifact(root, path))
        .transpose()?
        .flatten();
    Ok(serde_json::json!({
        "phase_index": phase.phase_index,
        "profiling_index": phase.profiling_index,
        "phase_name": phase.phase_name,
        "phase_kind": phase.phase_kind,
        "records": records,
        "start_ns": run_origin_utc_ns.and(phase.start_ns),
        "end_ns": run_origin_utc_ns.and(phase.end_ns),
        "baseline_start_ns": Value::Null,
        "baseline_end_ns": Value::Null,
        "was_cancelled": phase.was_cancelled,
        "successful_request_count": phase.successful_request_count,
        "error_request_count": phase.error_request_count,
        "error_summary": phase.error_summary,
        "telemetry_results": telemetry_results,
        "server_metrics_results": server_metrics_results,
        "telemetry_warnings": [],
        "server_metrics_warnings": [],
        "branch_stats": report
            .as_ref()
            .and_then(|report| report.get("branch_stats").cloned())
            .unwrap_or(Value::Null),
    }))
}

fn phase_metric_results(report: &Value) -> Vec<Value> {
    report
        .as_object()
        .into_iter()
        .flatten()
        .filter_map(|(tag, stats)| {
            let object = stats.as_object()?;
            let unit = object.get("unit")?.as_str()?;
            let mut result = Map::new();
            let catalog_entry = CATALOG.iter().find(|spec| spec.def.id == tag);
            result.insert("tag".to_owned(), tag.clone().into());
            result.insert(
                "header".to_owned(),
                catalog_entry
                    .map_or_else(|| tag.clone(), |spec| spec.def.header.to_owned())
                    .into(),
            );
            result.insert("unit".to_owned(), unit.into());
            for key in [
                "avg", "p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99", "min", "max",
                "std", "count", "sum", "current",
            ] {
                result.insert(key.to_owned(), Value::Null);
            }
            for key in [
                "avg", "count", "sum", "current", "min", "max", "std", "p1", "p5", "p10", "p25",
                "p50", "p75", "p90", "p95", "p99",
            ] {
                if let Some(value) = object.get(key) {
                    result.insert(key.to_owned(), value.clone());
                }
            }
            Some(Value::Object(result))
        })
        .collect()
}

fn optional_json_artifact(root: &Path, path: &str) -> Result<Option<Value>, String> {
    match read_json_artifact(root, path) {
        Ok(value) => Ok(value.get("data").cloned()),
        Err(super::ArchiveError::Missing(_)) => Ok(None),
        Err(error) => Err(error.to_string()),
    }
}

fn read_json_artifact(root: &Path, path: &str) -> Result<Value, super::ArchiveError> {
    if !super::valid_direct_filename(path) {
        return Err(super::ArchiveError::Invalid(
            "invalid phase artifact path".to_owned(),
        ));
    }
    let bytes =
        super::read_direct_result_file_bounded(root, path, crate::MAX_SUMMARY_EXPORT_BYTES)?;
    serde_json::from_slice(&bytes).map_err(|error| {
        super::ArchiveError::Invalid(format!("phase artifact is invalid JSON: {error}"))
    })
}

fn selected_series(metric: &MetricEntry) -> Option<&MetricSeries> {
    match summary_series(&metric.series) {
        SummarySeries::Selected(series) => Some(series),
        SummarySeries::Empty | SummarySeries::NoAggregate | SummarySeries::Ambiguous => None,
    }
}

fn metric_results(
    metrics: &BTreeMap<String, MetricEntry>,
    visibility: aiperf_core::model::report::export_config::MetricVisibility,
) -> Vec<Value> {
    metrics
        .iter()
        .filter(|(tag, _)| {
            !CATALOG
                .iter()
                .find(|spec| spec.def.id == tag.as_str())
                .is_some_and(|spec| spec.flags.summary_hidden(visibility))
        })
        .filter_map(|(tag, metric)| {
            let stats = &selected_series(metric)?.stats;
            Some(metric_result(tag, metric, stats))
        })
        .collect()
}

fn metric_result(tag: &str, metric: &MetricEntry, stats: &ReportStats) -> Value {
    let mut result = Map::new();
    let catalog_entry = CATALOG.iter().find(|spec| spec.def.id == tag);
    result.insert("tag".to_owned(), tag.into());
    result.insert(
        "header".to_owned(),
        catalog_entry
            .map_or_else(|| tag.to_owned(), |spec| spec.def.header.to_owned())
            .into(),
    );
    result.insert("unit".to_owned(), metric.unit.clone().into());
    for key in [
        "avg", "p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99", "min", "max", "std",
        "count", "sum", "current",
    ] {
        result.insert(key.to_owned(), Value::Null);
    }
    match stats {
        ReportStats::Distribution(stats) => {
            insert_value(&mut result, "avg", stats.avg);
            insert_value(&mut result, "min", stats.min);
            insert_value(&mut result, "max", stats.max);
            insert_value(&mut result, "std", stats.std);
            insert_value(&mut result, "sum", stats.sum);
            insert_u64(&mut result, "count", stats.count.map(|count| count as u64));
            insert_percentiles(&mut result, &stats.percentiles);
        }
        ReportStats::Scalar(stats) => {
            insert_value(&mut result, "avg", Some(stats.value));
            let count = catalog_entry
                .filter(|spec| {
                    spec.kind != MetricType::Record && matches!(spec.source, MetricSource::Computed)
                })
                .map(|_| 1);
            insert_u64(&mut result, "count", count);
        }
        ReportStats::Counter(stats) => {
            insert_value(&mut result, "avg", Some(stats.total));
        }
        ReportStats::Histogram(stats) => {
            insert_value(&mut result, "avg", stats.avg);
            insert_value(&mut result, "sum", Some(stats.sum));
            insert_u64(&mut result, "count", Some(stats.count));
            insert_percentiles(&mut result, &stats.percentiles);
        }
        ReportStats::Ratio(stats) => {
            insert_value(&mut result, "avg", Some(stats.avg));
            insert_value(&mut result, "current", Some(stats.current));
            insert_u64(&mut result, "count", Some(stats.count));
            insert_u64(&mut result, "sum", Some(stats.sum));
        }
    }
    Value::Object(result)
}

fn insert_value(result: &mut Map<String, Value>, key: &str, value: Option<ReportValue>) {
    result.insert(
        key.to_owned(),
        match value {
            Some(ReportValue::Finite(value)) => Value::from(value),
            Some(ReportValue::NonFinite(_) | ReportValue::Absent) | None => Value::Null,
        },
    );
}

fn insert_u64(result: &mut Map<String, Value>, key: &str, value: Option<u64>) {
    result.insert(key.to_owned(), value.map_or(Value::Null, Value::from));
}

fn insert_percentiles(result: &mut Map<String, Value>, values: &BTreeMap<String, ReportValue>) {
    for label in PERCENTILE_LABELS {
        insert_value(result, label, values.get(label).copied());
    }
}

fn timeslice_results(
    metrics: &BTreeMap<String, MetricEntry>,
    run_origin_utc_ns: Option<i64>,
    visibility: aiperf_core::model::report::export_config::MetricVisibility,
) -> Option<Vec<Value>> {
    let mut slices: BTreeMap<(i64, i64, bool), BTreeMap<String, Value>> = BTreeMap::new();
    for (tag, metric) in metrics {
        if CATALOG
            .iter()
            .find(|spec| spec.def.id == tag.as_str())
            .is_some_and(|spec| spec.flags.timeslice_hidden(visibility))
        {
            continue;
        }
        let Some(series) = selected_series(metric) else {
            continue;
        };
        for slice in &series.timeslices {
            // Aggregate on the original run-relative identity. Projecting to
            // epoch/null first would collapse every virtual-clock interval.
            slices
                .entry((slice.start_ns, slice.end_ns, slice.complete))
                .or_default()
                .insert(tag.clone(), metric_result(tag, metric, &slice.stats));
        }
    }
    if slices.is_empty() {
        return None;
    }
    Some(
        slices
            .into_iter()
            .map(|((start_ns, end_ns, complete), metric_results)| {
                serde_json::json!({
                    "start_ns": run_origin_utc_ns.map(|origin| origin.saturating_add(start_ns)),
                    "end_ns": run_origin_utc_ns.map(|origin| origin.saturating_add(end_ns)),
                    "is_complete": (!complete).then_some(false),
                    "metric_results": metric_results,
                })
            })
            .collect(),
    )
}

fn accuracy_metric_result(tag: &str, stats: &ReportStats) -> Value {
    let header = if tag == "accuracy.overall" {
        "Accuracy (Overall)".to_owned()
    } else if tag == "accuracy.unparsed" {
        "Accuracy Unparsed (Overall)".to_owned()
    } else if let Some(task) = tag.strip_prefix("accuracy.unparsed.task.") {
        format!("Accuracy Unparsed ({task})")
    } else if let Some(task) = tag.strip_prefix("accuracy.task.") {
        format!("Accuracy ({task})")
    } else {
        tag.to_owned()
    };
    let metric = MetricEntry {
        metric_type: "ratio",
        unit: "ratio".to_owned(),
        group: "none",
        higher_is_better: false,
        series: Vec::new(),
    };
    let mut result = metric_result(tag, &metric, stats);
    result["header"] = header.into();
    if let ReportStats::Ratio(stats) = stats {
        // The REST model carries the evaluated ratio in `current`. A zero
        // population has no rate, including OVERALL under selected
        // zero-fill; null is not a measured 0%. Keep `avg` present-null and do
        // not change the shared helper, whose other consumers intentionally omit it.
        result["current"] = if stats.count == 0 {
            Value::Null
        } else {
            serde_json::json!(stats.sum as f64 / stats.count as f64)
        };
    }
    result
}

fn phase_profile_result(
    phase: &NativePhase,
    run_origin_utc_ns: Option<i64>,
    visibility: aiperf_core::model::report::export_config::MetricVisibility,
) -> Value {
    let error_summary = phase
        .error_summary
        .iter()
        .map(|error| {
            serde_json::json!({
                "error_details": error_details(error),
                "count": error.count,
            })
        })
        .collect::<Vec<_>>();
    serde_json::json!({
        "phase_index": phase.phase_index,
        "profiling_index": phase.profiling_index,
        "phase_name": phase.phase_name.as_str(),
        "phase_kind": phase.phase_kind.as_str(),
        "records": metric_results(&phase.records, visibility),
        "start_ns": run_origin_utc_ns.and(phase.start_ns),
        "end_ns": run_origin_utc_ns.and(phase.end_ns),
        "baseline_start_ns": phase.baseline_start_ns,
        "baseline_end_ns": phase.baseline_end_ns,
        "was_cancelled": phase.was_cancelled,
        "successful_request_count": phase.successful_request_count,
        "error_request_count": phase.error_request_count,
        "error_summary": error_summary,
        "telemetry_results": phase.telemetry_results.as_ref(),
        "server_metrics_results": phase.server_metrics_results.as_ref(),
        "telemetry_warnings": phase.telemetry_warnings.as_slice(),
        "server_metrics_warnings": phase.server_metrics_warnings.as_slice(),
        "branch_stats": phase.branch_stats,
    })
}

fn error_details_with(error_type: &str, message: &str, details: Value) -> Value {
    serde_json::json!({
        "code": Value::Null,
        "type": error_type,
        "message": message,
        "cause": Value::Null,
        "cause_chain": Value::Null,
        "details": details,
    })
}

fn fatal_diagnostic(diagnostic: &aiperf_core::protocol::runner_v2::DiagnosticV2) -> Option<Value> {
    let error_type = match diagnostic.code.as_str() {
        aiperf_core::model::report::report_view::INSUFFICIENT_PROFILE_METRIC_COVERAGE => {
            "ProfileMetricCoverageError"
        }
        "profile_metric_coverage_validation_failed" => "ProfileMetricCoverageValidationError",
        _ => return None,
    };
    let details = diagnostic
        .path
        .as_ref()
        .map_or(Value::Null, |path| serde_json::json!({"path": path}));
    Some(error_details_with(error_type, &diagnostic.message, details))
}

fn error_details(error: &ReportError) -> Value {
    serde_json::json!({
        "code": error.code,
        "type": error.error_type.as_str(),
        "message": error.message.as_str(),
        "cause": error.cause.as_deref(),
        "cause_chain": error.cause_chain.as_deref(),
        "details": Value::Null,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn local_result_values_keep_five_nonfinite_or_absent_keys_null() {
        let mut result = Map::new();
        for (key, value) in [
            ("finite", Some(ReportValue::Finite(12.5))),
            ("nan", Some(ReportValue::NonFinite(f64::NAN))),
            (
                "positive_infinity",
                Some(ReportValue::NonFinite(f64::INFINITY)),
            ),
            (
                "negative_infinity",
                Some(ReportValue::NonFinite(f64::NEG_INFINITY)),
            ),
            ("absent", Some(ReportValue::Absent)),
            ("none", None),
        ] {
            insert_value(&mut result, key, value);
        }

        assert_eq!(result.len(), 6);
        assert_eq!(result.get("finite"), Some(&Value::from(12.5)));
        for key in [
            "nan",
            "positive_infinity",
            "negative_infinity",
            "absent",
            "none",
        ] {
            assert_eq!(result.get(key), Some(&Value::Null), "{key}");
        }
    }

    fn stats(count: u64, avg: f64) -> Value {
        serde_json::json!({
            "count": count,
            "avg": avg,
            "min": avg,
            "max": avg,
            "std": 0.0,
            "sum": avg * count as f64,
            "percentiles": {"p50": avg},
        })
    }

    fn distribution(count: u64, avg: f64, timeslices: Value) -> Value {
        serde_json::json!({
            "type": "distribution",
            "unit": "ms",
            "series": [{
                "stats": stats(count, avg),
                "timeslices": timeslices,
            }],
        })
    }

    fn counter(total: u64) -> Value {
        serde_json::json!({
            "type": "counter",
            "unit": "requests",
            "series": [{"stats": {"total": total}}],
        })
    }

    fn fixture() -> Value {
        serde_json::json!({
            "summary": {
                "start_time": 100,
                "end_time": 200,
                "conversations_ended_on_truncation": 2,
                "turns_skipped_on_truncation": 3,
            },
            "metrics": {
                "request_count": counter(2),
                "error_request_count": counter(1),
                "request_latency": distribution(2, 12.5, serde_json::json!([
                    {"start_ns": 150, "end_ns": 175, "complete": false,
                     "stats": stats(1, 14.0)},
                    {"start_ns": 100, "end_ns": 150, "complete": true,
                     "stats": stats(1, 11.0)},
                ])),
            },
            "warmup_metrics": {
                "request_latency": distribution(1, 5.0, serde_json::json!([])),
            },
            "errors": [{
                "code": 500,
                "type": "HTTPError",
                "message": "request failed",
                "cause": "upstream",
                "cause_chain": ["HTTPError", "IOError"],
                "count": 1,
            }],
            "skipped_context_overflow_count": 4,
            "profile_metric_coverage": [{
                "phase_name": "profiling",
                "expected_duration_seconds": 10.0,
                "required_ratio": 0.5,
                "ttft_ratio": 0.9,
                "inter_token_latency_ratio": 0.0,
            }],
            "runtime_submission_invalid_reasons": [],
            "phase_records": null,
            "pooled_spec_decode_acceptance_histogram": {"2": 3},
        })
    }

    fn native_phase(
        index: usize,
        phase_name: &str,
        phase_kind: &str,
        start_ns: i64,
        end_ns: i64,
    ) -> Value {
        serde_json::json!({
            "phase_index": index,
            "profiling_index": (phase_kind == "profiling").then_some(index),
            "phase_name": phase_name,
            "phase_kind": phase_kind,
            "records": {"request_count": counter(1)},
            "start_ns": start_ns,
            "end_ns": end_ns,
            "baseline_start_ns": null,
            "baseline_end_ns": null,
            "was_cancelled": false,
            "successful_request_count": 1,
            "error_request_count": 0,
            "error_summary": [],
            "telemetry_results": null,
            "server_metrics_results": null,
            "telemetry_warnings": [],
            "server_metrics_warnings": [],
            "branch_stats": null,
        })
    }

    #[test]
    fn ratio_sum_preserves_exact_json_integers_above_float_precision() {
        let native: NativeStats = serde_json::from_value(serde_json::json!({
            "sum": 9_007_199_254_740_993_u64,
        }))
        .expect("native ratio stats");
        match native.into_report_stats(NativeMetricType::Ratio) {
            ReportStats::Ratio(stats) => assert_eq!(stats.sum, 9_007_199_254_740_993),
            other => panic!("expected ratio stats, got {other:?}"),
        }
    }

    #[test]
    fn results_adapter_constructs_the_full_oracle_profile_results_model() {
        let converted = process_records_result(
            &fixture(),
            RuntimeResultsMetadata {
                run_origin_utc_ns: Some(1_000),
                incomplete_reason: Some("worker group 1 evicted before completion"),
                cancelled: false,
                processing_diagnostics: &[],
                visibility: Default::default(),
                artifact_root: None,
                fatal_errors: &[],
                runtime_submission_invalid_reasons: &[],
            },
        )
        .expect("convert native report");
        let inner = &converted["results"];
        let keys = inner
            .as_object()
            .expect("ProfileResults object")
            .keys()
            .map(String::as_str)
            .collect::<BTreeSet<_>>();
        assert_eq!(
            keys,
            [
                "branch_stats",
                "completed",
                "context_overflow_count",
                "conversations_ended_on_truncation",
                "end_ns",
                "error_request_count",
                "error_summary",
                "incomplete_reason",
                "is_complete",
                "metric_duration_coverage",
                "phase_records",
                "pooled_spec_decode_acceptance_histogram",
                "records",
                "runtime_submission_invalid_reasons",
                "start_ns",
                "successful_request_count",
                "timeslices",
                "total_expected",
                "turns_skipped_on_truncation",
                "warmup_records",
                "was_cancelled",
            ]
            .into_iter()
            .collect()
        );
        assert_eq!(inner["completed"], 7);
        assert!(inner["completed"].is_u64());
        assert_eq!(inner["successful_request_count"], 2);
        assert_eq!(inner["error_request_count"], 1);
        assert_eq!(inner["start_ns"], 1_100);
        assert_eq!(inner["end_ns"], 1_200);
        assert!(inner["start_ns"].is_i64());
        assert!(inner["end_ns"].is_i64());
        assert_eq!(inner["was_cancelled"], false);
        assert!(inner["was_cancelled"].is_boolean());
        assert_eq!(inner["is_complete"], false);
        assert!(inner["is_complete"].is_boolean());
        assert_eq!(
            inner["incomplete_reason"],
            "worker group 1 evicted before completion"
        );
        assert!(inner["total_expected"].is_null());

        let record = inner["records"]
            .as_array()
            .expect("metric records")
            .iter()
            .find(|record| record["tag"] == "request_latency")
            .expect("request_latency record");
        assert_eq!(record["tag"], "request_latency");
        assert_eq!(record["header"], "Request Latency");
        assert_eq!(record["unit"], "ms");
        assert_eq!(record["count"], 2);
        assert_eq!(record["sum"], 25.0);
        assert_eq!(record["p50"], 12.5);
        assert!(record.get("console_group").is_none());
        assert_eq!(inner["warmup_records"][0]["avg"], 5.0);

        let slices = inner["timeslices"].as_array().expect("timeslices");
        assert_eq!(slices.len(), 2);
        assert_eq!(slices[0]["start_ns"], 1_100);
        assert_eq!(slices[0]["end_ns"], 1_150);
        assert!(slices[0]["is_complete"].is_null());
        assert_eq!(slices[0]["metric_results"]["request_latency"]["avg"], 11.0);
        assert_eq!(slices[1]["is_complete"], false);
        assert_eq!(slices[1]["metric_results"]["request_latency"]["avg"], 14.0);

        assert_eq!(inner["error_summary"][0]["count"], 1);
        assert!(inner["error_summary"][0]["count"].is_u64());
        assert_eq!(
            inner["error_summary"][0]["error_details"]["type"],
            "HTTPError"
        );
        assert!(inner["branch_stats"].is_null());
        assert_eq!(inner["conversations_ended_on_truncation"], 2);
        assert_eq!(inner["turns_skipped_on_truncation"], 3);
        assert_eq!(inner["context_overflow_count"], 4);
        assert!(inner["metric_duration_coverage"].is_array());
        assert!(inner["runtime_submission_invalid_reasons"].is_array());
        assert!(inner["phase_records"].is_null());
        assert_eq!(inner["pooled_spec_decode_acceptance_histogram"]["2"], 3);

        assert_eq!(converted["fatal_errors"], serde_json::json!([]));
        assert_eq!(converted["errors"], serde_json::json!([]));
        let error = &inner["error_summary"][0]["error_details"];
        assert_eq!(error["code"], 500);
        assert!(error["code"].is_u64());
        assert_eq!(error["type"], "HTTPError");
        assert_eq!(error["message"], "request failed");
        assert_eq!(error["cause"], "upstream");
        assert!(error.get("count").is_none());
        assert!(error["details"].is_null());
        assert!(record["current"].is_null());
        assert!(record["p1"].is_null());
    }

    #[test]
    fn results_adapter_recorded_degradation_outranks_cancellation() {
        let converted = process_records_result(
            &fixture(),
            RuntimeResultsMetadata {
                run_origin_utc_ns: Some(10_000),
                incomplete_reason: Some("worker group 2 stalled"),
                cancelled: true,
                processing_diagnostics: &[],
                visibility: Default::default(),
                artifact_root: None,
                fatal_errors: &[],
                runtime_submission_invalid_reasons: &[],
            },
        )
        .expect("convert cancelled report");
        assert_eq!(converted["results"]["was_cancelled"], true);
        assert_eq!(converted["results"]["is_complete"], false);
        assert_eq!(
            converted["results"]["incomplete_reason"],
            "worker group 2 stalled"
        );
    }

    #[test]
    fn results_adapter_virtual_clock_returns_complete_with_null_epoch_timestamps() {
        let mut report = fixture();
        report["metrics"]["request_latency"] = distribution(
            1,
            11.0,
            serde_json::json!([{
                "start_ns": 100,
                "end_ns": 150,
                "complete": true,
                "stats": stats(1, 11.0),
            }]),
        );
        report["metrics"]["time_to_first_token"] = distribution(
            1,
            14.0,
            serde_json::json!([{
                "start_ns": 150,
                "end_ns": 175,
                "complete": true,
                "stats": stats(1, 14.0),
            }]),
        );
        let converted = process_records_result(&report, RuntimeResultsMetadata::default())
            .expect("a virtual-clock report remains available with honest null epoch fields");
        let results = &converted["results"];
        assert_eq!(results["is_complete"], true);
        assert!(results["start_ns"].is_null());
        assert!(results["end_ns"].is_null());
        let timeslices = results["timeslices"].as_array().expect("timeslices");
        assert_eq!(
            timeslices.len(),
            2,
            "distinct virtual-clock intervals must not collapse"
        );
        for slice in timeslices {
            assert!(slice["start_ns"].is_null());
            assert!(slice["end_ns"].is_null());
            assert_ne!(slice["is_complete"], false);
        }
        assert!(
            timeslices
                .iter()
                .any(|slice| slice["metric_results"].get("request_latency").is_some())
        );
        assert!(
            timeslices
                .iter()
                .any(|slice| slice["metric_results"].get("time_to_first_token").is_some())
        );
    }

    #[test]
    fn results_adapter_virtual_clock_nulls_typed_phase_bounds() {
        let mut report = fixture();
        report["phase_records"] = serde_json::json!([
            native_phase(0, "warmup", "warmup", 100, 200),
            native_phase(1, "profiling", "profiling", 200, 300),
        ]);
        let converted = process_records_result(&report, RuntimeResultsMetadata::default())
            .expect("typed virtual-clock phase records remain available");
        assert!(converted["results"]["start_ns"].is_null());
        assert!(converted["results"]["end_ns"].is_null());
        let phases = converted["results"]["phase_records"]
            .as_array()
            .expect("typed phase records");
        assert_eq!(phases.len(), 2);
        assert_eq!(phases[0]["phase_name"], "warmup");
        assert_eq!(phases[1]["phase_name"], "profiling");
        for phase in phases {
            assert!(phase["start_ns"].is_null());
            assert!(phase["end_ns"].is_null());
        }
    }

    #[test]
    fn results_adapter_virtual_clock_nulls_manifest_fallback_phase_bounds() {
        let directory = tempfile::tempdir().expect("phase artifact directory");
        for (phase_name, phase_kind, start_ns, end_ns) in [
            ("warmup", "warmup", 100, 200),
            ("profiling", "profiling", 200, 300),
        ] {
            let phase_dir = directory.path().join("phases").join(phase_name);
            std::fs::create_dir_all(&phase_dir).expect("phase directory");
            std::fs::write(phase_dir.join("profile_export_aiperf.json"), "{}")
                .expect("phase metrics");
            let manifest = serde_json::json!({
                "phase_index": (phase_kind == "profiling").then_some(1usize),
                "profiling_index": (phase_kind == "profiling").then_some(0usize),
                "phase_name": phase_name,
                "phase_kind": phase_kind,
                "start_ns": start_ns,
                "end_ns": end_ns,
                "metrics_json": format!("phases/{phase_name}/profile_export_aiperf.json"),
            });
            let manifest_path = directory.path().join("phase_manifest.json");
            let existing = std::fs::read_to_string(&manifest_path)
                .unwrap_or_else(|_| serde_json::json!({"phases": []}).to_string());
            let mut manifest_value: Value = serde_json::from_str(&existing).expect("manifest");
            manifest_value["phases"]
                .as_array_mut()
                .expect("phase list")
                .push(manifest);
            std::fs::write(manifest_path, manifest_value.to_string()).expect("write manifest");
        }
        let converted = process_records_result(
            &fixture(),
            RuntimeResultsMetadata {
                artifact_root: Some(directory.path()),
                ..RuntimeResultsMetadata::default()
            },
        )
        .expect("manifest-fallback virtual-clock phase records remain available");
        assert!(converted["results"]["start_ns"].is_null());
        assert!(converted["results"]["end_ns"].is_null());
        let phases = converted["results"]["phase_records"]
            .as_array()
            .expect("manifest phase records");
        assert_eq!(phases.len(), 2);
        for phase in phases {
            assert!(phase["start_ns"].is_null());
            assert!(phase["end_ns"].is_null());
        }
    }

    #[test]
    fn missing_phase_metadata_preserves_the_committed_root_report() {
        let directory = tempfile::tempdir().expect("artifact directory");
        std::fs::create_dir_all(directory.path().join("phases/steady"))
            .expect("valid sibling phase directory");
        std::fs::write(
            directory
                .path()
                .join("phases/steady/profile_export_aiperf.json"),
            br#"{"request_latency":{"unit":"ms","avg":12.5,"count":2,"sum":25.0,"p50":12.5}}"#,
        )
        .expect("valid sibling metrics");
        std::fs::write(
            directory.path().join("phase_manifest.json"),
            serde_json::json!({
                "phases": [
                    {"phase_name": "warmup", "phase_kind": "warmup", "start_ns": 100, "end_ns": 200, "metrics_json": "phases/warmup/missing.json"},
                    {"phase_name": "profiling", "phase_kind": "profiling", "start_ns": 200, "end_ns": 300, "metrics_json": "phases/profiling/missing.json"},
                    {"phase_name": "steady", "phase_kind": "profiling", "phase_index": 2, "profiling_index": 1, "metrics_json": "phases/steady/profile_export_aiperf.json"},
                ]
            })
            .to_string(),
        )
        .expect("manifest with unavailable metrics_json artifacts");
        let converted = process_records_result(
            &fixture(),
            RuntimeResultsMetadata {
                run_origin_utc_ns: Some(1_000),
                artifact_root: Some(directory.path()),
                ..RuntimeResultsMetadata::default()
            },
        )
        .expect("root report survives an optional phase-projection failure");
        assert_eq!(converted["results"]["start_ns"], 1_100);
        assert_eq!(converted["results"]["end_ns"], 1_200);
        assert!(
            converted["results"]["records"]
                .as_array()
                .is_some_and(|records| !records.is_empty())
        );
        let phases = converted["results"]["phase_records"]
            .as_array()
            .expect("valid sibling phase records");
        assert_eq!(phases.len(), 1);
        assert_eq!(phases[0]["phase_name"], "steady");
        assert_eq!(phases[0]["records"][0]["avg"], 12.5);
        let errors = converted["errors"].as_array().expect("phase diagnostics");
        assert_eq!(errors.len(), 2);
        assert!(errors.iter().any(|error| {
            error["type"] == "export_failed"
                && error["message"].as_str().is_some_and(|message| {
                    message.contains("warmup") && message.contains("missing.json")
                })
        }));
        assert!(errors.iter().any(|error| {
            error["type"] == "export_failed"
                && error["message"].as_str().is_some_and(|message| {
                    message.contains("profiling") && message.contains("missing.json")
                })
        }));
    }

    #[test]
    fn results_adapter_separates_processing_inference_and_fatal_error_channels() {
        let mut report = fixture();
        report["profile_metric_coverage"] = serde_json::json!([{
            "phase_name": "profiling",
            "expected_duration_seconds": 10.0,
            "required_ratio": 0.9,
            "ttft_ratio": 0.5,
            "inter_token_latency_ratio": 0.6,
        }]);
        report["errors"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "type": "ProfileMetricCoverageValidationError",
                "message": "coverage start is missing",
                "count": 1,
            }));
        report["diagnostics"] = serde_json::json!([{
            "metric": "request_error_rate",
            "reason": "derived metric failed",
            "scope": "timeslices",
        }]);
        let processing = [aiperf_core::protocol::runner_v2::DiagnosticV2 {
            code: "export_failed".to_owned(),
            message: "json exporter failed".to_owned(),
            path: None,
        }];
        let fatal = [
            aiperf_core::protocol::runner_v2::DiagnosticV2 {
                code: aiperf_core::model::report::report_view::INSUFFICIENT_PROFILE_METRIC_COVERAGE
                    .to_owned(),
                message: "runtime coverage failed".to_owned(),
                path: None,
            },
            aiperf_core::protocol::runner_v2::DiagnosticV2 {
                code: "profile_metric_coverage_validation_failed".to_owned(),
                message: "coverage start is missing".to_owned(),
                path: None,
            },
            aiperf_core::protocol::runner_v2::DiagnosticV2 {
                code: "profile_metric_coverage_validation_failed".to_owned(),
                message: "runtime validation failed".to_owned(),
                path: None,
            },
        ];
        let runtime_reasons = ["runtime_custom_reason".to_owned()];
        let converted = process_records_result(
            &report,
            RuntimeResultsMetadata {
                run_origin_utc_ns: Some(1_000),
                incomplete_reason: None,
                cancelled: false,
                processing_diagnostics: &processing,
                visibility: Default::default(),
                artifact_root: None,
                fatal_errors: &fatal,
                runtime_submission_invalid_reasons: &runtime_reasons,
            },
        )
        .expect("convert coverage failure");
        assert_eq!(converted["errors"].as_array().unwrap().len(), 2);
        assert_eq!(converted["errors"][0]["type"], "MetricDerivationError");
        assert_eq!(converted["errors"][1]["type"], "export_failed");
        assert_eq!(
            converted["fatal_errors"].as_array().unwrap().len(),
            2,
            "native per-phase failures take precedence over every runtime aggregate"
        );
        assert_eq!(
            converted["fatal_errors"][0]["type"],
            "ProfileMetricCoverageError"
        );
        assert_eq!(
            converted["fatal_errors"][1]["type"],
            "ProfileMetricCoverageValidationError"
        );
        assert_eq!(
            converted["results"]["error_summary"]
                .as_array()
                .unwrap()
                .len(),
            1,
            "coverage validation is fatal, not an ordinary inference error"
        );
        assert_eq!(converted["results"]["successful_request_count"], 2);
        assert_eq!(
            converted["results"]["error_request_count"], 1,
            "run-level coverage validation must not inflate failed requests"
        );
        assert_eq!(
            converted["results"]["completed"], 7,
            "2 successes + 1 failure + 4 skipped overflows, not another coverage error"
        );
        assert_eq!(
            converted["results"]["runtime_submission_invalid_reasons"],
            serde_json::json!([
                "insufficient_profile_metric_coverage",
                "profile_metric_coverage_validation_failed",
                "runtime_custom_reason"
            ])
        );
    }

    #[test]
    fn results_adapter_maps_runtime_coverage_when_native_failures_absent() {
        let mut report = fixture();
        report["profile_metric_coverage"] = serde_json::json!([]);
        report["errors"] = serde_json::json!([]);
        let fatal = [
            aiperf_core::protocol::runner_v2::DiagnosticV2 {
                code: aiperf_core::model::report::report_view::INSUFFICIENT_PROFILE_METRIC_COVERAGE
                    .to_owned(),
                message: "runtime coverage failed".to_owned(),
                path: None,
            },
            aiperf_core::protocol::runner_v2::DiagnosticV2 {
                code: aiperf_core::model::report::report_view::INSUFFICIENT_PROFILE_METRIC_COVERAGE
                    .to_owned(),
                message: "runtime coverage failed".to_owned(),
                path: None,
            },
            aiperf_core::protocol::runner_v2::DiagnosticV2 {
                code: "profile_metric_coverage_validation_failed".to_owned(),
                message: "runtime validation failed".to_owned(),
                path: None,
            },
        ];
        let converted = process_records_result(
            &report,
            RuntimeResultsMetadata {
                run_origin_utc_ns: Some(1_000),
                fatal_errors: &fatal,
                ..RuntimeResultsMetadata::default()
            },
        )
        .expect("convert runtime-only coverage failures");
        assert_eq!(converted["fatal_errors"].as_array().unwrap().len(), 2);
        assert_eq!(
            converted["fatal_errors"][0]["type"],
            "ProfileMetricCoverageError"
        );
        for field in ["code", "cause", "cause_chain", "details"] {
            assert_eq!(converted["fatal_errors"][0][field], Value::Null, "{field}");
        }
        assert_eq!(
            converted["fatal_errors"][1]["type"],
            "ProfileMetricCoverageValidationError"
        );
    }

    #[test]
    fn results_adapter_restores_multi_phase_records_from_the_native_report() {
        let mut report = fixture();
        let phase = |name: &str, index: usize| {
            serde_json::json!({
                "phase_index": index,
                "profiling_index": index,
                "phase_name": name,
                "phase_kind": "profiling",
                "records": {"request_count": counter(index as u64 + 1)},
                "start_ns": 10 + index as i64,
                "end_ns": 20 + index as i64,
                "baseline_start_ns": null,
                "baseline_end_ns": null,
                "was_cancelled": false,
                "successful_request_count": index + 1,
                "error_request_count": 0,
                "error_summary": [],
                "telemetry_results": (name == "first").then(|| serde_json::json!({"endpoint": "dcgm"})),
                "server_metrics_results": (name == "first").then(|| serde_json::json!({"phase": "profiling"})),
                "telemetry_warnings": [],
                "server_metrics_warnings": [],
                "branch_stats": null,
            })
        };
        report["phase_records"] = serde_json::json!([phase("first", 0), phase("second", 1)]);
        let converted = process_records_result(
            &report,
            RuntimeResultsMetadata {
                run_origin_utc_ns: Some(1_000),
                incomplete_reason: None,
                cancelled: false,
                processing_diagnostics: &[],
                visibility: Default::default(),
                artifact_root: None,
                fatal_errors: &[],
                runtime_submission_invalid_reasons: &[],
            },
        )
        .expect("convert multi-phase report");
        let phases = converted["results"]["phase_records"]
            .as_array()
            .expect("non-null multi-phase records");
        assert_eq!(phases.len(), 2);
        assert_eq!(phases[0]["phase_name"], "first");
        assert_eq!(phases[1]["phase_name"], "second");
        assert_eq!(phases[0]["records"][0]["avg"], 1.0);
        assert_eq!(phases[1]["records"][0]["avg"], 2.0);
        assert!(phases[0]["telemetry_results"].is_object());
        assert!(
            phases[0]["telemetry_results"]
                .get("schema_version")
                .is_none()
        );
        assert!(phases[0]["telemetry_results"].get("data").is_none());
        assert!(phases[0]["telemetry_results"].get("warnings").is_none());
        assert_eq!(phases[0]["telemetry_results"]["endpoint"], "dcgm");
        assert_eq!(phases[0]["server_metrics_results"]["phase"], "profiling");
        assert!(phases[0]["baseline_start_ns"].is_null());
    }

    #[test]
    fn results_adapter_falls_back_to_phase_manifest_when_native_phases_are_absent() {
        let directory = tempfile::tempdir().expect("phase artifact directory");
        std::fs::create_dir_all(directory.path().join("phases/warmup")).expect("warmup dir");
        std::fs::create_dir_all(directory.path().join("phases/profiling")).expect("profiling dir");
        for phase in ["warmup", "profiling"] {
            std::fs::write(
                directory
                    .path()
                    .join(format!("phases/{phase}/profile_export_aiperf.json")),
                br#"{"request_latency":{"unit":"ms","avg":12.5,"count":2,"sum":25.0,"p50":12.5}}"#,
            )
            .expect("phase report");
        }
        std::fs::write(
            directory.path().join("phases/warmup/gpu_telemetry.json"),
            br#"{"schema_version":1,"phase":{},"data":{"summary":{"start_time":1,"end_time":2}},"warnings":[]}"#,
        )
        .expect("telemetry");
        std::fs::write(
            directory
                .path()
                .join("phases/profiling/server_metrics.json"),
            br#"{"schema_version":1,"phase":{},"data":{"records":[]},"warnings":[]}"#,
        )
        .expect("server metrics");
        std::fs::write(
            directory.path().join("phase_manifest.json"),
            serde_json::to_string(&serde_json::json!({
                "schema_version": 1,
                "phases": [
                    {
                        "phase_index": 0,
                        "profiling_index": null,
                        "phase_name": "warmup",
                        "phase_kind": "warmup",
                        "start_ns": 1_100,
                        "end_ns": 1_200,
                        "was_cancelled": false,
                        "successful_request_count": 2,
                        "error_request_count": 0,
                        "error_summary": [],
                        "metrics_json": "phases/warmup/profile_export_aiperf.json",
                        "gpu_telemetry_json": "phases/warmup/gpu_telemetry.json",
                    },
                    {
                        "phase_index": 1,
                        "profiling_index": 0,
                        "phase_name": "profiling",
                        "phase_kind": "profiling",
                        "start_ns": 1_200,
                        "end_ns": 1_300,
                        "was_cancelled": false,
                        "successful_request_count": 2,
                        "error_request_count": 1,
                        "error_summary": [{
                            "error_details": {"code": 500, "type": "HTTPError", "message": "failed"},
                            "count": 1,
                        }],
                        "metrics_json": "phases/profiling/profile_export_aiperf.json",
                        "server_metrics_json": "phases/profiling/server_metrics.json",
                    },
                ],
            }))
            .expect("manifest JSON"),
        )
        .expect("manifest");

        let converted = process_records_result(
            &fixture(),
            RuntimeResultsMetadata {
                run_origin_utc_ns: Some(1_000),
                incomplete_reason: None,
                cancelled: false,
                processing_diagnostics: &[],
                visibility: Default::default(),
                artifact_root: Some(directory.path()),
                fatal_errors: &[],
                runtime_submission_invalid_reasons: &[],
            },
        )
        .expect("phase manifest fallback");
        let phases = converted["results"]["phase_records"]
            .as_array()
            .expect("fallback phase records");
        assert_eq!(phases.len(), 2);
        assert_eq!(phases[0]["phase_kind"], "warmup");
        assert_eq!(phases[0]["profiling_index"], Value::Null);
        assert_eq!(phases[0]["start_ns"], 1_100);
        assert_eq!(phases[0]["end_ns"], 1_200);
        assert!(phases[0]["telemetry_results"].is_object());
        assert_eq!(phases[1]["phase_kind"], "profiling");
        assert_eq!(phases[1]["profiling_index"], 0);
        assert_eq!(phases[1]["error_summary"][0]["count"], 1);
        assert_eq!(
            phases[1]["error_summary"][0]["error_details"]["type"],
            "HTTPError"
        );
        assert!(phases[1]["server_metrics_results"].is_object());
        assert!(
            phases[1]["records"]
                .as_array()
                .is_some_and(|records| !records.is_empty())
        );
        let record = &phases[1]["records"][0];
        for key in [
            "avg", "p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99", "min", "max",
            "std", "count", "sum", "current",
        ] {
            assert!(
                record.get(key).is_some(),
                "missing nullable phase statistic {key}"
            );
        }
        assert_eq!(record["avg"], 12.5);
        assert_eq!(record["p50"], 12.5);
        assert_eq!(record["count"], 2);
        assert_eq!(record["min"], Value::Null);
        assert_eq!(record["p99"], Value::Null);
        assert_eq!(record["current"], Value::Null);
    }

    /// Post-report artifact and publication failures belong to `errors`;
    /// request outcomes and unrelated terminal codes do not.
    #[test]
    fn results_errors_keep_every_artifact_processing_failure() {
        let processing = [
            "all_requests_failed",
            "export_failed",
            "server_metrics_collection_stopped",
            "reporting_failed",
            "report_commit_failed",
            "results_ready_marker_failed",
            "request_checkpoint_retire_failed",
            "execution_failed",
        ]
        .map(|code| aiperf_core::protocol::runner_v2::DiagnosticV2 {
            code: code.to_owned(),
            message: format!("{code} message"),
            path: None,
        });
        let converted = process_records_result(
            &fixture(),
            RuntimeResultsMetadata {
                run_origin_utc_ns: Some(1_000),
                incomplete_reason: None,
                cancelled: false,
                processing_diagnostics: &processing,
                visibility: Default::default(),
                artifact_root: None,
                fatal_errors: &[],
                runtime_submission_invalid_reasons: &[],
            },
        )
        .expect("convert artifact failures");
        let types = converted["errors"]
            .as_array()
            .expect("errors")
            .iter()
            .map(|error| error["type"].as_str().expect("error type"))
            .collect::<Vec<_>>();
        assert_eq!(types, ARTIFACT_PROCESSING_CODES);
        assert_eq!(
            converted["errors"][3]["message"],
            "report_commit_failed message"
        );
    }

    /// A post-run manifest entry without `metrics_json` (a failed phase
    /// metrics export, which the oracle still indexes) keeps the phase with no
    /// metric records rather than failing the whole results status.
    #[test]
    fn results_adapter_keeps_manifest_phases_whose_metrics_json_is_omitted() {
        let directory = tempfile::tempdir().expect("phase artifact directory");
        std::fs::create_dir_all(directory.path().join("phases/profiling")).expect("profiling dir");
        std::fs::write(
            directory
                .path()
                .join("phases/profiling/profile_export_aiperf.json"),
            br#"{"request_latency":{"unit":"ms","avg":7.0,"count":1}}"#,
        )
        .expect("profiling report");
        std::fs::write(
            directory.path().join("phase_manifest.json"),
            serde_json::to_string(&serde_json::json!({
                "schema_version": 1,
                "phases": [
                    // Post-run entry whose metrics export failed.
                    {
                        "phase_index": 1,
                        "profiling_index": 0,
                        "phase_name": "steady",
                        "phase_kind": "profiling",
                        "start_ns": 1_200,
                        "end_ns": 1_300,
                        "successful_request_count": 3,
                        "error_request_count": 1,
                    },
                    // A sibling whose export succeeded still reads its records.
                    {
                        "phase_index": 2,
                        "profiling_index": 1,
                        "phase_name": "profiling",
                        "phase_kind": "profiling",
                        "metrics_json": "phases/profiling/profile_export_aiperf.json",
                    },
                ],
            }))
            .expect("manifest JSON"),
        )
        .expect("manifest");

        let converted = process_records_result(
            &fixture(),
            RuntimeResultsMetadata {
                run_origin_utc_ns: Some(1_000),
                incomplete_reason: None,
                cancelled: false,
                processing_diagnostics: &[],
                visibility: Default::default(),
                artifact_root: Some(directory.path()),
                fatal_errors: &[],
                runtime_submission_invalid_reasons: &[],
            },
        )
        .expect("an omitted metrics_json must not fail the results status");
        let phases = converted["results"]["phase_records"]
            .as_array()
            .expect("fallback phase records");
        assert_eq!(phases.len(), 2);
        assert_eq!(phases[0]["phase_name"], "steady");
        assert_eq!(phases[0]["records"], serde_json::json!([]));
        assert_eq!(phases[0]["branch_stats"], Value::Null);
        assert_eq!(phases[0]["start_ns"], 1_200);
        assert_eq!(phases[0]["successful_request_count"], 3);
        assert_eq!(phases[0]["error_request_count"], 1);
        assert_eq!(phases[1]["records"][0]["tag"], "request_latency");
        assert_eq!(phases[1]["records"][0]["avg"], 7.0);
    }

    /// The engine's setup-time manifest lists authored phases before any of
    /// them runs. When it survives beside a report without native phase
    /// records, the status reports no phase records instead of inventing
    /// empty results for phases that may never have started (or a 503).
    #[test]
    fn results_adapter_ignores_a_surviving_setup_time_phase_manifest() {
        let directory = tempfile::tempdir().expect("artifact directory");
        std::fs::write(
            directory.path().join("phase_manifest.json"),
            serde_json::to_string(&serde_json::json!({
                "schema_version": 1,
                "phases": [
                    {
                        "phase_name": "ramp",
                        "phase_kind": "warmup",
                        "phase_index": 0,
                        "exclude_from_results": true,
                    },
                    {
                        "phase_name": "steady",
                        "phase_kind": "profiling",
                        "phase_index": 1,
                        "profiling_index": 0,
                        "exclude_from_results": false,
                    },
                ],
            }))
            .expect("manifest JSON"),
        )
        .expect("manifest");
        let converted = process_records_result(
            &fixture(),
            RuntimeResultsMetadata {
                run_origin_utc_ns: Some(1_000),
                incomplete_reason: None,
                cancelled: false,
                processing_diagnostics: &[],
                visibility: Default::default(),
                artifact_root: Some(directory.path()),
                fatal_errors: &[],
                runtime_submission_invalid_reasons: &[],
            },
        )
        .expect("a setup-time manifest must not fail the results status");
        assert_eq!(converted["results"]["phase_records"], Value::Null);
    }

    #[test]
    fn results_adapter_consumes_real_typed_native_report_serialization() {
        let mut summary = aiperf_core::model::metrics::AccumulatorSummary::new();
        summary.insert_finite(
            aiperf_core::model::report::metric_tag::MetricTagId::RequestCount,
            2.0,
        );
        summary.insert_finite(
            aiperf_core::model::report::metric_tag::MetricTagId::ErrorRequestCount,
            1.0,
        );
        let mut native = aiperf_core::model::metrics::NativeReport::new(&summary, None);
        native.summary.start_time = Some(100);
        native.summary.end_time = Some(200);
        native.profile_metric_coverage =
            vec![aiperf_core::model::metrics::ProfileMetricDurationCoverage {
                phase_name: "profiling".to_owned(),
                expected_duration_seconds: 10.0,
                required_ratio: 0.9,
                ttft_ratio: 0.5,
                inter_token_latency_ratio: 0.5,
            }];
        let report = serde_json::to_value(native).expect("serialize real native report");
        let converted = process_records_result(
            &report,
            RuntimeResultsMetadata {
                run_origin_utc_ns: Some(1_000),
                incomplete_reason: None,
                cancelled: false,
                processing_diagnostics: &[],
                visibility: Default::default(),
                artifact_root: None,
                fatal_errors: &[],
                runtime_submission_invalid_reasons: &[],
            },
        )
        .expect("real native report converts");
        assert_eq!(converted["results"]["completed"], 3);
        assert_eq!(converted["results"]["successful_request_count"], 2);
        assert_eq!(converted["results"]["error_request_count"], 1);
        assert_eq!(converted["fatal_errors"].as_array().unwrap().len(), 1);
        assert_eq!(
            converted["results"]["runtime_submission_invalid_reasons"],
            serde_json::json!(["insufficient_profile_metric_coverage"])
        );
        assert_eq!(converted["errors"], serde_json::json!([]));
        assert_eq!(converted["results"]["error_summary"], serde_json::json!([]));
    }

    fn scalar(value: f64, timeslices: Value) -> Value {
        serde_json::json!({
            "type": "scalar",
            "unit": "ratio",
            "series": [{"stats": {"value": value}, "timeslices": timeslices}],
        })
    }

    #[test]
    fn results_adapter_applies_visibility_accuracy_and_scalar_provenance() {
        let mut report = fixture();
        report["metrics"] = serde_json::json!({
            "request_error_rate": scalar(0.25, serde_json::json!([])),
            "total_gpu_energy": scalar(12.0, serde_json::json!([])),
            "accuracy.correct": scalar(0.5, serde_json::json!([{
                "start_ns": 100,
                "end_ns": 200,
                "complete": true,
                "stats": {"value": 0.5},
            }])),
        });
        report["warmup_metrics"] = Value::Null;
        report["accuracy"] = serde_json::json!({
            "summary": {
                "overall": {"n": 4, "correct_count": 3, "unparsed_count": 1},
                "per_task": {
                    "math": {"n": 2, "correct_count": 1, "unparsed_count": 1}
                }
            }
        });
        let convert = |visibility| {
            process_records_result(
                &report,
                RuntimeResultsMetadata {
                    run_origin_utc_ns: Some(1_000),
                    incomplete_reason: None,
                    cancelled: false,
                    processing_diagnostics: &[],
                    visibility,
                    artifact_root: None,
                    fatal_errors: &[],
                    runtime_submission_invalid_reasons: &[],
                },
            )
            .expect("convert accuracy report")
        };
        let default = convert(Default::default());
        let tags = default["results"]["records"]
            .as_array()
            .unwrap()
            .iter()
            .map(|record| record["tag"].as_str().unwrap().to_owned())
            .collect::<Vec<_>>();
        assert_eq!(
            tags,
            [
                "request_error_rate",
                "total_gpu_energy",
                "accuracy.overall",
                "accuracy.task.math",
                "accuracy.unparsed",
                "accuracy.unparsed.task.math",
            ]
        );
        assert!(default["results"]["timeslices"].is_null());
        assert_eq!(default["results"]["records"][0]["count"], 1);
        assert!(default["results"]["records"][1]["count"].is_null());
        assert_eq!(
            default["results"]["records"][2]["header"],
            "Accuracy (Overall)"
        );
        assert_eq!(default["results"]["records"][2]["count"], 4);
        assert_eq!(default["results"]["records"][2]["sum"], 3);
        assert!(default["results"]["records"][2]["avg"].is_null());
        assert_eq!(default["results"]["records"][2]["current"], 0.75);
        assert_eq!(default["results"]["records"][3]["current"], 0.5);
        assert_eq!(default["results"]["records"][4]["current"], 0.25);
        assert_eq!(default["results"]["records"][5]["current"], 0.5);
        for tag in [
            "accuracy.overall",
            "accuracy.unparsed",
            "accuracy.task.empty",
        ] {
            let empty = accuracy_metric_result(
                tag,
                &ReportStats::Ratio(ReportRatioStats {
                    count: 0,
                    sum: 0,
                    avg: ReportValue::NonFinite(f64::NAN),
                    current: ReportValue::NonFinite(f64::NAN),
                }),
            );
            assert!(
                empty.get("current").is_some_and(Value::is_null),
                "{tag} must carry an explicit null current, not a missing key or zero rate"
            );
            assert!(
                empty.get("avg").is_some_and(Value::is_null),
                "{tag} avg must be present-null"
            );
        }

        let visible = convert(
            aiperf_core::model::report::export_config::MetricVisibility {
                dev_mode: true,
                show_internal_metrics: true,
                show_experimental_metrics: true,
            },
        );
        assert!(
            visible["results"]["records"]
                .as_array()
                .unwrap()
                .iter()
                .any(|record| record["tag"] == "accuracy.correct")
        );
        assert_eq!(
            visible["results"]["timeslices"][0]["metric_results"]["accuracy.correct"]["avg"],
            0.5
        );
    }
}
