// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! AIPerf v1 summary sink.
//!
//! Emits Native JSON schema 1.8 (selected AgentX schema 1.4) and the CSV summary, named
//! `profile_export_aiperf.{json,csv}` when no stem is authored and
//! `<stem>.{json,csv}` under an authored stem. JSON uses
//! two-space indentation, shortest-round-trip floats, insertion-ordered fields,
//! and no trailing newline. Declared metrics precede extra tags; native-only
//! metrics, plus the keys the reference omits or declares late, follow every
//! key the reference emits at the same point. Per-metric keys
//! are ordered `unit, avg, p1, p5, p10, p25, p50, p75, p90, p95, p99, min, max,
//! std, count, sum`; scalar `count` is omitted.
//! - Value shapes per native metric type: distribution →
//!   count/avg/min/max/std/sum/percentiles;
//!   scalar → avg only; counter → avg=total (matching the oracle's
//!   avg-only aggregate JSON shape); histogram → count/sum/avg/percentiles.
//!
//! Present non-finite values are JSON null and empty in CSV; absent values remain
//! omitted. A genuine adjusted latency's uncomputed non-finite `std` is the
//! exception: summary JSON omits it like the oracle's explicit `None`.
//! Configured internal and
//! experimental tags are omitted. CSV separates metrics with percentiles from
//! scalar system metrics, sorts rows by tag, inserts one blank record between
//! sections, renders missing numbers empty and finite numbers to two decimals,
//! and omits `count` and `requests` units from display names.
//!
//! Accuracy runs add the oracle's `accuracy.overall`, `accuracy.task.<t>`,
//! `accuracy.unparsed`, and `accuracy.unparsed.task.<t>` rows to both
//! artifacts (see [`accuracy_rows`]). They carry `unit="ratio"`, the evaluated
//! population as `count`, and the numerator as `sum`, with no `avg` — so the
//! JSON object is `{unit, count, sum}` and the CSV value cell is empty.
//!
//! # Extension seam
//! Every new summary artifact is a new [`Exporter`]; this module owns only the
//! v1 JSON/CSV projection and stays a pure function of the finalized
//! [`aiperf_core::model::metrics::NativeReport`].

mod selected_errors;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use anyhow::Context as _;
use indexmap::IndexMap;

use crate::export::{ExportConfig, Exporter, crlf_csv_writer};
use crate::report::model::exporter::FileExport;
use crate::report::model::exporter::FileExportOrder;
use aiperf_core::model::metrics::catalog::{CATALOG, MetricType};
use aiperf_core::model::metrics::export_order::MetricExportOrder;
use aiperf_core::model::report::aggregate_output::RunSummaryObservation;
use aiperf_core::model::report::aggregate_output::SummaryMetricObservation;
use aiperf_core::model::report::aggregate_output::SummaryStat;
use aiperf_core::model::report::export_config::export_artifact_path;
use aiperf_core::model::report::export_sdk::helpers::normalize_endpoint_display;
use aiperf_core::model::report::report_output::BranchStats;
use aiperf_core::model::report::report_output::MetricEntry;
use aiperf_core::model::report::report_output::MetricSeries;
use aiperf_core::model::report::report_output::ReportError;
use aiperf_core::model::report::report_output::ReportGpuTelemetryFailure;
use aiperf_core::model::report::report_output::ReportGpuTelemetryStatus;
use aiperf_core::model::report::report_output::ReportStats;
use aiperf_core::model::report::report_output::ReportSummary;
use aiperf_core::model::report::report_output::ReportValue;
use aiperf_core::model::report::report_view::ReportView;
use chrono::{Local, TimeZone};
use serde::Serialize;
use serde::ser::SerializeMap;
use serde_json::{Map, Value};

/// AIPerf v1 summary-export policy. An absent `stem` writes the default
/// `profile_export_aiperf.{json,csv}`; an authored stem writes
/// `<stem>.{json,csv}`.
///
/// The report cannot reconstruct the caller-owned run envelope.
use aiperf_core::model::report::export_config::GenaiPerfExportConfig;
use aiperf_core::model::report::export_config::MetricVisibility;

/// JSON export schema version, independent of native report schema 2.0.
///
/// 1.6 adds `server_metrics_error_summary`. 1.7 adds the
/// `end_conversation_on_truncation` counters
/// (`conversations_ended_on_truncation` / `turns_skipped_on_truncation`), which
/// the run-level report summary supplies only when the option is on.
/// 1.8 adds the drained-join diagnostic to branch_stats.
const JSON_SCHEMA_VERSION: &str = "1.8";

/// The default stem used only when no stem is authored: the summary files
/// carry the `_aiperf` infix (`profile_export_aiperf.{json,csv}`). An authored
/// stem never carries the infix — even one equal to this value — matching
/// Python's `ArtifactsConfig._base()`, which keys on `prefix is not None`.
///
/// `aiperf_core::config::model::artifacts::DEFAULT_EXPORT_STEM` holds the same
/// value for the typed config model; the two constants are kept in sync
/// manually.
pub const DEFAULT_STEM: &str = "profile_export";

/// Declared metric-field order (the reference `JsonExportData` metric fields).
/// Extra report metrics follow in the reference's summary emission order
/// ([`aiperf_core::model::metrics::export_order::MetricExportOrder::summary`]).
const JSON_METRIC_ORDER: &[&str] = &[
    "request_throughput",
    "request_latency",
    "request_count",
    "time_to_first_token",
    "time_to_second_token",
    "inter_token_latency",
    "output_token_throughput",
    "output_token_throughput_per_user",
    "full_decode_duration",
    "full_response_inter_token_latency",
    "full_response_output_token_throughput_per_user",
    "output_sequence_length",
    "input_sequence_length",
    "goodput",
    "good_request_count",
    "output_token_count",
    "reasoning_token_count",
    "min_request_timestamp",
    "max_response_timestamp",
    "inter_chunk_latency",
    "total_output_tokens",
    "total_reasoning_tokens",
    "benchmark_duration",
    "total_isl",
    "total_osl",
    "error_request_count",
    "error_isl",
    "total_error_isl",
];

/// Percentile labels in artifact order.
const PERCENTILE_LABELS: [&str; 9] = ["p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99"];

/// CSV request-section stat order.
const STAT_KEYS: [&str; 14] = [
    "avg", "min", "max", "sum", "p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99", "std",
];

/// The AIPerf v1 summary compat [`Exporter`].
pub struct GenaiPerfV1Exporter;

impl Exporter for GenaiPerfV1Exporter {
    fn name(&self) -> &'static str {
        "genai_perf_v1"
    }

    fn enabled(&self, cfg: &ExportConfig) -> bool {
        cfg.genai_perf.enabled
    }

    fn export(
        &self,
        report: &dyn ReportView,
        artifact_dir: &Path,
        cfg: &ExportConfig,
    ) -> anyhow::Result<()> {
        let base = summary_base(cfg)?;

        // The authored `artifacts.summary` gate reaches only the JSON (the
        // `enabled`/`json` policy flags); the CSV summary ships regardless,
        // matching the oracle's `ArtifactsConfig.summary` contract. Writing an
        // unrequested artifact is as wrong as dropping a requested one.
        let mut written = Vec::new();
        if cfg.genai_perf.json {
            let json = render_json(report, &cfg.genai_perf, cfg.visibility)?;
            let path = export_artifact_path(artifact_dir, &format!("{base}.json"))?;
            std::fs::write(&path, json)?;
            written.push(path);
        }
        if cfg.genai_perf.csv {
            let csv = render_csv(report, &cfg.genai_perf, cfg.visibility)?;
            let path = export_artifact_path(artifact_dir, &format!("{base}.csv"))?;
            std::fs::write(&path, csv)?;
            written.push(path);
        }
        if !written.is_empty() {
            // The written artifact names, at DEBUG: the default
            // console follows the oracle, which lists exported files in its
            // end-of-run summary rather than as a log line.
            tracing::debug!(
                artifacts = %written
                    .iter()
                    .map(|path| path.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", "),
                "Exports written to"
            );
        }
        Ok(())
    }

    /// Oracle `MetricsCsvExporter` (never disabled) and `MetricsJsonExporter`
    /// (disabled unless `artifacts.summary` includes JSON — natively the
    /// `json` flag). An invalid stem names no path, so nothing is announced.
    fn announced_files(&self, _report: &dyn ReportView, cfg: &ExportConfig) -> Vec<FileExport> {
        let Ok(base) = summary_base(cfg) else {
            return Vec::new();
        };
        let mut files = Vec::new();
        if cfg.genai_perf.csv {
            files.push(FileExport::new(
                FileExportOrder::SummaryCsv,
                format!("{base}.csv"),
            ));
        }
        if cfg.genai_perf.json {
            files.push(FileExport::new(
                FileExportOrder::SummaryJson,
                format!("{base}.json"),
            ));
        }
        files
    }
}

crate::register_exporter!(crate::report::model::exporter::ExporterRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::export::BuiltinExportersMarker>(),
    origin: crate::report::model::exporter::DeclarationOrigin {
        module: module_path!(),
        implementation: "GenaiPerfV1Exporter",
    },
    id: "genai_perf_v1",
    emit_order: 0,
    register: |registry| {
        registry.register_declared_exporter(
            "genai_perf_v1",
            0,
            std::sync::Arc::new(GenaiPerfV1Exporter),
        )
    },
});

/// Summary file stem. The `_aiperf` infix appears for an
/// unset stem only (`profile_export_aiperf.{json,csv}`). Any authored stem
/// renames the pair without it (`<stem>.{json,csv}`) — even `profile_export`
/// itself — matching Python's `ArtifactsConfig._base()`, which keys on
/// `prefix is not None`. Export and file announcements share this resolver.
fn summary_base(cfg: &ExportConfig) -> anyhow::Result<String> {
    match cfg.genai_perf.stem.as_deref() {
        Some(stem) => {
            // Path-traversal guard: the stem is a filename stem, never a path.
            // `:` is refused on every platform: on Windows `C:foo` is a drive
            // prefix and `PathBuf::push` would replace the artifact directory
            // with it, and on Unix the same rule keeps the accepted set
            // identical across hosts.
            if stem.is_empty()
                || stem.contains(['/', '\\', ':'])
                || stem.contains("..")
                || stem.contains('\0')
                || stem.chars().any(char::is_control)
            {
                anyhow::bail!(
                    "invalid genai-perf export stem {stem:?}: must be a bare filename stem"
                );
            }
            Ok(stem.to_owned())
        }
        None => Ok(format!("{DEFAULT_STEM}_aiperf")),
    }
}

/// One report metric projected into the flat v1 stat set. `None` is absent;
/// `Some(ReportValue::NonFinite(_))` is present as JSON `null` and as an empty
/// summary CSV cell. GPU telemetry retains its separate literal-token contract.
struct Projected {
    header: String,
    unit: String,
    avg: Option<ReportValue>,
    percentiles: [Option<ReportValue>; 9],
    min: Option<ReportValue>,
    max: Option<ReportValue>,
    std: Option<ReportValue>,
    count: Option<u64>,
    sum: Option<ReportValue>,
    /// Integer numerator of a block-accumulator ratio (the oracle's integer
    /// `sum` for `theoretical_prefix_cache_hit`); serialized as a JSON
    /// integer, not a float.
    int_sum: Option<u64>,
}

impl Projected {
    /// True when any percentile is present, selecting the request section.
    fn has_percentiles(&self) -> bool {
        self.percentiles.iter().any(Option::is_some)
    }
}

/// Select the sole series or unique unlabeled aggregate. Degenerate shapes omit
/// only that metric.
fn summary_series(entry: &MetricEntry) -> Option<&MetricSeries> {
    match crate::export::summary_series(&entry.series) {
        crate::export::SummarySeries::Selected(series) => Some(series),
        _ => None,
    }
}

/// Project one report metric into the flat stat set, applying the native
/// metric-type value shape and the `count`-drop rule for scalar metrics.
/// The metric catalog controls display and `count` omission.
/// Metrics without a usable series are skipped.
fn project(name: &str, entry: &MetricEntry) -> Option<Projected> {
    let series = summary_series(entry)?;
    let spec = CATALOG.iter().find(|spec| spec.def.id == name);
    let header = spec
        .map(|spec| spec.def.header.to_owned())
        .unwrap_or_else(|| name.to_owned());
    let mut projected = project_stats(&series.stats, entry.unit.clone(), header)?;

    // The oracle's adjusted-latency producer clamps an inf-containing std to
    // None. Summary JSON drops that key under exclude_none; native-v2 retains
    // its authoritative non-finite null, and other metrics keep their own nulls.
    // finite_guarded covers both NonFinite and a defensively mislabeled
    // Finite(NaN/inf) payload, matching the timeslice classification.
    if crate::export::is_error_adjusted_latency(name)
        && projected
            .std
            .is_some_and(|value| crate::export::finite_guarded(value).is_none())
    {
        projected.std = None;
    }

    // Scalar metrics omit their trivial count of one. A block-accumulator
    // ratio count is the real total-block denominator and stays.
    if !matches!(series.stats, ReportStats::Ratio(_))
        && spec.is_some_and(|spec| matches!(spec.kind, MetricType::Aggregate | MetricType::Derived))
    {
        projected.count = None;
    }

    Some(projected)
}

/// Replace only the selected effective-latency population; never infer it from
/// an already success-masked Native distribution.
fn apply_agentx_effective_latency(
    stats: Option<&ReportStats>,
    collected: &mut Vec<(String, Projected)>,
) {
    collected.retain(|(name, _)| name != "effective_latency" && name != "adj_effective_latency");
    if let Some(stats) = stats
        && let Some(projected) = project_stats(
            stats,
            "ms".to_owned(),
            "Effective Latency (CO-aware)".to_owned(),
        )
    {
        collected.push(("effective_latency".to_owned(), projected));
    }
}

/// Supply the selected oracle's empty sweep curves without changing native metrics.
fn add_agentx_empty_curves(
    metrics: &BTreeMap<String, MetricEntry>,
    collected: &mut Vec<(String, Projected)>,
) {
    // Typed presence matters: a successful count with ambiguous series can be
    // omitted by JSON projection, but it still rules out an error-only phase.
    if metrics.contains_key("request_count") {
        return;
    }
    let Some(series) = metrics.get("error_request_count").and_then(summary_series) else {
        return;
    };
    let total = match &series.stats {
        ReportStats::Counter(stats) => stats.total,
        ReportStats::Scalar(stats) => stats.value,
        _ => return,
    };
    if !matches!(total, ReportValue::Finite(value) if value.is_finite() && value > 0.0) {
        return;
    }
    const EMPTY_CURVES: &[(&str, &str)] = &[
        ("effective_decode_concurrency", "requests"),
        ("effective_decode_throughput", "tokens/sec"),
        ("effective_decode_throughput_per_user", "tokens/sec/user"),
        ("effective_prefill_concurrency", "requests"),
        ("effective_prefill_throughput", "tokens/sec"),
        ("effective_prefill_throughput_per_user", "tokens/sec/user"),
        ("effective_total_throughput", "tokens/sec"),
        ("tokens_in_flight", "tokens"),
        ("active_decode_throughput", "tokens/sec"),
        ("active_decode_throughput_per_user", "tokens/sec/user"),
        ("active_prefill_throughput", "tokens/sec"),
        ("active_prefill_throughput_per_user", "tokens/sec/user"),
        ("active_total_throughput", "tokens/sec"),
    ];
    for &(tag, unit) in EMPTY_CURVES {
        // Never replace an observed curve, including an unprojectable extension.
        if metrics.contains_key(tag) {
            continue;
        }
        let zero = Some(ReportValue::Finite(0.0));
        collected.push((
            tag.to_owned(),
            Projected {
                header: tag.to_owned(),
                unit: unit.to_owned(),
                avg: zero,
                percentiles: PERCENTILE_LABELS.map(|label| {
                    matches!(label, "p50" | "p90" | "p95" | "p99")
                        .then_some(ReportValue::Finite(0.0))
                }),
                min: zero,
                max: zero,
                std: zero,
                count: None,
                sum: None,
                int_sum: None,
            },
        ));
    }
}

/// Map one series' [`ReportStats`] into the flat v1 stat set, applying the
/// native metric-type value shape. Scalar `count` omission is applied by the caller.
fn project_stats(stats: &ReportStats, unit: String, header: String) -> Option<Projected> {
    let mut projected = Projected {
        header,
        unit,
        avg: None,
        percentiles: [None; 9],
        min: None,
        max: None,
        std: None,
        count: None,
        sum: None,
        int_sum: None,
    };

    match stats {
        ReportStats::Distribution(stats) => {
            projected.avg = stats.avg;
            projected.min = stats.min;
            projected.max = stats.max;
            projected.std = stats.std;
            projected.sum = stats.sum;
            projected.count = stats.count.map(|count| count as u64);
            for (index, label) in PERCENTILE_LABELS.iter().enumerate() {
                projected.percentiles[index] = stats.percentiles.get(*label).copied();
            }
        }
        ReportStats::Scalar(stats) => {
            // Oracle parity: the accumulator's scalar branch builds
            // `MetricResult(avg=value, count=1)` and `to_json_result` drops
            // the trivial count, leaving `{unit, avg}` — no synthesized
            // min/max.
            projected.avg = Some(stats.value);
        }
        ReportStats::Counter(stats) => {
            // Oracle parity: aggregate counters carry avg only; min/max/sum
            // stay absent rather than replaying the total.
            projected.avg = Some(stats.total);
        }
        ReportStats::Histogram(stats) => {
            projected.count = Some(stats.count);
            projected.sum = Some(stats.sum);
            projected.avg = stats.avg;
            for (index, label) in PERCENTILE_LABELS.iter().enumerate() {
                projected.percentiles[index] = stats.percentiles.get(*label).copied();
            }
        }
        ReportStats::Ratio(stats) => {
            // The oracle's block-accumulator shape: integer total/hit counts
            // and the percentage as avg; no extrema, spread, or percentiles,
            // and `current` stays internal (the oracle's JSON stat set drops
            // it through `STAT_KEYS`).
            projected.avg = Some(stats.avg);
            projected.count = Some(stats.count);
            projected.int_sum = Some(stats.sum);
        }
    }

    Some(projected)
}

/// Collect exportable metrics in alphabetical report order after catalog filtering.
fn collect_metrics(
    metrics: &BTreeMap<String, MetricEntry>,
    visibility: MetricVisibility,
) -> Vec<(String, Projected)> {
    metrics
        .iter()
        .filter_map(|(name, entry)| {
            if crate::export::is_hidden_metric(name, visibility) {
                return None;
            }
            project(name, entry).map(|projected| (name.clone(), projected))
        })
        .collect()
}

/// The oracle's `accuracy.*` metric rows for the standard summary export.
///
/// The oracle keeps its accuracy summary on a dedicated channel and then
/// materializes it into `ProfileResults.records` at the end of the run
/// (`system_controller._inject_accuracy_results_into_records`), so the perf
/// CSV and JSON exporters render these rows as ordinary metrics.
/// `AccuracySummary.to_metric_results` fixes the order: overall, tasks sorted,
/// unparsed overall, unparsed tasks sorted. Each row carries `unit="ratio"`,
/// the evaluated population as `count`, and the numerator as `sum`; `avg` is
/// never set, so the JSON object is exactly `{unit, count, sum}` and the CSV
/// system row's value cell is empty. Overall and unparsed rows are emitted
/// whenever the overall population is non-empty or any per-task row exists;
/// per-task rows are emitted for every task in the summary, including an
/// all-zero one.
///
/// The rows are appended after [`collect_metrics`]' visibility filter instead
/// of being projected from the report's metric map, so catalog flags cannot
/// drop them: `accuracy.unparsed` does carry a retired, producer-less INTERNAL
/// catalog row, and the oracle emits it anyway. No accuracy tag is in
/// `NATIVE_ONLY_METRICS`, so they sort with the reference-emitted rows,
/// matching the oracle's alphabetical system-section order.
fn accuracy_rows(report: &dyn ReportView) -> Vec<(String, Projected)> {
    let Some(analysis) = report.accuracy() else {
        return Vec::new();
    };
    let summary = &analysis.summary;
    let mut rows = Vec::with_capacity(2 + 2 * summary.per_task.len());
    if summary.overall.n > 0 || !summary.per_task.is_empty() {
        rows.push(accuracy_row(
            "accuracy.overall".to_owned(),
            "Accuracy (Overall)".to_owned(),
            summary.overall.n,
            summary.overall.correct_count,
        ));
    }
    for (task, rollup) in &summary.per_task {
        rows.push(accuracy_row(
            format!("accuracy.task.{}", task.as_str()),
            format!("Accuracy ({})", task.as_str()),
            rollup.n,
            rollup.correct_count,
        ));
    }
    if summary.overall.n > 0 || !summary.per_task.is_empty() {
        rows.push(accuracy_row(
            "accuracy.unparsed".to_owned(),
            "Accuracy Unparsed (Overall)".to_owned(),
            summary.overall.n,
            summary.overall.unparsed_count,
        ));
    }
    for (task, rollup) in &summary.per_task {
        rows.push(accuracy_row(
            format!("accuracy.unparsed.task.{}", task.as_str()),
            format!("Accuracy Unparsed ({})", task.as_str()),
            rollup.n,
            rollup.unparsed_count,
        ));
    }
    rows
}

/// One `accuracy.*` row in the oracle's `MetricResult` shape.
fn accuracy_row(
    tag: String,
    header: String,
    count: usize,
    numerator: usize,
) -> (String, Projected) {
    (
        tag,
        Projected {
            header,
            unit: "ratio".to_owned(),
            avg: None,
            percentiles: [None; 9],
            min: None,
            max: None,
            std: None,
            count: Some(count as u64),
            sum: None,
            int_sum: Some(numerator as u64),
        },
    )
}

/// Project the canonical finite v1 summary statistics from a finalized report.
///
/// This shares `collect_metrics` and `project` with the visible v1
/// exporter, so aggregation cannot include a metric or value the ordinary
/// summary would filter out. Counts remain available for the single-trial
/// sweep projection; confidence aggregation explicitly ignores them because
/// Python's `STAT_KEYS` contract does not aggregate counts across trials.
///
/// The oracle's `accuracy.*` rows are appended from
/// [`aiperf_core::model::report::accuracy_rows::accuracy_metric_rows`] rather than read from the
/// report's metric map, exactly as the summary renderers do: they are
/// materialized into `ProfileResults.records` from a dedicated channel, so no
/// catalog flag may drop them. Without this the sweep aggregate loses the
/// accuracy rows the oracle aggregates.
pub fn summary_observation(
    report: &dyn ReportView,
    visibility: MetricVisibility,
) -> RunSummaryObservation {
    let mut collected = collect_metrics(report.metrics(), visibility);
    collected.extend(
        aiperf_core::model::report::accuracy_rows::accuracy_metric_rows(report)
            .into_iter()
            .filter_map(|(name, stats)| {
                project_stats(&stats, "ratio".to_owned(), name.clone())
                    .map(|projected| (name, projected))
            }),
    );
    let metrics = collected
        .into_iter()
        .filter_map(|(name, projected)| {
            let mut stats = BTreeMap::new();
            for stat in [
                SummaryStat::Avg,
                SummaryStat::Min,
                SummaryStat::Max,
                SummaryStat::Sum,
                SummaryStat::Count,
                SummaryStat::P1,
                SummaryStat::P5,
                SummaryStat::P10,
                SummaryStat::P25,
                SummaryStat::P50,
                SummaryStat::P75,
                SummaryStat::P90,
                SummaryStat::P95,
                SummaryStat::P99,
                SummaryStat::Std,
            ] {
                if let Some(value) = stat_value(&projected, stat.as_str())
                    && value.is_finite()
                {
                    stats.insert(stat, value);
                }
            }
            (!stats.is_empty()).then_some((
                name,
                SummaryMetricObservation {
                    unit: projected.unit,
                    stats,
                },
            ))
        })
        .collect();
    RunSummaryObservation {
        dataset_provenance: None,
        metrics,
        submission: None,
    }
}

/// Fold runtime facts into the caller's static scenario verdict.
pub fn run_submission(
    report: &dyn ReportView,
    envelope: &aiperf_core::model::report::export_config::GenaiPerfEnvelope,
) -> Option<aiperf_core::model::report::aggregate_output::ScenarioSubmission> {
    run_submission_inputs(report, envelope)
        .map(|inputs| inputs.evaluate(context_overflow_rate_limit()))
}

/// Resolve the shared single-run and aggregate overflow-rate threshold.
pub fn context_overflow_rate_limit() -> f64 {
    std::env::var("AIPERF_AGENTX_CONTEXT_OVERFLOW_RATE_LIMIT")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|value| value.is_finite() && *value >= 0.0)
        .unwrap_or(0.01)
}

/// Retain separate validator and runtime inputs before evaluating the verdict.
pub fn run_submission_inputs(
    report: &dyn ReportView,
    envelope: &aiperf_core::model::report::export_config::GenaiPerfEnvelope,
) -> Option<aiperf_core::model::report::aggregate_output::ScenarioSubmissionInputs> {
    let validator_submission = envelope.submission.clone()?;
    let count = |tag: &str| {
        report
            .metrics()
            .get(tag)
            .and_then(|entry| project(tag, entry))
            .and_then(|metric| stat_value(&metric, "avg"))
            .filter(|value| value.is_finite())
            .unwrap_or(0.0)
            .max(0.0) as u64
    };
    let skipped = report.skipped_context_overflow_count();
    Some(
        aiperf_core::model::report::aggregate_output::ScenarioSubmissionInputs {
            validator_submission,
            total_responses: count("request_count")
                .saturating_add(count("error_request_count"))
                .saturating_add(skipped),
            // The authoritative report already folded the skip path into this
            // metric at construction. Only `total_responses` still adds the
            // side channel: skip-path records never reach either request
            // count, so the denominator would undercount without it.
            context_overflow_count: {
                let projected = count("context_overflow_count");
                if projected == 0 && skipped > 0 {
                    // The fold lives in the metric's unlabeled aggregate;
                    // ambiguous unlabeled inference series can suppress the
                    // projection — read that aggregate's total rather than
                    // losing the folded count.
                    report
                        .metrics()
                        .get("context_overflow_count")
                        .and_then(|entry| entry.series.first())
                        .filter(|series| series.labels.is_none())
                        .and_then(|series| match &series.stats {
                            ReportStats::Counter(stats) => match stats.total {
                                ReportValue::Finite(total) => Some(total),
                                _ => None,
                            },
                            _ => None,
                        })
                        .filter(|value| value.is_finite() && *value >= 0.0)
                        .unwrap_or(projected as f64) as u64
                } else {
                    projected
                }
            },
            was_cancelled: report.run_summary().was_cancelled,
            runtime_invalid_reasons: envelope.runtime_submission_invalid_reasons.clone(),
        },
    )
}

/// Build one metric's JSON object in `JsonMetricResult` field order, omitting
/// absent fields (`exclude_none`).
fn metric_object(projected: &Projected) -> Value {
    let mut object = Map::new();
    object.insert("unit".to_owned(), Value::String(projected.unit.clone()));
    insert_number(&mut object, "avg", projected.avg);
    for (index, label) in PERCENTILE_LABELS.iter().enumerate() {
        insert_number(&mut object, label, projected.percentiles[index]);
    }
    insert_number(&mut object, "min", projected.min);
    insert_number(&mut object, "max", projected.max);
    insert_number(&mut object, "std", projected.std);
    if let Some(count) = projected.count {
        object.insert("count".to_owned(), Value::from(count));
    }
    match projected.int_sum {
        Some(sum) => {
            object.insert("sum".to_owned(), Value::from(sum));
        }
        None => insert_number(&mut object, "sum", projected.sum),
    }
    Value::Object(object)
}

/// Insert a present JSON number or null, omitting only absent statistics.
fn insert_number(object: &mut Map<String, Value>, key: &str, value: Option<ReportValue>) {
    if let Some(value) = value {
        object.insert(
            key.to_owned(),
            match value {
                ReportValue::Finite(number) => {
                    serde_json::Number::from_f64(number).map_or(Value::Null, Value::Number)
                }
                // JSON has no non-finite number and the oracle's
                // `scrub_non_finite` maps both states to null; the key stays
                // present, which is what distinguishes a slot from no slot.
                ReportValue::NonFinite(_) | ReportValue::Absent => Value::Null,
            },
        );
    }
}

/// One GPU accumulated across the report's metric series, in first-seen order.
struct TelemetryGpu {
    gpu_index: i64,
    gpu_name: String,
    gpu_uuid: String,
    platform: String,
    hostname: Option<String>,
    namespace: Option<String>,
    pod_name: Option<String>,
    /// `metric_name -> JsonMetricResult` object, inserted in report (alphabetical) order.
    metrics: Map<String, Value>,
}

/// One DCGM endpoint accumulated across the report's metric series, keyed by
/// raw scrape URL in first-seen order; the `summary` endpoint lists reuse it.
struct TelemetryEndpoint {
    /// GPU accumulators keyed by UUID, in first-seen order.
    gpus: IndexMap<String, TelemetryGpu>,
}

type TelemetryCsvKey = (String, String, String, &'static str);

/// JSON telemetry plus the original non-finite CSV spellings that JSON null
/// cannot carry. Keys are normalized endpoint, GPU index key, metric, and stat.
struct TelemetryProjection {
    value: Value,
    nonfinite_csv: BTreeMap<TelemetryCsvKey, String>,
}

/// Render one phase's GPU observability artifact, omitting empty telemetry.
/// The GPU data projection is shared with the top-level summary; the envelope
/// follows the oracle's sorted, indented per-phase observability exports.
pub fn phase_gpu_telemetry_json(
    header: &crate::export::server_metrics::PhaseExportHeader,
    report: &dyn ReportView,
) -> Option<String> {
    let data = render_telemetry_data(report)?;
    let payload = serde_json::json!({
        "schema_version": 1,
        "phase": header,
        "data": data,
        "warnings": [],
    });
    // `{:#}` is serde_json's pretty printer, identical to `to_string_pretty`.
    let mut content = format!("{:#}", crate::export::server_metrics::sort_keys(payload));
    content.push('\n');
    Some(content)
}

/// Project the report's GPU-telemetry series into the summary telemetry shape. A series is
/// GPU telemetry iff it carries an `endpoint_url` and string `gpu` / `gpu_uuid`
/// / `model_name` labels — this excludes request metrics and the unlabeled
/// `total_gpu_*` aggregates while naturally including custom (`sm_clock`, …)
/// signals. Grouping is by `endpoint_url` then `gpu_uuid`, both in first-seen
/// order with no sorting; per-metric objects reuse `project_stats` +
/// `metric_object` so gauge/counter rendering is byte-identical to the
/// top-level metrics. Returns `None` when the run collected no GPU telemetry, so
/// the caller omits the whole block (`exclude_none`).
fn render_telemetry_data(report: &dyn ReportView) -> Option<Value> {
    render_telemetry_projection(report).map(|projection| projection.value)
}

fn render_telemetry_projection(report: &dyn ReportView) -> Option<TelemetryProjection> {
    let mut nonfinite_csv = BTreeMap::new();
    let mut endpoints: IndexMap<String, TelemetryEndpoint> = IndexMap::new();

    for (name, entry) in report.metrics() {
        for series in &entry.series {
            let Some(labels) = &series.labels else {
                continue;
            };
            let Some(endpoint_url) = &series.endpoint_url else {
                continue;
            };
            // Required GPU-identity labels; a series missing any is not telemetry.
            let (Some(gpu_label), Some(gpu_uuid), Some(model_name)) = (
                labels.get("gpu"),
                labels.get("gpu_uuid"),
                labels.get("model_name"),
            ) else {
                continue;
            };
            // Best-effort export skips a malformed index rather than aborting.
            let Ok(gpu_index) = gpu_label.parse::<i64>() else {
                continue;
            };
            if gpu_index < 0 {
                continue;
            }
            let Some(projected) = project_stats(&series.stats, entry.unit.clone(), name.clone())
            else {
                continue;
            };

            let endpoint =
                endpoints
                    .entry(endpoint_url.clone())
                    .or_insert_with(|| TelemetryEndpoint {
                        gpus: IndexMap::new(),
                    });
            let gpu = match endpoint.gpus.entry(gpu_uuid.clone()) {
                indexmap::map::Entry::Occupied(entry) => entry.into_mut(),
                indexmap::map::Entry::Vacant(entry) => entry.insert(TelemetryGpu {
                    gpu_index,
                    gpu_name: model_name.clone(),
                    gpu_uuid: gpu_uuid.clone(),
                    platform: labels.get("platform").cloned().unwrap_or_else(|| {
                        crate::gpu_telemetry::UNKNOWN_GPU_TELEMETRY_PLATFORM.to_string()
                    }),
                    hostname: labels.get("hostname").cloned(),
                    namespace: labels.get("namespace").cloned(),
                    pod_name: labels.get("pod").cloned(),
                    metrics: Map::new(),
                }),
            };
            for stat in STAT_KEYS {
                let rendered = format_gpu_number(stat_value(&projected, stat));
                if matches!(rendered.as_str(), "nan" | "inf" | "-inf") {
                    nonfinite_csv.insert(
                        (
                            normalize_endpoint_display(endpoint_url),
                            format!("gpu_{gpu_index}"),
                            name.clone(),
                            stat,
                        ),
                        rendered,
                    );
                }
            }
            gpu.metrics.insert(name.clone(), metric_object(&projected));
        }
    }

    let lifecycle = report.run_summary().gpu_telemetry.as_ref();
    let endpoint_order: Vec<String> = endpoints.keys().cloned().collect();
    if endpoint_order.is_empty() && lifecycle.is_none() {
        return None;
    }

    let mut endpoints_obj = Map::new();
    for (raw_url, endpoint) in &mut endpoints {
        let mut gpus_obj = Map::new();
        for gpu in endpoint.gpus.values_mut() {
            let mut gpu_obj = Map::new();
            gpu_obj.insert("gpu_index".to_owned(), Value::from(gpu.gpu_index));
            gpu_obj.insert("gpu_name".to_owned(), Value::String(gpu.gpu_name.clone()));
            gpu_obj.insert("gpu_uuid".to_owned(), Value::String(gpu.gpu_uuid.clone()));
            gpu_obj.insert("platform".to_owned(), Value::String(gpu.platform.clone()));
            if let Some(hostname) = &gpu.hostname {
                gpu_obj.insert("hostname".to_owned(), Value::String(hostname.clone()));
            }
            if let Some(namespace) = &gpu.namespace {
                gpu_obj.insert("namespace".to_owned(), Value::String(namespace.clone()));
            }
            if let Some(pod_name) = &gpu.pod_name {
                gpu_obj.insert("pod_name".to_owned(), Value::String(pod_name.clone()));
            }
            // `gpu.metrics` is not read again after this point, so take it instead of cloning.
            gpu_obj.insert(
                "metrics".to_owned(),
                Value::Object(std::mem::take(&mut gpu.metrics)),
            );
            gpus_obj.insert(format!("gpu_{}", gpu.gpu_index), Value::Object(gpu_obj));
        }
        let mut endpoint_obj = Map::new();
        endpoint_obj.insert("gpus".to_owned(), Value::Object(gpus_obj));
        endpoints_obj.insert(
            normalize_endpoint_display(raw_url),
            Value::Object(endpoint_obj),
        );
    }

    let (configured, successful) = if let Some(status) = lifecycle {
        let mut configured = crate::gpu_telemetry::source::dcgm_display_order(status);
        for observed in &endpoint_order {
            if !configured.contains(observed) {
                configured.push(observed.clone());
            }
        }
        let successful = if status.endpoints_reachable.is_empty() {
            // A phase with measured GPU series must not lose its successful
            // endpoints merely because its lifecycle status has no reachability
            // list of its own.
            endpoint_order.clone()
        } else {
            status.endpoints_reachable.clone()
        };
        (configured, successful)
    } else {
        (endpoint_order.clone(), endpoint_order.clone())
    };
    let urls =
        |endpoints: Vec<String>| Value::Array(endpoints.into_iter().map(Value::String).collect());
    let mut summary = Map::new();
    summary.insert("endpoints_configured".to_owned(), urls(configured));
    summary.insert("endpoints_successful".to_owned(), urls(successful));
    let facts = report.run_summary();
    let times =
        if facts.gpu_telemetry_start_utc_ns.is_some() || facts.gpu_telemetry_end_utc_ns.is_some() {
            [
                ("start_time", facts.gpu_telemetry_start_utc_ns),
                ("end_time", facts.gpu_telemetry_end_utc_ns),
            ]
            .into_iter()
            .filter_map(|(key, timestamp)| format_local_time(timestamp?).map(|value| (key, value)))
            .collect()
        } else if !endpoint_order.is_empty() {
            // Existing series-only report views have no retained lifecycle metadata.
            run_times(report)
        } else {
            // Never invent collector-free times from successful request measurements.
            Vec::new()
        };
    for (key, value) in times {
        summary.insert(key.to_owned(), Value::String(value));
    }

    let mut telemetry = Map::new();
    telemetry.insert("summary".to_owned(), Value::Object(summary));
    telemetry.insert("endpoints".to_owned(), Value::Object(endpoints_obj));
    telemetry.insert(
        "error_summary".to_owned(),
        gpu_telemetry_error_summary(lifecycle),
    );
    Some(TelemetryProjection {
        value: Value::Object(telemetry),
        nonfinite_csv,
    })
}

fn telemetry_endpoint_occurrences(endpoints: &[String]) -> BTreeMap<&str, usize> {
    let mut counts = BTreeMap::new();
    for endpoint in endpoints {
        *counts.entry(endpoint.as_str()).or_default() += 1;
    }
    counts
}

/// The telemetry export's `error_summary` rows.
///
/// The oracle builds this from `_telemetry_state.error_counts`
/// (`records_manager.py`) and places the grouped rows on the export
/// (`gpu_telemetry/accumulator.py`); an empty array meant "no
/// telemetry failure", not "the field is unsupported". Native failure groups
/// retain occurrence counts and use deterministic lexicographic
/// `(source, stage, reason)` order; a healthy run keeps its empty array.
/// Implicit-default-only configure misses are suppressed even when a hand-built
/// status retained their failure rows. Mixed occurrence provenance is never
/// guessed: authored configure failures and every later lifecycle stage remain
/// visible.
fn gpu_telemetry_error_summary(status: Option<&ReportGpuTelemetryStatus>) -> Value {
    let Some(status) = status else {
        return Value::Array(Vec::new());
    };
    let configured = telemetry_endpoint_occurrences(&status.endpoints_configured);
    let reachable = telemetry_endpoint_occurrences(&status.endpoints_reachable);
    let implicit = telemetry_endpoint_occurrences(&status.implicit_dcgm_endpoints);
    let implicit_misses = telemetry_endpoint_occurrences(&status.implicit_dcgm_unreachable);
    let implicit_only_misses: BTreeMap<&str, ()> = implicit_misses
        .into_iter()
        .filter(|(endpoint, _)| {
            reachable.get(endpoint).copied().unwrap_or(0) == 0
                && configured.get(endpoint).copied().unwrap_or(0)
                    == implicit.get(endpoint).copied().unwrap_or(0)
        })
        .map(|(endpoint, _)| (endpoint, ()))
        .collect();
    let errors: Vec<ReportError> = status
        .failures
        .iter()
        .filter(|failure| {
            failure.stage != "configure"
                || !implicit_only_misses.contains_key(failure.endpoint.as_str())
        })
        .map(gpu_telemetry_error)
        .collect();
    error_summary_rows(&errors)
}

/// One retained GPU telemetry failure as the oracle's `ErrorDetails` row.
///
/// The reference `type` carries Python exception class names; a native
/// collector failure has no Python exception behind it, so the value names the
/// native failure class instead — the same value-differs/shape-matches
/// concession the 1.6 `server_metrics_error_summary` records. The lifecycle
/// stage is part of the message because it, not the class name, distinguishes
/// a source that never started from one that failed to shut down.
fn gpu_telemetry_error(failure: &ReportGpuTelemetryFailure) -> ReportError {
    ReportError {
        code: None,
        error_type: gpu_telemetry_error_type(&failure.stage).to_owned(),
        // Both fields are already credential-free by construction: the source
        // is redacted at capture and the reason is a bounded redacted detail or
        // a stable reason code.
        message: format!(
            "{} at {}: {}",
            failure.endpoint, failure.stage, failure.reason
        ),
        cause: None,
        cause_chain: None,
        count: failure.count,
        projection_parts: Vec::new(),
    }
}

/// Stable native failure class for a collector lifecycle stage.
fn gpu_telemetry_error_type(stage: &str) -> &'static str {
    match stage {
        "configure" | "initialize" => "GpuTelemetrySourceUnavailable",
        "shutdown" => "GpuTelemetryShutdownError",
        _ => "GpuTelemetrySourceError",
    }
}

/// The run's `start_time` / `end_time` as CPython
/// `datetime.fromtimestamp(utc_ns / 1_000_000_000).isoformat()` strings, in
/// that order.
///
/// Report times are run-relative monotonic nanoseconds; each is dated as
/// `run_origin_utc_ns + t` through the run's single UTC anchor. A time is
/// omitted when the run has no UTC origin (virtual clock) or the projected
/// instant is not after the epoch, matching Python's
/// `if start_ns else None`.
fn run_times(report: &dyn ReportView) -> Vec<(&'static str, String)> {
    let summary = report.run_summary();
    let Some(origin_utc_ns) = summary.run_origin_utc_ns else {
        return Vec::new();
    };
    [
        ("start_time", summary.start_time),
        ("end_time", summary.end_time),
    ]
    .into_iter()
    .filter_map(|(key, offset)| {
        let utc_ns = origin_utc_ns.checked_add(offset?)?;
        (utc_ns > 0)
            .then(|| format_local_time(utc_ns))
            .flatten()
            .map(|value| (key, value))
    })
    .collect()
}

/// Format UTC epoch nanoseconds exactly as CPython's
/// `datetime.fromtimestamp(ns / 1_000_000_000).isoformat()`. Python divides two
/// ints, which yields the correctly rounded double of the exact quotient (see
/// [`correctly_rounded_seconds`]); `fromtimestamp` then splits it with `modf`,
/// rounds the fraction half-to-even to microseconds (carrying into the second),
/// and naive local time is printed with a zero fraction dropped.
fn format_local_time(utc_ns: i64) -> Option<String> {
    let seconds = correctly_rounded_seconds(utc_ns);
    let whole = seconds.trunc();
    // `utc_ns > 0`, so the fraction is in [0, 1) and the cast cannot wrap.
    let fraction = seconds - whole;
    debug_assert!((0.0..1.0).contains(&fraction));
    let mut micros = (fraction * 1e6).round_ties_even() as u32;
    let mut whole = whole as i64;
    if micros >= 1_000_000 {
        whole += 1;
        micros -= 1_000_000;
    }
    let datetime = Local.timestamp_opt(whole, micros * 1_000).single()?;
    let base = datetime.format("%Y-%m-%dT%H:%M:%S").to_string();
    Some(if micros == 0 {
        base
    } else {
        format!("{base}.{micros:06}")
    })
}

/// The double nearest to the exact rational `ns / 10^9` (ties to even), as
/// CPython's int true division produces. `(ns as f64) / 1e9` rounds twice
/// (the conversion above 2^53, then the division) and can land one ulp away,
/// so the candidate doubles around that estimate are compared exactly in
/// integer arithmetic. Signed input is supported: negative epochs are real
/// timestamps, not an absent-window sentinel.
///
/// Shared with the server-metrics JSON sink, whose `start_time`/`end_time` come
/// from the same CPython `datetime.fromtimestamp(ns / 1_000_000_000)` expression.
pub(crate) fn correctly_rounded_seconds(ns: i64) -> f64 {
    const NANOS_PER_SECOND: i128 = 1_000_000_000;
    if ns == 0 {
        return 0.0;
    }
    let estimate = ns as f64 / 1e9;
    // `ns as f64 / 1e9` is within three ulps of the correctly rounded
    // quotient (two from the double rounding, plus the final rounding), so a
    // small window of neighbouring doubles brackets the answer.
    let bits = estimate.to_bits() as i64;
    let candidates = [-4_i64, -3, -2, -1, 0, 1, 2, 3, 4]
        .map(|offset| f64::from_bits(bits.wrapping_add(offset) as u64));
    // Each candidate is `sign * mantissa * 2^exponent`. Scale every error term
    // by `2^-min_exponent` so all are exact integers; for `ns` in the `i64`
    // range every term stays below 2^85, well inside `i128`.
    let parts = candidates.map(|value| {
        let bits = value.to_bits();
        let sign = if value.is_sign_negative() { -1_i128 } else { 1 };
        let mantissa = ((bits & ((1_u64 << 52) - 1)) | (1_u64 << 52)) as i128;
        let exponent = ((bits >> 52) & 0x7ff) as i32 - 1075;
        (sign * mantissa, exponent)
    });
    let min_exponent = parts
        .iter()
        .fold(i32::MAX, |lowest, (_, exponent)| lowest.min(*exponent));
    let shift = -min_exponent;
    let target = i128::from(ns) * (1_i128 << shift);
    let error = |(mantissa, exponent): (i128, i32)| {
        mantissa * NANOS_PER_SECOND * (1_i128 << (exponent + shift)) - target
    };
    let mut best = 4; // the estimate
    for index in 0..candidates.len() {
        let candidate = error(parts[index]).abs();
        let current = error(parts[best]).abs();
        // Ties go to the even significand, matching round-half-to-even.
        if candidate < current || (candidate == current && parts[index].0 & 1 == 0) {
            best = index;
        }
    }
    candidates[best]
}

/// Render the JSON summary (`profile_export_aiperf.json`, or `<stem>.json`
/// under an authored stem) in the reference `JsonExportData` order: `schema_version`,
/// `aiperf_version`, `benchmark_id`, declared metrics, `telemetry_data`,
/// `input_config`, `run_info`, `was_cancelled`,
/// `runtime_submission_invalid_reasons`, completion status,
/// `server_metrics_error_summary`, `error_summary`, `start_time`/`end_time`,
/// `branch_stats`, `conversations_ended_on_truncation`,
/// `turns_skipped_on_truncation`, `warmup_metrics`,
/// `pooled_spec_decode_acceptance_histogram`, extra reference metrics,
/// `metadata`; native-only keys (`accuracy`, `steady_state`, native-only
/// metrics) follow every shared key. `runtime_submission_invalid_reasons` is a
/// declared reference field, positioned between `was_cancelled` and
/// `is_complete` in `JsonExportData` (`export_models.py`), not a trailing
/// native addition. Caller-owned values are spliced from `cfg.envelope`;
/// the sink pins `schema_version` and derives `was_cancelled` / `error_summary`
/// from the [`aiperf_core::model::metrics::NativeReport`]. `telemetry_data` is projected from the report's
/// GPU-telemetry series and retained lifecycle status (see [`render_telemetry_data`]);
/// it is omitted only when both are absent. `steady_state` and the pooled histogram are omitted when the run
/// produced neither.
fn render_json(
    report: &dyn ReportView,
    cfg: &GenaiPerfExportConfig,
    visibility: MetricVisibility,
) -> anyhow::Result<String> {
    let mut collected = collect_metrics(report.metrics(), visibility);
    if cfg.envelope.profile_contract.is_agentx_1_0_12() {
        add_agentx_empty_curves(report.metrics(), &mut collected);
        apply_agentx_effective_latency(report.agentx_effective_latency(), &mut collected);
        // Shared envelope fields cannot simultaneously be custom metric names.
        // Accuracy/steady_state are intentionally excluded: metric-shaped values
        // with those names remain metrics unless an actual presentation collides.
        const RESERVED: &[&str] = &[
            "schema_version",
            "aiperf_version",
            "benchmark_id",
            "input_config",
            "run_info",
            "was_cancelled",
            "error_summary",
            "server_metrics_error_summary",
            "start_time",
            "end_time",
            "telemetry_data",
            "warmup_metrics",
            "branch_stats",
            "conversations_ended_on_truncation",
            "turns_skipped_on_truncation",
            "metadata",
            "pooled_spec_decode_acceptance_histogram",
        ];
        anyhow::ensure!(
            !collected
                .iter()
                .any(|(name, _)| RESERVED.contains(&name.as_str())),
            "selected summary metric/envelope field collision"
        );
        // Reject before either insertion order can overwrite one of the two
        // independently authorized facts. A final-root shape check is too late
        // when the owned presentation replaced a reference-extra metric.
        anyhow::ensure!(
            !collected.iter().any(|(name, _)| match name.as_str() {
                "accuracy" => report.accuracy().is_some(),
                "steady_state" => report.steady_state().is_some(),
                _ => false,
            }),
            "selected summary metric/presentation collision requires source-owner disposition"
        );
    }
    let export_order = MetricExportOrder::summary_for(report.reference_metric_filters());
    let mut by_name: HashMap<&str, &Projected> = HashMap::new();
    for (name, projected) in &collected {
        by_name.insert(name.as_str(), projected);
    }

    let mut root = Map::new();
    root.insert(
        "schema_version".to_owned(),
        Value::String(JSON_SCHEMA_VERSION.to_owned()),
    );
    // The configured package version takes precedence over the report fallback.
    let aiperf_version = cfg
        .envelope
        .aiperf_version
        .clone()
        .unwrap_or_else(|| report.aiperf_version().to_owned());
    root.insert("aiperf_version".to_owned(), Value::String(aiperf_version));
    if let Some(benchmark_id) = &cfg.envelope.benchmark_id {
        root.insert("benchmark_id".to_owned(), benchmark_id.clone());
    }

    // Declared metric fields precede extras.
    let declared: HashSet<&str> = JSON_METRIC_ORDER.iter().copied().collect();
    for tag in JSON_METRIC_ORDER {
        if let Some(projected) = by_name.get(tag) {
            root.insert((*tag).to_owned(), metric_object(projected));
        }
    }

    // Telemetry follows declared metrics and is omitted when empty.
    if let Some(telemetry) = render_telemetry_data(report) {
        root.insert("telemetry_data".to_owned(), telemetry);
    }

    // Caller-owned envelope values are inserted verbatim in declaration order.
    if let Some(input_config) = &cfg.envelope.input_config {
        root.insert("input_config".to_owned(), input_config.view().clone());
    }
    if let Some(run_info) = &cfg.envelope.run_info {
        root.insert(
            "run_info".to_owned(),
            reference_run_info(run_info, cfg.envelope.benchmark_id.as_ref()),
        );
    }

    let was_cancelled = report.run_summary().was_cancelled;
    let incomplete_reason = report.run_summary().effective_incomplete_reason();
    root.insert("was_cancelled".to_owned(), Value::Bool(was_cancelled));
    // `runtime_submission_invalid_reasons` is the oracle's declared field
    // immediately after `was_cancelled` in the oracle's `JsonExportData` model.
    // It is always present (possibly an empty
    // array), so it is not part of the trailing native-only block.
    root.insert(
        "runtime_submission_invalid_reasons".to_owned(),
        serde_json::to_value(&cfg.envelope.runtime_submission_invalid_reasons)?,
    );
    root.insert(
        "is_complete".to_owned(),
        Value::Bool(incomplete_reason.is_none()),
    );
    if let Some(reason) = incomplete_reason {
        root.insert(
            "incomplete_reason".to_owned(),
            Value::String(reason.to_owned()),
        );
    }
    // `server_metrics_error_summary` is the oracle's 1.6 envelope addition: it
    // sits between `incomplete_reason` and `error_summary` and is omitted when
    // collection reported no failure (`exclude_none` on a `None` field).
    let server_metrics_errors = &report.run_summary().server_metrics_error_summary;
    if !server_metrics_errors.is_empty() {
        root.insert(
            "server_metrics_error_summary".to_owned(),
            error_summary_rows(server_metrics_errors),
        );
    }
    // `error_summary` is always present, including as an empty array.
    root.insert("error_summary".to_owned(), error_summary(report));
    // Python's optional `start_time` / `end_time` follow `error_summary`.
    for (key, value) in run_times(report) {
        root.insert(key.to_owned(), Value::String(value));
    }
    merge_branch_stats(&mut root, report.branch_stats())?;
    // The oracle's 1.7 envelope addition: the truncation early-end counters sit
    // between `branch_stats` and `warmup_metrics` in `JsonExportData`'s field
    // order (`export_models.py`) and are
    // omitted when the option is off (`exclude_none`).
    merge_truncation_early_ends(&mut root, report.run_summary());

    // Warmup metrics (declared field), in the same reference summary order.
    if let Some(warmup) = report.warmup_metrics() {
        let mut warmup_metrics = collect_metrics(warmup, visibility);
        if cfg.envelope.profile_contract.is_agentx_1_0_12() {
            add_agentx_empty_curves(warmup, &mut warmup_metrics);
            apply_agentx_effective_latency(
                report.agentx_warmup_effective_latency(),
                &mut warmup_metrics,
            );
        }
        export_order.sort(&mut warmup_metrics);
        if !warmup_metrics.is_empty() {
            let mut object = Map::new();
            for (name, projected) in &warmup_metrics {
                object.insert(name.clone(), metric_object(projected));
            }
            root.insert("warmup_metrics".to_owned(), Value::Object(object));
        }
    }
    let pooled_spec_decode_acceptance_histogram = report
        .pooled_spec_decode_acceptance_histogram()
        .filter(|histogram| !histogram.is_empty());
    if pooled_spec_decode_acceptance_histogram.is_some() {
        // Position marker; `V1JsonRoot` serializes the exact `u128` map here.
        root.insert(POOLED_HISTOGRAM_KEY.to_owned(), Value::Null);
    }

    // Undeclared metrics: reference metrics first (pydantic extras), then the
    // reference's run-level metadata, then native-only keys.
    let mut extras: Vec<(String, &Projected)> = collected
        .iter()
        .filter(|(name, _)| !declared.contains(name.as_str()))
        .map(|(name, projected)| (name.clone(), projected))
        .collect();
    export_order.sort(&mut extras);
    let (native_extras, reference_extras): (Vec<_>, Vec<_>) =
        extras.into_iter().partition(|(name, _)| {
            aiperf_core::model::metrics::export_order::is_native_only_metric(name)
        });
    for (name, projected) in reference_extras {
        if name == "runtime_submission_invalid_reasons" {
            // The declared envelope field and its authoritative array were
            // emitted above. A same-named custom metric must not replace them.
            continue;
        }
        root.insert(name, metric_object(projected));
    }
    // The oracle appends the accuracy rows to `ProfileResults.records` after
    // every perf metric, so pydantic serializes them as extras: after every
    // declared key, in `to_metric_results` order, and before the run metadata
    // the exporter stamps afterwards.
    for (name, projected) in accuracy_rows(report) {
        root.insert(name, metric_object(&projected));
    }
    publish_folded_context_overflow(&mut root, report);
    publish_skipped_context_overflow(&mut root, report.skipped_context_overflow_count());
    let mut metadata = cfg.envelope.metadata.clone();
    if let Some(submission) = run_submission(report, &cfg.envelope) {
        let fields = serde_json::to_value(submission)?;
        if let Some(fields) = fields.as_object() {
            metadata.extend(
                fields
                    .iter()
                    .map(|(key, value)| (key.clone(), value.clone())),
            );
        }
    }
    if !metadata.is_empty() {
        root.insert("metadata".to_owned(), Value::Object(metadata));
    }

    // Keys that follow every key the reference also emits: the native-owned
    // `accuracy` block, then the native-only `steady_state` and extra metrics.
    // `runtime_submission_invalid_reasons` is not part of this block; it was
    // inserted earlier, between `was_cancelled` and `is_complete`.
    if let Some(accuracy) = report.accuracy() {
        let mut accuracy = serde_json::to_value(accuracy)?;
        // The accuracy summary is a grading-attribution surface like every
        // other: the engine label leads the block on both
        // engines, and `native` adds the fixed not-comparable-with-Python-AIPerf
        // disclosure. The block is native-owned (the oracle's v1 summary has
        // no accuracy attribution), so labeling it breaks no parity contract.
        if let (Some(object), Some(engine)) = (accuracy.as_object_mut(), report.grader_engine()) {
            let mut labeled = Map::with_capacity(object.len() + 2);
            labeled.insert(
                "grader_engine".to_owned(),
                Value::String(engine.engine.clone()),
            );
            if let Some(native) = &engine.native {
                labeled.insert(
                    "grader_engine_disclosure".to_owned(),
                    Value::String(native.disclosure.clone()),
                );
            }
            for (key, value) in std::mem::take(object) {
                labeled.insert(key, value);
            }
            *object = labeled;
        }
        root.insert("accuracy".to_owned(), accuracy);
    }

    // Closed-loop steady-state summary, omitted unless the run enabled it with
    // a concurrency target. Metrics use the same per-metric object shape as the
    // whole-run summary, scoped to the saturated window.
    if let Some(steady_state) = report.steady_state() {
        let mut object = Map::new();
        object.insert(
            "window_start_ns".to_owned(),
            Value::from(steady_state.window_start_ns),
        );
        object.insert(
            "window_end_ns".to_owned(),
            Value::from(steady_state.window_end_ns),
        );
        object.insert(
            "duration_s".to_owned(),
            Value::from(steady_state.duration_s),
        );
        object.insert(
            "threshold_concurrency".to_owned(),
            Value::from(steady_state.threshold_concurrency as u64),
        );
        object.insert(
            "peak_concurrency".to_owned(),
            Value::from(steady_state.peak_concurrency as u64),
        );
        object.insert(
            "short_window".to_owned(),
            Value::Bool(steady_state.short_window),
        );
        if let Some(warning) = &steady_state.warning {
            object.insert("warning".to_owned(), Value::String(warning.clone()));
        }
        let mut metrics_obj = Map::new();
        for (name, projected) in collect_metrics(&steady_state.metrics, visibility) {
            metrics_obj.insert(name, metric_object(&projected));
        }
        object.insert("metrics".to_owned(), Value::Object(metrics_obj));
        root.insert("steady_state".to_owned(), Value::Object(object));
    }
    for (name, projected) in native_extras {
        root.insert(name, metric_object(projected));
    }

    if cfg.envelope.profile_contract.is_agentx_1_0_12() {
        crate::export::selected_summary::gate_agentx_metric_presence(&mut root);
        crate::export::selected_summary::apply(
            &mut root,
            &cfg.envelope,
            report.run_summary(),
            [
                ("accuracy", report.accuracy().is_some()),
                ("steady_state", report.steady_state().is_some()),
            ],
        )?;
        let mut residual = Map::new();
        for (phase, metrics) in [
            ("profiling", Some(report.metrics())),
            ("warmup", report.warmup_metrics()),
        ] {
            let mut native_metrics = Map::new();
            if let Some(metrics) = metrics {
                for tag in ["effective_latency", "adj_effective_latency"] {
                    if let Some(projected) = metrics.get(tag).and_then(|entry| project(tag, entry))
                    {
                        native_metrics.insert(tag.to_owned(), metric_object(&projected));
                    }
                }
            }
            if !native_metrics.is_empty() {
                residual.insert(phase.to_owned(), Value::Object(native_metrics));
            }
        }
        if !residual.is_empty() {
            let native = root
                .get_mut("metadata")
                .and_then(|metadata| metadata.get_mut("aiperf_native"))
                .and_then(Value::as_object_mut)
                .ok_or_else(|| anyhow::anyhow!("selected summary native namespace missing"))?;
            native.insert(
                "metric_population_residual".to_owned(),
                Value::Object(residual),
            );
        }
        selected_errors::apply(&mut root, report.errors())?;
    }
    let text = serde_json::to_string_pretty(&V1JsonRoot {
        fields: &root,
        pooled_spec_decode_acceptance_histogram,
    })?;
    if let Some(config) = &cfg.envelope.input_config {
        let max_bytes = text
            .len()
            .checked_add(
                aiperf_core::model::report::export_config::PROJECTED_CONFIG_LIMITS.max_bytes,
            )
            .ok_or_else(|| anyhow::anyhow!("summary config overlay byte limit exceeded"))?;
        return config
            .overlay_in_json_text(&text, &["input_config".to_owned()], max_bytes)
            .map_err(Into::into);
    }
    Ok(text)
}

/// Root key of the pooled spec-decode histogram (a reference declared field).
const POOLED_HISTOGRAM_KEY: &str = "pooled_spec_decode_acceptance_histogram";

/// The reference `RunInfo` in field order;
/// `None` fields are omitted like its `exclude_none` dump.
#[derive(Serialize)]
struct ReferenceRunInfo<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    benchmark_id: Option<&'a Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sweep_id: Option<&'a Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    random_seed: Option<&'a Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    trial: Option<&'a Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    run_label: Option<&'a Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    variation_label: Option<&'a Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    variation_index: Option<&'a Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    variation_values: Option<&'a Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cli_command: Option<&'a Value>,
}

/// Envelope fields [`ReferenceRunInfo`] consumes (plus the AgentX provenance,
/// which never reaches this artifact); every other envelope field is native.
const REFERENCE_RUN_INFO_SOURCES: &[&str] = &[
    "benchmark_id",
    "sweep_id",
    "random_seed",
    "trial",
    "label",
    "cli_command",
    "agentx",
];

/// Project the run envelope onto [`ReferenceRunInfo`], then append the
/// remaining native-only envelope fields in their envelope order. The native
/// nested `variation` remains alongside the reference's three flat fields.
fn reference_run_info(envelope: &Value, benchmark_id: Option<&Value>) -> Value {
    let Some(source) = envelope.as_object() else {
        return envelope.clone();
    };
    let field = |key: &str| source.get(key).filter(|value| !value.is_null());
    let variation = |key: &str| {
        field("variation")
            .and_then(|variation| variation.get(key))
            .filter(|value| !value.is_null())
    };
    let reference = ReferenceRunInfo {
        benchmark_id: benchmark_id.filter(|value| !value.is_null()),
        sweep_id: field("sweep_id"),
        random_seed: field("random_seed"),
        trial: field("trial"),
        run_label: field("label").filter(|label| label.as_str() != Some("")),
        variation_label: variation("label"),
        variation_index: variation("index"),
        variation_values: variation("values"),
        cli_command: field("cli_command"),
    };
    let mut out = match serde_json::to_value(reference) {
        Ok(Value::Object(map)) => map,
        // Serializing borrowed JSON values into a map cannot fail or change shape.
        _ => Map::new(),
    };
    out.extend(
        source
            .iter()
            .filter(|(key, value)| {
                !REFERENCE_RUN_INFO_SOURCES.contains(&key.as_str())
                    && (key.as_str() != "variation" || !value.is_null())
            })
            .map(|(key, value)| (key.clone(), value.clone())),
    );
    Value::Object(out)
}

/// Oracle `branch_stats` merge: DAG branch orchestration counters exported as
/// one run-level object in oracle `BranchStats` field order.
/// No-op for non-DAG runs, matching
/// the oracle's profiling-only, exclude-none attachment.
///
/// `serde_json::to_value` emits the struct's fields in declaration order
/// (the aiperf-results crate enables serde_json's preserve_order), and the `BranchStats`
/// declaration order is the pinned oracle order, so the rendered object is
/// byte-identical to the oracle's dump.
/// `branch_stats_serializes_in_oracle_field_order` pins the exact object.
fn merge_branch_stats(
    root: &mut Map<String, Value>,
    branch_stats: Option<&BranchStats>,
) -> serde_json::Result<()> {
    let Some(stats) = branch_stats else {
        return Ok(());
    };
    root.insert("branch_stats".to_owned(), serde_json::to_value(stats)?);
    Ok(())
}

/// Splice the 1.7 truncation early-end counters into the summary root.
///
/// Each field is independently optional and omitted when absent, matching the
/// oracle's `MetricsJsonExporter._splice_run_level_aggregates`
/// (`metrics_json_exporter.py`), which copies a
/// value only when `ProfileResults` carries one. Both are plain integers, not
/// metric objects.
fn merge_truncation_early_ends(root: &mut Map<String, Value>, summary: &ReportSummary) {
    if let Some(ended) = summary.conversations_ended_on_truncation {
        root.insert(
            "conversations_ended_on_truncation".to_owned(),
            Value::from(ended),
        );
    }
    if let Some(skipped) = summary.turns_skipped_on_truncation {
        root.insert(
            "turns_skipped_on_truncation".to_owned(),
            Value::from(skipped),
        );
    }
}

/// The accepted summary contract folds the profiling skip count into
/// `context_overflow_count`, creating it `{unit: "requests", avg}` when the
/// metric path produced none. Construction already folded it into the
/// metric's unlabeled aggregate; when ambiguous unlabeled inference series
/// suppress the projection, render that aggregate — never a second merge —
/// rather than omitting the count the contract requires. No-op when the
/// metric projects normally or nothing was skipped.
fn publish_folded_context_overflow(root: &mut Map<String, Value>, report: &dyn ReportView) {
    if root.contains_key("context_overflow_count") || report.skipped_context_overflow_count() == 0 {
        return;
    }
    let Some((unit, total)) = report
        .metrics()
        .get("context_overflow_count")
        .and_then(|entry| {
            let aggregate = entry
                .series
                .first()
                .filter(|series| series.labels.is_none())?;
            let total = match &aggregate.stats {
                ReportStats::Counter(stats) => match stats.total {
                    ReportValue::Finite(total) => total,
                    _ => return None,
                },
                _ => return None,
            };
            Some((entry.unit.clone(), total))
        })
    else {
        return;
    };
    let mut object = Map::new();
    object.insert("unit".to_owned(), Value::String(unit));
    object.insert("avg".to_owned(), Value::from(total));
    root.insert("context_overflow_count".to_owned(), Value::Object(object));
}

/// Python `MetricsJsonExporter`'s AGENTIC_REPLAY skip side channel: publish
/// the skip-only count as `skipped_context_overflow_count`. No-op when
/// nothing was skipped. The `context_overflow_count` fold itself happened at
/// report construction ([`NativeReporter`](aiperf_core::model::metrics::NativeReporter)),
/// so the metric renders like any other and is never merged a second time
/// here.
fn publish_skipped_context_overflow(root: &mut Map<String, Value>, skipped: u64) {
    if skipped == 0 {
        return;
    }
    let mut object = Map::new();
    object.insert("unit".to_owned(), Value::String("requests".to_owned()));
    object.insert("avg".to_owned(), Value::from(skipped as f64));
    root.insert(
        "skipped_context_overflow_count".to_owned(),
        Value::Object(object),
    );
}

/// Serialize the dynamic v1 field set plus an exact `u128` histogram map.
///
/// `serde_json::Value` cannot represent integers above `u64::MAX`; serializing
/// this typed field directly preserves the widened aggregate without changing
/// the existing dynamic metric projection.
struct V1JsonRoot<'a> {
    fields: &'a Map<String, Value>,
    pooled_spec_decode_acceptance_histogram: Option<&'a BTreeMap<u64, u128>>,
}

impl Serialize for V1JsonRoot<'_> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        let mut map = serializer.serialize_map(Some(self.fields.len()))?;
        for (name, value) in self.fields {
            match (name.as_str(), self.pooled_spec_decode_acceptance_histogram) {
                (POOLED_HISTOGRAM_KEY, Some(histogram)) => {
                    map.serialize_entry(name, histogram)?;
                }
                _ => map.serialize_entry(name, value)?,
            }
        }
        map.end()
    }
}

/// Build `error_summary` from grouped errors in report (first-seen) order. Each
/// item is `{"error_details": {code?, type, message, cause?, cause_chain?},
/// "count": N}`, the reference `ErrorDetails` field order with absent fields
/// omitted.
fn error_summary(report: &dyn ReportView) -> Value {
    error_summary_rows(report.errors())
}

/// Render one `ErrorDetailsCount` array: `{error_details, count}` per group, in
/// the groups' own order. Shared by the inference `error_summary` and the
/// 1.6 `server_metrics_error_summary`, which have the same shape.
fn error_summary_rows(errors: &[ReportError]) -> Value {
    let mut items = Vec::with_capacity(errors.len());
    for error in errors {
        let mut details = Map::new();
        if let Some(code) = error.code {
            details.insert("code".to_owned(), Value::from(code));
        }
        details.insert("type".to_owned(), Value::String(error.error_type.clone()));
        details.insert("message".to_owned(), Value::String(error.message.clone()));
        // First-seen record's bounded, redacted causal metadata.
        if let Some(cause) = &error.cause {
            details.insert("cause".to_owned(), Value::String(cause.clone()));
        }
        if let Some(cause_chain) = &error.cause_chain {
            details.insert(
                "cause_chain".to_owned(),
                Value::Array(
                    cause_chain
                        .iter()
                        .map(|name| Value::String(name.clone()))
                        .collect(),
                ),
            );
        }
        let mut item = Map::new();
        item.insert("error_details".to_owned(), Value::Object(details));
        item.insert("count".to_owned(), Value::from(error.count as u64));
        items.push(Value::Object(item));
    }
    Value::Array(items)
}

/// Append ` (unit)` unless the unit is empty, `count`, or `requests`.
fn format_metric_name(header: &str, unit: &str) -> String {
    let lower = unit.to_ascii_lowercase();
    if unit.is_empty() || lower == "count" || lower == "requests" {
        header.to_owned()
    } else if header.is_empty() {
        format!("({unit})")
    } else {
        format!("{header} ({unit})")
    }
}

/// Format floating statistics without erasing their numeric kind.
fn format_number(value: Option<f64>) -> String {
    value.map_or_else(String::new, |value| {
        if value.is_finite() {
            aiperf_core::model::report::export_sdk::helpers::format_csv_float(Some(value))
        } else {
            String::new()
        }
    })
}

/// Render GPU telemetry's present non-finite tokens, a separate contract from
/// the accepted blank-cell policy for ordinary summary metrics.
fn format_gpu_number(value: Option<f64>) -> String {
    aiperf_core::model::report::export_sdk::helpers::format_csv_float(value)
}

/// Preserve exact integer counts and ratio numerators, including values above
/// the `f64` exact-integer range. Other report statistics are floating-point.
fn format_stat_csv(projected: &Projected, stat: &str) -> String {
    match (stat, projected.int_sum) {
        ("count", _) => projected
            .count
            .map(|value| value.to_string())
            .unwrap_or_default(),
        ("sum", Some(value)) => value.to_string(),
        _ => format_number(stat_value(projected, stat)),
    }
}

/// Lower a statistic for numeric observations. CSV handles integer statistics
/// before this floating-point projection. Presence is preserved through the
/// numeric value so [`format_number`] can distinguish a finite measurement from
/// the accepted blank-cell rendering for non-finite or absent values.
fn stat_value(projected: &Projected, stat: &str) -> Option<f64> {
    match stat {
        "count" => projected.count.map(|value| value as f64),
        "avg" => projected.avg.and_then(crate::export::nonfinite_passthrough),
        "min" => projected.min.and_then(crate::export::nonfinite_passthrough),
        "max" => projected.max.and_then(crate::export::nonfinite_passthrough),
        "sum" => projected
            .int_sum
            .map(|value| value as f64)
            .or_else(|| projected.sum.and_then(crate::export::nonfinite_passthrough)),
        "std" => projected.std.and_then(crate::export::nonfinite_passthrough),
        percentile => PERCENTILE_LABELS
            .iter()
            .position(|label| *label == percentile)
            .and_then(|index| projected.percentiles[index])
            .and_then(crate::export::nonfinite_passthrough),
    }
}

/// Render the CSV summary (`profile_export_aiperf.csv`, or `<stem>.csv` under
/// an authored stem): request section (metrics with percentiles), a
/// blank row, then the system section (scalar metrics), each sorted by tag with native-only rows last. The
/// CSV uses CRLF with minimal quoting. The empty separator record is emitted
/// manually because the crate would quote a zero-field record.
fn render_csv(
    report: &dyn ReportView,
    cfg: &GenaiPerfExportConfig,
    visibility: MetricVisibility,
) -> anyhow::Result<String> {
    let mut collected = collect_metrics(report.metrics(), visibility);
    // Accuracy rows join the system section, sorted by tag with the other
    // scalar metrics exactly as the oracle's `sorted(records.items())` does.
    collected.extend(accuracy_rows(report));
    if cfg.envelope.profile_contract.is_agentx_1_0_12() {
        apply_agentx_effective_latency(report.agentx_effective_latency(), &mut collected);
        let count = |tag: &str| {
            collected
                .iter()
                .find(|(name, _)| name == tag)
                .and_then(|(_, projected)| projected.avg)
                .and_then(crate::export::finite_guarded)
        };
        let requests = count("request_count");
        let errors = count("error_request_count");
        collected.retain(|(tag, _)| {
            crate::export::selected_summary::is_agentx_metric_present(tag, requests, errors)
        });
    }

    let mut request: Vec<&(String, Projected)> = collected
        .iter()
        .filter(|(_, projected)| projected.has_percentiles())
        .collect();
    let mut system: Vec<&(String, Projected)> = collected
        .iter()
        .filter(|(_, projected)| !projected.has_percentiles())
        .collect();
    // Sorted by tag like the reference; native-only rows trail each section
    // so the rows both implementations emit keep the reference order.
    for section in [&mut request, &mut system] {
        section.sort_by(|left, right| left.0.cmp(&right.0));
        section.sort_by_key(|(name, _)| {
            aiperf_core::model::metrics::export_order::is_native_only_metric(name)
        });
    }

    let mut out: Vec<u8> = Vec::new();

    if !request.is_empty() {
        let mut writer = crlf_csv_writer(Vec::new());
        let mut header = Vec::with_capacity(1 + STAT_KEYS.len());
        header.push("Metric".to_owned());
        header.extend(STAT_KEYS.iter().map(|key| (*key).to_owned()));
        writer.write_record(&header)?;
        for (_, projected) in &request {
            let mut row = Vec::with_capacity(1 + STAT_KEYS.len());
            row.push(format_metric_name(&projected.header, &projected.unit));
            for stat in STAT_KEYS {
                row.push(format_stat_csv(projected, stat));
            }
            writer.write_record(&row)?;
        }
        out.extend_from_slice(&writer.into_inner()?);
        // A bare CRLF separates request and system sections.
        if !system.is_empty() {
            out.extend_from_slice(b"\r\n");
        }
    }

    if !system.is_empty() {
        let mut writer = crlf_csv_writer(Vec::new());
        writer.write_record(["Metric", "Value"])?;
        for (_, projected) in &system {
            writer.write_record([
                format_metric_name(&projected.header, &projected.unit),
                format_number(projected.avg.and_then(crate::export::nonfinite_passthrough)),
            ])?;
        }
        out.extend_from_slice(&writer.into_inner()?);
    }

    if let Some(telemetry) = render_telemetry_projection(report) {
        out.extend_from_slice(b"\r\n\r\n");
        out.extend_from_slice(&render_telemetry_csv(&telemetry)?);
    }

    Ok(String::from_utf8(out)?)
}

/// Render the same per-GPU population as JSON in the oracle's flat Endpoint
/// table. Identity and optional deployment columns remain distinct from stats.
fn render_telemetry_csv(projection: &TelemetryProjection) -> anyhow::Result<Vec<u8>> {
    let telemetry = &projection.value;
    // Local construction invariant: the sole caller passes the freshly built
    // telemetry projection, never decoded user JSON. That constructor inserts
    // endpoints -> endpoint objects -> gpus -> GPU objects -> metrics exclusively
    // as Value::Object, including empty maps. Every object expectation below is
    // justified by those unconditional insertions, not by incoming metric labels.
    let endpoints = telemetry["endpoints"]
        .as_object()
        .context("GPU telemetry projection has no endpoints object")?
        .iter()
        .map(|(endpoint, data)| {
            let gpus = data["gpus"]
                .as_object()
                .context("GPU telemetry projection endpoint has no gpus object")?;
            Ok((endpoint, gpus))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let optional: Vec<_> = [
        ("Hostname", "hostname"),
        ("Namespace", "namespace"),
        ("Pod Name", "pod_name"),
    ]
    .into_iter()
    .filter(|(_, field)| {
        endpoints.iter().any(|(_, gpus)| {
            gpus.values()
                .any(|gpu| gpu.get(*field).is_some_and(|value| !value.is_null()))
        })
    })
    .collect();
    let mut writer = crlf_csv_writer(Vec::new());
    let mut header = vec![
        "Endpoint",
        "GPU_Index",
        "GPU_Name",
        "GPU_UUID",
        "Platform",
        "Metric",
    ];
    header.extend(STAT_KEYS);
    header.extend(optional.iter().map(|(header, _)| *header));
    writer.write_record(header)?;
    for (endpoint, gpus) in endpoints {
        for (gpu_key, gpu) in gpus {
            let metrics = gpu["metrics"]
                .as_object()
                .context("GPU telemetry projection GPU has no metrics object")?;
            let order = crate::gpu_telemetry::fields::GPU_TELEMETRY_ROW_ORDER;
            let names = order.iter().copied().chain(
                metrics
                    .keys()
                    .map(String::as_str)
                    .filter(|name| !order.contains(name)),
            );
            for name in names {
                let Some(metric) = metrics.get(name) else {
                    continue;
                };
                let display = crate::gpu_telemetry::fields::metric_spec(name)
                    .map_or(name, |spec| spec.header);
                let mut row = vec![
                    endpoint.clone(),
                    gpu["gpu_index"].to_string(),
                    gpu["gpu_name"].as_str().unwrap_or_default().to_owned(),
                    gpu["gpu_uuid"].as_str().unwrap_or_default().to_owned(),
                    gpu["platform"].as_str().unwrap_or_default().to_owned(),
                    format!(
                        "{} ({})",
                        display,
                        metric["unit"].as_str().unwrap_or_default()
                    ),
                ];
                for stat in STAT_KEYS {
                    row.push(match metric.get(stat) {
                        Some(value) if value.is_u64() || value.is_i64() => value.to_string(),
                        Some(Value::Null) => projection
                            .nonfinite_csv
                            .get(&(endpoint.clone(), gpu_key.clone(), name.to_owned(), stat))
                            .cloned()
                            .unwrap_or_default(),
                        value => format_gpu_number(value.and_then(Value::as_f64)),
                    });
                }
                row.extend(optional.iter().map(|(_, field)| {
                    gpu.get(*field)
                        .and_then(Value::as_str)
                        .unwrap_or("None")
                        .to_owned()
                }));
                writer.write_record(row)?;
            }
        }
    }
    Ok(writer.into_inner()?)
}

#[cfg(test)]
mod tests;
