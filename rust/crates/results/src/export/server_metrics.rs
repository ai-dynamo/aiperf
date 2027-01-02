// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Server-metrics summary sink for `server_metrics_export.json` and `.csv`.
//!
//! JSON uses schema 1.1, insertion-ordered fields, two-space indentation, and
//! omits absent values. CSV uses schema 1.0, LF comment headers, CRLF records,
//! per-type stat columns, union-find label ordering, vertical clustering, and a
//! transposed `_info` section. Units are inferred from metric names and
//! descriptions; the report's stored unit is intentionally ignored.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::Context as _;

use serde_json::{Map, Value};

use crate::export::{ExportConfig, Exporter, crlf_csv_writer};
use crate::report::model::exporter::FileExport;
use crate::report::model::exporter::FileExportOrder;
use aiperf_core::model::report::export_sdk::helpers::normalize_endpoint_display;
use aiperf_core::model::report::export_sdk::unit_inference::infer_unit;
use aiperf_core::model::report::report_output::MetricEntry;
use aiperf_core::model::report::report_output::MetricSeries;
use aiperf_core::model::report::report_output::ReportServerMetricsEndpointInfo;
use aiperf_core::model::report::report_output::ReportServerMetricsMetadata;
use aiperf_core::model::report::report_output::ReportServerMetricsPhaseRange;
use aiperf_core::model::report::report_output::ReportStats;
use aiperf_core::model::report::report_output::ReportTimeslice;
use aiperf_core::model::report::report_output::ReportValue;
use aiperf_core::model::report::report_view::ReportView;
use aiperf_core::model::report::units::Unit;

#[cfg(test)]
mod tests;

/// Output filenames (joined onto the run's exclusive artifact directory).
const JSON_FILE: &str = "server_metrics_export.json";
const CSV_FILE: &str = "server_metrics_export.csv";

/// JSON schema version.
const JSON_SCHEMA_VERSION: &str = "1.1";
/// CSV comment-header schema version, pinned to the `# schema_version:` line.
const CSV_SCHEMA_VERSION: &str = "1.0";

/// Fixed percentile ladder shared by gauge stats and histogram estimates.
const PERCENTILES: [u32; 9] = [1, 5, 10, 25, 50, 75, 90, 95, 99];

pub(crate) use aiperf_core::model::report::export_config::ServerMetricsExportConfig;

/// The server-metrics summary [`Exporter`] (JSON + CSV).
pub struct ServerMetricsExporter;

impl Exporter for ServerMetricsExporter {
    fn name(&self) -> &'static str {
        "server_metrics"
    }

    fn enabled(&self, cfg: &ExportConfig) -> bool {
        cfg.server_metrics.json || cfg.server_metrics.csv
    }

    fn export(
        &self,
        report: &dyn ReportView,
        artifact_dir: &Path,
        cfg: &ExportConfig,
    ) -> anyhow::Result<()> {
        let policy = &cfg.server_metrics;
        // Missing metadata or an empty endpoint-summary result produces no artifacts.
        let Some(meta) = server_metrics_available(report) else {
            return Ok(());
        };

        if policy.json {
            let content = build_json(report, meta, policy)?;
            let path = aiperf_core::model::report::export_config::export_artifact_path(
                artifact_dir,
                &json_name(policy),
            )?;
            std::fs::write(path, content)?;
        }
        if policy.csv {
            let content = build_csv(report, policy)?;
            let path = aiperf_core::model::report::export_config::export_artifact_path(
                artifact_dir,
                &csv_name(policy),
            )?;
            std::fs::write(path, content)?;
        }
        Ok(())
    }

    /// Oracle `ServerMetrics{Csv,Json}Exporter`: disabled unless the format
    /// is selected and endpoint summaries exist — the same availability gate
    /// [`Exporter::export`] writes under.
    fn announced_files(&self, report: &dyn ReportView, cfg: &ExportConfig) -> Vec<FileExport> {
        let policy = &cfg.server_metrics;
        if server_metrics_available(report).is_none() {
            return Vec::new();
        }
        let mut files = Vec::new();
        if policy.csv {
            files.push(FileExport::new(
                FileExportOrder::ServerMetricsCsv,
                csv_name(policy),
            ));
        }
        if policy.json {
            files.push(FileExport::new(
                FileExportOrder::ServerMetricsJson,
                json_name(policy),
            ));
        }
        files
    }
}

crate::register_exporter!(crate::report::model::exporter::ExporterRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::export::BuiltinExportersMarker>(),
    origin: crate::report::model::exporter::DeclarationOrigin {
        module: module_path!(),
        implementation: "ServerMetricsExporter",
    },
    id: "server_metrics",
    emit_order: 1,
    register: |registry| {
        registry.register_declared_exporter(
            "server_metrics",
            1,
            std::sync::Arc::new(ServerMetricsExporter),
        )
    },
});

/// Identity and timing of one phase, as the oracle's per-phase artifacts
/// (`_write_phase_observability_export`) record it.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct PhaseExportHeader {
    /// Original authored phase position, never an inserted execution position.
    /// Synthetic warmup has no authored envelope and is omitted by the producer.
    pub phase_index: usize,
    /// Position among profiling phases; `None` for a warmup phase.
    pub profiling_index: Option<usize>,
    /// Authored phase name (the `phases/<name>/` directory).
    pub phase_name: String,
    /// `warmup` or `profiling`.
    pub phase_kind: String,
    /// Phase start, wall-clock epoch ns.
    pub start_ns: Option<i64>,
    /// Last request end, wall-clock epoch ns.
    pub end_ns: Option<i64>,
    /// Whether the phase was cancelled.
    pub was_cancelled: bool,
}

impl PhaseExportHeader {
    fn json(&self) -> Value {
        let mut phase = Map::new();
        phase.insert("phase_index".into(), Value::from(self.phase_index));
        phase.insert(
            "profiling_index".into(),
            self.profiling_index.map_or(Value::Null, Value::from),
        );
        phase.insert("phase_name".into(), Value::String(self.phase_name.clone()));
        phase.insert("phase_kind".into(), Value::String(self.phase_kind.clone()));
        phase.insert(
            "start_ns".into(),
            self.start_ns.map_or(Value::Null, Value::from),
        );
        phase.insert(
            "end_ns".into(),
            self.end_ns.map_or(Value::Null, Value::from),
        );
        phase.insert("was_cancelled".into(), Value::Bool(self.was_cancelled));
        Value::Object(phase)
    }
}

/// `phases/<name>/server_metrics.json`: one phase's server-metric summary in
/// the oracle's per-phase envelope (`{schema_version, phase, data, warnings}`
/// with `data` the phase-scoped `ServerMetricsResults` dump — endpoint
/// summaries keyed by display endpoint, each with its phase-window fetch info
/// and its own series), every object key sorted and two-space indented with a
/// trailing newline, as `orjson.OPT_INDENT_2 | OPT_SORT_KEYS` writes it.
pub fn phase_server_metrics_json(
    header: &PhaseExportHeader,
    metrics: &BTreeMap<String, MetricEntry>,
    meta: &ReportServerMetricsMetadata,
    benchmark_id: Option<&str>,
) -> String {
    let mut endpoints: BTreeSet<&str> = meta.endpoint_info.keys().map(String::as_str).collect();
    for entry in metrics.values() {
        for series in &entry.series {
            if let Some(url) = &series.endpoint_url {
                endpoints.insert(url.as_str());
            }
        }
    }
    let mut endpoint_summaries = Map::new();
    for url in endpoints {
        let mut endpoint_metrics = Map::new();
        for (name, entry) in metrics {
            let mut series: Vec<&MetricSeries> = entry
                .series
                .iter()
                .filter(|series| series.endpoint_url.as_deref() == Some(url))
                .collect();
            if series.is_empty() {
                continue;
            }
            series.sort_by_key(|series| python_labels_repr(series.labels.as_ref()));
            let mut metric = Map::new();
            metric.insert(
                "type".into(),
                Value::String(prometheus_type(meta, name, entry)),
            );
            metric.insert(
                "description".into(),
                Value::String(meta.descriptions.get(name).cloned().unwrap_or_default()),
            );
            metric.insert(
                "series".into(),
                Value::Array(
                    series
                        .into_iter()
                        .map(|series| {
                            let mut value = build_json_series(series);
                            if let Value::Object(map) = &mut value {
                                map.remove("endpoint_url");
                            }
                            value
                        })
                        .collect(),
                ),
            );
            endpoint_metrics.insert(name.clone(), Value::Object(metric));
        }
        let mut summary = Map::new();
        summary.insert("endpoint_url".into(), Value::String(url.to_string()));
        if let Some(info) = meta.endpoint_info.get(url) {
            summary.insert("info".into(), build_json_endpoint_info(info));
        }
        summary.insert("metrics".into(), Value::Object(endpoint_metrics));
        endpoint_summaries.insert(normalize_endpoint_display(url), Value::Object(summary));
    }

    let urls = |list: &[String]| Value::Array(list.iter().cloned().map(Value::String).collect());
    let (start_ns, end_ns) = meta
        .profiling
        .as_ref()
        .map_or((0, 0), |range| (range.start_ns, range.end_ns));
    let mut data = Map::new();
    if let Some(benchmark_id) = benchmark_id {
        data.insert(
            "benchmark_id".into(),
            Value::String(benchmark_id.to_string()),
        );
    }
    // The oracle's phase-scoped result lists its scraped endpoints as both
    // configured and successful (`_build_concrete_phase_results`).
    data.insert(
        "endpoints_configured".into(),
        urls(&meta.endpoints_successful),
    );
    data.insert(
        "endpoints_successful".into(),
        urls(&meta.endpoints_successful),
    );
    data.insert(
        "endpoint_summaries".into(),
        Value::Object(endpoint_summaries),
    );
    data.insert("error_summary".into(), Value::Array(Vec::new()));
    data.insert("phase".into(), Value::String(header.phase_kind.clone()));
    data.insert("phase_index".into(), Value::from(header.phase_index));
    if let Some(profiling_index) = header.profiling_index {
        data.insert("profiling_index".into(), Value::from(profiling_index));
    }
    data.insert(
        "phase_name".into(),
        Value::String(header.phase_name.clone()),
    );
    data.insert(
        "phase_kind".into(),
        Value::String(header.phase_kind.clone()),
    );
    data.insert("phase_results".into(), Value::Array(Vec::new()));
    data.insert("start_ns".into(), Value::from(start_ns));
    data.insert("end_ns".into(), Value::from(end_ns));

    let mut payload = Map::new();
    payload.insert("schema_version".into(), Value::from(1));
    payload.insert("phase".into(), header.json());
    payload.insert("data".into(), Value::Object(data));
    payload.insert("warnings".into(), Value::Array(Vec::new()));
    // `{:#}` is serde_json's pretty printer, identical to `to_string_pretty`.
    let mut content = format!("{:#}", sort_keys(Value::Object(payload)));
    content.push('\n');
    content
}

/// Recursively order every object's keys, as `orjson.OPT_SORT_KEYS` does.
pub(crate) fn sort_keys(value: Value) -> Value {
    match value {
        Value::Object(map) => {
            let sorted: BTreeMap<String, Value> = map
                .into_iter()
                .map(|(key, value)| (key, sort_keys(value)))
                .collect();
            Value::Object(sorted.into_iter().collect())
        }
        Value::Array(items) => Value::Array(items.into_iter().map(sort_keys).collect()),
        other => other,
    }
}

/// The accumulator selects phase-first or timestamp-fallback endpoint summaries
/// together with their metrics. Export admission must use that same selection,
/// including endpoints with an empty metric map in a valid fallback window.
fn server_metrics_available(report: &dyn ReportView) -> Option<&ReportServerMetricsMetadata> {
    let meta = report.run_summary().server_metrics.as_ref()?;
    (!meta.endpoint_info.is_empty()).then_some(meta)
}

fn json_name(policy: &ServerMetricsExportConfig) -> String {
    aiperf_core::model::report::export_config::stemmed_export_name(
        policy.stem.as_deref(),
        JSON_FILE,
        "_server_metrics.json",
    )
}

fn csv_name(policy: &ServerMetricsExportConfig) -> String {
    aiperf_core::model::report::export_config::stemmed_export_name(
        policy.stem.as_deref(),
        CSV_FILE,
        "_server_metrics.csv",
    )
}

/// Preserve presence when lowering a report value.
///
/// A present non-finite statistic is kept as the number it carries: the JSON
/// sinks then retain its key as `null` (the oracle's `scrub_non_finite`) and
/// the CSV sink writes the oracle's `nan`/`inf` spelling. A structurally
/// absent statistic — and a required slot no measurement filled — is `None`.
fn present(value: ReportValue) -> Option<f64> {
    crate::export::nonfinite_passthrough(value)
}

/// Infer the artifact's display-unit spelling from the metric name and description.
fn display_unit(name: &str, description: &str) -> Option<&'static str> {
    let description = (!description.is_empty()).then_some(description);
    infer_unit(name, description).map(Unit::display_name)
}

/// Prometheus family type from metadata, or from the stats shape when absent.
/// Scalar stats default to `gauge`.
fn prometheus_type(meta: &ReportServerMetricsMetadata, name: &str, entry: &MetricEntry) -> String {
    if let Some(kind) = meta.metric_types.get(name) {
        return kind.clone();
    }
    match entry.series.first().map(|series| &series.stats) {
        Some(ReportStats::Counter(_)) => "counter",
        Some(ReportStats::Histogram(_)) => "histogram",
        _ => "gauge",
    }
    .to_string()
}

/// Deterministic single-quoted label-map representation used as a sort tie-break.
fn python_labels_repr(labels: Option<&BTreeMap<String, String>>) -> String {
    match labels {
        None => String::new(),
        Some(labels) if labels.is_empty() => "{}".to_string(),
        Some(labels) => {
            let mut out = String::from("{");
            for (index, (key, value)) in labels.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                out.push_str(&format!("'{key}': '{value}'"));
            }
            out.push('}');
            out
        }
    }
}

/// Render local time with a fractional part only for non-zero microseconds.
/// `None` only when the instant is outside chrono's representable range.
fn python_isoformat_from_ns(ns: i64) -> Option<String> {
    use chrono::{Local, TimeZone};
    // CPython's `datetime.fromtimestamp(ns / 1_000_000_000)` divides the exact
    // integer by 10^9 once (correctly rounded), then `modf`s the result into a
    // truncation-toward-zero whole part and a same-signed fraction, rounds the
    // fraction half-to-even to microseconds, and normalises a negative
    // fraction by borrowing one second. Negative epochs are real signed
    // timestamps, not an absent-window sentinel, so the split must stay signed
    // rather than flooring first.
    let seconds_f = crate::export::genai_perf::correctly_rounded_seconds(ns);
    let mut seconds = seconds_f.trunc() as i64;
    let mut micros = (seconds_f.fract() * 1e6).round_ties_even() as i64;
    if micros >= 1_000_000 {
        seconds += 1;
        micros -= 1_000_000;
    } else if micros < 0 {
        seconds -= 1;
        micros += 1_000_000;
    }
    let naive = Local
        .timestamp_opt(seconds, (micros as u32) * 1_000)
        .single()?
        .naive_local();
    Some(isoformat_naive(naive, micros as u32))
}

/// Render seconds plus an optional six-digit microsecond fraction.
fn isoformat_naive(naive: chrono::NaiveDateTime, micros: u32) -> String {
    let base = naive.format("%Y-%m-%dT%H:%M:%S").to_string();
    if micros == 0 {
        base
    } else {
        format!("{base}.{micros:06}")
    }
}

/// Builds the hybrid `server_metrics_export.json` content.
fn build_json(
    report: &dyn ReportView,
    meta: &ReportServerMetricsMetadata,
    policy: &ServerMetricsExportConfig,
) -> anyhow::Result<String> {
    let mut root = Map::new();
    root.insert(
        "schema_version".into(),
        Value::String(JSON_SCHEMA_VERSION.into()),
    );
    // The configured package version takes precedence over the report fallback.
    root.insert(
        "aiperf_version".into(),
        Value::String(
            policy
                .aiperf_version
                .clone()
                .unwrap_or_else(|| report.aiperf_version().to_owned()),
        ),
    );
    if let Some(benchmark_id) = &policy.benchmark_id {
        root.insert("benchmark_id".into(), Value::String(benchmark_id.clone()));
    }
    root.insert("summary".into(), build_json_summary(meta));
    // `metrics_phase` is always `profiling`.
    root.insert("metrics_phase".into(), Value::String("profiling".into()));
    root.insert(
        "metrics".into(),
        build_json_metrics(report.server_metrics(), meta),
    );
    let warmup = build_json_metrics(report.warmup_server_metrics(), meta);
    if let Value::Object(map) = &warmup
        && !map.is_empty()
    {
        root.insert("warmup_metrics".into(), warmup);
    }
    root.insert(
        "input_config".into(),
        match policy.input_config.view() {
            Value::Null => Value::Object(Map::new()),
            other => other.clone(),
        },
    );

    let mut content = serde_json::to_string_pretty(&Value::Object(root))?;
    // JSON output has no trailing newline.
    content.truncate(content.trim_end().len());
    let max_bytes = content
        .len()
        .checked_add(aiperf_core::model::report::export_config::PROJECTED_CONFIG_LIMITS.max_bytes)
        .ok_or_else(|| anyhow::anyhow!("server-metrics config overlay byte limit exceeded"))?;
    policy
        .input_config
        .overlay_in_json_text(&content, &["input_config".to_owned()], max_bytes)
        .map_err(Into::into)
}

/// Builds the `summary` object (endpoints, phase datetimes, endpoint metadata).
fn build_json_summary(meta: &ReportServerMetricsMetadata) -> Value {
    let mut summary = Map::new();
    summary.insert(
        "endpoints_configured".into(),
        Value::Array(
            meta.endpoints_configured
                .iter()
                .map(|url| Value::String(url.clone()))
                .collect(),
        ),
    );
    summary.insert(
        "endpoints_successful".into(),
        Value::Array(
            meta.endpoints_successful
                .iter()
                .map(|url| Value::String(url.clone()))
                .collect(),
        ),
    );
    let (start_ns, end_ns) = meta
        .profiling
        .as_ref()
        .map(|range| (range.start_ns, range.end_ns))
        .unwrap_or((0, 0));
    summary.insert(
        "start_time".into(),
        python_isoformat_from_ns(start_ns).map_or(Value::Null, Value::String),
    );
    summary.insert(
        "end_time".into(),
        python_isoformat_from_ns(end_ns).map_or(Value::Null, Value::String),
    );

    // Membership is selected together with metrics by the accumulator. Fetch
    // statistics cover the whole run even when metric values are time-filtered.
    let endpoint_info = meta
        .endpoint_info
        .iter()
        .map(|(url, info)| (url.clone(), build_json_endpoint_info(info)))
        .collect::<Map<_, _>>();
    if !endpoint_info.is_empty() {
        summary.insert("endpoint_info".into(), Value::Object(endpoint_info));
    }

    let mut phase_ranges = Map::new();
    if let Some(range) = &meta.profiling
        && range.start_ns < range.end_ns
    {
        phase_ranges.insert("profiling".into(), phase_range_json(range));
    }
    if let Some(range) = &meta.warmup
        && range.start_ns < range.end_ns
    {
        phase_ranges.insert("warmup".into(), phase_range_json(range));
    }
    if !phase_ranges.is_empty() {
        summary.insert("phase_time_ranges".into(), Value::Object(phase_ranges));
    }

    Value::Object(summary)
}

fn phase_range_json(range: &ReportServerMetricsPhaseRange) -> Value {
    let mut out = Map::new();
    out.insert("start_ns".into(), Value::from(range.start_ns));
    out.insert("end_ns".into(), Value::from(range.end_ns));
    Value::Object(out)
}

fn build_json_endpoint_info(info: &ReportServerMetricsEndpointInfo) -> Value {
    let mut map = Map::new();
    map.insert("total_fetches".into(), Value::from(info.total_fetches));
    map.insert("first_fetch_ns".into(), Value::from(info.first_fetch_ns));
    map.insert("last_fetch_ns".into(), Value::from(info.last_fetch_ns));
    insert_f64(&mut map, "avg_fetch_latency_ms", info.avg_fetch_latency_ms);
    map.insert("unique_updates".into(), Value::from(info.unique_updates));
    map.insert("first_update_ns".into(), Value::from(info.first_update_ns));
    map.insert("last_update_ns".into(), Value::from(info.last_update_ns));
    insert_f64(&mut map, "duration_seconds", info.duration_seconds);
    insert_f64(
        &mut map,
        "avg_update_interval_ms",
        info.avg_update_interval_ms,
    );
    if let Some(median) = info.median_update_interval_ms {
        insert_f64(&mut map, "median_update_interval_ms", median);
    }
    Value::Object(map)
}

/// Builds the metrics-first `metrics` / `warmup_metrics` object.
fn build_json_metrics(
    metrics: &BTreeMap<String, MetricEntry>,
    meta: &ReportServerMetricsMetadata,
) -> Value {
    let mut out = Map::new();
    for (name, entry) in metrics {
        let kind = prometheus_type(meta, name, entry);
        let description = meta.descriptions.get(name).cloned().unwrap_or_default();
        let mut metric = Map::new();
        metric.insert("type".into(), Value::String(kind));
        metric.insert("description".into(), Value::String(description.clone()));
        if let Some(unit) = display_unit(name, &description) {
            metric.insert("unit".into(), Value::String(unit.to_string()));
        }

        let mut series: Vec<&MetricSeries> = entry.series.iter().collect();
        series.sort_by(|left, right| {
            let left_key = (
                left.endpoint_url.clone().unwrap_or_default(),
                python_labels_repr(left.labels.as_ref()),
            );
            let right_key = (
                right.endpoint_url.clone().unwrap_or_default(),
                python_labels_repr(right.labels.as_ref()),
            );
            left_key.cmp(&right_key)
        });
        metric.insert(
            "series".into(),
            Value::Array(
                series
                    .iter()
                    .map(|series| build_json_series(series))
                    .collect(),
            ),
        );
        out.insert(name.clone(), Value::Object(metric));
    }
    Value::Object(out)
}

fn build_json_series(series: &MetricSeries) -> Value {
    let mut out = Map::new();
    if let Some(url) = &series.endpoint_url {
        out.insert("endpoint_url".into(), Value::String(url.clone()));
    }
    if let Some(labels) = &series.labels {
        out.insert("labels".into(), labels_json(labels));
    }
    match &series.stats {
        ReportStats::Counter(counter) => {
            let mut stats = Map::new();
            if let Some(total) = present(counter.total) {
                insert_f64(&mut stats, "total", total);
            }
            if let Some(rate) = counter.rate.and_then(present) {
                insert_f64(&mut stats, "rate", rate);
            }
            if let Some(rate_avg) = counter.rate_avg.and_then(present) {
                insert_f64(&mut stats, "rate_avg", rate_avg);
            }
            if let Some(rate_min) = counter.rate_min.and_then(present) {
                insert_f64(&mut stats, "rate_min", rate_min);
            }
            if let Some(rate_max) = counter.rate_max.and_then(present) {
                insert_f64(&mut stats, "rate_max", rate_max);
            }
            if let Some(rate_std) = counter.rate_std.and_then(present) {
                insert_f64(&mut stats, "rate_std", rate_std);
            }
            out.insert("stats".into(), Value::Object(stats));
            if let Some(slices) = counter_timeslices(&series.timeslices) {
                out.insert("timeslices".into(), slices);
            }
        }
        ReportStats::Histogram(histogram) => {
            let mut stats = Map::new();
            stats.insert("count".into(), Value::from(histogram.count));
            // An empty phase delta carries only its count and bucket deltas
            // (the oracle's `HistogramStats(count=0)` branch, which builds no
            // timeslices).
            if histogram.count == 0 {
                out.insert("stats".into(), Value::Object(stats));
                if !histogram.buckets.is_empty() {
                    out.insert("buckets".into(), buckets_json(&histogram.buckets));
                }
                return Value::Object(out);
            }
            if let Some(sum) = present(histogram.sum) {
                insert_f64(&mut stats, "sum", sum);
            }
            if let Some(avg) = histogram.avg.and_then(present) {
                insert_f64(&mut stats, "avg", avg);
            }
            if let Some(rate) = histogram.count_rate.and_then(present) {
                insert_f64(&mut stats, "count_rate", rate);
            }
            if let Some(rate) = histogram.sum_rate.and_then(present) {
                insert_f64(&mut stats, "sum_rate", rate);
            }
            for percentile in PERCENTILES {
                if let Some(value) = histogram
                    .percentiles
                    .get(&format!("p{percentile}"))
                    .copied()
                    .and_then(present)
                {
                    insert_f64(&mut stats, &format!("p{percentile}_estimate"), value);
                }
            }
            out.insert("stats".into(), Value::Object(stats));
            if !histogram.buckets.is_empty() {
                out.insert("buckets".into(), buckets_json(&histogram.buckets));
            }
            if let Some(slices) = histogram_timeslices(&series.timeslices) {
                out.insert("timeslices".into(), slices);
            }
        }
        ReportStats::Distribution(dist) => {
            let mut stats = Map::new();
            for (key, value) in [
                ("avg", dist.avg),
                ("min", dist.min),
                ("max", dist.max),
                ("std", dist.std),
            ] {
                if let Some(value) = value.and_then(present) {
                    insert_f64(&mut stats, key, value);
                }
            }
            for percentile in PERCENTILES {
                if let Some(value) = dist
                    .percentiles
                    .get(&format!("p{percentile}"))
                    .copied()
                    .and_then(present)
                {
                    insert_f64(&mut stats, &format!("p{percentile}"), value);
                }
            }
            out.insert("stats".into(), Value::Object(stats));
            if let Some(slices) = gauge_timeslices(&series.timeslices) {
                out.insert("timeslices".into(), slices);
            }
        }
        ReportStats::Scalar(_) => {
            // Server-metric series are never scalar; emit an empty stats object
            // rather than panicking on an out-of-contract report.
            out.insert("stats".into(), Value::Object(Map::new()));
        }
        ReportStats::Ratio(_) => {
            // Server-metric series are never block-accumulator ratios; emit an
            // empty stats object like the out-of-contract scalar path.
            out.insert("stats".into(), Value::Object(Map::new()));
        }
    }
    Value::Object(out)
}

fn labels_json(labels: &BTreeMap<String, String>) -> Value {
    Value::Object(
        labels
            .iter()
            .map(|(key, value)| (key.clone(), Value::String(value.clone())))
            .collect(),
    )
}

fn buckets_json(buckets: &BTreeMap<String, u64>) -> Value {
    Value::Object(
        ordered_buckets(buckets)
            .into_iter()
            .map(|(bound, count)| (bound.clone(), Value::from(*count)))
            .collect(),
    )
}

/// Histogram buckets in ascending upper-bound order with `+Inf` last — the
/// oracle's `_bucket_sort_key` (`float(le)`, `+Inf` as infinity) — rather than
/// the map's lexicographic order, which puts `+Inf` first and `10.0` before
/// `2.5`. The sort is stable, so equal bounds keep map order.
fn ordered_buckets(buckets: &BTreeMap<String, u64>) -> Vec<(&String, &u64)> {
    let bound = |le: &str| {
        if le == "+Inf" {
            f64::INFINITY
        } else {
            le.parse::<f64>().unwrap_or(f64::NAN)
        }
    };
    let mut ordered: Vec<_> = buckets.iter().collect();
    ordered.sort_by(|(left, _), (right, _)| bound(left).total_cmp(&bound(right)));
    ordered
}

fn gauge_timeslices(slices: &[ReportTimeslice]) -> Option<Value> {
    let projected: Vec<Value> = slices
        .iter()
        .filter_map(|slice| {
            let ReportStats::Distribution(dist) = &slice.stats else {
                return None;
            };
            let avg = dist.avg.and_then(present)?;
            let min = dist.min.and_then(present)?;
            let max = dist.max.and_then(present)?;
            let mut map = timeslice_head(slice);
            insert_f64(&mut map, "avg", avg);
            insert_f64(&mut map, "min", min);
            insert_f64(&mut map, "max", max);
            Some(Value::Object(map))
        })
        .collect();
    (!projected.is_empty()).then_some(Value::Array(projected))
}

fn counter_timeslices(slices: &[ReportTimeslice]) -> Option<Value> {
    let projected: Vec<Value> = slices
        .iter()
        .filter_map(|slice| {
            let ReportStats::Counter(counter) = &slice.stats else {
                return None;
            };
            let total = present(counter.total)?;
            let rate = counter.rate.and_then(present)?;
            let mut map = timeslice_head(slice);
            insert_f64(&mut map, "total", total);
            insert_f64(&mut map, "rate", rate);
            Some(Value::Object(map))
        })
        .collect();
    (!projected.is_empty()).then_some(Value::Array(projected))
}

fn histogram_timeslices(slices: &[ReportTimeslice]) -> Option<Value> {
    let projected: Vec<Value> = slices
        .iter()
        .filter_map(|slice| {
            let ReportStats::Histogram(histogram) = &slice.stats else {
                return None;
            };
            let sum = present(histogram.sum)?;
            let avg = histogram.avg.and_then(present)?;
            let mut map = timeslice_head(slice);
            map.insert("count".into(), Value::from(histogram.count));
            insert_f64(&mut map, "sum", sum);
            insert_f64(&mut map, "avg", avg);
            if !histogram.buckets.is_empty() {
                map.insert("buckets".into(), buckets_json(&histogram.buckets));
            }
            Some(Value::Object(map))
        })
        .collect();
    (!projected.is_empty()).then_some(Value::Array(projected))
}

/// Emit `start_ns`, `end_ns`, and `is_complete: false` only for partial slices.
fn timeslice_head(slice: &ReportTimeslice) -> Map<String, Value> {
    let mut map = Map::new();
    map.insert("start_ns".into(), Value::from(slice.start_ns));
    map.insert("end_ns".into(), Value::from(slice.end_ns));
    if !slice.complete {
        map.insert("is_complete".into(), Value::Bool(false));
    }
    map
}

/// Insert finite values as JSON numbers and any non-finite value as JSON null.
fn insert_f64(map: &mut Map<String, Value>, key: &str, value: f64) {
    let number = serde_json::Number::from_f64(value)
        .map(Value::Number)
        .unwrap_or(Value::Null);
    map.insert(key.to_string(), number);
}

/// One CSV row's worth of metric facts (one native series).
struct CsvMetricInfo<'a> {
    endpoint: String,
    metric_name: &'a str,
    description: &'a str,
    unit: Option<&'static str>,
    stats: &'a ReportStats,
    labels: Option<&'a BTreeMap<String, String>>,
}

impl CsvMetricInfo<'_> {
    fn is_info_metric(&self) -> bool {
        self.metric_name.ends_with("_info")
    }
}

/// Gauge and unknown stat-column order.
const GAUGE_STAT_KEYS: [&str; 13] = [
    "avg", "min", "max", "std", "p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99",
];
/// Counter stat columns.
const COUNTER_STAT_KEYS: [&str; 6] = [
    "total", "rate", "rate_avg", "rate_min", "rate_max", "rate_std",
];
/// Histogram stat columns (note the distinct order from the JSON stats shape).
const HISTOGRAM_STAT_KEYS: [&str; 14] = [
    "count",
    "count_rate",
    "sum",
    "sum_rate",
    "avg",
    "p1_estimate",
    "p5_estimate",
    "p10_estimate",
    "p25_estimate",
    "p50_estimate",
    "p75_estimate",
    "p90_estimate",
    "p95_estimate",
    "p99_estimate",
];

fn stat_keys(kind: &str) -> &'static [&'static str] {
    match kind {
        "counter" => &COUNTER_STAT_KEYS,
        "histogram" => &HISTOGRAM_STAT_KEYS,
        _ => &GAUGE_STAT_KEYS,
    }
}

/// A CSV statistic before formatting.
enum StatCell {
    Absent,
    Int(u64),
    Float(f64),
}

impl StatCell {
    /// Format absent values as empty, integers exactly, and reals to four
    /// decimals — a present non-finite real keeps the oracle's literal
    /// `nan`/`inf`/`-inf` cell.
    fn format(&self) -> String {
        match self {
            StatCell::Absent => String::new(),
            StatCell::Int(value) => value.to_string(),
            StatCell::Float(value) => {
                aiperf_core::model::report::export_sdk::helpers::format_csv_float_with_precision(
                    *value, 4,
                )
            }
        }
    }
}

fn csv_stat(stats: &ReportStats, key: &str) -> StatCell {
    match stats {
        ReportStats::Distribution(dist) => {
            let value = match key {
                "avg" => dist.avg,
                "min" => dist.min,
                "max" => dist.max,
                "std" => dist.std,
                other => dist.percentiles.get(other).copied(),
            };
            value
                .and_then(present)
                .map_or(StatCell::Absent, StatCell::Float)
        }
        ReportStats::Counter(counter) => match key {
            "total" => present(counter.total).map_or(StatCell::Absent, StatCell::Float),
            "rate" => counter
                .rate
                .and_then(present)
                .map_or(StatCell::Absent, StatCell::Float),
            "rate_avg" => counter
                .rate_avg
                .and_then(present)
                .map_or(StatCell::Absent, StatCell::Float),
            "rate_min" => counter
                .rate_min
                .and_then(present)
                .map_or(StatCell::Absent, StatCell::Float),
            "rate_max" => counter
                .rate_max
                .and_then(present)
                .map_or(StatCell::Absent, StatCell::Float),
            "rate_std" => counter
                .rate_std
                .and_then(present)
                .map_or(StatCell::Absent, StatCell::Float),
            _ => StatCell::Absent,
        },
        ReportStats::Histogram(histogram) => match key {
            "count" => StatCell::Int(histogram.count),
            // An empty phase delta has only its count (oracle `HistogramStats(count=0)`).
            _ if histogram.count == 0 => StatCell::Absent,
            "count_rate" => histogram
                .count_rate
                .and_then(present)
                .map_or(StatCell::Absent, StatCell::Float),
            "sum" => present(histogram.sum).map_or(StatCell::Absent, StatCell::Float),
            "sum_rate" => histogram
                .sum_rate
                .and_then(present)
                .map_or(StatCell::Absent, StatCell::Float),
            "avg" => histogram
                .avg
                .and_then(present)
                .map_or(StatCell::Absent, StatCell::Float),
            estimate => {
                let percentile = estimate.strip_suffix("_estimate").unwrap_or(estimate);
                histogram
                    .percentiles
                    .get(percentile)
                    .copied()
                    .and_then(present)
                    .map_or(StatCell::Absent, StatCell::Float)
            }
        },
        ReportStats::Scalar(_) => StatCell::Absent,
        ReportStats::Ratio(_) => StatCell::Absent,
    }
}

/// Builds the full `server_metrics_export.csv` content.
fn build_csv(
    report: &dyn ReportView,
    policy: &ServerMetricsExportConfig,
) -> anyhow::Result<String> {
    // Comment header lines use `\n`; the CSV body below uses `\r\n`.
    let mut content = String::new();
    content.push_str("# AIPerf Server Metrics Export (CSV)\n");
    content.push_str(&format!(
        "# aiperf_version: {}\n",
        policy
            .aiperf_version
            .as_deref()
            .unwrap_or(report.aiperf_version())
    ));
    content.push_str(&format!("# schema_version: {CSV_SCHEMA_VERSION}\n"));
    content.push_str(&format!(
        "# benchmark_id: {}\n",
        policy.benchmark_id.as_deref().unwrap_or("None")
    ));
    content.push_str("# Note: Same benchmark_id and version appear in JSON and Parquet exports\n");
    content.push_str("#\n");

    let meta = report
        .run_summary()
        .server_metrics
        .as_ref()
        .context("server-metrics CSV requires server-metrics metadata")?;

    // Group every series into its Prometheus type bucket.
    let mut by_type: BTreeMap<String, Vec<CsvMetricInfo<'_>>> = BTreeMap::new();
    for (name, entry) in report.server_metrics() {
        let kind = prometheus_type(meta, name, entry);
        let description = meta
            .descriptions
            .get(name)
            .map(String::as_str)
            .unwrap_or("");
        let unit = display_unit(name, description);
        for series in &entry.series {
            let endpoint = series
                .endpoint_url
                .as_deref()
                .map(normalize_endpoint_display)
                .unwrap_or_default();
            by_type
                .entry(kind.clone())
                .or_default()
                .push(CsvMetricInfo {
                    endpoint,
                    metric_name: name,
                    description,
                    unit,
                    stats: &series.stats,
                    labels: series.labels.as_ref(),
                });
        }
    }

    // Pull info metrics out of the gauge bucket into the transposed section.
    let mut info_metrics: Vec<CsvMetricInfo<'_>> = Vec::new();
    if let Some(gauges) = by_type.get_mut("gauge") {
        let (info, kept): (Vec<_>, Vec<_>) = std::mem::take(gauges)
            .into_iter()
            .partition(|m| m.is_info_metric());
        info_metrics = info;
        *gauges = kept;
        if gauges.is_empty() {
            by_type.remove("gauge");
        }
    }

    // Each section is serialized independently, then joined by a blank `\r\n`
    // line; the csv crate cannot emit a bare zero-field record without quoting it.
    let mut sections: Vec<Vec<u8>> = Vec::new();
    for kind in ["gauge", "counter", "histogram", "unknown"] {
        if let Some(metrics) = by_type.get(kind) {
            sections.push(render_section(kind, metrics)?);
        }
    }
    if !info_metrics.is_empty() {
        sections.push(render_info_section(&info_metrics)?);
    }

    let body = sections.join(&b"\r\n"[..]);
    content.push_str(&String::from_utf8(body).context("server-metrics CSV is not UTF-8")?);
    Ok(content)
}

/// Serializes one type section to CSV bytes (CRLF-terminated rows).
fn render_section(kind: &str, metrics: &[CsvMetricInfo<'_>]) -> anyhow::Result<Vec<u8>> {
    let mut writer = crlf_csv_writer(Vec::new());
    write_section(&mut writer, kind, metrics)?;
    writer
        .into_inner()
        .map_err(|error| anyhow::anyhow!("flushing server-metrics CSV section: {error}"))
}

/// Serializes the transposed info section to CSV bytes.
fn render_info_section(metrics: &[CsvMetricInfo<'_>]) -> anyhow::Result<Vec<u8>> {
    let mut writer = crlf_csv_writer(Vec::new());
    write_info_section(&mut writer, metrics)?;
    writer
        .into_inner()
        .map_err(|error| anyhow::anyhow!("flushing server-metrics CSV info section: {error}"))
}

fn write_section<W: std::io::Write>(
    writer: &mut csv::Writer<W>,
    kind: &str,
    metrics: &[CsvMetricInfo<'_>],
) -> csv::Result<()> {
    let keys = stat_keys(kind);
    let label_order = optimal_label_order(metrics);

    let mut header: Vec<String> = vec![
        "Endpoint".into(),
        "Type".into(),
        "Metric".into(),
        "Unit".into(),
    ];
    header.extend(keys.iter().map(|key| (*key).to_string()));
    header.extend(label_order.iter().cloned());
    header.push("Description".into());
    let is_histogram = kind == "histogram";
    if is_histogram {
        header.push("buckets".into());
    }
    writer.write_record(&header)?;

    let mut ordered: Vec<&CsvMetricInfo<'_>> = metrics.iter().collect();
    ordered.sort_by(|left, right| {
        vertical_sort_key(left, &label_order).cmp(&vertical_sort_key(right, &label_order))
    });

    for metric in ordered {
        let is_info = metric.is_info_metric();
        let mut row: Vec<String> = vec![
            metric.endpoint.clone(),
            kind.to_string(),
            metric.metric_name.to_string(),
            metric.unit.unwrap_or("").to_string(),
        ];
        for key in keys {
            row.push(csv_stat(metric.stats, key).format());
        }
        let empty = BTreeMap::new();
        let labels = metric.labels.unwrap_or(&empty);
        for label_key in &label_order {
            if is_info {
                row.push(String::new());
            } else {
                row.push(labels.get(label_key).cloned().unwrap_or_default());
            }
        }
        row.push(metric.description.to_string());
        if is_histogram {
            row.push(histogram_buckets_cell(metric.stats));
        }
        writer.write_record(&row)?;
    }
    Ok(())
}

/// Histogram `buckets` column: `key=value` joined by `;` in ascending bound order.
fn histogram_buckets_cell(stats: &ReportStats) -> String {
    let ReportStats::Histogram(histogram) = stats else {
        return String::new();
    };
    ordered_buckets(&histogram.buckets)
        .into_iter()
        .map(|(bound, count)| format!("{bound}={}", StatCell::Int(*count).format()))
        .collect::<Vec<_>>()
        .join(";")
}

fn write_info_section<W: std::io::Write>(
    writer: &mut csv::Writer<W>,
    metrics: &[CsvMetricInfo<'_>],
) -> csv::Result<()> {
    writer.write_record(["Endpoint", "Metric", "Key", "Value", "Description"])?;
    let mut ordered: Vec<&CsvMetricInfo<'_>> = metrics.iter().collect();
    ordered.sort_by(|left, right| {
        (left.metric_name, &left.endpoint).cmp(&(right.metric_name, &right.endpoint))
    });
    for metric in ordered {
        let empty = BTreeMap::new();
        let labels = metric.labels.unwrap_or(&empty);
        for (key, value) in labels {
            writer.write_record([
                metric.endpoint.as_str(),
                metric.metric_name,
                key,
                value,
                metric.description,
            ])?;
        }
    }
    Ok(())
}

/// Order exclusive labels before shared bridge labels within each co-occurrence
/// family, with families ordered by their minimum member.
fn optimal_label_order(metrics: &[CsvMetricInfo<'_>]) -> Vec<String> {
    let label_sets: Vec<BTreeSet<String>> = metrics
        .iter()
        .filter(|metric| !metric.is_info_metric())
        .filter_map(|metric| metric.labels)
        .filter(|labels| !labels.is_empty())
        .map(|labels| labels.keys().cloned().collect())
        .collect();

    let mut all_labels: BTreeSet<String> = BTreeSet::new();
    for set in &label_sets {
        all_labels.extend(set.iter().cloned());
    }
    if all_labels.is_empty() {
        return Vec::new();
    }

    let mut parent: BTreeMap<String, String> = BTreeMap::new();
    fn find(parent: &mut BTreeMap<String, String>, node: &str) -> String {
        let current = parent
            .entry(node.to_string())
            .or_insert_with(|| node.to_string())
            .clone();
        if current == node {
            node.to_string()
        } else {
            let root = find(parent, &current);
            parent.insert(node.to_string(), root.clone());
            root
        }
    }
    for set in &label_sets {
        let sorted: Vec<&String> = set.iter().collect();
        for pair in sorted.windows(2) {
            let root_b = find(&mut parent, pair[1]);
            let root_a = find(&mut parent, pair[0]);
            parent.insert(root_b, root_a);
        }
    }

    let mut families: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for label in &all_labels {
        let root = find(&mut parent, label);
        families.entry(root).or_default().insert(label.clone());
    }
    let bridges: BTreeSet<String> = all_labels
        .iter()
        .filter(|label| label_sets.iter().filter(|set| set.contains(*label)).count() > 1)
        .cloned()
        .collect();

    let mut family_vec: Vec<BTreeSet<String>> = families.into_values().collect();
    family_vec.sort_by(|left, right| left.iter().min().cmp(&right.iter().min()));

    let mut result = Vec::new();
    for family in family_vec {
        for label in &family {
            if !bridges.contains(label) {
                result.push(label.clone());
            }
        }
        for label in &family {
            if bridges.contains(label) {
                result.push(label.clone());
            }
        }
    }
    result
}

/// Cluster rows by label fill pattern, then name, endpoint, and label representation.
fn vertical_sort_key(
    metric: &CsvMetricInfo<'_>,
    label_order: &[String],
) -> (String, String, String, String) {
    let empty = BTreeMap::new();
    let labels = metric.labels.unwrap_or(&empty);
    let pattern: String = label_order
        .iter()
        .map(|column| {
            if labels.contains_key(column) {
                '1'
            } else {
                '0'
            }
        })
        .collect();
    let labels_repr = if labels.is_empty() {
        String::new()
    } else {
        python_labels_repr(Some(labels))
    };
    (
        pattern,
        metric.metric_name.to_string(),
        metric.endpoint.clone(),
        labels_repr,
    )
}
