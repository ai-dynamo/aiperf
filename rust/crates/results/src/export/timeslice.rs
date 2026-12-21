// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Timeslice sink for `profile_export_aiperf_timeslices.{json,csv}`.
//!
//! Per-series slices are grouped by `(start_ns, end_ns, complete)` and sorted by
//! that tuple. Each metric uses its sole series or unique unlabeled aggregate.
//! JSON omits `is_complete` for complete slices and orders metric fields as
//! `unit, avg, p1, p5, p10, p25, p50, p75, p90, p95, p99, min, max, std, count,
//! sum`; scalar counts and absent fields are omitted. CSV uses
//! `Timeslice,Start_NS,End_NS,Metric,Unit,Stat,Value`, tag-sorted metrics, fixed
//! stat order, and CRLF records. CSV floating-point statistics render to two
//! decimals; JSON integer counts render directly from their integer form.
//!
//! Optional absence omits a statistic; a required-but-unfilled slot instead
//! keeps JSON `null` without producing a CSV row. Finite values render normally.
//! A present non-finite statistic also keeps JSON `null`, but its CSV row has an
//! empty `Value` cell under the accepted-different disposition. The sole row-presence exception is an
//! error-adjusted non-finite `std`, which the oracle omits before either sink.

use std::collections::BTreeMap;
use std::path::{Component, Path};

use anyhow::{Context, bail, ensure};
use serde_json::{Map, Value};

use crate::export::{ExportConfig, Exporter, crlf_csv_writer};
use crate::report::model::exporter::FileExport;
use crate::report::model::exporter::FileExportOrder;
use aiperf_core::model::metrics::catalog::MetricType;
use aiperf_core::model::report::export_config::MetricVisibility;
use aiperf_core::model::report::report_output::MetricSeries;
use aiperf_core::model::report::report_output::ReportStats;
use aiperf_core::model::report::report_output::ReportValue;
use aiperf_core::model::report::report_view::ReportView;

/// Canonical percentile field order shared by the JSON `JsonMetricResult`
/// declaration and the CSV `STAT_KEYS` list. A `BTreeMap` key sort is *not*
/// usable here: lexical ordering places `p10` before `p5`, so the fixed numeric
/// order must be applied explicitly.
const PERCENTILE_ORDER: [&str; 9] = ["p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99"];

/// One lowered timeslice statistic. Optional absence, required absence, and
/// present non-finiteness stay distinct because their JSON key and CSV row
/// behavior differ.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
enum SliceValue {
    /// Structurally absent: the oracle's `None` under `exclude_none`.
    #[default]
    Absent,
    /// A required slot produced no measurement: JSON keeps `null`, CSV omits
    /// the row rather than presenting it as a non-finite measurement.
    RequiredAbsent,
    /// Present finite value.
    Finite(f64),
    /// Present but not finite: JSON keeps `null`, while CSV keeps the row with
    /// an empty value cell under the accepted-different disposition.
    NonFinite,
}

impl SliceValue {
    fn from_report(value: ReportValue) -> Self {
        match value {
            ReportValue::Finite(value) if value.is_finite() => Self::Finite(value),
            // A defensively mislabeled `Finite` payload is non-finite all the
            // same; the oracle's `scrub_non_finite` treats it as such.
            ReportValue::Finite(_) | ReportValue::NonFinite(_) => Self::NonFinite,
            ReportValue::Absent => Self::RequiredAbsent,
        }
    }

    fn from_optional(value: Option<ReportValue>) -> Self {
        value.map_or(Self::Absent, Self::from_report)
    }
}

/// Per-slice, per-metric statistics lowered to the outer-orchestrator
/// contract. Each numeric field is absent, finite, or present-but-non-finite.
#[derive(Debug, Clone, Default)]
struct SliceStats {
    avg: SliceValue,
    min: SliceValue,
    max: SliceValue,
    sum: SliceValue,
    std: SliceValue,
    /// Record-distribution observation count; suppressed for scalar metrics.
    count: Option<i64>,
    /// Percentiles retained in canonical numeric order.
    percentiles: Vec<(&'static str, SliceValue)>,
}

#[derive(Debug, Clone)]
struct SliceMetric {
    /// Stable metric tag (report key); drives CSV metric-sort and JSON field key.
    tag: String,
    /// Display header (metric-catalog header, falling back to the tag) for the CSV.
    header: String,
    /// Metric display unit copied from the report metric entry.
    unit: String,
    stats: SliceStats,
}

/// One regrouped compatibility slice keyed by `(start_ns, end_ns, complete)`.
#[derive(Debug, Clone)]
struct SliceGroup {
    start_ns: i64,
    end_ns: i64,
    complete: bool,
    /// Metrics in tag-sorted order (report `metrics` is a `BTreeMap`).
    metrics: Vec<SliceMetric>,
}

pub struct TimesliceExporter;

impl Exporter for TimesliceExporter {
    fn name(&self) -> &'static str {
        "timeslice"
    }

    fn enabled(&self, cfg: &ExportConfig) -> bool {
        cfg.timeslice.json || cfg.timeslice.csv
    }

    fn export(
        &self,
        report: &dyn ReportView,
        artifact_dir: &Path,
        cfg: &ExportConfig,
    ) -> anyhow::Result<()> {
        let slices = regroup_timeslices(report, cfg.visibility)?;
        // Empty timeslice sets produce no artifacts.
        if slices.is_empty() {
            return Ok(());
        }

        let base = timeslice_base(cfg);

        if cfg.timeslice.json {
            let content = render_json(&slices, &cfg.timeslice.input_config)?;
            write_artifact(artifact_dir, &format!("{base}_timeslices.json"), &content)?;
        }
        if cfg.timeslice.csv {
            let content = render_csv(&slices)?;
            write_artifact(artifact_dir, &format!("{base}_timeslices.csv"), &content)?;
        }
        Ok(())
    }

    /// Oracle `TimesliceMetrics{Csv,Json}Exporter`, narrowed to what native
    /// `export` writes: a file is announced only when the visible,
    /// aggregate-bearing timeslices that `export` would render are non-empty.
    /// A hidden-only or aggregate-less result announces nothing, rather than
    /// announcing the oracle's availability gate that `export` never honors.
    /// The JSON one also inherits the summary-JSON gate, which the native
    /// `json` flag already folds in.
    fn announced_files(&self, report: &dyn ReportView, cfg: &ExportConfig) -> Vec<FileExport> {
        // Share the export gate so hidden-only or aggregate-less slices cannot
        // announce artifacts that `export` will not write.
        let slices = match regroup_timeslices(report, cfg.visibility) {
            Ok(slices) => slices,
            Err(error) => {
                // `export` surfaces the same error; keep the reason visible
                // here instead of announcing nothing silently.
                tracing::debug!(error = %error, "timeslice announcement skipped: regroup failed");
                return Vec::new();
            }
        };
        if slices.is_empty() {
            return Vec::new();
        }
        let base = timeslice_base(cfg);
        let mut files = Vec::new();
        if cfg.timeslice.csv {
            files.push(FileExport::new(
                FileExportOrder::TimesliceCsv,
                format!("{base}_timeslices.csv"),
            ));
        }
        if cfg.timeslice.json {
            files.push(FileExport::new(
                FileExportOrder::TimesliceJson,
                format!("{base}_timeslices.json"),
            ));
        }
        files
    }
}

crate::register_exporter!(crate::report::model::exporter::ExporterRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::export::BuiltinExportersMarker>(),
    origin: crate::report::model::exporter::DeclarationOrigin {
        module: module_path!(),
        implementation: "TimesliceExporter",
    },
    id: "timeslice",
    emit_order: 2,
    register: |registry| {
        registry.register_declared_exporter("timeslice", 2, std::sync::Arc::new(TimesliceExporter))
    },
});

/// Timeslice artifact stem.
fn timeslice_base(cfg: &ExportConfig) -> &str {
    cfg.timeslice
        .stem
        .as_deref()
        .unwrap_or("profile_export_aiperf")
}

/// Filter hidden metrics, select summary series, and group slices by
/// `(start_ns, end_ns, complete)` in sorted order.
fn regroup_timeslices(
    report: &dyn ReportView,
    visibility: MetricVisibility,
) -> anyhow::Result<Vec<SliceGroup>> {
    let mut groups: BTreeMap<(i64, i64, bool), Vec<SliceMetric>> = BTreeMap::new();

    for (tag, entry) in report.metrics() {
        // Python filters each timeslice with `_filter_hidden_metrics`, and its
        // derived run-scoped latencies are computed only on the overall
        // results — never per slice — so at default visibility the timeslice
        // gate excludes every INTERNAL metric regardless of SUMMARY_VISIBLE;
        // developer visibility admits INTERNAL metrics per
        // slice; unregistered tags are always kept.
        if crate::export::is_hidden_timeslice_metric(tag, visibility) {
            continue;
        }

        let series = match summary_series(tag, &entry.series)? {
            Some(series) => series,
            None => continue,
        };

        // Python's CSV writes `metric.header or tag`: the `MetricRegistry`
        // display header, falling back to the tag for unregistered metrics.
        // Dynamic `adj_<parent>` tags carry no catalog entry; the oracle
        // renders them under the parent header with the "(error-adjusted)"
        // suffix, matching the accumulator's own adjusted_from_parent
        // construction.
        let spec = crate::export::catalog_spec(tag);
        let adjusted_header = adj_header(tag);
        let is_error_adjusted = adjusted_header.is_some();
        let header = spec.map_or_else(
            || adjusted_header.unwrap_or_else(|| tag.clone()),
            |spec| spec.def.header.to_owned(),
        );
        // Scalar (AGGREGATE/DERIVED) metrics suppress `count` in JSON.
        let is_scalar = spec
            .is_some_and(|spec| matches!(spec.kind, MetricType::Aggregate | MetricType::Derived));

        for slice in &series.timeslices {
            let stats = lower_stats(&slice.stats, is_scalar, is_error_adjusted);
            groups
                .entry((slice.start_ns, slice.end_ns, slice.complete))
                .or_default()
                .push(SliceMetric {
                    tag: tag.clone(),
                    header: header.clone(),
                    unit: entry.unit.clone(),
                    stats,
                });
        }
    }

    Ok(groups
        .into_iter()
        .map(|((start_ns, end_ns, complete), metrics)| SliceGroup {
            start_ns,
            end_ns,
            complete,
            metrics,
        })
        .collect())
}

/// The display header for a genuine adjusted-latency tag: the parent's catalog
/// header with the oracle's "(error-adjusted)" suffix. A custom `adj_` name is
/// not enough: the parent must either include failed requests in its native
/// adjusted percentile population or be the separately masked effective
/// latency. `None` preserves the custom metric's own tag and non-finite stats.
fn adj_header(tag: &str) -> Option<String> {
    if !crate::export::is_error_adjusted_latency(tag) {
        return None;
    }
    let parent = tag.strip_prefix("adj_")?;
    let spec = crate::export::catalog_spec(parent)?;
    Some(format!("{} (error-adjusted)", spec.def.header))
}

/// Select a metric's summary series exactly as `_summary_series`: the single
/// series when there is one, otherwise the unique unlabeled aggregate series.
/// Zero unlabeled series among many yields `None` (metric contributes no
/// slices); more than one unlabeled aggregate is a hard report error.
fn summary_series<'a>(
    tag: &str,
    series: &'a [MetricSeries],
) -> anyhow::Result<Option<&'a MetricSeries>> {
    match crate::export::summary_series(series) {
        crate::export::SummarySeries::Empty => {
            bail!("metric {tag:?} must contain at least one series")
        }
        crate::export::SummarySeries::Selected(series) => Ok(Some(series)),
        crate::export::SummarySeries::NoAggregate => Ok(None),
        crate::export::SummarySeries::Ambiguous => {
            bail!("metric {tag:?} contains multiple unlabeled aggregate series")
        }
    }
}

/// Percentiles retained in canonical numeric order. Present non-finite entries
/// are retained as [`SliceValue::NonFinite`]; only structurally absent
/// percentiles are dropped.
fn ordered_percentiles(
    percentiles: &BTreeMap<String, ReportValue>,
) -> Vec<(&'static str, SliceValue)> {
    PERCENTILE_ORDER
        .iter()
        .filter_map(|&key| {
            percentiles
                .get(key)
                .map(|value| (key, SliceValue::from_report(*value)))
        })
        .collect()
}

/// Lower one type-specific report stats block to the compatibility stat set.
/// `is_scalar` controls `count` suppression. The oracle never constructs an
/// error-adjusted `std`; a non-finite adjusted `std` is therefore absent, while
/// every other present non-finite statistic retains its JSON key and CSV row.
fn lower_stats(stats: &ReportStats, is_scalar: bool, is_error_adjusted: bool) -> SliceStats {
    match stats {
        ReportStats::Distribution(dist) => SliceStats {
            avg: SliceValue::from_optional(dist.avg),
            min: SliceValue::from_optional(dist.min),
            max: SliceValue::from_optional(dist.max),
            // Oracle parity: the windowed accumulator feeds `metric_result_from_array`,
            // whose `MetricResult` carries the running `sum` and whose JSON/CSV
            // projection retains it.
            sum: SliceValue::from_optional(dist.sum),
            std: if is_error_adjusted
                && matches!(SliceValue::from_optional(dist.std), SliceValue::NonFinite)
            {
                SliceValue::Absent
            } else {
                SliceValue::from_optional(dist.std)
            },
            count: if is_scalar {
                None
            } else {
                dist.count.map(|count| count as i64)
            },
            percentiles: ordered_percentiles(&dist.percentiles),
        },
        ReportStats::Scalar(scalar) => {
            // Oracle parity: a derived/aggregate scalar slice lowers to the
            // scalar branch's `{unit, avg}` shape — no synthesized min/max.
            SliceStats {
                avg: SliceValue::from_report(scalar.value),
                ..SliceStats::default()
            }
        }
        ReportStats::Counter(counter) => {
            // Oracle parity: an aggregate counter slice lowers to the scalar
            // branch's `{unit, avg}` shape — the total rides as avg only, with
            // no synthesized min/max/sum.
            SliceStats {
                avg: SliceValue::from_report(counter.total),
                ..SliceStats::default()
            }
        }
        ReportStats::Histogram(hist) => SliceStats {
            avg: SliceValue::from_optional(hist.avg),
            sum: SliceValue::from_report(hist.sum),
            count: if is_scalar {
                None
            } else {
                Some(hist.count as i64)
            },
            percentiles: ordered_percentiles(&hist.percentiles),
            ..SliceStats::default()
        },
        // A block-accumulator ratio is phase-scoped, not windowed: the
        // percentage is the sole timeslice stat, matching the console.
        ReportStats::Ratio(ratio) => SliceStats {
            avg: SliceValue::from_report(ratio.avg),
            ..SliceStats::default()
        },
    }
}

/// Serialize the regrouped slices to the compatibility JSON shape. Insertion order is
/// preserved by `serde_json`'s `preserve_order` feature; `to_string_pretty`
/// matches orjson's two-space indent byte-for-byte. The frontend-projected
/// `input_config` (if present) is wrapped after the `timeslices` array, in
/// `TimesliceCollectionExportData` field order; a `Null` projection omits the
/// key.
fn render_json(
    slices: &[SliceGroup],
    input_config: &aiperf_core::model::report::export_config::ProjectedConfigView,
) -> anyhow::Result<String> {
    let mut array = Vec::with_capacity(slices.len());
    for slice in slices {
        let mut object = Map::new();
        object.insert("start_ns".to_string(), Value::from(slice.start_ns));
        object.insert("end_ns".to_string(), Value::from(slice.end_ns));
        // `is_complete` is emitted only for partial slices; complete slices omit
        // it (`is_complete=None` under `exclude_none`).
        if !slice.complete {
            object.insert("is_complete".to_string(), Value::Bool(false));
        }
        for metric in &slice.metrics {
            object.insert(metric.tag.clone(), metric_json(metric));
        }
        array.push(Value::Object(object));
    }

    let mut root = Map::new();
    root.insert("timeslices".to_string(), Value::Array(array));
    if !input_config.view().is_null() {
        root.insert("input_config".to_string(), input_config.view().clone());
    }
    let text = serde_json::to_string_pretty(&Value::Object(root))
        .context("serializing timeslice JSON export")?;
    let max_bytes = text
        .len()
        .checked_add(aiperf_core::model::report::export_config::PROJECTED_CONFIG_LIMITS.max_bytes)
        .ok_or_else(|| anyhow::anyhow!("timeslice config overlay byte limit exceeded"))?;
    input_config
        .overlay_in_json_text(&text, &["input_config".to_owned()], max_bytes)
        .map_err(Into::into)
}

/// Preserves `JsonMetricResult` field order.
fn metric_json(metric: &SliceMetric) -> Value {
    let stats = &metric.stats;
    let mut object = Map::new();
    object.insert("unit".to_string(), Value::from(metric.unit.clone()));
    insert_number(&mut object, "avg", stats.avg);
    for (key, value) in &stats.percentiles {
        insert_number(&mut object, key, *value);
    }
    insert_number(&mut object, "min", stats.min);
    insert_number(&mut object, "max", stats.max);
    insert_number(&mut object, "std", stats.std);
    if let Some(count) = stats.count {
        object.insert("count".to_string(), Value::from(count));
    }
    insert_number(&mut object, "sum", stats.sum);
    Value::Object(object)
}

/// Insert a statistic. Optional absence leaves the key out; required absence
/// and present non-finite values keep the key with JSON `null`, matching the
/// oracle's `exclude_none`-then-`scrub_non_finite` order.
fn insert_number(object: &mut Map<String, Value>, key: &str, value: SliceValue) {
    match value {
        SliceValue::Absent => {}
        SliceValue::Finite(value) => {
            object.insert(
                key.to_string(),
                serde_json::Number::from_f64(value).map_or(Value::Null, Value::Number),
            );
        }
        SliceValue::RequiredAbsent | SliceValue::NonFinite => {
            object.insert(key.to_string(), Value::Null);
        }
    }
}

/// Serialize regrouped slices with CRLF, minimal quoting, and floating-point
/// statistic formatting (see [`format_csv_number`]).
fn render_csv(slices: &[SliceGroup]) -> anyhow::Result<String> {
    let mut writer = crlf_csv_writer(Vec::new());

    writer
        .write_record([
            "Timeslice",
            "Start_NS",
            "End_NS",
            "Metric",
            "Unit",
            "Stat",
            "Value",
        ])
        .context("writing timeslice CSV header")?;

    for (index, slice) in slices.iter().enumerate() {
        let timeslice_index = index.to_string();
        let start = slice.start_ns.to_string();
        let end = slice.end_ns.to_string();
        for metric in &slice.metrics {
            for (stat, value) in csv_stat_rows(&metric.stats) {
                writer
                    .write_record([
                        timeslice_index.as_str(),
                        start.as_str(),
                        end.as_str(),
                        metric.header.as_str(),
                        metric.unit.as_str(),
                        stat,
                        &format_csv_number(value),
                    ])
                    .context("writing timeslice CSV row")?;
            }
        }
    }

    let bytes = writer
        .into_inner()
        .context("flushing timeslice CSV writer")?;
    String::from_utf8(bytes).context("timeslice CSV is not valid UTF-8")
}

/// Preserve the floating-point payload of timeslice statistics. A present
/// non-finite statistic renders an empty value cell by deliberate policy: the
/// row and the `NonFinite(f64)` payload stay present rather than being erased.
fn format_csv_number(value: SliceValue) -> String {
    match value {
        SliceValue::Finite(value) => {
            aiperf_core::model::report::export_sdk::helpers::format_csv_float(Some(value))
        }
        SliceValue::Absent | SliceValue::RequiredAbsent | SliceValue::NonFinite => String::new(),
    }
}

/// Present stats in `STAT_KEYS` order (`count` is intentionally excluded from
/// the CSV). Percentiles are interleaved between `sum` and `std`, in canonical
/// numeric order. Present non-finite stats keep their row; only absent ones are
/// dropped.
fn csv_stat_rows(stats: &SliceStats) -> Vec<(&'static str, SliceValue)> {
    let mut rows = Vec::new();
    for (stat, value) in [
        ("avg", stats.avg),
        ("min", stats.min),
        ("max", stats.max),
        ("sum", stats.sum),
    ] {
        if !matches!(value, SliceValue::Absent | SliceValue::RequiredAbsent) {
            rows.push((stat, value));
        }
    }
    rows.extend(
        stats
            .percentiles
            .iter()
            .copied()
            .filter(|(_, value)| !matches!(value, SliceValue::Absent | SliceValue::RequiredAbsent)),
    );
    if !matches!(stats.std, SliceValue::Absent | SliceValue::RequiredAbsent) {
        rows.push(("std", stats.std));
    }
    rows
}

/// Join `name` onto the run's artifact directory, rejecting any stem that would
/// escape it, then write `content` without a trailing newline.
fn write_artifact(artifact_dir: &Path, name: &str, content: &str) -> anyhow::Result<()> {
    let mut components = Path::new(name).components();
    ensure!(
        matches!(components.next(), Some(Component::Normal(_))) && components.next().is_none(),
        "refusing to write timeslice artifact with unsafe name {name:?}"
    );
    std::fs::create_dir_all(artifact_dir)
        .with_context(|| format!("creating artifact directory {}", artifact_dir.display()))?;
    let path = artifact_dir.join(name);
    std::fs::write(&path, content)
        .with_context(|| format!("writing timeslice artifact {}", path.display()))
}

#[cfg(test)]
mod tests;
