// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `ConsoleMetricsExporter` and its derived exporters: the grouped main
//! metrics tables, the experimental / HTTP-trace / internal developer tables,
//! the NVIDIA and AMD power-efficiency tables, and the Spec Decode table with
//! its pooled accepted-draft histogram line.
//!
//! Metric metadata supplies each tag's header, group, display order, and
//! flags. Tags absent from that metadata render under their raw names in the
//! default group and sort last. Multi-series metrics use their sole unlabeled
//! aggregate; metrics with no unique aggregate are omitted.

use std::collections::BTreeMap;

use crate::rich::document::{DocGroup, DocRenderable, DocRow, PrintCall};
use crate::rich::text::Justify;
use aiperf_core::fsio::number_format::comma_fixed;
use aiperf_core::model::metrics::cache_hint::CACHE_REPORTING_HINT;
use aiperf_core::model::report::console_group::MetricConsoleGroup;
use aiperf_core::model::report::export_config::ConsoleMetricMeta;
use aiperf_core::model::report::export_config::ConsoleTxtExportConfig;
use aiperf_core::model::report::report_view::ReportView;

use super::{
    column, escape_data, metric_avg, print_markup, print_newline, print_object, series_stat_value,
    summary_series, titled_table,
};

/// `ConsoleMetricsExporter.console_groups`: the main table's group order.
/// `MetricConsoleGroup::None` is absent — those rows are hidden.
const GROUP_ORDER: &[MetricConsoleGroup] = &[
    MetricConsoleGroup::Effective,
    MetricConsoleGroup::Active,
    MetricConsoleGroup::Usage,
    MetricConsoleGroup::Cache,
    MetricConsoleGroup::Prediction,
    MetricConsoleGroup::Audio,
    MetricConsoleGroup::Reasoning,
    MetricConsoleGroup::Default,
];

/// `ConsoleMetricsExporter.DEFAULT_STAT_KEYS`.
const STAT_KEYS: &[&str] = &["avg", "min", "max", "p99", "p90", "p50", "std"];

/// Native-only metrics (no oracle counterpart): their values stay in the
/// JSON/CSV exports, but the oracle's console never prints them.
const NATIVE_ONLY_TAGS: &[&str] = &[
    "full_decode_duration",
    "full_response_inter_token_latency",
    "full_response_output_token_throughput_per_user",
];

/// The power-efficiency exporters' avg-only `STAT_COLUMN_KEYS`: their totals
/// are single aggregate values.
const AVG_STAT_KEYS: &[&str] = &["avg"];

/// One `ConsoleMetricsExporter`-derived exporter.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum MetricTable {
    /// `ConsoleMetricsExporter`: one table per non-empty main group.
    Public,
    /// `ConsoleInternalMetricsExporter`; `show_experimental` admits metrics
    /// also flagged experimental.
    Internal { show_experimental: bool },
    /// `ConsoleExperimentalMetricsExporter`; `show_internal` admits metrics
    /// also flagged internal.
    Experimental { show_internal: bool },
    /// `HttpTraceConsoleExporter`.
    HttpTrace,
    /// `ConsoleNvidiaPowerEfficiencyExporter`.
    PowerNvidia,
    /// `ConsoleAmdPowerEfficiencyExporter`.
    PowerAmd,
    /// `ConsoleSpecDecodeExporter`.
    SpecDecode,
}

impl MetricTable {
    /// Groups rendered, in order; developer tables apply no group filter.
    fn groups(self) -> &'static [MetricConsoleGroup] {
        match self {
            Self::Public => GROUP_ORDER,
            Self::Internal { .. } | Self::Experimental { .. } | Self::HttpTrace => {
                &[MetricConsoleGroup::Default]
            }
            Self::PowerNvidia => &[MetricConsoleGroup::GpuPowerEfficiencyNvidia],
            Self::PowerAmd => &[MetricConsoleGroup::GpuPowerEfficiencyAmd],
            Self::SpecDecode => &[MetricConsoleGroup::SpecDecode],
        }
    }

    fn stat_keys(self) -> &'static [&'static str] {
        match self {
            Self::PowerNvidia | Self::PowerAmd => AVG_STAT_KEYS,
            _ => STAT_KEYS,
        }
    }

    /// Whether a metric with this metadata is hidden from the table, per the
    /// exporter's `require_flags` / `exclude_flags` / group filter.
    fn excludes(self, meta: Option<&ConsoleMetricMeta>) -> bool {
        match self {
            Self::Public | Self::PowerNvidia | Self::PowerAmd | Self::SpecDecode => {
                meta.is_some_and(|meta| meta.internal || meta.experimental || meta.error_only)
            }
            // The summary pre-filters hidden classes, so a metric carrying
            // both developer flags needs both classes admitted.
            Self::Internal { show_experimental } => meta.is_none_or(|meta| {
                !meta.internal || meta.error_only || (meta.experimental && !show_experimental)
            }),
            Self::Experimental { show_internal } => meta.is_none_or(|meta| {
                !meta.experimental || meta.error_only || (meta.internal && !show_internal)
            }),
            Self::HttpTrace => meta.is_none_or(|meta| !meta.http_trace || meta.error_only),
        }
    }

    /// The group a metric renders under for this exporter.
    fn group_of(self, meta: Option<&ConsoleMetricMeta>) -> MetricConsoleGroup {
        match (self, meta) {
            (Self::Internal { .. } | Self::Experimental { .. } | Self::HttpTrace, _)
            | (_, None) => MetricConsoleGroup::Default,
            (_, Some(meta)) => MetricConsoleGroup::from_config_str(&meta.group),
        }
    }

    /// The table title for one rendered group.
    fn title(self, group: MetricConsoleGroup, base: &str) -> String {
        match self {
            Self::Public => group_title(group, base),
            Self::Internal { .. } => "[yellow]NVIDIA AIPerf | Internal Metrics[/yellow]".into(),
            Self::Experimental { .. } => {
                "[yellow]NVIDIA AIPerf | Experimental Metrics[/yellow]".into()
            }
            Self::HttpTrace => "NVIDIA AIPerf | HTTP Trace Timing".into(),
            Self::PowerNvidia => "GPU Power Efficiency (NVIDIA)".into(),
            Self::PowerAmd => "GPU Power Efficiency (AMD)".into(),
            Self::SpecDecode => format!("{base}: Spec Decode"),
        }
    }
}

/// `_get_group_title`: the base title for the default group, `<base>: <Group>`
/// otherwise.
pub(super) fn group_title(group: MetricConsoleGroup, base: &str) -> String {
    let name = match group {
        MetricConsoleGroup::Default | MetricConsoleGroup::None => return base.to_string(),
        MetricConsoleGroup::Usage => "Usage",
        MetricConsoleGroup::Cache => "Cache",
        MetricConsoleGroup::Prediction => "Prediction",
        MetricConsoleGroup::Audio => "Audio",
        MetricConsoleGroup::Reasoning => "Reasoning",
        MetricConsoleGroup::SpecDecode => "Spec Decode",
        MetricConsoleGroup::Effective => "Effective",
        MetricConsoleGroup::Active => "Active",
        MetricConsoleGroup::GpuPowerEfficiencyNvidia => "Gpu_Power_Efficiency_Nvidia",
        MetricConsoleGroup::GpuPowerEfficiencyAmd => "Gpu_Power_Efficiency_Amd",
    };
    format!("{base}: {name}")
}

/// A table row with its sort key.
struct MetricRow {
    /// The oracle's `display_order or sys.maxsize`. The stable sort keeps
    /// the report's emission order among ties; zero and unknown sort last.
    key: u32,
    cells: Vec<DocRenderable>,
}

/// `get_renderable`: one table per non-empty group, a `Group` when several
/// render, `None` when nothing matched.
fn renderable(
    report: &dyn ReportView,
    cfg: &ConsoleTxtExportConfig,
    kind: MetricTable,
) -> Option<DocRenderable> {
    let stat_keys = kind.stat_keys();
    let mut grouped: Vec<(MetricConsoleGroup, Vec<MetricRow>)> =
        kind.groups().iter().map(|g| (*g, Vec::new())).collect();
    for name in report.ordered_metric_names() {
        let tag = name.as_ref();
        let Some(entry) = report.metrics().get(tag) else {
            continue;
        };
        if NATIVE_ONLY_TAGS.contains(&tag) {
            continue;
        }
        let Some(series) = summary_series(entry) else {
            continue;
        };
        // Per-GPU telemetry renders in its own tables; the oracle's metric
        // records never carry it.
        if super::gpu::is_telemetry_series(tag, report, series) {
            continue;
        }
        // Error-adjusted distributions are dynamic, not catalog entries; they
        // carry their parent's display contract.
        let adjusted_meta = tag
            .strip_prefix("adj_")
            .and_then(|parent| cfg.metrics.get(parent))
            .map(|parent| {
                let mut meta = parent.clone();
                meta.header.push_str(" (error-adjusted)");
                meta.display_order = meta.display_order.map(|order| order.saturating_add(1));
                meta
            });
        let meta = cfg.metrics.get(tag).or(adjusted_meta.as_ref());
        if kind.excludes(meta) {
            continue;
        }
        let group = kind.group_of(meta);
        let Some((_, rows)) = grouped
            .iter_mut()
            .find(|(candidate, _)| *candidate == group)
        else {
            continue;
        };
        let header = meta.map_or(tag, |meta| meta.header.as_str());
        // `_format_row`: headers longer than 30 characters put the unit on a
        // second line.
        let delimiter = if header.chars().count() > 30 {
            "\n"
        } else {
            " "
        };
        let mut cells = Vec::with_capacity(1 + stat_keys.len());
        cells.push(DocRenderable::markup(escape_data(&format!(
            "{header}{delimiter}({})",
            entry.unit
        ))));
        for key in stat_keys {
            cells.push(DocRenderable::markup(
                series_stat_value(series, key).map_or_else(
                    || "[dim]N/A[/dim]".to_string(),
                    |value| comma_fixed(value, 2),
                ),
            ));
        }
        rows.push(MetricRow {
            key: meta
                .and_then(|meta| meta.display_order)
                .filter(|order| *order != 0)
                .unwrap_or(u32::MAX),
            cells,
        });
    }

    let mut tables = Vec::new();
    for (group, mut rows) in grouped {
        if rows.is_empty() {
            continue;
        }
        rows.sort_by_key(|row| row.key);
        let mut table = titled_table(kind.title(group, &cfg.title));
        table
            .columns
            .push(column("Metric", Justify::Right, Some("cyan")));
        for key in stat_keys {
            table
                .columns
                .push(column(key, Justify::Right, Some("green")));
        }
        table.rows = rows.into_iter().map(|row| DocRow::new(row.cells)).collect();
        tables.push(DocRenderable::Table(table));
    }
    match tables.len() {
        0 => None,
        1 => tables.pop(),
        _ => Some(DocRenderable::Group(DocGroup {
            renderables: tables,
            fit: true,
        })),
    }
}

/// `usage_without_cache_in_results`: a prompt-token total without a
/// prompt-cache-read total. A reported total of 0 counts as reported.
fn usage_without_cache(report: &dyn ReportView) -> bool {
    metric_avg(report, "total_usage_prompt_tokens").is_some()
        && metric_avg(report, "total_usage_prompt_cache_read_tokens").is_none()
}

/// `ConsoleMetricsExporter.export` for one derived exporter: `"\n"`, the
/// renderable, then the cache-reporting hint line.
pub(super) fn exporter(
    prints: &mut Vec<PrintCall>,
    report: &dyn ReportView,
    cfg: &ConsoleTxtExportConfig,
    kind: MetricTable,
) {
    let Some(renderable) = renderable(report, cfg, kind) else {
        return;
    };
    prints.push(print_newline());
    prints.push(print_object(renderable));
    if usage_without_cache(report) {
        prints.push(print_markup(format!(
            "\n[yellow]{CACHE_REPORTING_HINT}[/yellow]"
        )));
    }
}

/// `ConsoleSpecDecodeExporter.export`: the Spec Decode table (no cache hint),
/// then the cyan histogram line whenever the pooled histogram is non-empty.
pub(super) fn spec_decode(
    prints: &mut Vec<PrintCall>,
    report: &dyn ReportView,
    cfg: &ConsoleTxtExportConfig,
) {
    if let Some(renderable) = renderable(report, cfg, MetricTable::SpecDecode) {
        prints.push(print_newline());
        prints.push(print_object(renderable));
    }
    if let Some(line) = report
        .pooled_spec_decode_acceptance_histogram()
        .and_then(histogram_line)
    {
        prints.push(print_markup(format!("  [cyan]{line}[/cyan]")));
    }
}

/// Buckets at or above this fold into one trailing `>=CAP` bucket.
const HISTOGRAM_CAP: u64 = 8;

/// `format_acceptance_histogram_line`: each bucket's share of verify steps,
/// `0 ..= min(max bucket, CAP - 1)`, plus the folded `>=CAP` bucket.
pub(super) fn histogram_line(histogram: &BTreeMap<u64, u128>) -> Option<String> {
    let total = histogram
        .values()
        .try_fold(0_u128, |sum, count| sum.checked_add(*count))?;
    if total == 0 {
        return None;
    }
    let max_bucket = *histogram.keys().next_back()?;
    let overflow = max_bucket >= HISTOGRAM_CAP;
    let top = if overflow {
        HISTOGRAM_CAP - 1
    } else {
        max_bucket
    };
    // Python divides before scaling (`steps / total * 100`); keep the order
    // so `:.0f`'s ties land identically.
    let share = |steps: u128| format!("{:.0}%", steps as f64 / total as f64 * 100.0);
    let mut parts: Vec<String> = (0..=top)
        .map(|bucket| {
            format!(
                "{bucket}: {}",
                share(histogram.get(&bucket).copied().unwrap_or(0))
            )
        })
        .collect();
    if overflow {
        let folded = histogram
            .range(HISTOGRAM_CAP..)
            .try_fold(0_u128, |sum, (_, steps)| sum.checked_add(*steps))?;
        parts.push(format!(">={HISTOGRAM_CAP}: {}", share(folded)));
    }
    Some(format!(
        "Accepted drafts per step (% of steps):  {}",
        parts.join("   ")
    ))
}
