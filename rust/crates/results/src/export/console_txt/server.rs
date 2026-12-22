// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `SGLangSpeculativeDecodingConsoleExporter`: active, model-matched SGLang
//! speculative-decoding gauge summaries from the server-metrics sidecar.

use std::collections::BTreeSet;

use crate::rich::document::{DocRenderable, DocRow, PrintCall};
use crate::rich::text::Justify;
use aiperf_core::fsio::number_format::comma_fixed;
use aiperf_core::model::report::export_config::ConsoleTxtExportConfig;
use aiperf_core::model::report::report_output::MetricSeries;
use aiperf_core::model::report::report_output::ReportStats;
use aiperf_core::model::report::report_output::ReportValue;
use aiperf_core::model::report::report_view::ReportView;

use super::{column, escape_data, print_blank, print_object, titled_table, value_f64};
use aiperf_core::model::report::export_sdk::helpers::normalize_endpoint_display;

const SPEC_ACCEPT_RATE: &str = "sglang:spec_accept_rate";
const SPEC_ACCEPT_LENGTH: &str = "sglang:spec_accept_length";
const MODEL_LABEL: &str = "model_name";
const LEADER_RANK_LABELS: [&str; 2] = ["pp_rank", "tp_rank"];

/// Display policy for one gauge family (`SGLangSpeculativeDecodingMetric`).
struct SpecMetric {
    source: &'static str,
    display_name: &'static str,
    scale: f64,
    precision: usize,
}

const SPEC_METRICS: [SpecMetric; 2] = [
    SpecMetric {
        source: SPEC_ACCEPT_RATE,
        display_name: "Accept Rate (%)",
        scale: 100.0,
        precision: 1,
    },
    SpecMetric {
        source: SPEC_ACCEPT_LENGTH,
        display_name: "Accept Length",
        scale: 1.0,
        precision: 2,
    },
];

/// One model-matched leader series with its endpoint display.
struct Selected<'a> {
    series: &'a MetricSeries,
    endpoint: String,
}

impl Selected<'_> {
    fn label(&self, name: &str) -> Option<&str> {
        self.series
            .labels
            .as_ref()
            .and_then(|labels| labels.get(name))
            .map(String::as_str)
    }
}

/// `_collect_gauge_series`: distribution series whose `model_name` matches a
/// configured model (case-insensitively) and whose rank labels are the leader.
fn collect<'a>(report: &'a dyn ReportView, models: &[String], source: &str) -> Vec<Selected<'a>> {
    let Some(entry) = report.server_metrics().get(source) else {
        return Vec::new();
    };
    entry
        .series
        .iter()
        .filter(|series| matches!(series.stats, ReportStats::Distribution(_)))
        .filter(|series| {
            let Some(labels) = series.labels.as_ref() else {
                return false;
            };
            let Some(model) = labels.get(MODEL_LABEL) else {
                return false;
            };
            models
                .iter()
                .any(|configured| configured.to_lowercase() == model.to_lowercase())
                && LEADER_RANK_LABELS
                    .iter()
                    .all(|rank| labels.get(*rank).is_none_or(|value| value == "0"))
        })
        .map(|series| Selected {
            series,
            endpoint: normalize_endpoint_display(series.endpoint_url.as_deref().unwrap_or("")),
        })
        .collect()
}

fn has_positive_max(selected: &Selected<'_>) -> bool {
    let ReportStats::Distribution(stats) = &selected.series.stats else {
        return false;
    };
    stats
        .max
        .as_ref()
        .and_then(value_f64)
        .is_some_and(|value| value > 0.0)
}

/// `_has_multiple_label_values`: more than one distinct value among the
/// series that carry the label.
fn has_multiple_values(series: &[Selected<'_>], label: &str) -> bool {
    series
        .iter()
        .filter_map(|selected| selected.label(label))
        .collect::<BTreeSet<_>>()
        .len()
        > 1
}

/// `_row_label`: the display name, plus a suffix of escaped `key=value` parts
/// distinguishing the series when several are selected.
fn row_label(display_name: &str, series: &[Selected<'_>], index: usize) -> String {
    if series.len() == 1 {
        return display_name.to_string();
    }
    let source = &series[index];
    let mut parts = Vec::new();
    if series
        .iter()
        .map(|selected| selected.endpoint.as_str())
        .collect::<BTreeSet<_>>()
        .len()
        > 1
    {
        parts.push(format!("endpoint={}", escape_data(&source.endpoint)));
    }
    if has_multiple_values(series, MODEL_LABEL)
        && let Some(model) = source.label(MODEL_LABEL)
    {
        parts.push(format!("{MODEL_LABEL}={}", escape_data(model)));
    }
    if let Some(labels) = source.series.labels.as_ref() {
        for (key, value) in labels {
            if key == MODEL_LABEL
                || LEADER_RANK_LABELS.contains(&key.as_str())
                || !has_multiple_values(series, key)
            {
                continue;
            }
            parts.push(format!("{}={}", escape_data(key), escape_data(value)));
        }
    }
    if parts.is_empty() {
        format!("{display_name} (series={})", index + 1)
    } else {
        format!("{display_name} ({})", parts.join(", "))
    }
}

/// Finite, presentation-scaled stat.
fn scaled(value: Option<&ReportValue>, scale: f64) -> Option<f64> {
    let scaled = value.and_then(value_f64)? * scale;
    scaled.is_finite().then_some(scaled)
}

/// Render the table after a bare `console.print()` when any row survives.
pub(super) fn speculative_decoding(
    prints: &mut Vec<PrintCall>,
    report: &dyn ReportView,
    cfg: &ConsoleTxtExportConfig,
) {
    if cfg.model_names.is_empty() {
        return;
    }
    let collected: Vec<Vec<Selected<'_>>> = SPEC_METRICS
        .iter()
        .map(|metric| collect(report, &cfg.model_names, metric.source))
        .collect();
    // An all-zero accept-length summary is SGLang's idle value, not activity;
    // fall back to the accept rate only when no length series exists.
    let activity = if collected[1].is_empty() {
        &collected[0]
    } else {
        &collected[1]
    };
    if !activity.iter().any(has_positive_max) {
        return;
    }
    let mut rows = Vec::new();
    for (metric, series) in SPEC_METRICS.iter().zip(&collected) {
        for (index, selected) in series.iter().enumerate() {
            let ReportStats::Distribution(stats) = &selected.series.stats else {
                continue;
            };
            let values = [
                scaled(stats.avg.as_ref(), metric.scale),
                scaled(stats.min.as_ref(), metric.scale),
                scaled(stats.max.as_ref(), metric.scale),
                scaled(stats.percentiles.get("p50"), metric.scale),
                scaled(stats.percentiles.get("p90"), metric.scale),
            ];
            if values.iter().any(Option::is_none) {
                continue;
            }
            let mut cells = vec![DocRenderable::markup(row_label(
                metric.display_name,
                series,
                index,
            ))];
            cells.extend(
                values
                    .into_iter()
                    .flatten()
                    .map(|value| DocRenderable::markup(comma_fixed(value, metric.precision))),
            );
            rows.push(DocRow::new(cells));
        }
    }
    if rows.is_empty() {
        return;
    }
    let mut table = titled_table("NVIDIA AIPerf | Server Metrics: Speculative Decoding");
    table
        .columns
        .push(column("Metric", Justify::Left, Some("cyan")));
    for key in ["mean", "min", "max", "p50", "p90"] {
        table
            .columns
            .push(column(key, Justify::Right, Some("green")));
    }
    table.rows = rows;
    prints.push(print_blank());
    prints.push(print_object(DocRenderable::Table(table)));
}
