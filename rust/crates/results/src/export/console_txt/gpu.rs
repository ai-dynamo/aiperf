// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! GPU prints: the vendor-disclaimer panel
//! (`ConsoleGpuVendorDisclaimerExporter`) and the per-GPU telemetry tables or
//! no-data message (`GPUTelemetryConsoleExporter`).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::gpu_telemetry::fields::GPU_TELEMETRY_ROW_ORDER;
use crate::gpu_telemetry::source::is_redacted_telemetry_endpoint;
use crate::gpu_telemetry::{UNKNOWN_GPU_TELEMETRY_PLATFORM, dcgm_display_order};
use crate::rich::document::{DocGroup, DocRenderable, DocRow, DocText, PrintCall};
use crate::rich::text::Justify;
use aiperf_core::fsio::number_format::comma_fixed;
use aiperf_core::model::report::export_config::ConsoleTxtExportConfig;
use aiperf_core::model::report::report_output::MetricSeries;
use aiperf_core::model::report::report_output::ReportStats;
use aiperf_core::model::report::report_view::ReportView;

use super::{
    column, escape_data, print_newline, print_object, series_stat_value, titled_table, value_f64,
    warning_panel,
};
use aiperf_core::model::report::export_sdk::helpers::normalize_endpoint_display;

/// `GPUTelemetryConsoleExporter.STAT_COLUMN_KEYS`.
const STAT_KEYS: &[&str] = &["avg", "min", "max", "p99", "p90", "p50", "std"];

struct ConsoleMetric<'a> {
    name: &'a str,
    unit: &'a str,
    series: &'a MetricSeries,
}

/// One GPU's telemetry series.
struct ConsoleGpu<'a> {
    gpu_index: i64,
    gpu_name: &'a str,
    platform: &'a str,
    metrics: BTreeMap<&'a str, ConsoleMetric<'a>>,
}

/// Telemetry projection: `(endpoint display, GPUs)` pairs.
type Endpoints<'a> = Vec<(String, Vec<ConsoleGpu<'a>>)>;

/// Display form for a telemetry endpoint: ordinary sources keep their
/// redacted path; ambiguous sources keep the native `#gpu-source-N` fallback.
pub(super) fn telemetry_endpoint_display(endpoint_url: &str) -> String {
    let (base, fragment) = match endpoint_url.split_once('#') {
        Some((base, fragment)) => (base, Some(fragment)),
        None => (endpoint_url, None),
    };
    let mut display = normalize_endpoint_display(base);
    if let Some(fragment) = fragment {
        display.push('#');
        display.push_str(fragment);
    }
    display
}

/// Whether a series is per-GPU telemetry: a registered GPU metric, a redacted
/// endpoint owned by GPU status when present, and the GPU identity labels.
pub(super) fn is_telemetry_series(
    metric_name: &str,
    report: &dyn ReportView,
    series: &MetricSeries,
) -> bool {
    let is_builtin = crate::gpu_telemetry::metric_spec(metric_name).is_some();
    let is_lifecycle_custom = report.run_summary().gpu_telemetry.is_some()
        && (metric_name.starts_with("nvidia_") || metric_name.starts_with("amd_"));
    if !is_builtin && !is_lifecycle_custom {
        return false;
    }
    let (Some(labels), Some(endpoint_url)) = (&series.labels, &series.endpoint_url) else {
        return false;
    };
    if let Some(status) = report.run_summary().gpu_telemetry.as_ref()
        && !status.endpoints_configured.contains(endpoint_url)
        && !status.endpoints_reachable.contains(endpoint_url)
    {
        return false;
    }
    is_redacted_telemetry_endpoint(endpoint_url)
        && labels.contains_key("gpu")
        && labels.contains_key("gpu_uuid")
        && labels.contains_key("model_name")
}

/// Project telemetry series into per-endpoint, per-GPU buckets in first-seen
/// order. A telemetry series carries a redacted endpoint plus
/// `gpu`/`gpu_uuid`/`model_name` labels.
fn project(report: &dyn ReportView) -> Endpoints<'_> {
    let mut endpoints: Endpoints<'_> = Vec::new();
    let mut endpoint_slots: HashMap<&str, usize> = HashMap::new();
    let mut gpu_slots: HashMap<(usize, &str), usize> = HashMap::new();
    for (name, entry) in report.metrics() {
        for series in &entry.series {
            let (Some(labels), Some(endpoint_url)) = (&series.labels, &series.endpoint_url) else {
                continue;
            };
            if !is_telemetry_series(name, report, series) {
                continue;
            }
            let (Some(gpu_label), Some(gpu_uuid), Some(model_name)) = (
                labels.get("gpu"),
                labels.get("gpu_uuid"),
                labels.get("model_name"),
            ) else {
                continue;
            };
            let Ok(gpu_index) = gpu_label.parse::<i64>() else {
                continue;
            };
            if gpu_index < 0 {
                continue;
            }
            let endpoint_slot = *endpoint_slots
                .entry(endpoint_url.as_str())
                .or_insert_with(|| {
                    endpoints.push((telemetry_endpoint_display(endpoint_url), Vec::new()));
                    endpoints.len() - 1
                });
            let gpus = &mut endpoints[endpoint_slot].1;
            let gpu_slot = *gpu_slots
                .entry((endpoint_slot, gpu_uuid.as_str()))
                .or_insert_with(|| {
                    gpus.push(ConsoleGpu {
                        gpu_index,
                        gpu_name: model_name,
                        platform: labels
                            .get("platform")
                            .map_or(UNKNOWN_GPU_TELEMETRY_PLATFORM, String::as_str),
                        metrics: BTreeMap::new(),
                    });
                    gpus.len() - 1
                });
            gpus[gpu_slot].metrics.insert(
                name.as_str(),
                ConsoleMetric {
                    name: name.as_str(),
                    unit: &entry.unit,
                    series,
                },
            );
        }
    }
    endpoints
}

/// `(endpoint display, reachable)` pairs in the oracle's display order.
///
/// With the controller's status, authored endpoints render whether or not they
/// produced data, followed by reachable implicit defaults, each block in the
/// report's configured order. Without a status, every observed endpoint is
/// reachable by construction. Observed endpoints missing from the status lists
/// stay visible as reachable.
fn display_endpoints(report: &dyn ReportView, observed: &[String]) -> Vec<(String, bool)> {
    let fallback = || observed.iter().map(|name| (name.clone(), true)).collect();
    let Some(status) = report.run_summary().gpu_telemetry.as_ref() else {
        return fallback();
    };
    if status.endpoints_configured.is_empty() {
        return fallback();
    }
    let mut reachable = BTreeMap::<&str, usize>::new();
    for endpoint in &status.endpoints_reachable {
        *reachable.entry(endpoint.as_str()).or_default() += 1;
    }
    let mut endpoints = Vec::new();
    // Authored sources precede reachable implicit defaults. Unreachable
    // implicit defaults remain hidden, and an authored default URL's configure
    // failure keeps it visible.
    for configured in dcgm_display_order(status) {
        let is_reachable = match reachable.get_mut(configured.as_str()) {
            Some(remaining) if *remaining > 0 => {
                *remaining -= 1;
                true
            }
            _ => false,
        };
        endpoints.push((telemetry_endpoint_display(&configured), is_reachable));
    }
    for name in observed {
        if !endpoints.iter().any(|(display, _)| display == name) {
            endpoints.push((name.clone(), true));
        }
    }
    endpoints
}

/// `ConsoleGpuVendorDisclaimerExporter`: rendered whenever telemetry is
/// enabled, reading `unknown` with no GPUs (an empty `TelemetryExportData` is
/// truthy on the Python side).
pub(super) fn vendor_disclaimer(
    prints: &mut Vec<PrintCall>,
    report: &dyn ReportView,
    cfg: &ConsoleTxtExportConfig,
) {
    if !cfg.gpu_telemetry {
        return;
    }
    let platforms: BTreeSet<&str> = project(report)
        .iter()
        .flat_map(|(_, gpus)| gpus.iter().map(|gpu| gpu.platform))
        .collect();
    let platform_text = if platforms.is_empty() {
        UNKNOWN_GPU_TELEMETRY_PLATFORM.to_string()
    } else {
        platforms.into_iter().collect::<Vec<_>>().join(", ")
    };
    let mut body = DocText::new(format!(
        "Platform: {platform_text}\nMetric semantics are platform-specific; \
         cross-platform comparisons require workload and collector validation."
    ));
    body.style = Some("yellow".to_string());
    prints.push(print_newline());
    prints.push(print_object(DocRenderable::Panel(warning_panel(
        "GPU Telemetry Platform",
        DocRenderable::Text(body),
    ))));
}

/// `GPUTelemetryConsoleExporter`: per-GPU tables separated by `Text("")`, the
/// first titled with the reachability summary, or the dim italic no-data
/// message.
pub(super) fn telemetry(
    prints: &mut Vec<PrintCall>,
    report: &dyn ReportView,
    cfg: &ConsoleTxtExportConfig,
) {
    if !cfg.gpu_telemetry {
        return;
    }
    let mut endpoints = project(report);
    let observed: Vec<String> = endpoints.iter().map(|(name, _)| name.clone()).collect();
    let display = display_endpoints(report, &observed);
    // Keep endpoint display order and each endpoint's first-seen GPU order,
    // matching the oracle's insertion-ordered GPU dictionary.
    endpoints.sort_by_key(|(name, _)| {
        display
            .iter()
            .position(|(candidate, _)| candidate == name)
            .unwrap_or(usize::MAX)
    });
    let mut renderables = Vec::new();
    for (endpoint, gpus) in &endpoints {
        for gpu in gpus.iter() {
            let base = format!(
                "{} | GPU {} | {}",
                escape_data(endpoint),
                gpu.gpu_index,
                escape_data(gpu.gpu_name)
            );
            let title = if renderables.is_empty() {
                summary_title(&display, &base)
            } else {
                renderables.push(DocRenderable::Text(DocText::new("")));
                base
            };
            renderables.push(gpu_table(title, gpu));
        }
    }
    let renderable = if renderables.is_empty() {
        no_data_message(&display)
    } else {
        DocRenderable::Group(DocGroup {
            renderables,
            fit: true,
        })
    };
    prints.push(print_newline());
    prints.push(print_object(renderable));
}

/// `_create_summary_header`: the reachability block ahead of the first
/// table's base title.
fn summary_title(endpoints: &[(String, bool)], base: &str) -> String {
    let total = endpoints.len();
    let reachable = endpoints.iter().filter(|(_, ok)| *ok).count();
    let style = if reachable == total {
        "bold green"
    } else if reachable == 0 {
        "bold red"
    } else {
        "bold yellow"
    };
    let mut lines = vec![
        "AIPerf | GPU Telemetry Summary".to_string(),
        format!("[{style}]{reachable}/{total} telemetry sources reachable[/{style}]"),
    ];
    for (endpoint, is_reachable) in endpoints {
        let endpoint = escape_data(endpoint);
        lines.push(if *is_reachable {
            format!("[green]• {endpoint} \u{2714} [/green]")
        } else {
            format!("[red]• {endpoint} \u{2718} (unreachable)[/red]")
        });
    }
    lines.push(String::new());
    lines.push(base.to_string());
    lines.join("\n")
}

/// `_create_no_data_message`: `Text` (no markup) joining the base sentence and
/// the unreachable endpoints, `style="dim italic"`.
fn no_data_message(endpoints: &[(String, bool)]) -> DocRenderable {
    let mut message = "No GPU telemetry data collected during the benchmarking run.".to_string();
    let failed: Vec<&str> = endpoints
        .iter()
        .filter(|(_, ok)| !ok)
        .map(|(display, _)| display.as_str())
        .collect();
    if !failed.is_empty() {
        message.push_str("\n\nUnreachable endpoints:");
        for display in failed {
            message.push_str("  • ");
            message.push_str(display);
        }
    }
    let mut text = DocText::new(message);
    text.style = Some("dim italic".to_string());
    DocRenderable::Text(text)
}

/// `_create_gpu_metrics_table` in the oracle's fixed row order.
fn gpu_table(title: String, gpu: &ConsoleGpu<'_>) -> DocRenderable {
    let mut table = titled_table(title);
    table.title_style = Some("italic".to_string());
    table
        .columns
        .push(column("Metric", Justify::Right, Some("cyan")));
    for key in STAT_KEYS {
        table
            .columns
            .push(column(key, Justify::Right, Some("green")));
    }
    for &name in GPU_TELEMETRY_ROW_ORDER {
        let (Some(series), Some(spec)) = (
            gpu.metrics.get(name).map(|metric| metric.series),
            crate::gpu_telemetry::metric_spec(name),
        ) else {
            continue;
        };
        let mut cells = vec![DocRenderable::markup(format!(
            "{} ({})",
            spec.header,
            spec.unit.as_str()
        ))];
        cells.extend(
            STAT_KEYS
                .iter()
                .map(|key| DocRenderable::markup(stat_cell(series, key))),
        );
        table.rows.push(DocRow::new(cells));
    }
    let mut custom_metrics = gpu
        .metrics
        .values()
        .filter(|metric| crate::gpu_telemetry::metric_spec(metric.name).is_none())
        .collect::<Vec<_>>();
    custom_metrics.sort_by_key(|metric| {
        metric
            .series
            .labels
            .as_ref()
            .and_then(|labels| labels.get("telemetry_order"))
            .and_then(|order| order.parse::<usize>().ok())
            .unwrap_or(usize::MAX)
    });
    for metric in custom_metrics {
        let header = metric
            .series
            .labels
            .as_ref()
            .and_then(|labels| labels.get("telemetry_header"))
            .map_or_else(
                || crate::gpu_telemetry::custom_metric_header(metric.name),
                Clone::clone,
            );
        let mut cells = vec![DocRenderable::markup(escape_data(&format!(
            "{} ({})",
            header, metric.unit
        )))];
        cells.extend(
            STAT_KEYS
                .iter()
                .map(|key| DocRenderable::markup(stat_cell(metric.series, key))),
        );
        table.rows.push(DocRow::new(cells));
    }
    DocRenderable::Table(table)
}

/// `_format_number`. Oracle telemetry counters are avg-only
/// (`MetricResult(avg=delta)`), so a counter renders `N/A` outside `avg`.
fn stat_cell(series: &MetricSeries, key: &str) -> String {
    let value = match &series.stats {
        ReportStats::Counter(counter) => match key {
            "avg" => value_f64(&counter.total),
            _ => None,
        },
        _ => series_stat_value(series, key),
    };
    value.map_or_else(|| "N/A".to_string(), gpu_number)
}

/// Python `f"{v:.2e}"` at |v| ≥ 1e6, else `f"{v:,.2f}"`.
fn gpu_number(value: f64) -> String {
    if value.abs() >= 1_000_000.0 {
        py_scientific(value)
    } else {
        comma_fixed(value, 2)
    }
}

/// Python's `:.2e`: Rust prints a bare exponent (`1.23e6`) where Python pads
/// a sign and two digits (`1.23e+06`).
pub(super) fn py_scientific(value: f64) -> String {
    let raw = format!("{value:.2e}");
    let Some(pos) = raw.find(['e', 'E']) else {
        return raw;
    };
    let (mantissa, exponent) = raw.split_at(pos);
    let Ok(exp) = exponent[1..].parse::<i32>() else {
        return raw;
    };
    format!("{mantissa}e{exp:+03}")
}
