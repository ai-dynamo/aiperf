// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unit tests for the console projection. These pin native selection, ordering,
//! gating, and formatting rules on the document and its plain rendering.
//!
//! The oracle's captured console documents are replayed byte-exactly by the
//! `aiperf-rich` golden suite (`console_goldens` in the `aiperf-results` crate),
//! which covers the renderer (`Document` -> bytes). The projection exercised here
//! (`ReportView` -> `Document`) is covered by
//! `tests/integration/console_oracle_parity.rs`, which projects a report and
//! compares it against captured oracle output.
//! The unit tests below still pin the finer selection, ordering, gating and
//! formatting rules that the whole-document comparison cannot localise.

use super::*;
use crate::rich::document::DocRenderable;
use aiperf_core::model::metrics::{AccumulatorSummary, NativeReport};
use aiperf_core::model::report::console_group::MetricConsoleGroup;
use aiperf_core::model::report::export_config::ConsoleMetricMeta;
use aiperf_core::model::report::report_output::MetricEntry;
use aiperf_core::model::report::report_output::MetricSeries;
use aiperf_core::model::report::report_output::ReportCounterStats;
use aiperf_core::model::report::report_output::ReportDistributionStats;
use aiperf_core::model::report::report_output::ReportError;
use aiperf_core::model::report::report_output::ReportGpuTelemetryStatus;
use aiperf_core::model::report::report_output::ReportScalarStats;
use aiperf_core::model::report::report_output::ReportStats;
use aiperf_core::model::report::report_output::ReportValue;
use std::collections::BTreeMap;

/// Plain render wide enough that no row wraps.
fn render_text(
    report: &dyn ReportView,
    cfg: &ConsoleTxtExportConfig,
    visibility: MetricVisibility,
) -> String {
    render_plain(&console_document(report, cfg, visibility), 240).expect("render")
}

fn default_text(report: &dyn ReportView, cfg: &ConsoleTxtExportConfig) -> String {
    render_text(report, cfg, MetricVisibility::default())
}

/// Every markup string of top-level `str` prints and panel bodies.
fn markups(document: &Document) -> Vec<String> {
    fn walk(object: &DocRenderable, out: &mut Vec<String>) {
        match object {
            DocRenderable::Str(value) => out.push(value.markup.clone()),
            DocRenderable::Panel(panel) => walk(&panel.renderable, out),
            _ => {}
        }
    }
    let mut out = Vec::new();
    for print in &document.prints {
        for object in &print.objects {
            walk(object, &mut out);
        }
    }
    out
}

fn panel_body(
    report: &dyn ReportView,
    cfg: &ConsoleTxtExportConfig,
    title: &str,
) -> Option<String> {
    console_document(report, cfg, MetricVisibility::default())
        .prints
        .iter()
        .flat_map(|print| &print.objects)
        .find_map(|object| match object {
            DocRenderable::Panel(panel)
                if matches!(panel.title.as_deref(), Some(DocRenderable::Str(t)) if t.markup == title) =>
            {
                match panel.renderable.as_ref() {
                    DocRenderable::Str(body) => Some(body.markup.clone()),
                    DocRenderable::Text(body) => Some(body.plain.clone()),
                    _ => None,
                }
            }
            _ => None,
        })
}

fn empty_report() -> NativeReport {
    NativeReport::new(&AccumulatorSummary::new(), None)
}

fn counter_entry(total: f64) -> MetricEntry {
    MetricEntry {
        metric_type: "counter",
        unit: "requests".to_string(),
        group: "none",
        higher_is_better: false,
        series: vec![MetricSeries {
            labels: None,
            endpoint_url: None,
            stats: ReportStats::Counter(ReportCounterStats {
                total: ReportValue::Finite(total),
                rate: None,
                rate_avg: None,
                rate_min: None,
                rate_max: None,
                rate_std: None,
            }),
            timeslices: Vec::new(),
        }],
    }
}

fn dist_entry(unit: &str, avg: f64) -> MetricEntry {
    let mut percentiles = BTreeMap::new();
    percentiles.insert("p50".to_string(), ReportValue::Finite(avg));
    percentiles.insert("p90".to_string(), ReportValue::Finite(avg));
    percentiles.insert("p99".to_string(), ReportValue::Finite(avg));
    MetricEntry {
        metric_type: "distribution",
        unit: unit.to_string(),
        group: "default",
        higher_is_better: false,
        series: vec![MetricSeries {
            labels: None,
            endpoint_url: None,
            stats: ReportStats::Distribution(ReportDistributionStats {
                count: Some(10),
                avg: Some(ReportValue::Finite(avg)),
                min: Some(ReportValue::Finite(avg - 1.0)),
                max: Some(ReportValue::Finite(avg + 1.0)),
                std: Some(ReportValue::Finite(1.0)),
                sum: None,
                percentiles,
            }),
            timeslices: Vec::new(),
        }],
    }
}

fn labeled_gauge(
    labels: BTreeMap<String, String>,
    endpoint_url: &str,
    avg: ReportValue,
    min: ReportValue,
    max: ReportValue,
    p50: ReportValue,
    p90: ReportValue,
) -> MetricSeries {
    MetricSeries {
        labels: Some(labels),
        endpoint_url: Some(endpoint_url.to_string()),
        stats: ReportStats::Distribution(ReportDistributionStats {
            count: Some(10),
            avg: Some(avg),
            min: Some(min),
            max: Some(max),
            std: None,
            sum: None,
            percentiles: BTreeMap::from([("p50".to_string(), p50), ("p90".to_string(), p90)]),
        }),
        timeslices: Vec::new(),
    }
}

fn labeled_counter(
    labels: BTreeMap<String, String>,
    endpoint_url: &str,
    total: f64,
) -> MetricSeries {
    MetricSeries {
        labels: Some(labels),
        endpoint_url: Some(endpoint_url.to_string()),
        stats: ReportStats::Counter(ReportCounterStats {
            total: ReportValue::Finite(total),
            rate: None,
            rate_avg: None,
            rate_min: None,
            rate_max: None,
            rate_std: None,
        }),
        timeslices: Vec::new(),
    }
}

fn server_metric_entry(series: Vec<MetricSeries>) -> MetricEntry {
    MetricEntry {
        metric_type: "gauge",
        unit: "ratio".to_string(),
        group: "server",
        higher_is_better: true,
        series,
    }
}

fn error(code: Option<u16>, error_type: &str, message: &str, count: usize) -> ReportError {
    ReportError {
        projection_parts: Vec::new(),
        code,
        error_type: error_type.to_string(),
        message: message.to_string(),
        cause: None,
        cause_chain: None,
        count,
    }
}

fn developer_meta(header: &str, internal: bool, experimental: bool) -> ConsoleMetricMeta {
    ConsoleMetricMeta {
        header: header.to_string(),
        group: "none".to_string(),
        display_order: None,
        internal,
        experimental,
        error_only: false,
        cache_hint: false,
        http_trace: false,
    }
}

fn developer_console_fixture() -> (NativeReport, ConsoleTxtExportConfig) {
    let mut report = empty_report();
    report
        .metrics
        .insert("request_latency".to_string(), dist_entry("ms", 123.0));
    report
        .metrics
        .insert("credit_drop_latency".to_string(), dist_entry("ms", 4.0));
    report
        .metrics
        .insert("stream_setup_latency".to_string(), dist_entry("ms", 7.0));
    let cfg = ConsoleTxtExportConfig {
        title: "NVIDIA AIPerf | LLM Metrics".to_string(),
        metrics: BTreeMap::from([
            (
                "request_latency".to_string(),
                ConsoleMetricMeta {
                    group: "default".to_string(),
                    ..developer_meta("Request Latency", false, false)
                },
            ),
            (
                "credit_drop_latency".to_string(),
                developer_meta("Credit Drop Latency", true, false),
            ),
            (
                "stream_setup_latency".to_string(),
                developer_meta("Stream Setup Latency", false, true),
            ),
        ]),
        ..ConsoleTxtExportConfig::default()
    };
    (report, cfg)
}

/// Scalar entry mirroring the injected vendor power-efficiency totals.
fn scalar_entry(unit: &str, value: f64) -> MetricEntry {
    MetricEntry {
        metric_type: "scalar",
        unit: unit.to_string(),
        group: "none",
        higher_is_better: false,
        series: vec![MetricSeries {
            labels: None,
            endpoint_url: None,
            stats: ReportStats::Scalar(ReportScalarStats {
                count: Some(1),
                value: ReportValue::Finite(value),
            }),
            timeslices: Vec::new(),
        }],
    }
}

fn power_efficiency_meta(header: &str, group: &str) -> ConsoleMetricMeta {
    ConsoleMetricMeta {
        header: header.to_string(),
        group: group.to_string(),
        display_order: None,
        internal: false,
        experimental: false,
        error_only: false,
        cache_hint: false,
        http_trace: false,
    }
}

fn http_trace_console_fixture() -> (NativeReport, ConsoleTxtExportConfig) {
    let mut report = empty_report();
    report
        .metrics
        .insert("request_latency".to_string(), dist_entry("ms", 123.0));
    report
        .metrics
        .insert("http_req_blocked".to_string(), dist_entry("ms", 2.0));
    report
        .metrics
        .insert("http_req_total".to_string(), dist_entry("ms", 40.0));
    let cfg = ConsoleTxtExportConfig {
        title: "NVIDIA AIPerf | LLM Metrics".to_string(),
        metrics: BTreeMap::from([
            (
                "request_latency".to_string(),
                power_efficiency_meta("Request Latency", "default"),
            ),
            (
                "http_req_blocked".to_string(),
                ConsoleMetricMeta {
                    http_trace: true,
                    ..power_efficiency_meta("HTTP Blocked", "none")
                },
            ),
            (
                "http_req_total".to_string(),
                ConsoleMetricMeta {
                    error_only: true,
                    http_trace: true,
                    ..power_efficiency_meta("HTTP Total", "none")
                },
            ),
        ]),
        ..ConsoleTxtExportConfig::default()
    };
    (report, cfg)
}

fn telemetry_labels(
    gpu: &str,
    gpu_uuid: &str,
    model_name: &str,
    platform: &str,
) -> BTreeMap<String, String> {
    BTreeMap::from([
        ("gpu".to_string(), gpu.to_string()),
        ("gpu_uuid".to_string(), gpu_uuid.to_string()),
        ("model_name".to_string(), model_name.to_string()),
        ("platform".to_string(), platform.to_string()),
    ])
}

fn telemetry_entry(series: Vec<MetricSeries>) -> MetricEntry {
    MetricEntry {
        metric_type: "gauge",
        unit: "W".to_string(),
        group: "none",
        higher_is_better: false,
        series,
    }
}

/// Two endpoints (`dcgm:9400/dcgm1`, `remote:9400/dcgm2`), one
/// GPU each, with the NVIDIA power and SM metrics on the first and AMD power
/// on the second. Endpoint labels use the redacted form the gpu-telemetry
/// source boundary emits (origin plus the opaque ordinal); the report's
/// `BTreeMap` metric order visits `amd_power` first, so the AMD endpoint leads
/// the projection and carries the summary header.
fn gpu_telemetry_console_fixture() -> (NativeReport, ConsoleTxtExportConfig) {
    let mut report = empty_report();
    let finite = |v: f64| ReportValue::Finite(v);
    report.metrics.insert(
        "nvidia_power_usage".to_string(),
        telemetry_entry(vec![
            labeled_gauge(
                telemetry_labels("0", "GPU-aaa", "NVIDIA H100 80GB HBM3", "nvidia"),
                "http://dcgm:9400/dcgm1/metrics",
                finite(412.5),
                finite(300.0),
                finite(500.0),
                finite(410.0),
                finite(420.0),
            ),
            labeled_gauge(
                telemetry_labels("0", "GPU-bbb", "AMD Instinct MI300X", "amd"),
                "http://remote:9400/dcgm2/metrics",
                finite(1_230_000.0),
                finite(1_000_000.0),
                finite(1_500_000.0),
                finite(1_200_000.0),
                finite(1_250_000.0),
            ),
        ]),
    );
    report.metrics.insert(
        "nvidia_sm_utilization".to_string(),
        telemetry_entry(vec![labeled_gauge(
            telemetry_labels("0", "GPU-aaa", "NVIDIA H100 80GB HBM3", "nvidia"),
            "http://dcgm:9400/dcgm1/metrics",
            finite(88.0),
            finite(10.0),
            finite(100.0),
            finite(85.0),
            finite(92.0),
        )]),
    );
    report.metrics.insert(
        "amd_power".to_string(),
        telemetry_entry(vec![labeled_gauge(
            telemetry_labels("0", "GPU-bbb", "AMD Instinct MI300X", "amd"),
            "http://remote:9400/dcgm2/metrics",
            finite(560.25),
            finite(400.0),
            finite(700.0),
            finite(550.0),
            finite(580.0),
        )]),
    );
    let cfg = ConsoleTxtExportConfig {
        gpu_telemetry: true,
        ..ConsoleTxtExportConfig::default()
    };
    (report, cfg)
}
const OSL_TITLE: &str = "Output Sequence Length Mismatch Warning";
const USAGE_TITLE: &str = "Token Count Discrepancy Warning";
const TRUNCATION_TITLE: &str = "Conversations Ended on Truncation";
const MCT_TITLE: &str = "Unsupported Parameter: max_completion_tokens";

fn peak_entry(avg: f64, max: Option<ReportValue>) -> MetricEntry {
    let mut entry = dist_entry("tokens/sec", avg);
    let ReportStats::Distribution(stats) = &mut entry.series[0].stats else {
        panic!("distribution fixture");
    };
    stats.max = max;
    entry
}

/// The oracle prints no decode-peak advisory, however large
/// the instantaneous maxima are.
#[test]
fn decode_peaks_print_no_advisory_panel() {
    let cfg = ConsoleTxtExportConfig::default();
    let mut report = empty_report();
    for tag in ["active_decode_throughput", "effective_decode_throughput"] {
        report.metrics.insert(
            tag.into(),
            peak_entry(100.0, Some(ReportValue::Finite(40_000.0))),
        );
    }
    let document = console_document(&report, &cfg, MetricVisibility::default());
    assert!(
        document
            .prints
            .iter()
            .flat_map(|print| &print.objects)
            .all(|object| !matches!(object, DocRenderable::Panel(_)))
    );
    assert!(!default_text(&report, &cfg).contains("Decode Peaks"));
}

fn osl_report(mismatches: f64, requests: f64) -> NativeReport {
    let mut report = empty_report();
    report
        .metrics
        .insert("osl_mismatch_count".to_string(), counter_entry(mismatches));
    report
        .metrics
        .insert("request_count".to_string(), counter_entry(requests));
    report
}

#[test]
fn osl_mismatch_absent_without_mismatches_or_records() {
    let cfg = ConsoleTxtExportConfig::default();
    assert!(panel_body(&empty_report(), &cfg, OSL_TITLE).is_none());
    assert!(panel_body(&osl_report(0.0, 10.0), &cfg, OSL_TITLE).is_none());
    assert!(panel_body(&osl_report(3.0, 0.0), &cfg, OSL_TITLE).is_none());
}

#[test]
fn osl_mismatch_reports_average_or_na() {
    let cfg = ConsoleTxtExportConfig::default();
    let mut report = osl_report(3.0, 10.0);
    let body = panel_body(&report, &cfg, OSL_TITLE).expect("osl warning");
    assert!(body.starts_with("[bold]3 of 10 requests (30.0%) have output length"));
    assert!(body.contains("[bold]Average mismatch:[/bold] N/A\n"));
    report.metrics.insert(
        "osl_mismatch_diff_pct".to_string(),
        dist_entry("percent", 7.5),
    );
    let body = panel_body(&report, &cfg, OSL_TITLE).expect("osl warning");
    assert!(body.contains("[bold]Average mismatch:[/bold] 7.5%\n"));
}

#[test]
fn osl_mismatch_interpolates_configured_thresholds_in_oracle_variables() {
    let cfg = ConsoleTxtExportConfig {
        osl_mismatch_threshold_pct: 7.0,
        osl_mismatch_max_tokens: 42.0,
        ..ConsoleTxtExportConfig::default()
    };
    let body = panel_body(&osl_report(3.0, 10.0), &cfg, OSL_TITLE).expect("osl warning");
    assert!(body.contains("[bold]Threshold (tokens):[/bold] min(requested x 7%, 42)"));
    assert!(body.ends_with(
        "  - Adjust: [green]AIPERF_METRICS_OSL_MISMATCH_PCT_THRESHOLD=7[/green]\n  \
         - Adjust: [green]AIPERF_METRICS_OSL_MISMATCH_MAX_TOKEN_THRESHOLD=42[/green]"
    ));
}

#[test]
fn osl_mismatch_swaps_the_ignore_eos_recommendation_when_truncation_ends_sessions() {
    let report = osl_report(3.0, 10.0);
    let ordinary = panel_body(&report, &ConsoleTxtExportConfig::default(), OSL_TITLE)
        .expect("ordinary warning");
    assert!(
        ordinary.contains(
            "  - [green]--extra-inputs ignore_eos:true[/green] - Generate until max_tokens"
        )
    );

    let cfg = ConsoleTxtExportConfig {
        end_conversation_on_truncation: true,
        ..ConsoleTxtExportConfig::default()
    };
    let truncation = panel_body(&report, &cfg, OSL_TITLE).expect("truncation-aware warning");
    assert!(truncation.contains(
        "  - [dim]--extra-inputs ignore_eos:true is not suggested: with \
         --end-conversation-on-truncation on, it would end every conversation \
         after its first turn[/dim]"
    ));
    assert!(!truncation.contains("[green]--extra-inputs ignore_eos:true[/green]"));
}

fn osl_report_with_full_length(
    mismatches: f64,
    requests: f64,
    full_length: Option<f64>,
) -> NativeReport {
    let mut report = osl_report(mismatches, requests);
    if let Some(full_length) = full_length {
        report.metrics.insert(
            "osl_mismatch_full_length_count".to_string(),
            counter_entry(full_length),
        );
    }
    report
}

#[test]
fn osl_mismatch_why_follows_the_full_length_count() {
    let cfg = ConsoleTxtExportConfig::default();
    let reached = "reached or exceeded the requested output length";
    for (full_length, blames_eos, reports_reached) in [
        (None, true, false),
        (Some(0.0), true, false),
        (Some(1.0), true, true),
        (Some(3.0), false, true),
    ] {
        let body = panel_body(
            &osl_report_with_full_length(3.0, 10.0, full_length),
            &cfg,
            OSL_TITLE,
        )
        .expect("osl warning");
        assert_eq!(body.contains("Server hit EOS token"), blames_eos);
        assert_eq!(body.contains(reached), reports_reached);
        assert!(!body.contains("re-encodes"));
        assert!(!body.contains("different number of tokens"));
        assert_eq!(
            body.contains("For 1 of these requests, server usage instead reached"),
            full_length == Some(1.0)
        );
    }
    let all_full = panel_body(
        &osl_report_with_full_length(3.0, 10.0, Some(3.0)),
        &cfg,
        OSL_TITLE,
    )
    .expect("all full length");
    assert!(all_full.contains(
        "[bold]Why:[/bold] Server usage reached or exceeded the requested output length.\n"
    ));
}

#[test]
fn osl_mismatch_drops_ignore_eos_only_when_every_mismatch_reached_full_length() {
    let cfg = ConsoleTxtExportConfig {
        ignore_eos: true,
        ..ConsoleTxtExportConfig::default()
    };
    for full_length in [None, Some(0.0), Some(1.0)] {
        let body = panel_body(
            &osl_report_with_full_length(3.0, 10.0, full_length),
            &cfg,
            OSL_TITLE,
        )
        .expect("osl warning");
        assert!(
            body.contains(
                "[green]--extra-inputs ignore_eos:true[/green] - Generate until max_tokens"
            ),
            "full_length={full_length:?} keeps the tip"
        );
    }

    let mut all_full_cfg = cfg.clone();
    all_full_cfg.ignore_eos = false;
    let unset = panel_body(
        &osl_report_with_full_length(3.0, 10.0, Some(3.0)),
        &all_full_cfg,
        OSL_TITLE,
    )
    .expect("unset ignore_eos");
    assert!(unset.contains("[green]--extra-inputs ignore_eos:true[/green]"));

    let dropped = panel_body(
        &osl_report_with_full_length(3.0, 10.0, Some(3.0)),
        &cfg,
        OSL_TITLE,
    )
    .expect("ignore_eos already set");
    assert!(!dropped.contains("ignore_eos:true"));
    assert!(dropped.contains("min_tokens"));
    assert!(!dropped.contains("\n\n  - [green]--extra-inputs min_tokens"));

    let truncation_cfg = ConsoleTxtExportConfig {
        ignore_eos: true,
        end_conversation_on_truncation: true,
        ..ConsoleTxtExportConfig::default()
    };
    let truncation = panel_body(
        &osl_report_with_full_length(3.0, 10.0, Some(3.0)),
        &truncation_cfg,
        OSL_TITLE,
    )
    .expect("truncation still replaces the tip");
    assert!(truncation.contains("ignore_eos:true is not suggested"));
    assert!(!truncation.contains("[green]--extra-inputs ignore_eos:true[/green]"));
}

fn usage_report(discrepancies: f64, requests: f64) -> NativeReport {
    let mut report = empty_report();
    report.metrics.insert(
        "usage_discrepancy_count".to_string(),
        counter_entry(discrepancies),
    );
    report
        .metrics
        .insert("request_count".to_string(), counter_entry(requests));
    report
}

#[test]
fn usage_discrepancy_absent_when_zero() {
    let cfg = ConsoleTxtExportConfig::default();
    assert!(panel_body(&empty_report(), &cfg, USAGE_TITLE).is_none());
    assert!(panel_body(&usage_report(0.0, 10.0), &cfg, USAGE_TITLE).is_none());
}

#[test]
fn usage_discrepancy_interpolates_configured_threshold_in_oracle_variable() {
    let cfg = ConsoleTxtExportConfig {
        usage_diff_threshold_pct: 12.5,
        ..ConsoleTxtExportConfig::default()
    };
    let body = panel_body(&usage_report(2.0, 10.0), &cfg, USAGE_TITLE).expect("usage warning");
    assert!(body.starts_with(
        "[bold]2 of 10 requests (20.0%) show a difference exceeding 12.5% between:[/bold]\n"
    ));
    assert!(body.ends_with(
        "  4. Adjust threshold: [green]AIPERF_METRICS_USAGE_PCT_DIFF_THRESHOLD=12.5[/green]"
    ));
}

fn truncation_report(ended: Option<u64>, skipped: Option<u64>) -> NativeReport {
    let mut report = empty_report();
    report.summary.conversations_ended_on_truncation = ended;
    report.summary.turns_skipped_on_truncation = skipped;
    report
}

/// The truncation notice panel object, for attribute assertions.
fn truncation_panel(report: &dyn ReportView) -> Option<DocPanel> {
    console_document(
        report,
        &ConsoleTxtExportConfig::default(),
        MetricVisibility::default(),
    )
    .prints
    .iter()
    .flat_map(|print| &print.objects)
    .find_map(|object| match object {
        DocRenderable::Panel(panel)
            if matches!(panel.title.as_deref(), Some(DocRenderable::Str(t)) if t.markup == TRUNCATION_TITLE) =>
        {
            Some(panel.clone())
        }
        _ => None,
    })
}

/// `ConsoleTruncationNoticeExporter`: `if not ended: return` — absent when the
/// run recorded no ended conversations (the option was off, or none ended).
#[test]
fn truncation_notice_absent_without_ended_conversations() {
    let cfg = ConsoleTxtExportConfig::default();
    assert!(panel_body(&empty_report(), &cfg, TRUNCATION_TITLE).is_none());
    assert!(panel_body(&truncation_report(None, Some(5)), &cfg, TRUNCATION_TITLE).is_none());
    assert!(panel_body(&truncation_report(Some(0), Some(5)), &cfg, TRUNCATION_TITLE).is_none());
}

/// `f"{ended:,}"` / `f"{skipped:,}"`, and the oracle's exact two-sentence body.
#[test]
fn truncation_notice_reports_comma_grouped_counts() {
    let cfg = ConsoleTxtExportConfig::default();
    let body = panel_body(
        &truncation_report(Some(1234), Some(56789)),
        &cfg,
        TRUNCATION_TITLE,
    )
    .expect("truncation notice");
    assert_eq!(
        body,
        "[bold]1,234[/bold] conversations ended early after a turn was truncated at the \
         output-token cap; [bold]56,789[/bold] remaining turns were skipped.\n\
         Each truncated turn is still measured. Raise --osl (or the dataset's max_tokens) \
         to complete more conversations, or pass --no-end-conversation-on-truncation to \
         send every turn."
    );
}

/// `skipped = self._results.turns_skipped_on_truncation or 0`.
#[test]
fn truncation_notice_defaults_skipped_to_zero() {
    let cfg = ConsoleTxtExportConfig::default();
    let body =
        panel_body(&truncation_report(Some(3), None), &cfg, TRUNCATION_TITLE).expect("notice");
    assert!(
        body.starts_with(
            "[bold]3[/bold] conversations ended early after a turn was truncated at the \
             output-token cap; [bold]0[/bold] remaining turns were skipped.\n"
        ),
        "{body:?}"
    );
}

/// `Panel(..., border_style="bold cyan", title_align="center", padding=(0, 2),
/// expand=False)`.
#[test]
fn truncation_notice_panel_uses_cyan_border_and_oracle_padding() {
    let panel = truncation_panel(&truncation_report(Some(1), Some(2))).expect("notice panel");
    assert_eq!(panel.border_style.as_deref(), Some("bold cyan"));
    assert_eq!(panel.title_align, AlignMethod::Center);
    assert_eq!(panel.padding, [0, 2, 0, 2]);
    assert!(!panel.expand);
    assert_eq!(panel.style.as_deref(), Some("none"));
}

/// The notice reaches the plain-text artifact, not only the document.
#[test]
fn truncation_notice_renders_in_plain_text() {
    let text = default_text(
        &truncation_report(Some(2), Some(3)),
        &ConsoleTxtExportConfig::default(),
    );
    assert!(text.contains(TRUNCATION_TITLE), "{text:?}");
    assert!(
        text.contains(
            "2 conversations ended early after a turn was truncated at the output-token cap; \
             3 remaining turns were skipped."
        ),
        "{text:?}"
    );
}

#[test]
fn warning_populations_select_aggregate_once_and_reject_ambiguity() {
    let mut report = empty_report();
    for (tag, count) in [
        ("request_count", 16.0),
        ("usage_discrepancy_count", 2.0),
        ("osl_mismatch_count", 7.0),
    ] {
        let mut entry = counter_entry(count);
        entry.series.push(labeled_counter(
            BTreeMap::from([("model".to_owned(), "m".to_owned())]),
            "http://localhost",
            count,
        ));
        report.metrics.insert(tag.to_owned(), entry);
    }
    let cfg = ConsoleTxtExportConfig::default();
    assert!(
        panel_body(&report, &cfg, USAGE_TITLE)
            .unwrap()
            .starts_with("[bold]2 of 16 requests (12.5%)")
    );
    assert!(
        panel_body(&report, &cfg, OSL_TITLE)
            .unwrap()
            .starts_with("[bold]7 of 16 requests (43.8%)")
    );
    let entry = report.metrics.get_mut("request_count").unwrap();
    entry.series.push(entry.series[0].clone());
    assert!(panel_body(&report, &cfg, USAGE_TITLE).is_none());
    assert!(panel_body(&report, &cfg, OSL_TITLE).is_none());
}

fn hint_count(report: &dyn ReportView, cfg: &ConsoleTxtExportConfig) -> usize {
    let hint = format!(
        "\n[yellow]{}[/yellow]",
        aiperf_core::model::metrics::cache_hint::CACHE_REPORTING_HINT
    );
    markups(&console_document(report, cfg, MetricVisibility::default()))
        .iter()
        .filter(|markup| **markup == hint)
        .count()
}

#[test]
fn cache_hint_follows_each_rendered_metrics_table() {
    let mut report = empty_report();
    report.metrics.insert(
        "total_usage_prompt_tokens".to_string(),
        counter_entry(500.0),
    );
    let cfg = ConsoleTxtExportConfig::default();
    // The raw-tag row renders the main table, which the hint follows.
    assert_eq!(hint_count(&report, &cfg), 1);
    assert!(
        default_text(&report, &cfg).contains("usage.prompt_tokens_details.cached_tokens absent")
    );
    assert!(!default_text(&report, &cfg).contains("Prompt Cache Reporting Hint"));

    // Each power-efficiency table repeats it, as the oracle does.
    report
        .metrics
        .insert("nvidia_total_gpu_power".to_string(), scalar_entry("W", 1.0));
    report
        .metrics
        .insert("amd_total_gpu_power".to_string(), scalar_entry("W", 1.0));
    let cfg = ConsoleTxtExportConfig {
        metrics: BTreeMap::from([
            (
                "nvidia_total_gpu_power".to_string(),
                power_efficiency_meta("Total GPU Power", "gpu_power_efficiency_nvidia"),
            ),
            (
                "amd_total_gpu_power".to_string(),
                power_efficiency_meta("Total GPU Power", "gpu_power_efficiency_amd"),
            ),
        ]),
        ..ConsoleTxtExportConfig::default()
    };
    assert_eq!(hint_count(&report, &cfg), 3);
}

#[test]
fn cache_hint_absent_when_cache_reads_reported_or_no_table_renders() {
    let cfg = ConsoleTxtExportConfig::default();
    let with_cache = |cache_read_total: f64| {
        let mut report = empty_report();
        report.metrics.insert(
            "total_usage_prompt_tokens".to_string(),
            counter_entry(500.0),
        );
        report.metrics.insert(
            "total_usage_prompt_cache_read_tokens".to_string(),
            counter_entry(cache_read_total),
        );
        report
    };
    // A reported cache-read total of 0 (caching on, no hits) counts as reported.
    assert_eq!(hint_count(&with_cache(0.0), &cfg), 0);
    assert_eq!(hint_count(&with_cache(120.0), &cfg), 0);
    let mut cache_only = empty_report();
    cache_only.metrics.insert(
        "total_usage_prompt_cache_read_tokens".to_string(),
        counter_entry(120.0),
    );
    assert_eq!(hint_count(&cache_only, &cfg), 0);
    assert_eq!(hint_count(&empty_report(), &cfg), 0);
}

#[test]
fn max_completion_tokens_insight_matches_raw_and_json_messages() {
    let cfg = ConsoleTxtExportConfig::default();
    let mut report = empty_report();
    report.errors = vec![error(
        Some(400),
        "BadRequestError",
        "extra_forbidden: max_completion_tokens - Extra inputs are not permitted",
        5,
    )];
    let body = panel_body(&report, &cfg, MCT_TITLE).expect("insight");
    assert!(body.starts_with("[bold]The backend rejected 'max_completion_tokens'."));
    // Every investigation step is numbered `1.`, as the oracle prints it.
    assert_eq!(body.matches("\n  1. ").count(), 2);

    let json = serde_json::json!({
        "message": "extra_forbidden for max_completion_tokens: Extra inputs are not permitted",
        "code": 400
    })
    .to_string();
    report.errors = vec![error(Some(400), "BadRequestError", &json, 1)];
    assert!(panel_body(&report, &cfg, MCT_TITLE).is_some());

    report.errors = vec![error(Some(500), "ServerError", "internal error", 1)];
    assert!(panel_body(&report, &cfg, MCT_TITLE).is_none());
    assert!(panel_body(&empty_report(), &cfg, MCT_TITLE).is_none());
}

#[test]
fn api_error_insight_uses_python_truthiness_and_non_string_message_coercion() {
    let cfg = ConsoleTxtExportConfig::default();
    let mut report = empty_report();
    for (message, detected) in [
        (serde_json::json!(42), false),
        (serde_json::json!(true), false),
        (serde_json::json!(["unrelated"]), false),
        (serde_json::json!({"reason": "unrelated"}), false),
        (serde_json::json!(null), true),
        (serde_json::json!(false), true),
        (serde_json::json!(0), true),
        (serde_json::json!(""), true),
        (serde_json::json!([]), true),
        (serde_json::json!({}), true),
        (
            serde_json::json!([
                "extra_forbidden",
                "max_completion_tokens",
                "Extra inputs are not permitted"
            ]),
            true,
        ),
    ] {
        let raw = serde_json::json!({
            "message": message,
            "details": "extra_forbidden max_completion_tokens Extra inputs are not permitted"
        })
        .to_string();
        report.errors = vec![error(Some(400), "BadRequestError", &raw, 1)];
        assert_eq!(
            panel_body(&report, &cfg, MCT_TITLE).is_some(),
            detected,
            "{raw}"
        );
    }
}

#[test]
fn group_title_follows_the_oracle_group_naming() {
    for (group, title) in [
        (MetricConsoleGroup::Usage, "Base: Usage"),
        (MetricConsoleGroup::Cache, "Base: Cache"),
        (MetricConsoleGroup::Prediction, "Base: Prediction"),
        (MetricConsoleGroup::Audio, "Base: Audio"),
        (MetricConsoleGroup::Reasoning, "Base: Reasoning"),
        (MetricConsoleGroup::Effective, "Base: Effective"),
        (MetricConsoleGroup::Active, "Base: Active"),
        (MetricConsoleGroup::SpecDecode, "Base: Spec Decode"),
        (MetricConsoleGroup::Default, "Base"),
        (MetricConsoleGroup::None, "Base"),
    ] {
        assert_eq!(metrics::group_title(group, "Base"), title);
    }
}

fn sglang_cfg() -> ConsoleTxtExportConfig {
    ConsoleTxtExportConfig {
        model_names: vec!["test-model".to_string()],
        ..ConsoleTxtExportConfig::default()
    }
}

fn gauge(labels: &[(&str, &str)], endpoint: &str, values: [f64; 5]) -> MetricSeries {
    let finite = ReportValue::Finite;
    labeled_gauge(
        labels
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect(),
        endpoint,
        finite(values[0]),
        finite(values[1]),
        finite(values[2]),
        finite(values[3]),
        finite(values[4]),
    )
}

#[test]
fn sglang_speculative_table_filters_model_and_leader_ranks() {
    let mut report = empty_report();
    report.server_metrics.insert(
        "sglang:spec_accept_rate".to_string(),
        server_metric_entry(vec![
            gauge(
                &[("model_name", "Test-Model")],
                "http://leader:8000/metrics",
                [0.695, 0.5, 0.9, 0.7, 0.86],
            ),
            gauge(
                &[("model_name", "other-model")],
                "http://other:8000/metrics",
                [0.999; 5],
            ),
            gauge(
                &[("model_name", "test-model"), ("pp_rank", "1")],
                "http://pp:8000/metrics",
                [0.888; 5],
            ),
            gauge(
                &[("model_name", "test-model"), ("tp_rank", "1")],
                "http://tp:8000/metrics",
                [0.888; 5],
            ),
        ]),
    );
    report.server_metrics.insert(
        "sglang:spec_accept_length".to_string(),
        server_metric_entry(vec![gauge(
            &[("model_name", "test-model")],
            "http://leader:8000/metrics",
            [2.78, 1.5, 4.0, 2.75, 3.8],
        )]),
    );
    let text = default_text(&report, &sglang_cfg());
    assert!(text.contains("NVIDIA AIPerf | Server Metrics: Speculative Decoding"));
    for cell in [
        "Accept Rate (%)",
        "69.5",
        "50.0",
        "90.0",
        "70.0",
        "86.0",
        "Accept Length",
        "2.78",
        "1.50",
        "4.00",
        "2.75",
        "3.80",
    ] {
        assert!(text.contains(cell), "{cell}: {text}");
    }
    assert!(!text.contains("99.9"));
    assert!(!text.contains("88.8"));
}

#[test]
fn sglang_speculative_table_labels_distinct_series_like_the_oracle() {
    let mut report = empty_report();
    report.server_metrics.insert(
        "sglang:spec_accept_rate".to_string(),
        server_metric_entry(vec![
            gauge(
                &[
                    ("model_name", "test-model"),
                    ("dp_rank", "0"),
                    ("common", "same"),
                ],
                "http://host-a:8000/metrics",
                [0.6, 0.5, 0.7, 0.6, 0.65],
            ),
            gauge(
                &[
                    ("model_name", "test-model"),
                    ("dp_rank", "1"),
                    ("common", "same"),
                ],
                "http://host-b:8000/metrics",
                [0.8, 0.7, 0.9, 0.8, 0.85],
            ),
            labeled_gauge(
                BTreeMap::from([
                    ("model_name".to_string(), "test-model".to_string()),
                    ("dp_rank".to_string(), "2".to_string()),
                    ("common".to_string(), "same".to_string()),
                ]),
                "http://host-c:8000/metrics",
                ReportValue::NonFinite(f64::NAN),
                ReportValue::Finite(0.7),
                ReportValue::Finite(0.9),
                ReportValue::Finite(0.8),
                ReportValue::Finite(0.85),
            ),
        ]),
    );
    let text = default_text(&report, &sglang_cfg());
    assert!(
        text.contains("Accept Rate (%) (endpoint=host-a:8000, dp_rank=0)"),
        "{text}"
    );
    assert!(
        text.contains("Accept Rate (%) (endpoint=host-b:8000, dp_rank=1)"),
        "{text}"
    );
    assert!(text.contains("60.0"));
    assert!(text.contains("80.0"));
    assert!(!text.contains("common=same"));
    // A non-finite row is skipped, but still counts toward label variety.
    assert!(!text.contains("dp_rank=2"));
}

#[test]
fn sglang_label_suffix_ignores_series_missing_the_label() {
    // Oracle `_has_multiple_label_values` counts only series carrying the
    // label, so one value plus an absence is not variety.
    let mut report = empty_report();
    report.server_metrics.insert(
        "sglang:spec_accept_rate".to_string(),
        server_metric_entry(vec![
            gauge(
                &[("model_name", "test-model"), ("engine", "x[y]")],
                "http://h:8000/metrics",
                [0.6, 0.5, 0.7, 0.6, 0.65],
            ),
            gauge(
                &[("model_name", "test-model")],
                "http://h:8000/metrics",
                [0.8, 0.7, 0.9, 0.8, 0.85],
            ),
        ]),
    );
    let text = default_text(&report, &sglang_cfg());
    assert!(text.contains("Accept Rate (%) (series=1)"), "{text}");
    assert!(text.contains("Accept Rate (%) (series=2)"), "{text}");
}

#[test]
fn sglang_speculative_table_carries_the_oracle_one_blank_line_lead() {
    let mut report = empty_report();
    report.server_metrics.insert(
        "sglang:spec_accept_rate".to_string(),
        server_metric_entry(vec![gauge(
            &[("model_name", "test-model")],
            "http://leader:8000/metrics",
            [0.6, 0.5, 0.7, 0.6, 0.65],
        )]),
    );
    let document = console_document(&report, &sglang_cfg(), MetricVisibility::default());
    assert_eq!(document.prints.len(), 2);
    assert!(
        document.prints[0].objects.is_empty(),
        "bare console.print()"
    );
    let DocRenderable::Table(table) = &document.prints[1].objects[0] else {
        panic!("table");
    };
    assert_eq!(table.columns[0].justify, Justify::Left);
    assert_eq!(table.columns[0].style.as_deref(), Some("cyan"));
}

#[test]
fn sglang_speculative_activity_uses_rate_only_without_length() {
    let mut report = empty_report();
    report.server_metrics.insert(
        "sglang:spec_accept_rate".to_string(),
        server_metric_entry(vec![gauge(
            &[("model_name", "test-model")],
            "http://leader:8000/metrics",
            [0.6, 0.5, 0.7, 0.6, 0.65],
        )]),
    );
    assert!(default_text(&report, &sglang_cfg()).contains("Speculative Decoding"));
    report.server_metrics.insert(
        "sglang:spec_accept_length".to_string(),
        server_metric_entry(vec![gauge(
            &[("model_name", "test-model")],
            "http://leader:8000/metrics",
            [0.0; 5],
        )]),
    );
    assert!(!default_text(&report, &sglang_cfg()).contains("Speculative Decoding"));
}

fn spec_decode_console_config() -> ConsoleTxtExportConfig {
    ConsoleTxtExportConfig {
        title: "NVIDIA AIPerf".to_string(),
        metrics: BTreeMap::from([(
            "spec_decode_acceptance_length".to_string(),
            ConsoleMetricMeta {
                header: "Acceptance Length".to_string(),
                group: "spec_decode".to_string(),
                display_order: Some(5000),
                internal: false,
                experimental: false,
                error_only: false,
                cache_hint: false,
                http_trace: false,
            },
        )]),
        ..ConsoleTxtExportConfig::default()
    }
}

fn histogram_markup(report: &dyn ReportView) -> Option<String> {
    markups(&console_document(
        report,
        &spec_decode_console_config(),
        MetricVisibility::default(),
    ))
    .into_iter()
    .find(|markup| markup.contains("Accepted drafts per step"))
}

#[test]
fn spec_decode_section_is_separate_from_default_metrics_tables() {
    let mut report = empty_report();
    report.metrics.insert(
        "spec_decode_acceptance_length".to_string(),
        dist_entry("ratio", 3.25),
    );
    report.pooled_spec_decode_acceptance_histogram = Some(BTreeMap::from([(0, 1), (1, 1)]));
    report
        .metrics
        .insert("request_latency".to_string(), dist_entry("ms", 123.0));
    let text = default_text(&report, &spec_decode_console_config());
    let default = text.find("request_latency").expect("default table row");
    let spec = text.find("NVIDIA AIPerf: Spec Decode").expect("spec table");
    let histogram = text.find("  Accepted drafts per step").expect("histogram");
    assert!(default < spec && spec < histogram, "{text}");
    assert_eq!(text.matches("Acceptance Length").count(), 1);
}

#[test]
fn spec_decode_histogram_buckets_follow_the_oracle() {
    let mut report = empty_report();
    for (histogram, line) in [
        (
            BTreeMap::from([(0, 1), (1, 1), (2, 2), (3, 3), (4, 1)]),
            "0: 12%   1: 12%   2: 25%   3: 38%   4: 12%",
        ),
        (
            BTreeMap::from([(0, 1), (8, 1), (12, 2)]),
            "0: 25%   1: 0%   2: 0%   3: 0%   4: 0%   5: 0%   6: 0%   7: 0%   >=8: 75%",
        ),
        (
            BTreeMap::from([(0, 1), (9, 0)]),
            "0: 100%   1: 0%   2: 0%   3: 0%   4: 0%   5: 0%   6: 0%   7: 0%   >=8: 0%",
        ),
    ] {
        report.pooled_spec_decode_acceptance_histogram = Some(histogram);
        // The histogram prints even without a Spec Decode table.
        assert_eq!(
            histogram_markup(&report).as_deref(),
            Some(format!("  [cyan]Accepted drafts per step (% of steps):  {line}[/cyan]").as_str())
        );
    }
    report.pooled_spec_decode_acceptance_histogram = Some(BTreeMap::from([(0, 0)]));
    assert!(histogram_markup(&report).is_none());
}

#[test]
fn spec_decode_section_is_omitted_when_absent() {
    let text = default_text(&empty_report(), &spec_decode_console_config());
    assert!(!text.contains("Spec Decode"));
    assert!(!text.contains("Accepted drafts per step"));
}

fn error_table(report: &dyn ReportView) -> Option<crate::rich::document::DocTable> {
    console_document(report, &ConsoleTxtExportConfig::default(), MetricVisibility::default())
        .prints
        .into_iter()
        .flat_map(|print| print.objects)
        .find_map(|object| match object {
            DocRenderable::Table(table)
                if matches!(table.title.as_deref(), Some(DocRenderable::Str(t)) if t.markup.contains("Error Summary")) =>
            {
                Some(table)
            }
            _ => None,
        })
}

fn cell(table: &crate::rich::document::DocTable, row: usize, column: usize) -> String {
    match &table.rows[row].cells[column] {
        DocRenderable::Str(value) => value.markup.clone(),
        other => panic!("cell {other:?}"),
    }
}

#[test]
fn error_summary_cells_follow_the_oracle_and_escape_data() {
    assert!(error_table(&empty_report()).is_none());
    let mut report = empty_report();
    report.errors = vec![
        error(Some(429), "RateLimit", "Too Many Requests", 1_234),
        error(None, "", "connection reset [pod evicted]", 7),
        error(Some(0), "Type", "msg", 1),
    ];
    let table = error_table(&report).expect("error table");
    assert_eq!(cell(&table, 0, 0), "429");
    assert_eq!(cell(&table, 0, 1), "RateLimit");
    assert_eq!(cell(&table, 0, 3), "1,234");
    assert_eq!(cell(&table, 1, 0), "[dim]N/A[/dim]");
    assert_eq!(cell(&table, 1, 1), "[dim]N/A[/dim]");
    // Report data is escaped, so the bracketed text prints literally.
    assert_eq!(cell(&table, 1, 2), "connection reset \\[pod evicted]");
    // Code zero renders as absent.
    assert_eq!(cell(&table, 2, 0), "[dim]N/A[/dim]");
    assert!(
        default_text(&report, &ConsoleTxtExportConfig::default())
            .contains("connection reset [pod evicted]")
    );
}

/// A message ending in one backslash prints one backslash, as the oracle's
/// raw interpolation does; `rich.markup.escape`'s trailing doubling is only
/// for text a tag immediately follows.
#[test]
fn trailing_backslash_error_cells_print_a_single_backslash() {
    let mut report = empty_report();
    report.errors = vec![error(Some(500), "Path\\", "C:\\temp\\", 1)];
    let table = error_table(&report).expect("error table");
    assert_eq!(cell(&table, 0, 1), "Path\\");
    assert_eq!(cell(&table, 0, 2), "C:\\temp\\");
    let text = default_text(&report, &ConsoleTxtExportConfig::default());
    assert!(text.contains("C:\\temp\\ "), "{text}");
    assert!(!text.contains("temp\\\\"), "{text}");
}

/// The incomplete reason sits directly before `[/yellow]`, so its trailing
/// backslash is doubled and the closing tag still applies.
#[test]
fn trailing_backslash_before_a_tag_keeps_the_tag() {
    assert_eq!(escape_data_before_tag("reason\\"), "reason\\\\");
    assert_eq!(escape_data("reason\\"), "reason\\");
}

#[test]
fn main_table_counter_rows_render_avg_only_like_the_oracle() {
    let mut report = empty_report();
    report
        .metrics
        .insert("request_count".to_string(), counter_entry(10.0));
    report.metrics.insert(
        "request_throughput".to_string(),
        scalar_entry("requests/sec", 12.5),
    );
    let text = default_text(&report, &ConsoleTxtExportConfig::default());
    for (header, avg) in [
        ("request_count (requests)", "10.00"),
        ("request_throughput (requests/sec)", "12.50"),
    ] {
        let row = text
            .lines()
            .find(|line| line.contains(header))
            .expect("row");
        assert!(row.contains(avg), "{row}");
        assert_eq!(row.matches("N/A").count(), 6, "{row}");
    }
}

#[test]
fn long_metric_headers_put_the_unit_on_a_second_line() {
    let mut report = empty_report();
    report
        .metrics
        .insert("long".to_string(), dist_entry("ms", 1.0));
    report
        .metrics
        .insert("short".to_string(), dist_entry("ms", 1.0));
    let cfg = ConsoleTxtExportConfig {
        metrics: BTreeMap::from([
            (
                "long".to_string(),
                power_efficiency_meta("A Header Of Exactly Thirty One!", "default"),
            ),
            (
                "short".to_string(),
                power_efficiency_meta("A Header Of Exactly Thirty One", "default"),
            ),
        ]),
        ..ConsoleTxtExportConfig::default()
    };
    let headers: Vec<String> = console_document(&report, &cfg, MetricVisibility::default())
        .prints
        .iter()
        .flat_map(|print| &print.objects)
        .filter_map(|object| match object {
            DocRenderable::Table(table) => Some(
                table
                    .rows
                    .iter()
                    .map(|row| match &row.cells[0] {
                        DocRenderable::Str(value) => value.markup.clone(),
                        _ => String::new(),
                    })
                    .collect::<Vec<_>>(),
            ),
            _ => None,
        })
        .flatten()
        .collect();
    assert!(
        headers.contains(&"A Header Of Exactly Thirty One!\n(ms)".to_string()),
        "{headers:?}"
    );
    assert!(
        headers.contains(&"A Header Of Exactly Thirty One (ms)".to_string()),
        "{headers:?}"
    );
}

#[test]
fn telemetry_series_never_enter_the_main_metrics_tables() {
    let (report, cfg) = gpu_telemetry_console_fixture();
    let text = default_text(&report, &cfg);
    assert!(!text.contains("amd_power"), "{text}");
    assert!(!text.contains("nvidia_sm_utilization"), "{text}");
}

#[test]
fn console_txt_defaults_mirror_metrics_defaults() {
    let console_defaults = ConsoleTxtExportConfig::default();
    let metrics_defaults = aiperf_core::model::metrics::MetricsConfig::default();
    assert_eq!(
        console_defaults.usage_diff_threshold_pct,
        metrics_defaults.usage_diff_threshold_pct
    );
    assert_eq!(
        console_defaults.osl_mismatch_threshold_pct,
        metrics_defaults.osl_mismatch_threshold_pct
    );
    assert_eq!(
        console_defaults.osl_mismatch_max_tokens,
        metrics_defaults.osl_mismatch_max_tokens
    );
}

#[test]
fn developer_tables_are_hidden_by_default() {
    let (report, cfg) = developer_console_fixture();
    let text = default_text(&report, &cfg);
    assert!(text.contains("Request Latency"));
    assert!(!text.contains("Credit Drop Latency"));
    assert!(!text.contains("Stream Setup Latency"));
    assert!(!text.contains("Internal Metrics"));
    assert!(!text.contains("Experimental Metrics"));
    // Show flags without developer mode are inert.
    let ungated = MetricVisibility {
        dev_mode: false,
        show_internal_metrics: true,
        show_experimental_metrics: true,
    };
    assert_eq!(
        render_text(&report, &cfg, ungated),
        default_text(&report, &cfg)
    );
}

#[test]
fn developer_tables_render_in_python_registry_order_with_fixed_titles() {
    let (report, cfg) = developer_console_fixture();
    let all = MetricVisibility {
        dev_mode: true,
        show_internal_metrics: true,
        show_experimental_metrics: true,
    };
    let titles: Vec<String> = console_document(&report, &cfg, all)
        .prints
        .iter()
        .flat_map(|print| &print.objects)
        .filter_map(|object| match object {
            DocRenderable::Table(table) => match table.title.as_deref() {
                Some(DocRenderable::Str(title)) => Some(title.markup.clone()),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert_eq!(
        titles,
        [
            "[yellow]NVIDIA AIPerf | Experimental Metrics[/yellow]",
            "[yellow]NVIDIA AIPerf | Internal Metrics[/yellow]",
            "NVIDIA AIPerf | LLM Metrics",
        ]
    );
    let text = render_text(&report, &cfg, all);
    let experimental = text.find("Experimental Metrics").unwrap();
    let internal = text.find("Internal Metrics").unwrap();
    let primary = text.find("NVIDIA AIPerf | LLM Metrics").unwrap();
    assert!(!text[primary..].contains("Credit Drop Latency"));
    assert!(!text[primary..].contains("Stream Setup Latency"));
    assert!(!text[experimental..internal].contains("Credit Drop Latency"));
    assert!(!text[internal..primary].contains("Stream Setup Latency"));

    let internal_only = text_for(&report, &cfg, true, false);
    assert!(internal_only.contains("NVIDIA AIPerf | Internal Metrics"));
    assert!(!internal_only.contains("Experimental Metrics"));
    assert!(!internal_only.contains("Stream Setup Latency"));
}

fn text_for(
    report: &dyn ReportView,
    cfg: &ConsoleTxtExportConfig,
    internal: bool,
    experimental: bool,
) -> String {
    render_text(
        report,
        cfg,
        MetricVisibility {
            dev_mode: true,
            show_internal_metrics: internal,
            show_experimental_metrics: experimental,
        },
    )
}

#[test]
fn developer_tables_drop_metrics_whose_other_class_is_hidden() {
    let (mut report, mut cfg) = developer_console_fixture();
    report
        .metrics
        .insert("dual_class_latency".to_string(), dist_entry("ms", 9.0));
    cfg.metrics.insert(
        "dual_class_latency".to_string(),
        developer_meta("Dual Class Latency", true, true),
    );
    assert!(!text_for(&report, &cfg, true, false).contains("Dual Class Latency"));
    assert!(!text_for(&report, &cfg, false, true).contains("Dual Class Latency"));
    assert_eq!(
        text_for(&report, &cfg, true, true)
            .matches("Dual Class Latency")
            .count(),
        2
    );
}

#[test]
fn export_renames_the_artifact_under_an_authored_stem() {
    for (stem, expected) in [
        (Some("bench"), "bench_console.txt"),
        (Some("profile_export"), "profile_export_console.txt"),
        (None, CONSOLE_TXT_FILENAME),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let config = ExportConfig {
            console_txt: ConsoleTxtExportConfig {
                enabled: true,
                stem: stem.map(str::to_owned),
                ..ConsoleTxtExportConfig::default()
            },
            ..ExportConfig::default()
        };
        ConsoleTxtExporter
            .export(&empty_report(), dir.path(), &config)
            .unwrap();
        assert!(dir.path().join(expected).exists());
        if expected != CONSOLE_TXT_FILENAME {
            assert!(!dir.path().join(CONSOLE_TXT_FILENAME).exists());
        }
    }
}

#[test]
fn export_rejects_a_path_traversal_stem() {
    let config = ExportConfig {
        console_txt: ConsoleTxtExportConfig {
            enabled: true,
            stem: Some("../evil".to_owned()),
            ..ConsoleTxtExportConfig::default()
        },
        ..ExportConfig::default()
    };
    assert!(
        ConsoleTxtExporter
            .export(&empty_report(), std::env::temp_dir().as_path(), &config)
            .is_err()
    );
}

#[test]
fn export_writes_the_plain_render_at_the_configured_width() {
    let (report, mut cfg) = developer_console_fixture();
    cfg.width = 100;
    let dir = tempfile::tempdir().unwrap();
    let config = ExportConfig {
        console_txt: ConsoleTxtExportConfig {
            enabled: true,
            ..cfg.clone()
        },
        ..ExportConfig::default()
    };
    ConsoleTxtExporter
        .export(&report, dir.path(), &config)
        .unwrap();
    let written = std::fs::read_to_string(dir.path().join(CONSOLE_TXT_FILENAME)).unwrap();
    let expected = render_plain(
        &console_document(&report, &cfg, MetricVisibility::default()),
        100,
    )
    .unwrap();
    assert_eq!(written, expected);
    assert!(!written.contains('\x1b'));
}

#[test]
fn adjusted_rows_inherit_human_label_group_and_flags_with_named_stats() {
    let mut report = empty_report();
    let mut entry = dist_entry("ms", 10.0);
    let ReportStats::Distribution(stats) = &mut entry.series[0].stats else {
        panic!("unexpected test case")
    };
    stats.avg = Some(ReportValue::NonFinite(f64::INFINITY));
    stats.max = Some(ReportValue::NonFinite(f64::INFINITY));
    stats.std = None;
    stats
        .percentiles
        .insert("p99".to_owned(), ReportValue::Finite(99.0));
    stats
        .percentiles
        .insert("p90".to_owned(), ReportValue::Finite(90.0));
    stats
        .percentiles
        .insert("p50".to_owned(), ReportValue::Finite(50.0));
    report
        .metrics
        .insert("adj_request_latency".to_owned(), entry);
    let mut cfg = ConsoleTxtExportConfig::default();
    cfg.metrics.insert(
        "request_latency".to_owned(),
        power_efficiency_meta("Request Latency", "default"),
    );
    let text = default_text(&report, &cfg);
    assert!(!text.contains("adj_request_latency"));
    let row = text
        .lines()
        .find(|line| line.contains("Request Latency (error-adjusted)"))
        .expect("adjusted row");
    let cells: Vec<_> = row.split('│').map(str::trim).collect();
    assert_eq!(
        &cells[2..9],
        &["N/A", "9.00", "N/A", "99.00", "90.00", "50.00", "N/A"]
    );
    cfg.metrics.get_mut("request_latency").unwrap().internal = true;
    assert!(!default_text(&report, &cfg).contains("error-adjusted"));
    assert!(text_for(&report, &cfg, true, false).contains("Request Latency (error-adjusted)"));
}

#[derive(Debug)]
struct OrderedReport<'a> {
    report: &'a NativeReport,
    names: Vec<std::sync::Arc<str>>,
}

macro_rules! delegate_report {
    ($($name:ident() -> $result:ty;)*) => {
        $(fn $name(&self) -> $result { self.report.$name() })*
    };
}

impl ReportView for OrderedReport<'_> {
    delegate_report! {
        aiperf_version() -> &str;
        run_summary() -> &aiperf_core::model::report::report_output::ReportSummary;
        metric_names() -> Vec<std::sync::Arc<str>>;
        metrics() -> &BTreeMap<String, MetricEntry>;
        warmup_metrics() -> Option<&BTreeMap<String, MetricEntry>>;
        server_metrics() -> &BTreeMap<String, MetricEntry>;
        warmup_server_metrics() -> &BTreeMap<String, MetricEntry>;
        accuracy() -> Option<&aiperf_core::model::report::accuracy_output::AccuracyAnalysis>;
        errors() -> &[ReportError];
        steady_state() -> Option<&aiperf_core::model::report::report_output::ReportSteadyState>;
        pooled_spec_decode_acceptance_histogram() -> Option<&BTreeMap<u64, u128>>;
        skipped_context_overflow_count() -> u64;
    }

    fn metric(
        &self,
        tag: aiperf_core::model::report::metric_tag::MetricTagId,
    ) -> Option<&MetricEntry> {
        self.report.metric(tag)
    }

    fn ordered_metric_names(&self) -> Vec<std::sync::Arc<str>> {
        self.names.clone()
    }
}

#[test]
fn tied_display_orders_keep_the_reports_order_not_map_or_catalog_order() {
    let mut report = empty_report();
    let mut cfg = ConsoleTxtExportConfig::default();
    let names = [
        "z_unknown",
        "request_latency",
        "time_to_first_token",
        "a_unknown",
    ];
    for name in names {
        report
            .metrics
            .insert(name.to_owned(), dist_entry("ms", 1.0));
        let mut meta = power_efficiency_meta(name, "default");
        meta.display_order = Some(7);
        cfg.metrics.insert(name.to_owned(), meta);
    }
    let ordered = OrderedReport {
        report: &report,
        names: names
            .iter()
            .map(|name| std::sync::Arc::from(*name))
            .collect(),
    };
    for display_order in [Some(7), Some(0), None] {
        for meta in cfg.metrics.values_mut() {
            meta.display_order = display_order;
        }
        for order in [names.to_vec(), names.into_iter().rev().collect()] {
            let ordered = OrderedReport {
                report: ordered.report,
                names: order
                    .iter()
                    .map(|name| std::sync::Arc::from(*name))
                    .collect(),
            };
            let text = default_text(&ordered, &cfg);
            let positions: Vec<_> = order.iter().map(|name| text.find(name).unwrap()).collect();
            assert!(positions.windows(2).all(|pair| pair[0] < pair[1]), "{text}");
        }
    }
}

#[test]
fn adjusted_rows_follow_the_parent_before_the_next_display_order() {
    let mut report = empty_report();
    for tag in ["request_latency", "adj_request_latency", "next_metric"] {
        report
            .metrics
            .insert(tag.to_owned(), dist_entry("ms", 10.0));
    }
    let mut cfg = ConsoleTxtExportConfig::default();
    let mut parent = power_efficiency_meta("Request Latency", "default");
    parent.display_order = Some(100);
    let mut next = power_efficiency_meta("Next Metric", "default");
    next.display_order = Some(102);
    cfg.metrics.insert("request_latency".to_owned(), parent);
    cfg.metrics.insert("next_metric".to_owned(), next);
    let text = default_text(&report, &cfg);
    let rows: Vec<_> = text
        .lines()
        .filter(|line| line.contains("Request Latency") || line.contains("Next Metric"))
        .collect();
    assert_eq!(rows.len(), 3);
    assert!(!rows[0].contains("error-adjusted"));
    assert!(rows[1].contains("Request Latency (error-adjusted)"));
    assert!(rows[2].contains("Next Metric"));
}

#[test]
fn equal_display_orders_preserve_report_iteration_order_and_zero_is_last() {
    let mut report = empty_report();
    let mut cfg = ConsoleTxtExportConfig::default();
    for (tag, header, order) in [
        ("request_latency", "First Zero", 0),
        ("inter_token_latency", "Second Inserted", 7),
        ("time_to_first_token", "Third Inserted", 7),
        ("z_last_unknown", "Last Zero", 0),
    ] {
        report.metrics.insert(tag.to_owned(), dist_entry("ms", 1.0));
        let mut meta = power_efficiency_meta(header, "default");
        meta.display_order = Some(order);
        cfg.metrics.insert(tag.to_owned(), meta);
    }
    let text = default_text(&report, &cfg);
    let positions: Vec<_> = [
        "Second Inserted",
        "Third Inserted",
        "First Zero",
        "Last Zero",
    ]
    .iter()
    .map(|header| text.find(header).expect("metric row"))
    .collect();
    assert!(positions.windows(2).all(|pair| pair[0] < pair[1]), "{text}");
}

#[test]
fn power_efficiency_tables_render_avg_only_with_fixed_oracle_titles() {
    let mut report = empty_report();
    report
        .metrics
        .insert("request_latency".to_string(), dist_entry("ms", 123.0));
    report.metrics.insert(
        "nvidia_total_gpu_power".to_string(),
        scalar_entry("W", 1400.5),
    );
    report
        .metrics
        .insert("amd_total_gpu_power".to_string(), scalar_entry("W", 800.25));
    let cfg = ConsoleTxtExportConfig {
        title: "NVIDIA AIPerf | LLM Metrics".to_string(),
        metrics: BTreeMap::from([
            (
                "request_latency".to_string(),
                power_efficiency_meta("Request Latency", "default"),
            ),
            (
                "nvidia_total_gpu_power".to_string(),
                power_efficiency_meta("Total GPU Power", "gpu_power_efficiency_nvidia"),
            ),
            (
                "amd_total_gpu_power".to_string(),
                power_efficiency_meta("Total GPU Power", "gpu_power_efficiency_amd"),
            ),
        ]),
        ..ConsoleTxtExportConfig::default()
    };
    let text = default_text(&report, &cfg);
    let primary = text.find("NVIDIA AIPerf | LLM Metrics").expect("primary");
    let nvidia = text.find("GPU Power Efficiency (NVIDIA)").expect("nvidia");
    let amd = text.find("GPU Power Efficiency (AMD)").expect("amd");
    assert!(primary < nvidia && nvidia < amd, "{text}");
    let nvidia_block = &text[nvidia..amd];
    assert!(nvidia_block.contains("avg"));
    assert!(!nvidia_block.contains("p99"));
    assert!(nvidia_block.contains("Total GPU Power (W)"));
    assert!(nvidia_block.contains("1,400.50"));
    assert!(text[amd..].contains("800.25"));
    assert!(!text[primary..nvidia].contains("Total GPU Power"));

    report.metrics.remove("nvidia_total_gpu_power");
    report.metrics.remove("amd_total_gpu_power");
    assert!(!default_text(&report, &cfg).contains("GPU Power Efficiency"));
}

#[test]
fn http_trace_table_requires_the_gate_and_excludes_error_only() {
    let (report, mut cfg) = http_trace_console_fixture();
    let text = default_text(&report, &cfg);
    assert!(!text.contains("HTTP Trace Timing"));
    assert!(!text.contains("HTTP Blocked"));

    cfg.trace_timing = true;
    let text = default_text(&report, &cfg);
    let trace = text
        .find("NVIDIA AIPerf | HTTP Trace Timing")
        .expect("trace");
    let primary = text.find("NVIDIA AIPerf | LLM Metrics").expect("primary");
    assert!(trace < primary, "{text}");
    let trace_block = &text[trace..primary];
    assert!(trace_block.contains("HTTP Blocked (ms)"));
    assert!(trace_block.contains("2.00"));
    assert!(!trace_block.contains("HTTP Total"));
    assert!(!text[primary..].contains("HTTP Blocked"));
}

#[test]
fn gpu_telemetry_row_order_matches_the_oracle_metrics_config() {
    let oracle: &[(&str, &str, &str)] = &[
        ("nvidia_power_usage", "NVIDIA GPU Power Usage", "W"),
        (
            "nvidia_energy_consumption",
            "NVIDIA Energy Consumption",
            "MJ",
        ),
        ("nvidia_gpu_utilization", "NVIDIA GPU Utilization", "%"),
        (
            "nvidia_memory_utilization",
            "NVIDIA Memory Utilization",
            "%",
        ),
        ("nvidia_memory_used", "NVIDIA GPU Memory Used", "GB"),
        ("nvidia_temperature", "NVIDIA GPU Temperature", "°C"),
        ("nvidia_sm_utilization", "NVIDIA SM Utilization", "%"),
        (
            "nvidia_decoder_utilization",
            "NVIDIA Decoder Utilization",
            "%",
        ),
        (
            "nvidia_encoder_utilization",
            "NVIDIA Encoder Utilization",
            "%",
        ),
        ("nvidia_jpg_utilization", "NVIDIA JPEG Utilization", "%"),
        ("nvidia_xid_errors", "NVIDIA XID Errors", "count"),
        ("nvidia_power_violation", "NVIDIA Power Violation", "us"),
        ("amd_power", "AMD GPU Power", "W"),
        ("amd_energy_consumption", "AMD Energy Consumption", "MJ"),
        ("amd_gfx_activity", "AMD GFX Activity", "%"),
        ("amd_umc_activity", "AMD UMC Activity", "%"),
        ("amd_mm_activity", "AMD MM Activity", "%"),
        ("amd_memory_used", "AMD GPU Memory Used", "GB"),
        ("amd_temperature", "AMD GPU Temperature", "°C"),
        ("amd_ecc_uncorrectable", "AMD ECC Uncorrectable", "count"),
        ("amd_throttle_status", "AMD Throttle Status", "count"),
    ];
    let native: Vec<(&str, &str, &str)> = crate::gpu_telemetry::fields::GPU_TELEMETRY_ROW_ORDER
        .iter()
        .map(|name| {
            let spec = crate::gpu_telemetry::metric_spec(name).expect("registered spec");
            (*name, spec.header, spec.unit.as_str())
        })
        .collect();
    assert_eq!(native, oracle);
}

#[test]
fn gpu_telemetry_counter_rows_render_avg_only_like_the_oracle() {
    let (mut report, cfg) = gpu_telemetry_console_fixture();
    report.metrics.insert(
        "nvidia_xid_errors".to_string(),
        telemetry_entry(vec![labeled_counter(
            telemetry_labels("0", "GPU-aaa", "NVIDIA H100 80GB HBM3", "nvidia"),
            "http://dcgm:9400/dcgm1/metrics",
            3.0,
        )]),
    );
    let text = default_text(&report, &cfg);
    let row = text
        .lines()
        .find(|line| line.contains("NVIDIA XID Errors (count)"))
        .expect("xid errors row");
    assert!(row.contains("3.00"), "{row}");
    assert_eq!(row.matches("N/A").count(), 6, "{row}");
}

/// The first telemetry table's title markup.
fn telemetry_title(report: &dyn ReportView, cfg: &ConsoleTxtExportConfig) -> String {
    console_document(report, cfg, MetricVisibility::default())
        .prints
        .iter()
        .flat_map(|print| &print.objects)
        .find_map(|object| match object {
            DocRenderable::Group(group) => match group.renderables.first() {
                Some(DocRenderable::Table(table)) => match table.title.as_deref() {
                    Some(DocRenderable::Str(title)) => Some(title.markup.clone()),
                    _ => None,
                },
                _ => None,
            },
            _ => None,
        })
        .expect("telemetry group")
}

#[test]
fn gpu_telemetry_summary_title_matches_the_oracle_markup() {
    let (mut report, cfg) = gpu_telemetry_console_fixture();
    report.summary.gpu_telemetry = Some(ReportGpuTelemetryStatus {
        enabled: true,
        reason: None,
        endpoints_configured: vec![
            "http://dcgm:9400/dcgm1/metrics".to_string(),
            "http://localhost:9400/metrics".to_string(),
            "http://offline:9400/dcgm3/metrics".to_string(),
            "http://remote:9400/dcgm2/metrics".to_string(),
        ],
        endpoints_reachable: vec![
            "http://dcgm:9400/dcgm1/metrics".to_string(),
            "http://remote:9400/dcgm2/metrics".to_string(),
        ],
        failures: Vec::new(),
        implicit_dcgm_endpoints: Vec::new(),
        implicit_dcgm_unreachable: Vec::new(),
    });
    // Authored endpoints in the report's sorted order; the unreachable default
    // never renders; tables follow the display order.
    assert_eq!(
        telemetry_title(&report, &cfg),
        "AIPerf | GPU Telemetry Summary\n\
         [bold yellow]2/3 telemetry sources reachable[/bold yellow]\n\
         [green]\u{2022} dcgm:9400/dcgm1 \u{2714} [/green]\n\
         [red]\u{2022} offline:9400/dcgm3 \u{2718} (unreachable)[/red]\n\
         [green]\u{2022} remote:9400/dcgm2 \u{2714} [/green]\n\
         \n\
         dcgm:9400/dcgm1 | GPU 0 | NVIDIA H100 80GB HBM3"
    );
}

#[test]
fn gpu_telemetry_summary_counts_duplicate_reachability_per_collector() {
    const ENDPOINT: &str = "http://<redacted>@node-a:9401/metrics";
    let mut report = empty_report();
    let finite = ReportValue::Finite;
    report.metrics.insert(
        "nvidia_power_usage".to_string(),
        telemetry_entry(vec![labeled_gauge(
            telemetry_labels("0", "GPU-aaa", "NVIDIA H100 80GB HBM3", "nvidia"),
            ENDPOINT,
            finite(250.0),
            finite(200.0),
            finite(300.0),
            finite(240.0),
            finite(260.0),
        )]),
    );
    report.summary.gpu_telemetry = Some(ReportGpuTelemetryStatus {
        enabled: true,
        endpoints_configured: vec![ENDPOINT.to_string(), ENDPOINT.to_string()],
        endpoints_reachable: vec![ENDPOINT.to_string()],
        ..Default::default()
    });
    let cfg = ConsoleTxtExportConfig {
        gpu_telemetry: true,
        ..ConsoleTxtExportConfig::default()
    };
    let title = telemetry_title(&report, &cfg);
    assert!(title.contains("1/2 telemetry sources reachable"), "{title}");
    assert_eq!(
        title.matches("• <redacted>@node-a:9401 ✔").count(),
        1,
        "{title}"
    );
    assert_eq!(
        title
            .matches("• <redacted>@node-a:9401 ✘ (unreachable)")
            .count(),
        1,
        "{title}"
    );
}

#[test]
fn gpu_telemetry_tables_render_summary_header_and_per_gpu_rows() {
    let (report, cfg) = gpu_telemetry_console_fixture();
    // Without a status, the observed endpoints are all reachable, in first-seen
    // order (`amd_power` sorts first).
    let title = telemetry_title(&report, &cfg);
    assert!(
        title.contains("[bold green]2/2 telemetry sources reachable[/bold green]"),
        "{title}"
    );
    assert!(
        title.ends_with("\n\nremote:9400/dcgm2 | GPU 0 | AMD Instinct MI300X"),
        "{title}"
    );
    let text = default_text(&report, &cfg);
    let nvidia_title = text
        .find("dcgm:9400/dcgm1 | GPU 0 | NVIDIA H100 80GB HBM3")
        .expect("nvidia table");
    let nvidia_block = &text[nvidia_title..];
    let power = nvidia_block
        .find("NVIDIA GPU Power Usage (W)")
        .expect("power row");
    let sm = nvidia_block
        .find("NVIDIA SM Utilization (%)")
        .expect("sm row");
    assert!(power < sm, "{nvidia_block}");
    assert!(nvidia_block.contains("412.50"));
    assert!(nvidia_block.contains("88.00"));
    // |v| >= 1e6 renders as Python `:.2e`.
    let amd_block = &text[..nvidia_title];
    assert!(amd_block.contains("AMD GPU Power (W)"));
    assert!(amd_block.contains("560.25"));
    assert!(amd_block.contains("1.23e+06"), "{amd_block}");
    assert!(amd_block.contains("1.50e+06"), "{amd_block}");
    // labeled_gauge leaves `std` and `p99` unset.
    assert!(nvidia_block.contains("N/A"));
}

#[test]
fn gpu_telemetry_tables_preserve_first_seen_gpu_order_not_index_order() {
    let mut report = empty_report();
    let series = [7, 2, 5]
        .into_iter()
        .map(|index| {
            gauge(
                &[
                    ("gpu", &index.to_string()),
                    ("gpu_uuid", &format!("GPU-{index}")),
                    ("model_name", "NVIDIA H100"),
                ],
                "http://dcgm:9400/dcgm1/metrics",
                [100.0; 5],
            )
        })
        .collect();
    report
        .metrics
        .insert("nvidia_power_usage".to_owned(), telemetry_entry(series));
    let cfg = ConsoleTxtExportConfig {
        gpu_telemetry: true,
        ..ConsoleTxtExportConfig::default()
    };
    let text = default_text(&report, &cfg);
    let positions: Vec<usize> = [7, 2, 5]
        .into_iter()
        .map(|index| {
            text.find(&format!("| GPU {index} | NVIDIA H100"))
                .expect("GPU table")
        })
        .collect();
    assert!(positions.windows(2).all(|pair| pair[0] < pair[1]), "{text}");
}

#[test]
fn gpu_telemetry_no_data_message_lists_unreachable_authored_endpoints() {
    let mut report = empty_report();
    report.summary.gpu_telemetry = Some(ReportGpuTelemetryStatus {
        enabled: false,
        reason: Some("no reachable GPU telemetry sources".to_string()),
        endpoints_configured: vec![
            "http://127.0.0.1:9/metrics".to_string(),
            "http://localhost:9400/metrics".to_string(),
            "http://localhost:9401/metrics".to_string(),
        ],
        endpoints_reachable: Vec::new(),
        failures: Vec::new(),
        implicit_dcgm_endpoints: Vec::new(),
        implicit_dcgm_unreachable: Vec::new(),
    });
    let cfg = ConsoleTxtExportConfig {
        gpu_telemetry: true,
        ..ConsoleTxtExportConfig::default()
    };
    let document = console_document(&report, &cfg, MetricVisibility::default());
    let message = document
        .prints
        .iter()
        .flat_map(|print| &print.objects)
        .find_map(|object| match object {
            DocRenderable::Text(text) if text.plain.starts_with("No GPU telemetry") => Some(text),
            _ => None,
        })
        .expect("no-data text");
    assert_eq!(message.style.as_deref(), Some("dim italic"));
    // The oracle joins the footer items onto the header line (`"".join`).
    assert_eq!(
        message.plain,
        "No GPU telemetry data collected during the benchmarking run.\n\n\
         Unreachable endpoints:  • 127.0.0.1:9"
    );
}

#[test]
fn gpu_telemetry_ignores_series_whose_endpoint_label_is_not_redaction_shaped() {
    let mut report = empty_report();
    let finite = ReportValue::Finite;
    report.metrics.insert(
        "nvidia_power_usage".to_string(),
        telemetry_entry(vec![labeled_gauge(
            telemetry_labels("0", "GPU-aaa", "NVIDIA H100 80GB HBM3", "nvidia"),
            "http://host:9400/tenant-key/metrics",
            finite(412.5),
            finite(300.0),
            finite(500.0),
            finite(410.0),
            finite(420.0),
        )]),
    );
    let cfg = ConsoleTxtExportConfig {
        gpu_telemetry: true,
        ..ConsoleTxtExportConfig::default()
    };
    let text = default_text(&report, &cfg);
    assert!(!text.contains("AIPerf | GPU Telemetry Summary"), "{text}");
    assert!(text.contains("No GPU telemetry data collected during the benchmarking run."));
    assert!(text.contains("Platform: unknown"));
}

#[test]
fn gpu_telemetry_renders_ordinary_redacted_url_series() {
    let mut report = empty_report();
    let finite = ReportValue::Finite;
    report.metrics.insert(
        "nvidia_power_usage".to_string(),
        telemetry_entry(vec![labeled_gauge(
            telemetry_labels("0", "GPU-aaa", "NVIDIA H100 80GB HBM3", "nvidia"),
            "http://<redacted>@host:9400/dcgm1/metrics?token=<redacted>&tenant=blue",
            finite(412.5),
            finite(300.0),
            finite(500.0),
            finite(410.0),
            finite(420.0),
        )]),
    );
    let cfg = ConsoleTxtExportConfig {
        gpu_telemetry: true,
        ..ConsoleTxtExportConfig::default()
    };
    let text = default_text(&report, &cfg);
    assert!(text.contains("AIPerf | GPU Telemetry Summary"), "{text}");
    assert!(
        text.contains("<redacted>@host:9400/dcgm1 | GPU 0"),
        "{text}"
    );
    assert!(!text.contains("No GPU telemetry data collected"), "{text}");
    assert!(!text.contains("Platform: unknown"), "{text}");
}

#[test]
fn gpu_telemetry_rejects_same_shaped_server_metrics_series() {
    let mut report = empty_report();
    report.summary.gpu_telemetry = Some(ReportGpuTelemetryStatus {
        enabled: true,
        endpoints_configured: vec!["http://localhost:9400/metrics".to_string()],
        endpoints_reachable: vec!["http://localhost:9400/metrics".to_string()],
        ..Default::default()
    });
    let finite = ReportValue::Finite;
    let mut series = labeled_gauge(
        telemetry_labels("0", "GPU-aaa", "NVIDIA H100 80GB HBM3", "nvidia"),
        "http://server:9400/metrics",
        finite(1.0),
        finite(1.0),
        finite(2.0),
        finite(1.0),
        finite(1.5),
    );
    assert!(!gpu::is_telemetry_series(
        "nvidia_power_usage",
        &report,
        &series
    ));
    series.endpoint_url = Some("http://localhost:9400/metrics".to_string());
    assert!(!gpu::is_telemetry_series(
        "server_requests_total",
        &report,
        &series
    ));
    assert!(gpu::is_telemetry_series(
        "nvidia_power_usage",
        &report,
        &series
    ));
    assert!(gpu::is_telemetry_series(
        "nvidia_sm_clock",
        &report,
        &series
    ));
    report.summary.gpu_telemetry = None;
    assert!(gpu::is_telemetry_series(
        "nvidia_power_usage",
        &report,
        &series
    ));
    assert!(!gpu::is_telemetry_series(
        "nvidia_sm_clock",
        &report,
        &series
    ));
}

#[test]
fn gpu_telemetry_renders_custom_fields_with_help_labels_and_order() {
    const ENDPOINT: &str = "http://localhost:9400/metrics";
    let mut report = empty_report();
    let finite = ReportValue::Finite;
    let custom_series = |name: &str, header: &str, order: usize, value: f64| {
        let mut labels = telemetry_labels("0", "GPU-aaa", "NVIDIA H100 80GB HBM3", "nvidia");
        labels.insert("telemetry_header".to_string(), header.to_string());
        labels.insert("telemetry_order".to_string(), order.to_string());
        let mut entry = telemetry_entry(vec![labeled_gauge(
            labels,
            ENDPOINT,
            finite(value),
            finite(value - 100.0),
            finite(value + 100.0),
            finite(value - 50.0),
            finite(value + 50.0),
        )]);
        entry.unit = "MHz".to_string();
        (name.to_string(), entry)
    };
    report.metrics.extend([
        custom_series("nvidia_sm_clock", "SM Clock CSV Help", 0, 1_500.0),
        custom_series("nvidia_a_clock", "A [red] Clock CSV Help", 1, 900.0),
    ]);
    report.summary.gpu_telemetry = Some(ReportGpuTelemetryStatus {
        enabled: true,
        endpoints_configured: vec![ENDPOINT.to_string()],
        endpoints_reachable: vec![ENDPOINT.to_string()],
        ..Default::default()
    });
    let cfg = ConsoleTxtExportConfig {
        gpu_telemetry: true,
        ..ConsoleTxtExportConfig::default()
    };
    let text = default_text(&report, &cfg);
    assert!(text.contains("AIPerf | GPU Telemetry Summary"), "{text}");
    let first = text
        .find("SM Clock CSV Help (MHz)")
        .expect("first CSV row in registration order");
    let second = text
        .find("A [red] Clock CSV Help (MHz)")
        .expect("second CSV row with literal brackets");
    assert!(
        first < second,
        "CSV order must beat metric-name order: {text}"
    );
    assert_eq!(text.matches("SM Clock CSV Help (MHz)").count(), 1);
    assert_eq!(text.matches("A [red] Clock CSV Help (MHz)").count(), 1);
}

#[test]
fn py_scientific_pads_the_exponent_like_python() {
    assert_eq!(gpu::py_scientific(1_230_000.0), "1.23e+06");
    assert_eq!(gpu::py_scientific(1_000_000.0), "1.00e+06");
    assert_eq!(gpu::py_scientific(-2_500_000.0), "-2.50e+06");
    assert_eq!(gpu::py_scientific(1.5e10), "1.50e+10");
}

#[test]
fn gpu_sections_render_nothing_when_disabled() {
    let (report, cfg) = gpu_telemetry_console_fixture();
    let cfg = ConsoleTxtExportConfig {
        gpu_telemetry: false,
        ..cfg
    };
    let text = default_text(&report, &cfg);
    assert!(!text.contains("GPU Telemetry Summary"));
    assert!(!text.contains("GPU Telemetry Platform"));
    assert!(!text.contains("No GPU telemetry data"));
}

#[test]
fn gpu_vendor_disclaimer_lists_sorted_platforms_or_unknown() {
    let (report, cfg) = gpu_telemetry_console_fixture();
    assert_eq!(
        panel_body(&report, &cfg, "GPU Telemetry Platform").as_deref(),
        Some(
            "Platform: amd, nvidia\nMetric semantics are platform-specific; \
             cross-platform comparisons require workload and collector validation."
        )
    );
    let cfg = ConsoleTxtExportConfig {
        gpu_telemetry: true,
        ..ConsoleTxtExportConfig::default()
    };
    assert!(
        panel_body(&empty_report(), &cfg, "GPU Telemetry Platform")
            .unwrap()
            .starts_with("Platform: unknown\n")
    );
}

#[test]
fn same_origin_telemetry_sources_keep_their_ordinal_fragment() {
    let mut report = empty_report();
    let finite = ReportValue::Finite;
    report.metrics.insert(
        "nvidia_power_usage".to_string(),
        telemetry_entry(vec![
            labeled_gauge(
                telemetry_labels("0", "GPU-aaa", "NVIDIA H200", "nvidia"),
                "http://127.0.0.1:9400#gpu-source-0",
                finite(412.5),
                finite(300.0),
                finite(500.0),
                finite(410.0),
                finite(420.0),
            ),
            labeled_gauge(
                telemetry_labels("0", "GPU-bbb", "NVIDIA H200", "nvidia"),
                "http://127.0.0.1:9400#gpu-source-1",
                finite(413.5),
                finite(301.0),
                finite(501.0),
                finite(411.0),
                finite(421.0),
            ),
        ]),
    );
    let cfg = ConsoleTxtExportConfig {
        gpu_telemetry: true,
        ..ConsoleTxtExportConfig::default()
    };
    let text = default_text(&report, &cfg);
    assert!(text.contains("• 127.0.0.1:9400#gpu-source-0 ✔"), "{text}");
    assert!(text.contains("• 127.0.0.1:9400#gpu-source-1 ✔"), "{text}");
    assert!(text.contains("127.0.0.1:9400#gpu-source-0 | GPU 0 | NVIDIA H200"));
    assert!(text.contains("127.0.0.1:9400#gpu-source-1 | GPU 0 | NVIDIA H200"));
}

/// A Ctrl+C run records no deeper cause, yet the oracle still prints its
/// INCOMPLETE RESULTS block with the cancellation wording.
#[test]
fn cancelled_run_prints_the_incomplete_results_block() {
    let mut report = empty_report();
    report.summary.was_cancelled = true;
    let text = default_text(&report, &ConsoleTxtExportConfig::default());
    assert!(
        text.starts_with(
            "\n\nNVIDIA AIPerf | INCOMPLETE RESULTS\n\
             Run cancelled before all records were processed.\n\
             These metrics were computed over a subset of the run"
        ),
        "{text:?}"
    );

    report.summary.was_cancelled = false;
    let text = default_text(&report, &ConsoleTxtExportConfig::default());
    assert!(!text.contains("INCOMPLETE RESULTS"), "{text:?}");
}

/// A recorded cause outranks the cancellation wording, as in the oracle.
#[test]
fn recorded_incomplete_reason_outranks_cancellation() {
    let mut report = empty_report();
    report.summary.was_cancelled = true;
    report.summary.incomplete_reason = Some("worker group 1 evicted".to_string());
    let text = default_text(&report, &ConsoleTxtExportConfig::default());
    assert!(text.contains("\nworker group 1 evicted\n"), "{text:?}");
    assert!(!text.contains("Run cancelled before"), "{text:?}");
}

#[test]
fn sections_render_in_oracle_registry_order() {
    let (mut report, mut cfg) = gpu_telemetry_console_fixture();
    report
        .metrics
        .insert("request_latency".to_string(), dist_entry("ms", 123.0));
    report.metrics.insert(
        "nvidia_total_gpu_power".to_string(),
        scalar_entry("W", 1400.5),
    );
    report.summary.incomplete_reason = Some("worker [group-1] evicted".to_string());
    report.errors = vec![error(Some(500), "ServerError", "boom", 1)];
    report
        .metrics
        .insert("osl_mismatch_count".to_string(), counter_entry(1.0));
    report
        .metrics
        .insert("request_count".to_string(), counter_entry(10.0));
    report.summary.conversations_ended_on_truncation = Some(4);
    report.summary.turns_skipped_on_truncation = Some(9);
    cfg.title = "NVIDIA AIPerf | LLM Metrics".to_string();
    cfg.metrics = BTreeMap::from([
        (
            "request_latency".to_string(),
            power_efficiency_meta("Request Latency", "default"),
        ),
        (
            "nvidia_total_gpu_power".to_string(),
            power_efficiency_meta("Total GPU Power", "gpu_power_efficiency_nvidia"),
        ),
    ]);
    report.accuracy = Some(
        aiperf_core::model::report::accuracy_output::AccuracyAnalysis {
            summary: aiperf_core::model::report::accuracy_output::AccuracySummary {
                overall: aiperf_core::model::report::accuracy_output::AccuracyRollup {
                    n: 6,
                    correct_count: 6,
                    unparsed_count: 0,
                    accuracy: Some(1.0),
                    unparsed_rate: Some(0.0),
                    mean_confidence: None,
                    ci: None,
                },
                per_task: BTreeMap::new(),
            },
            accuracy_at_load: None,
            correct_answers_per_kwh: None,
        },
    );
    let text = default_text(&report, &cfg);
    let positions: Vec<usize> = [
        "NVIDIA AIPerf | INCOMPLETE RESULTS",
        "worker [group-1] evicted",
        "NVIDIA AIPerf | Error Summary",
        "NVIDIA AIPerf | LLM Metrics",
        "GPU Telemetry Platform",
        "GPU Power Efficiency (NVIDIA)",
        "AIPerf | GPU Telemetry Summary",
        OSL_TITLE,
        TRUNCATION_TITLE,
        "Accuracy Benchmark Results",
    ]
    .iter()
    .map(|needle| {
        text.find(needle)
            .unwrap_or_else(|| panic!("{needle}: {text}"))
    })
    .collect();
    assert!(
        positions.windows(2).all(|pair| pair[0] < pair[1]),
        "{positions:?}\n{text}"
    );
}

#[test]
fn accuracy_section_is_absent_without_accuracy_or_records() {
    let cfg = ConsoleTxtExportConfig::default();
    assert!(!default_text(&empty_report(), &cfg).contains("Accuracy Benchmark Results"));
    let analysis = aiperf_core::model::report::accuracy_output::AccuracyAnalysis {
        summary: aiperf_core::model::report::accuracy_output::AccuracySummary {
            overall: aiperf_core::model::report::accuracy_output::AccuracyRollup::default(),
            per_task: BTreeMap::new(),
        },
        accuracy_at_load: None,
        correct_answers_per_kwh: None,
    };
    let report = NativeReport::new(&AccumulatorSummary::new(), Some(analysis));
    assert!(!default_text(&report, &cfg).contains("Accuracy Benchmark Results"));
}
