// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Oracle parity of the end-of-run console projection.
//!
//! Each test builds a native report and console config carrying the same
//! inputs the oracle golden scenario used, projects it with
//! [`console_document`], and requires the golden's print calls to appear
//! verbatim in the native document. Byte-exact scenarios then render the
//! native prints in every captured (mode, width) and compare against the
//! oracle bytes. Scenarios touching a deliberate, registered discrepancy first patch
//! exactly those strings in the golden and compare the rest.

#[path = "../console_oracle_parity/fixtures.rs"]
mod fixtures;
#[path = "../console_oracle_parity/support.rs"]
mod support;

use aiperf_core::model::metrics::NativeReport;
use aiperf_core::model::report::export_config::ConsoleTxtExportConfig;
use aiperf_core::model::report::export_config::ExportConfig;
use aiperf_core::model::report::export_config::MetricVisibility;
use aiperf_core::model::report::report_output::MetricEntry;
use aiperf_core::model::report::report_output::ReportError;
use aiperf_core::model::report::report_view::ReportView;
use aiperf_results::export::console_txt::{ConsoleTxtExporter, console_document};
use aiperf_results::report::model::exporter::Exporter;
use aiperf_results::rich::document::Document;
use std::collections::BTreeMap;
use std::sync::Arc;

/// The synthetic oracle fixture authors a record list, not an accumulator's
/// registry order. Keep that construction provenance outside the lookup map.
#[derive(Debug)]
struct OrderedFixture<'a> {
    report: &'a NativeReport,
    names: Vec<Arc<str>>,
}

macro_rules! delegate_fixture_report {
    ($($name:ident() -> $result:ty;)*) => {
        $(fn $name(&self) -> $result { self.report.$name() })*
    };
}

impl ReportView for OrderedFixture<'_> {
    delegate_fixture_report! {
        aiperf_version() -> &str;
        run_summary() -> &aiperf_core::model::report::report_output::ReportSummary;
        metric_names() -> Vec<Arc<str>>;
        metrics() -> &BTreeMap<String, MetricEntry>;
        warmup_metrics() -> Option<&BTreeMap<String, MetricEntry>>;
        server_metrics() -> &BTreeMap<String, MetricEntry>;
        warmup_server_metrics() -> &BTreeMap<String, MetricEntry>;
        accuracy() -> Option<&aiperf_core::model::report::accuracy_output::AccuracyAnalysis>;
        errors() -> &[ReportError];
        steady_state() -> Option<&aiperf_core::model::report::report_output::ReportSteadyState>;
        streaming() -> Option<&aiperf_core::model::report::report_output::ReportStreamingPlane>;
        branch_stats() -> Option<&aiperf_core::model::report::report_output::BranchStats>;
        pooled_spec_decode_acceptance_histogram() -> Option<&BTreeMap<u64, u128>>;
        skipped_context_overflow_count() -> u64;
    }

    fn metric(
        &self,
        tag: aiperf_core::model::report::metric_tag::MetricTagId,
    ) -> Option<&MetricEntry> {
        self.report.metric(tag)
    }

    fn ordered_metric_names(&self) -> Vec<Arc<str>> {
        self.names.clone()
    }
}

fn full_summary_fixture_order(report: &NativeReport) -> Vec<Arc<str>> {
    // Matches the e2e concatenation of authored lists.
    let authored = llm_default_records(true)
        .into_iter()
        .chain(usage_records(false))
        .chain(hidden_records())
        .chain(spec_records())
        .chain(power_records())
        .chain(http_records());
    let mut names = Vec::<Arc<str>>::new();
    for (tag, _) in authored {
        if report.metrics.contains_key(tag) && !names.iter().any(|name| name.as_ref() == tag) {
            names.push(Arc::from(tag));
        }
    }
    for name in report.metric_names() {
        if !names.contains(&name) {
            names.push(name);
        }
    }
    names
}

use fixtures::*;
use support::{assert_byte_exact, assert_patched, find_window, load, patch_prints, render};

fn project(report: &NativeReport, cfg: &ConsoleTxtExportConfig) -> Document {
    console_document(report, cfg, MetricVisibility::default())
}

#[test]
fn metrics_chat_streaming_is_byte_exact() {
    let mut report = new_report();
    let mut cfg = console_cfg("LLM Metrics");
    put_effective_and_active(&mut report, &mut cfg);
    put_all(&mut report, &llm_default_records(true));
    put_all(&mut report, &usage_records(true));
    put_all(&mut report, &hidden_records());
    assert_byte_exact(&load("metrics_chat_streaming"), &project(&report, &cfg));
}

#[test]
fn metrics_cache_reporting_hint_is_byte_exact() {
    let mut report = new_report();
    put_all(&mut report, &llm_default_records(true));
    put_all(&mut report, &usage_records(false));
    assert_byte_exact(
        &load("metrics_cache_reporting_hint"),
        &project(&report, &console_cfg("LLM Metrics")),
    );
}

#[test]
fn metrics_completions_non_streaming_is_byte_exact() {
    let mut report = new_report();
    put_all(&mut report, &llm_default_records(false));
    assert_byte_exact(
        &load("metrics_completions_non_streaming"),
        &project(&report, &console_cfg("LLM Metrics")),
    );
}

#[test]
fn metrics_embeddings_is_byte_exact() {
    let mut report = new_report();
    put_all(
        &mut report,
        &[
            (
                "request_latency",
                dist(15.25, 4.5, 120.0, 98.0, 30.0, 12.0, 8.75),
            ),
            (
                "input_sequence_length",
                dist(512.0, 512.0, 512.0, 512.0, 512.0, 512.0, 0.0),
            ),
            ("request_throughput", avg(1_234.567_8)),
            ("request_count", avg(50_000.0)),
        ],
    );
    assert_byte_exact(
        &load("metrics_embeddings"),
        &project(&report, &console_cfg("Embeddings Metrics")),
    );
}

fn error_report() -> NativeReport {
    let mut report = new_report();
    put_all(&mut report, &llm_default_records(false));
    report.errors = error_summary_items();
    report
}

#[test]
fn error_summary_is_byte_exact() {
    assert_byte_exact(
        &load("error_summary"),
        &project(&error_report(), &console_cfg("LLM Metrics")),
    );
}

#[test]
fn api_error_max_completion_tokens_is_byte_exact() {
    assert_byte_exact(
        &load("api_error_max_completion_tokens"),
        &project(&error_report(), &console_cfg("LLM Metrics")),
    );
}

fn discrepancy_report() -> NativeReport {
    let mut report = new_report();
    put_all(&mut report, &llm_default_records(true));
    put_all(
        &mut report,
        &[
            ("usage_discrepancy_count", avg(137.0)),
            ("osl_mismatch_count", avg(642.0)),
            (
                "osl_mismatch_diff_pct",
                dist(-37.25, -95.0, 0.0, 0.0, -5.0, -40.0, 20.0),
            ),
        ],
    );
    report
}

#[test]
fn usage_discrepancy_warning_is_byte_exact() {
    assert_byte_exact(
        &load("usage_discrepancy_warning"),
        &project(&discrepancy_report(), &console_cfg("LLM Metrics")),
    );
}

#[test]
fn osl_mismatch_warning_is_byte_exact() {
    assert_byte_exact(
        &load("osl_mismatch_warning"),
        &project(&discrepancy_report(), &console_cfg("LLM Metrics")),
    );
}

#[test]
fn osl_mismatch_warning_without_average_is_byte_exact() {
    let mut report = new_report();
    put_all(&mut report, &llm_default_records(true));
    put(&mut report, "osl_mismatch_count", avg(3.0));
    assert_byte_exact(
        &load("osl_mismatch_warning_no_avg"),
        &project(&report, &console_cfg("LLM Metrics")),
    );
}

fn telemetry_report(sources: &[TelemetrySource<'_>]) -> (NativeReport, ConsoleTxtExportConfig) {
    let mut report = new_report();
    put_all(&mut report, &llm_default_records(true));
    put_telemetry(&mut report, sources);
    let cfg = ConsoleTxtExportConfig {
        gpu_telemetry: true,
        ..console_cfg("LLM Metrics")
    };
    (report, cfg)
}

#[test]
fn gpu_vendor_disclaimer_is_byte_exact() {
    let (report, cfg) = telemetry_report(&MULTI_EP);
    assert_byte_exact(&load("gpu_vendor_disclaimer"), &project(&report, &cfg));
}

#[test]
fn gpu_telemetry_multi_matches_oracle() {
    let (report, cfg) = telemetry_report(&MULTI_EP);
    assert_byte_exact(&load("gpu_telemetry_multi"), &project(&report, &cfg));
}

#[test]
fn gpu_telemetry_single_matches_oracle() {
    let (report, cfg) = telemetry_report(&[(
        "http://localhost:9400/metrics",
        true,
        &[(0, "NVIDIA H100 80GB HBM3", "nvidia")],
    )]);
    assert_byte_exact(&load("gpu_telemetry_single"), &project(&report, &cfg));
}

#[test]
fn gpu_telemetry_path_credential_fallback_uses_native_ordinal() {
    let (report, cfg) = telemetry_report(&[(
        "http://localhost:9400#gpu-source-0",
        true,
        &[(0, "NVIDIA H100 80GB HBM3", "nvidia")],
    )]);
    assert_patched(
        &load("gpu_telemetry_single"),
        &project(&report, &cfg),
        &[("localhost:9400", "localhost:9400#gpu-source-0")],
    );
}

#[test]
fn gpu_telemetry_no_data_non_default_port_matches_oracle() {
    // `localhost:9400` is a native default DCGM source, which (like the
    // oracle's `_compute_endpoints_for_display`) is hidden when unreachable;
    // the oracle scenario lists it as authored, so author a non-default port.
    let (report, cfg) = telemetry_report(&[
        ("http://localhost:9500/metrics", false, &[]),
        ("http://10.1.2.3:9400/metrics", false, &[]),
    ]);
    assert_patched(
        &load("gpu_telemetry_no_data"),
        &project(&report, &cfg),
        &[("localhost:9400", "localhost:9500")],
    );
}

#[test]
fn power_efficiency_tables_are_byte_exact() {
    let mut report = new_report();
    put_all(&mut report, &llm_default_records(true));
    put_all(&mut report, &power_records());
    let document = project(&report, &console_cfg("LLM Metrics"));
    assert_byte_exact(&load("power_efficiency_nvidia"), &document);
    assert_byte_exact(&load("power_efficiency_amd"), &document);
}

#[test]
fn spec_decode_is_byte_exact() {
    let mut report = new_report();
    put_all(&mut report, &llm_default_records(true));
    put_all(&mut report, &spec_records());
    report.pooled_spec_decode_acceptance_histogram = Some(
        [
            (0, 120),
            (1, 300),
            (2, 250),
            (3, 180),
            (5, 60),
            (7, 30),
            (8, 25),
            (12, 35),
        ]
        .into_iter()
        .collect(),
    );
    assert_byte_exact(
        &load("spec_decode"),
        &project(&report, &console_cfg("LLM Metrics")),
    );
}

#[test]
fn spec_decode_histogram_only_is_byte_exact() {
    let mut report = new_report();
    put_all(&mut report, &llm_default_records(true));
    report.pooled_spec_decode_acceptance_histogram =
        Some([(0, 1), (1, 2), (3, 3)].into_iter().collect());
    assert_byte_exact(
        &load("spec_decode_histogram_only"),
        &project(&report, &console_cfg("LLM Metrics")),
    );
}

#[test]
fn sglang_speculative_decoding_is_byte_exact() {
    let mut report = new_report();
    put_all(&mut report, &llm_default_records(true));
    put_sglang_server_metrics(&mut report);
    assert_byte_exact(
        &load("sglang_speculative_decoding"),
        &project(&report, &console_cfg("LLM Metrics")),
    );
}

#[test]
fn http_trace_is_byte_exact() {
    let mut report = new_report();
    put_all(&mut report, &llm_default_records(true));
    put_all(&mut report, &http_records());
    let cfg = ConsoleTxtExportConfig {
        trace_timing: true,
        ..console_cfg("LLM Metrics")
    };
    assert_byte_exact(&load("http_trace"), &project(&report, &cfg));
}

#[test]
fn accuracy_is_byte_exact() {
    let mut report = new_report();
    put_all(&mut report, &llm_default_records(true));
    report.accuracy = Some(accuracy(&accuracy_tasks(false)));
    assert_byte_exact(
        &load("accuracy"),
        &project(&report, &console_cfg("LLM Metrics")),
    );
}

#[test]
fn accuracy_all_unparsed_is_byte_exact() {
    let mut report = new_report();
    put_all(&mut report, &llm_default_records(true));
    report.accuracy = Some(accuracy(&accuracy_tasks(true)));
    assert_byte_exact(
        &load("accuracy_all_unparsed"),
        &project(&report, &console_cfg("LLM Metrics")),
    );
}

/// Executed cancellation-path proof for the accuracy console table —
/// the golden was captured from the oracle's AccuracyConsoleExporter driven on
/// a cancelled `ProfileResults` (the exporter reads no cancellation state, so
/// the table renders from the graded population byte-identically).
#[test]
fn accuracy_cancelled_is_byte_exact() {
    let mut report = new_report();
    put_all(&mut report, &llm_default_records(true));
    report.accuracy = Some(accuracy(&accuracy_tasks(false)));
    report.summary.was_cancelled = true;
    assert_byte_exact(
        &load("accuracy_cancelled"),
        &project(&report, &console_cfg("LLM Metrics")),
    );
}

const INCOMPLETE_REASON: &str = "Record stall watchdog fired after 120.0s with 37 of 1,000 records outstanding; [records] processor 'records_manager_2' stopped reporting.";

#[test]
fn incomplete_results_warning_escapes_the_reason() {
    // The oracle interpolates the reason raw, so Rich consumes `[records]`
    // as a style tag; the native document escapes it and prints it.
    let mut report = new_report();
    put_all(&mut report, &llm_default_records(true));
    report.summary.incomplete_reason = Some(INCOMPLETE_REASON.to_string());
    let golden = load("incomplete_results_warning");
    let document = project(&report, &console_cfg("LLM Metrics"));
    assert_patched(&golden, &document, &[("[records]", "\\[records]")]);
    let cache = aiperf_results::rich::console::SgrCache::new();
    let start = find_window(
        &golden.scenario,
        &patch_prints(&golden.document.prints, &[("[records]", "\\[records]")]),
        &document.prints,
    );
    let plain = render(&document.prints[start..start + 2], "plain", 240, &cache);
    assert!(plain.contains("; [records] processor"), "{plain}");
}

/// The e2e scenario's exporter prints (`document.prints[..exporter_prints]`)
/// equal the native document after the endpoint patches, and the native txt
/// artifact body equals the oracle's `profile_export_console.txt` render of
/// the patched prints.
#[test]
fn e2e_full_summary_exporter_portion_matches() {
    let mut report = new_report();
    let mut cfg = ConsoleTxtExportConfig {
        trace_timing: true,
        gpu_telemetry: true,
        ..console_cfg("LLM Metrics")
    };
    put_effective_and_active(&mut report, &mut cfg);
    put_all(&mut report, &llm_default_records(true));
    put_all(&mut report, &usage_records(false));
    put_all(&mut report, &hidden_records());
    put_all(&mut report, &spec_records());
    put_all(&mut report, &power_records());
    put_all(&mut report, &http_records());
    put_all(
        &mut report,
        &[
            ("usage_discrepancy_count", avg(137.0)),
            ("osl_mismatch_count", avg(642.0)),
            ("osl_mismatch_diff_pct", avg(-37.25)),
        ],
    );
    report.errors = error_summary_items();
    report.summary.incomplete_reason = Some("Record stall watchdog fired after 120.0s.".into());
    report.pooled_spec_decode_acceptance_histogram = Some(
        [(0, 120), (1, 300), (2, 250), (3, 180)]
            .into_iter()
            .collect(),
    );
    put_telemetry(&mut report, &MULTI_EP);
    put_sglang_server_metrics(&mut report);
    report.accuracy = Some(accuracy(&[("abstract_algebra", 100, 47, 3)]));

    let visibility = MetricVisibility {
        dev_mode: true,
        show_internal_metrics: true,
        show_experimental_metrics: true,
    };
    let ordered_report = OrderedFixture {
        report: &report,
        names: full_summary_fixture_order(&report),
    };
    let document = console_document(&ordered_report, &cfg, visibility);

    let golden = load("e2e_full_summary");
    let exporter_prints = golden.exporter_prints.expect("exporter_prints");
    let expected = patch_prints(
        &golden.document.prints[..exporter_prints],
        &MULTI_EP_PATCHES,
    );
    assert_eq!(
        find_window("e2e_full_summary", &expected, &document.prints),
        0,
        "exporter prints lead the document"
    );
    assert_eq!(
        document.prints.len(),
        expected.len(),
        "no extra native prints"
    );

    // The txt artifact is the recording console's `export_text` at the export
    // width (the e2e `plain` render).
    let width = golden.console_export_width.expect("console_export_width");
    cfg.width = u16::try_from(width).expect("export width");
    let mut export = ExportConfig {
        visibility,
        ..ExportConfig::default()
    };
    export.console_txt = cfg;
    let dir = tempfile::tempdir().expect("artifact dir");
    ConsoleTxtExporter
        .export(&ordered_report, dir.path(), &export)
        .expect("console txt export");
    let txt = std::fs::read_to_string(dir.path().join("profile_export_console.txt"))
        .expect("read console txt");
    let cache = aiperf_results::rich::console::SgrCache::new();
    assert_eq!(txt, render(&expected, "plain", width, &cache));
}
