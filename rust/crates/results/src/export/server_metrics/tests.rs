// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Golden byte-contract tests for the server-metrics summary sink.
//!
//! The JSON and CSV fixtures pin field order, number formatting, omission, and
//! record delimiters. The JSON test substitutes process-local datetime values so
//! the remaining bytes stay timezone-portable.

use std::collections::BTreeMap;

use serde_json::json;

use super::*;
use crate::server_metrics::parser::{MetricsTextParser, PrometheusTextParser};
use crate::server_metrics::{ServerMetricsAccumulator, ServerMetricsPhaseBoundary};
use aiperf_core::model::metrics::server_metrics::{
    MetricSample, PrometheusMetricType, ServerMetricsRecord,
};
use aiperf_core::model::metrics::{AccumulatorSummary, NativeReport, Phase, RunOutcome};
use aiperf_core::model::report::report_output::MetricEntry;
use aiperf_core::model::report::report_output::MetricSeries;
use aiperf_core::model::report::report_output::NATIVE_REPORT_SCHEMA_VERSION;
use aiperf_core::model::report::report_output::ReportCounterStats;
use aiperf_core::model::report::report_output::ReportDistributionStats;
use aiperf_core::model::report::report_output::ReportHistogramStats;
use aiperf_core::model::report::report_output::ReportServerMetricsEndpointInfo;
use aiperf_core::model::report::report_output::ReportServerMetricsMetadata;
use aiperf_core::model::report::report_output::ReportServerMetricsPhaseRange;
use aiperf_core::model::report::report_output::ReportStats;
use aiperf_core::model::report::report_output::ReportSummary;
use aiperf_core::model::report::report_output::ReportTimeslice;
use aiperf_core::model::report::report_output::ReportValue;

const EP: &str = "http://localhost:8081/metrics";

fn fin(value: f64) -> ReportValue {
    ReportValue::Finite(value)
}

fn labels(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(key, value)| ((*key).to_string(), (*value).to_string()))
        .collect()
}

fn percentiles(pairs: &[(u32, f64)]) -> BTreeMap<String, ReportValue> {
    pairs
        .iter()
        .map(|(percentile, value)| (format!("p{percentile}"), fin(*value)))
        .collect()
}

fn entry(series: Vec<MetricSeries>) -> MetricEntry {
    MetricEntry {
        metric_type: "distribution",
        unit: String::new(),
        group: "default",
        higher_is_better: false,
        series,
    }
}

fn gauge_series(
    label_pairs: &[(&str, &str)],
    avg: f64,
    min: f64,
    max: f64,
    std: f64,
    pcts: &[(u32, f64)],
    timeslices: Vec<ReportTimeslice>,
) -> MetricSeries {
    MetricSeries {
        labels: Some(labels(label_pairs)),
        endpoint_url: Some(EP.to_string()),
        stats: ReportStats::Distribution(ReportDistributionStats {
            count: Some(10),
            avg: Some(fin(avg)),
            min: Some(fin(min)),
            max: Some(fin(max)),
            std: Some(fin(std)),
            sum: None,
            percentiles: percentiles(pcts),
        }),
        timeslices,
    }
}

fn synthetic_report() -> NativeReport {
    let gauge = entry(vec![gauge_series(
        &[("model", "llama")],
        2.5,
        1.0,
        4.0,
        1.2,
        &[
            (1, 1.0),
            (5, 1.0),
            (10, 1.0),
            (25, 2.0),
            (50, 2.5),
            (75, 3.0),
            (90, 4.0),
            (95, 4.0),
            (99, 4.0),
        ],
        vec![ReportTimeslice {
            start_ns: 1_000_000_000,
            end_ns: 2_000_000_000,
            complete: true,
            stats: ReportStats::Distribution(ReportDistributionStats {
                count: Some(5),
                avg: Some(fin(2.0)),
                min: Some(fin(1.0)),
                max: Some(fin(3.0)),
                std: None,
                sum: None,
                percentiles: BTreeMap::new(),
            }),
        }],
    )]);

    let counter = entry(vec![MetricSeries {
        labels: None,
        endpoint_url: Some(EP.to_string()),
        stats: ReportStats::Counter(ReportCounterStats {
            total: fin(1000.0),
            rate: Some(fin(16.6667)),
            rate_avg: Some(fin(16.0)),
            rate_min: Some(fin(10.0)),
            rate_max: Some(fin(22.0)),
            rate_std: Some(fin(6.0)),
        }),
        timeslices: Vec::new(),
    }]);

    let histogram = entry(vec![MetricSeries {
        labels: None,
        endpoint_url: Some(EP.to_string()),
        stats: ReportStats::Histogram(ReportHistogramStats {
            count: 5,
            sum: fin(3.5),
            avg: Some(fin(0.7)),
            count_rate: Some(fin(0.0833)),
            sum_rate: Some(fin(0.0583)),
            percentiles: percentiles(&[(50, 0.6), (99, 1.4)]),
            buckets: BTreeMap::from([
                ("+Inf".to_string(), 5),
                ("0.1".to_string(), 1),
                ("1.0".to_string(), 3),
            ]),
        }),
        timeslices: Vec::new(),
    }]);

    let info = entry(vec![gauge_series(
        &[("block_size", "16"), ("version", "1.2")],
        1.0,
        1.0,
        1.0,
        0.0,
        &[
            (1, 1.0),
            (5, 1.0),
            (10, 1.0),
            (25, 1.0),
            (50, 1.0),
            (75, 1.0),
            (90, 1.0),
            (95, 1.0),
            (99, 1.0),
        ],
        Vec::new(),
    )]);

    let metadata = ReportServerMetricsMetadata {
        endpoints_configured: vec!["localhost:8081".to_string()],
        endpoints_successful: vec!["localhost:8081".to_string()],
        descriptions: BTreeMap::from([
            (
                "cache_config_info".to_string(),
                "Cache configuration.".to_string(),
            ),
            (
                "num_requests_running".to_string(),
                "Number of running requests.".to_string(),
            ),
            (
                "prompt_tokens_total".to_string(),
                "Total prompt tokens.".to_string(),
            ),
            (
                "request_latency_seconds".to_string(),
                "Request latency in seconds.".to_string(),
            ),
        ]),
        metric_types: BTreeMap::from([
            ("cache_config_info".to_string(), "gauge".to_string()),
            ("num_requests_running".to_string(), "gauge".to_string()),
            ("prompt_tokens_total".to_string(), "counter".to_string()),
            (
                "request_latency_seconds".to_string(),
                "histogram".to_string(),
            ),
        ]),
        endpoint_info: BTreeMap::from([(
            EP.to_string(),
            ReportServerMetricsEndpointInfo {
                total_fetches: 60,
                first_fetch_ns: 1_000_000_000,
                last_fetch_ns: 61_000_000_000,
                avg_fetch_latency_ms: 2.5,
                unique_updates: 50,
                first_update_ns: 1_000_000_000,
                last_update_ns: 60_000_000_000,
                duration_seconds: 59.0,
                avg_update_interval_ms: 1180.0,
                median_update_interval_ms: None,
            },
        )]),
        profiling: Some(ReportServerMetricsPhaseRange {
            start_ns: 1_000_000_000,
            end_ns: 61_000_000_000,
        }),
        warmup: None,
    };

    NativeReport {
        schema_version: NATIVE_REPORT_SCHEMA_VERSION,
        aiperf_version: "0.0.0".to_string(),
        run: Default::default(),
        summary: ReportSummary {
            server_metrics: Some(metadata),
            ..ReportSummary::default()
        },
        metrics: BTreeMap::new(),
        pooled_spec_decode_acceptance_histogram: None,
        profile_metric_coverage: Vec::new(),
        phase_records: None,
        skipped_context_overflow_count: 0,
        warmup_metrics: None,
        server_metrics: BTreeMap::from([
            ("cache_config_info".to_string(), info),
            ("num_requests_running".to_string(), gauge),
            ("prompt_tokens_total".to_string(), counter),
            ("request_latency_seconds".to_string(), histogram),
        ]),
        warmup_server_metrics: BTreeMap::new(),
        media_metrics: BTreeMap::new(),
        media_counters: None,
        accuracy: None,
        accuracy_records: Vec::new(),
        accuracy_export_records: None,
        evaluator: None,
        errors: Vec::new(),
        diagnostics: Vec::new(),
        steady_state: None,
        streaming: None,
        branch_stats: None,
        reference_metric_filters: None,
        agentx_effective_latency: None,
        agentx_warmup_effective_latency: None,
    }
}

fn full_policy() -> ServerMetricsExportConfig {
    ServerMetricsExportConfig {
        json: true,
        csv: true,
        stem: None,
        // `None` exercises the report-version fallback pinned by the fixture.
        aiperf_version: None,
        benchmark_id: Some("bench-123".to_string()),
        concurrency: Some("4".to_string()),
        request_rate: None,
        input_config: aiperf_core::model::report::export_config::ProjectedConfigView::new(
            json!({"model": "llama", "concurrency": 4}),
            Vec::new(),
            aiperf_core::model::report::export_config::PROJECTED_CONFIG_LIMITS,
        )
        .unwrap(),
        // Producer-only provenance; this policy is built by hand, so it must
        // name the models explicitly rather than inherit a default.
        model_names: vec!["llama".to_string()],
    }
}

fn scrape(
    endpoint_url: &str,
    timestamp_ns: i64,
    phase: Phase,
    metric_type: PrometheusMetricType,
) -> ServerMetricsRecord {
    ServerMetricsRecord {
        endpoint_url: endpoint_url.to_string(),
        timestamp_ns,
        endpoint_latency_ns: Some(10),
        request_sent_ns: Some(timestamp_ns - 10),
        first_byte_ns: Some(timestamp_ns),
        is_duplicate: false,
        benchmark_phase: Some(phase),
        phase_index: None,
        profiling_index: None,
        phase_name: None,
        phase_kind: Some(phase),
        metrics: PrometheusTextParser::default().parse_classic(match metric_type {
            PrometheusMetricType::Gauge => "# TYPE test_metric gauge\ntest_metric 1\n",
            PrometheusMetricType::Counter => "# TYPE test_counter_total counter\ntest_counter_total 7\n",
            PrometheusMetricType::Histogram => "# TYPE test_histogram histogram\ntest_histogram_bucket{le=\"1.0\"} 4\ntest_histogram_bucket{le=\"+Inf\"} 4\ntest_histogram_sum 2\ntest_histogram_count 4\n",
            _ => panic!("test scrape must be admitted by the production parser"),
        }).unwrap(),
    }
}

fn ingest_phase(
    accumulator: &mut ServerMetricsAccumulator,
    phase: Phase,
    start: ServerMetricsRecord,
    end: ServerMetricsRecord,
) {
    accumulator.ingest_record(start.clone()).unwrap();
    accumulator.ingest_record(end.clone()).unwrap();
    let endpoint = start.endpoint_url.clone();
    accumulator
        .set_phase_boundary(ServerMetricsPhaseBoundary {
            phase,
            start_ns: start.timestamp_ns,
            end_ns: end.timestamp_ns,
            start_records: BTreeMap::from([(endpoint.clone(), start)]),
            end_records: BTreeMap::from([(endpoint, end)]),
        })
        .unwrap();
}

fn accumulated_report(
    accumulator: &ServerMetricsAccumulator,
    configured_urls: &[String],
) -> NativeReport {
    let profiling = accumulator.summarize_profiling(None, 3_000, None);
    let warmup = accumulator.summarize_phase(Phase::Warmup, None);
    let metadata = accumulator
        .report_metadata(
            configured_urls,
            &profiling,
            warmup.boundary().is_some().then_some(&warmup),
        )
        .unwrap();
    NativeReport::from_outcome(
        &AccumulatorSummary::new(),
        &RunOutcome {
            summary: ReportSummary {
                server_metrics: Some(metadata),
                ..ReportSummary::default()
            },
            server_metrics: profiling.sidecar_metrics().clone(),
            warmup_server_metrics: warmup.sidecar_metrics().clone(),
            ..RunOutcome::default()
        },
    )
}

fn production_json_export(report: &NativeReport) -> (Value, String, Vec<String>) {
    let cfg = ExportConfig {
        server_metrics: full_policy(),
        ..ExportConfig::default()
    };
    let announced = ServerMetricsExporter
        .announced_files(report, &cfg)
        .into_iter()
        .map(|file| file.file_name)
        .collect();
    let directory = tempfile::tempdir().unwrap();
    ServerMetricsExporter
        .export(report, directory.path(), &cfg)
        .unwrap();
    let content = std::fs::read_to_string(directory.path().join(JSON_FILE)).unwrap();
    let csv = std::fs::read_to_string(directory.path().join(CSV_FILE)).unwrap();
    (serde_json::from_str(&content).unwrap(), csv, announced)
}

fn endpoint_info_keys(payload: &Value) -> Vec<&str> {
    payload["summary"]["endpoint_info"]
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect()
}

#[test]
fn json_matches_python_exporter_bytes() {
    let report = synthetic_report();
    let meta = report.summary.server_metrics.as_ref().unwrap();
    let produced = build_json(&report, meta, &full_policy()).unwrap();

    // The two summary datetimes render in the process-local zone; the golden was
    // generated with TZ=UTC. Substitute the sink's own render so the byte pin is
    // timezone-portable while pinning field order, numbers, and presence.
    let start = python_isoformat_from_ns(1_000_000_000).unwrap();
    let end = python_isoformat_from_ns(61_000_000_000).unwrap();
    let expected = include_str!("../../../tests/export/golden/server_metrics_export.json")
        .trim_end()
        .replace("1970-01-01T00:00:01", &start)
        .replace("1970-01-01T00:01:01", &end);

    assert_eq!(produced, expected);
}

#[test]
fn csv_matches_python_exporter_bytes() {
    let report = synthetic_report();
    let produced = build_csv(&report, &full_policy()).unwrap();
    // The CSV carries no timezone-dependent field, so it is pinned exactly.
    let expected = include_str!("../../../tests/export/golden/server_metrics_export.csv");
    assert_eq!(produced, expected);
}

#[test]
fn non_finite_stats_stay_in_the_csv_cell_and_the_json_key() {
    // The oracle's CSV never applies `scrub_non_finite`, so a present
    // non-finite stat keeps its four-decimal cell as the literal `nan`/`inf`;
    // its JSON scrubs the same value to `null` after `exclude_none`, which
    // retains the key. Neither may be dropped or blanked.
    let mut report = synthetic_report();
    let gauge = report
        .server_metrics
        .get_mut("num_requests_running")
        .unwrap();
    let ReportStats::Distribution(stats) = &mut gauge.series[0].stats else {
        panic!("num_requests_running is a gauge distribution");
    };
    stats.avg = Some(ReportValue::NonFinite(f64::NAN));
    stats.max = Some(ReportValue::NonFinite(f64::INFINITY));

    let meta = report.summary.server_metrics.as_ref().unwrap();
    let json: serde_json::Value =
        serde_json::from_str(&build_json(&report, meta, &full_policy()).unwrap()).unwrap();
    let projected = &json["metrics"]["num_requests_running"]["series"][0]["stats"];
    assert_eq!(projected.get("avg"), Some(&serde_json::Value::Null));
    assert_eq!(projected.get("max"), Some(&serde_json::Value::Null));
    assert_eq!(projected["min"], 1.0);
    assert_eq!(projected["std"], 1.2);

    let csv = build_csv(&report, &full_policy()).unwrap();
    let gauge_row = csv
        .lines()
        .find(|line| line.contains(",gauge,num_requests_running,"))
        .expect("the gauge row is still emitted");
    let cells: Vec<&str> = gauge_row.trim_end_matches('\r').split(',').collect();
    // Endpoint, Type, Metric, Unit, then avg..p99.
    assert_eq!(cells[4], "nan", "avg: {gauge_row}");
    assert_eq!(cells[5], "1.0000", "min: {gauge_row}");
    assert_eq!(cells[6], "inf", "max: {gauge_row}");
    assert_eq!(cells[7], "1.2000", "std: {gauge_row}");
}

#[test]
fn optional_counter_total_and_histogram_sum_honor_absence_without_losing_nonfinite_keys() {
    let mut report = synthetic_report();
    let ReportStats::Counter(counter) = &mut report
        .server_metrics
        .get_mut("prompt_tokens_total")
        .unwrap()
        .series[0]
        .stats
    else {
        panic!("prompt_tokens_total is a counter");
    };
    counter.total = ReportValue::Absent;
    let ReportStats::Histogram(histogram) = &mut report
        .server_metrics
        .get_mut("request_latency_seconds")
        .unwrap()
        .series[0]
        .stats
    else {
        panic!("request_latency_seconds is a histogram");
    };
    histogram.sum = ReportValue::Absent;

    let meta = report.summary.server_metrics.as_ref().unwrap();
    let json: serde_json::Value =
        serde_json::from_str(&build_json(&report, meta, &full_policy()).unwrap()).unwrap();
    let counter_stats = &json["metrics"]["prompt_tokens_total"]["series"][0]["stats"];
    let histogram_stats = &json["metrics"]["request_latency_seconds"]["series"][0]["stats"];
    assert!(counter_stats.get("total").is_none());
    assert!(histogram_stats.get("sum").is_none());
    let csv = build_csv(&report, &full_policy()).unwrap();
    let counter_row = csv
        .lines()
        .find(|line| line.contains(",counter,prompt_tokens_total,"))
        .unwrap();
    let histogram_row = csv
        .lines()
        .find(|line| line.contains(",histogram,request_latency_seconds,"))
        .unwrap();
    assert_eq!(
        counter_row.trim_end_matches('\r').split(',').nth(4),
        Some("")
    );
    assert_eq!(
        histogram_row.trim_end_matches('\r').split(',').nth(6),
        Some("")
    );

    let ReportStats::Counter(counter) = &mut report
        .server_metrics
        .get_mut("prompt_tokens_total")
        .unwrap()
        .series[0]
        .stats
    else {
        panic!("unexpected test case");
    };
    counter.total = ReportValue::NonFinite(f64::NAN);
    let ReportStats::Histogram(histogram) = &mut report
        .server_metrics
        .get_mut("request_latency_seconds")
        .unwrap()
        .series[0]
        .stats
    else {
        panic!("unexpected test case");
    };
    histogram.sum = ReportValue::NonFinite(f64::INFINITY);

    let json: serde_json::Value =
        serde_json::from_str(&build_json(&report, meta, &full_policy()).unwrap()).unwrap();
    let counter_stats = &json["metrics"]["prompt_tokens_total"]["series"][0]["stats"];
    let histogram_stats = &json["metrics"]["request_latency_seconds"]["series"][0]["stats"];
    assert_eq!(counter_stats.get("total"), Some(&serde_json::Value::Null));
    assert_eq!(histogram_stats.get("sum"), Some(&serde_json::Value::Null));
    let csv = build_csv(&report, &full_policy()).unwrap();
    let counter_row = csv
        .lines()
        .find(|line| line.contains(",counter,prompt_tokens_total,"))
        .unwrap();
    let histogram_row = csv
        .lines()
        .find(|line| line.contains(",histogram,request_latency_seconds,"))
        .unwrap();
    assert_eq!(
        counter_row.trim_end_matches('\r').split(',').nth(4),
        Some("nan")
    );
    assert_eq!(
        histogram_row.trim_end_matches('\r').split(',').nth(6),
        Some("inf")
    );
}

#[test]
fn export_writes_both_files_and_gates_on_policy() {
    let report = synthetic_report();
    let base = std::env::temp_dir().join(format!(
        "aiperf_sm_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&base).unwrap();

    let mut cfg = ExportConfig {
        server_metrics: full_policy(),
        ..ExportConfig::default()
    };
    ServerMetricsExporter.export(&report, &base, &cfg).unwrap();
    assert!(base.join("server_metrics_export.json").exists());
    assert!(base.join("server_metrics_export.csv").exists());
    let json_bytes = std::fs::read_to_string(base.join("server_metrics_export.json")).unwrap();
    assert_eq!(
        json_bytes,
        build_json(
            &report,
            report.summary.server_metrics.as_ref().unwrap(),
            &cfg.server_metrics
        )
        .unwrap()
    );

    // Gating: JSON only.
    let json_only = base.join("json_only");
    std::fs::create_dir_all(&json_only).unwrap();
    cfg.server_metrics = ServerMetricsExportConfig {
        json: true,
        csv: false,
        ..full_policy()
    };
    ServerMetricsExporter
        .export(&report, &json_only, &cfg)
        .unwrap();
    assert!(json_only.join("server_metrics_export.json").exists());
    assert!(!json_only.join("server_metrics_export.csv").exists());

    std::fs::remove_dir_all(&base).ok();
    std::fs::remove_dir_all(&json_only).ok();
}

#[test]
fn export_renames_both_files_under_a_custom_stem() {
    let report = synthetic_report();
    let base = std::env::temp_dir().join(format!(
        "aiperf_sm_stem_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&base).unwrap();

    let cfg = ExportConfig {
        server_metrics: ServerMetricsExportConfig {
            stem: Some("bench".to_string()),
            ..full_policy()
        },
        ..ExportConfig::default()
    };
    ServerMetricsExporter.export(&report, &base, &cfg).unwrap();
    assert!(base.join("bench_server_metrics.json").exists());
    assert!(base.join("bench_server_metrics.csv").exists());
    assert!(!base.join("server_metrics_export.json").exists());

    std::fs::remove_dir_all(&base).ok();
}

#[test]
fn export_rejects_a_path_traversal_stem() {
    let report = synthetic_report();
    let cfg = ExportConfig {
        server_metrics: ServerMetricsExportConfig {
            stem: Some("../evil".to_string()),
            ..full_policy()
        },
        ..ExportConfig::default()
    };
    assert!(
        ServerMetricsExporter
            .export(&report, std::env::temp_dir().as_path(), &cfg)
            .is_err()
    );
}

#[test]
fn mixed_production_export_prefers_profiling_endpoint_info() {
    const PROFILING: &str = "http://profiling:8081/metrics";
    const WARMUP_ONLY: &str = "http://warmup-only:8081/metrics";
    let mut accumulator = ServerMetricsAccumulator::new();
    ingest_phase(
        &mut accumulator,
        Phase::Warmup,
        scrape(WARMUP_ONLY, 100, Phase::Warmup, PrometheusMetricType::Gauge),
        scrape(WARMUP_ONLY, 200, Phase::Warmup, PrometheusMetricType::Gauge),
    );
    ingest_phase(
        &mut accumulator,
        Phase::Profiling,
        scrape(
            PROFILING,
            1_000,
            Phase::Profiling,
            PrometheusMetricType::Gauge,
        ),
        scrape(
            PROFILING,
            2_000,
            Phase::Profiling,
            PrometheusMetricType::Gauge,
        ),
    );
    let configured = vec![PROFILING.to_string(), WARMUP_ONLY.to_string()];
    let report = accumulated_report(&accumulator, &configured);
    let metadata = report.summary.server_metrics.as_ref().unwrap();
    assert_eq!(
        metadata
            .endpoint_info
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        [PROFILING]
    );
    assert!(report.server_metrics().values().all(|entry| {
        entry
            .series
            .iter()
            .all(|series| series.endpoint_url.as_deref() == Some(PROFILING))
    }));

    let (payload, csv, announced) = production_json_export(&report);

    assert_eq!(announced, [CSV_FILE, JSON_FILE]);
    assert_eq!(endpoint_info_keys(&payload), [PROFILING]);
    assert_eq!(
        payload["summary"]["endpoints_successful"],
        json!([PROFILING, WARMUP_ONLY])
    );
    assert!(csv.contains(",gauge,test_metric,"));
    assert!(!csv.contains("warmup-only"));
    assert_eq!(
        payload["metrics"]["test_metric"]["series"][0]["endpoint_url"],
        PROFILING
    );
    assert_eq!(
        payload["warmup_metrics"]["test_metric"]["series"][0]["endpoint_url"],
        WARMUP_ONLY
    );
}

fn empty_profiling_boundary(
    accumulator: &mut ServerMetricsAccumulator,
    start_ns: i64,
    end_ns: i64,
) {
    accumulator
        .set_phase_boundary(ServerMetricsPhaseBoundary {
            phase: Phase::Profiling,
            start_ns,
            end_ns,
            start_records: BTreeMap::new(),
            end_records: BTreeMap::new(),
        })
        .unwrap();
}

fn warmup_history(accumulator: &mut ServerMetricsAccumulator) {
    ingest_phase(
        accumulator,
        Phase::Warmup,
        scrape(EP, 100, Phase::Warmup, PrometheusMetricType::Histogram),
        scrape(EP, 200, Phase::Warmup, PrometheusMetricType::Histogram),
    );
    for kind in [PrometheusMetricType::Gauge, PrometheusMetricType::Counter] {
        accumulator
            .ingest_record(scrape(EP, 150, Phase::Warmup, kind))
            .unwrap();
    }
}

fn assert_idle_fallback(accumulator: &mut ServerMetricsAccumulator) {
    warmup_history(accumulator);
    // Production collection registers the measured window even when both
    // profiling boundary fetches fail or return empty/unsupported exposition.
    empty_profiling_boundary(accumulator, 1_000, 2_000);
    assert!(
        accumulator
            .summarize_phase(Phase::Profiling, None)
            .sidecar_metrics()
            .is_empty()
    );
    let report = accumulated_report(
        accumulator,
        &[EP.to_string(), "http://unreachable/metrics".to_string()],
    );
    let (payload, csv, announced) = production_json_export(&report);
    assert_eq!(announced, [CSV_FILE, JSON_FILE]);
    assert_eq!(endpoint_info_keys(&payload), [EP]);
    assert_eq!(payload["summary"]["endpoints_successful"], json!([EP]));
    assert_eq!(payload["summary"]["endpoint_info"][EP]["total_fetches"], 4);
    // ai-dynamo/aiperf@62510dc2b: storage.py854-872 selects the last
    // pre-window histogram as both reference and final; export_stats.py757-781
    // emits count=0 plus zero bucket deltas. Scalar stats need an in-window sample.
    assert_eq!(payload["metrics"].as_object().unwrap().len(), 1);
    let histogram = &payload["metrics"]["test_histogram"]["series"][0];
    assert_eq!(histogram["stats"], json!({"count": 0}));
    assert_eq!(histogram["buckets"], json!({"1.0": 0, "+Inf": 0}));
    assert!(
        payload["warmup_metrics"]
            .as_object()
            .is_some_and(|metrics| !metrics.is_empty())
    );
    let row = csv
        .lines()
        .find(|line| line.contains(",histogram,test_histogram,"))
        .unwrap();
    assert_eq!(row.split(',').nth(4), Some("0"));
    assert!(!csv.contains(",gauge,test_metric,"));
    assert!(!csv.contains(",counter,test_counter,"));
}

#[test]
fn all_idle_production_export_recomputes_timestamp_fallback() {
    assert_idle_fallback(&mut ServerMetricsAccumulator::new());
}

#[cfg(feature = "server-metrics-storage")]
#[test]
fn all_idle_sqlite_export_recomputes_timestamp_fallback() {
    let directory = tempfile::tempdir().unwrap();
    let mut accumulator =
        ServerMetricsAccumulator::with_storage(20_000, directory.path(), 16_777_216, 4096);
    assert_idle_fallback(&mut accumulator);
}

#[test]
fn fallback_recomputes_metrics_across_phase_tags_and_extends_to_last_update() {
    let mut accumulator = ServerMetricsAccumulator::new();
    warmup_history(&mut accumulator);
    empty_profiling_boundary(&mut accumulator, 1_000, 2_000);
    // Not phase-attributed profiling data, but within its timestamp window.
    // The last update extends past end_ns; neither observation may be lost.
    for timestamp in [1_500, 2_500] {
        let mut record = scrape(EP, timestamp, Phase::Warmup, PrometheusMetricType::Gauge);
        for sample in &mut record.metrics.get_mut("test_metric").unwrap().samples {
            if let MetricSample::Scalar { value, .. } = sample {
                *value = timestamp as f64;
            }
        }
        accumulator.ingest_record(record).unwrap();
    }
    let report = accumulated_report(&accumulator, &[EP.to_string()]);
    let (payload, csv, _) = production_json_export(&report);
    assert_eq!(
        payload["metrics"]["test_metric"]["series"][0]["stats"]["avg"],
        2_000.0
    );
    assert!(csv.contains(",gauge,test_metric,"));
}

#[test]
fn scalar_only_idle_fallback_announces_and_writes_header_only_csv() {
    let mut accumulator = ServerMetricsAccumulator::new();
    ingest_phase(
        &mut accumulator,
        Phase::Warmup,
        scrape(EP, 100, Phase::Warmup, PrometheusMetricType::Gauge),
        scrape(EP, 200, Phase::Warmup, PrometheusMetricType::Gauge),
    );
    empty_profiling_boundary(&mut accumulator, 1_000, 2_000);
    let report = accumulated_report(&accumulator, &[EP.to_string()]);
    let (payload, csv, announced) = production_json_export(&report);
    assert_eq!(announced, [CSV_FILE, JSON_FILE]);
    assert_eq!(endpoint_info_keys(&payload), [EP]);
    assert_eq!(payload["metrics"], json!({}));
    assert!(
        csv.lines().all(|line| line.starts_with('#')),
        "scalar-only fallback must have metadata headers but no metric rows: {csv}"
    );
    assert!(csv.contains("# AIPerf Server Metrics Export (CSV)"));
}

fn assert_timestamp_fallback_timeslices(accumulator: &mut ServerMetricsAccumulator) {
    // Oracle export_stats.py217-255 includes the pre-window reference in the
    // cumulative time series and clips earlier slice boundaries to that point.
    for (timestamp, count) in [(0, 10.0), (1_500_000_000, 20.0), (2_500_000_000, 30.0)] {
        let mut record = scrape(EP, timestamp, Phase::Warmup, PrometheusMetricType::Counter);
        record.benchmark_phase = None;
        record.phase_kind = None;
        let parser = PrometheusTextParser::default();
        record.metrics = parser.parse_classic(&format!("# TYPE test_counter_total counter\ntest_counter_total {count}\n# TYPE test_histogram histogram\ntest_histogram_bucket{{le=\"+Inf\"}} {count}\ntest_histogram_sum {count}\ntest_histogram_count {count}\n")).unwrap();
        accumulator.ingest_record(record).unwrap();
    }
    empty_profiling_boundary(accumulator, 1_000_000_000, 3_000_000_000);
    let profiling = accumulator.summarize_profiling(Some(1_000_000_000), 3_000_000_000, None);
    let metadata = accumulator
        .report_metadata(&[EP.to_string()], &profiling, None)
        .unwrap();
    let report = NativeReport::from_outcome(
        &AccumulatorSummary::new(),
        &RunOutcome {
            summary: ReportSummary {
                server_metrics: Some(metadata),
                ..ReportSummary::default()
            },
            server_metrics: profiling.sidecar_metrics().clone(),
            ..RunOutcome::default()
        },
    );
    let (payload, csv, _) = production_json_export(&report);
    let counter = &payload["metrics"]["test_counter"]["series"][0];
    assert_eq!(counter["stats"]["total"], 20.0);
    assert_eq!(counter["stats"]["rate_avg"], 10.0);
    let slices = counter["timeslices"].as_array().unwrap();
    assert_eq!(slices.len(), 2);
    assert!(
        slices
            .iter()
            .all(|slice| slice["total"] == 10.0 && slice["rate"] == 10.0)
    );
    let histogram = &payload["metrics"]["test_histogram"]["series"][0];
    assert_eq!(histogram["stats"]["count"], 20);
    let slices = histogram["timeslices"].as_array().unwrap();
    assert_eq!(slices.len(), 2);
    assert!(
        slices
            .iter()
            .all(|slice| slice["count"] == 10 && slice["sum"] == 10.0)
    );
    assert!(csv.contains(",counter,test_counter,"));
    assert!(csv.contains(",histogram,test_histogram,"));
}

#[test]
fn timestamp_fallback_timeslices_include_pre_window_reference() {
    assert_timestamp_fallback_timeslices(&mut ServerMetricsAccumulator::new());
}

#[cfg(feature = "server-metrics-storage")]
#[test]
fn sqlite_timestamp_fallback_timeslices_include_unphased_pre_window_reference() {
    let directory = tempfile::tempdir().unwrap();
    let mut accumulator =
        ServerMetricsAccumulator::with_storage(20_000, directory.path(), 16_777_216, 4096);
    assert_timestamp_fallback_timeslices(&mut accumulator);
}

fn assert_duplicate_timestamp_fallback(accumulator: &mut ServerMetricsAccumulator) {
    // The pinned oracle stores every sample (storage.py150-184), while only
    // nonduplicates advance update metadata. Its pre-window reference is the
    // last sample, including an identical-body scrape (storage.py485-511).
    for (timestamp_ns, count, is_duplicate) in [
        (0, 5, false),
        (1_000_000_000, 5, true),
        (2_000_000_000, 5, true),
        (3_000_000_000, 15, false),
        (4_000_000_000, 15, true),
    ] {
        let mut record = scrape(EP, timestamp_ns, Phase::Warmup, PrometheusMetricType::Gauge);
        record.metrics = PrometheusTextParser::default()
            .parse_classic(&format!(
                "# TYPE duplicate_gauge gauge\nduplicate_gauge {count}\n\
             # TYPE duplicate_counter_total counter\nduplicate_counter_total {count}\n\
             # TYPE duplicate_histogram histogram\n\
             duplicate_histogram_bucket{{le=\"+Inf\"}} {count}\n\
             duplicate_histogram_sum {count}\nduplicate_histogram_count {count}\n"
            ))
            .unwrap();
        record.is_duplicate = is_duplicate;
        accumulator.ingest_record(record).unwrap();
    }
    empty_profiling_boundary(accumulator, 1_500_000_000, 3_500_000_000);
    let report = accumulated_report(accumulator, &[EP.to_owned()]);
    let (payload, csv, announced) = production_json_export(&report);
    assert_eq!(announced, [CSV_FILE, JSON_FILE]);
    let info = &payload["summary"]["endpoint_info"][EP];
    assert_eq!(info["total_fetches"], 5);
    assert_eq!(info["unique_updates"], 2);
    assert_eq!(info["last_update_ns"], 3_000_000_000_i64);
    assert_eq!(info["last_fetch_ns"], 4_000_000_000_i64);
    let metrics = &payload["metrics"];
    assert_eq!(
        metrics["duplicate_gauge"]["series"][0]["stats"]["avg"],
        10.0
    );
    let counter = &metrics["duplicate_counter"]["series"][0]["stats"];
    assert_eq!(counter["total"], 10.0);
    assert_eq!(
        counter["rate"], 5.0,
        "reference must be the duplicate at 1s, not the unique update at 0s"
    );
    let histogram = &metrics["duplicate_histogram"]["series"][0]["stats"];
    assert_eq!(histogram["count"], 10);
    assert_eq!(histogram["count_rate"], 5.0);
    let row = csv
        .lines()
        .find(|line| line.contains(",counter,duplicate_counter,"))
        .unwrap();
    assert_eq!(row.split(',').nth(5).unwrap().parse::<f64>().unwrap(), 5.0);
}

#[test]
fn duplicate_timestamp_fallback_keeps_in_window_samples_and_latest_reference() {
    assert_duplicate_timestamp_fallback(&mut ServerMetricsAccumulator::new());
}

#[cfg(feature = "server-metrics-storage")]
#[test]
fn sqlite_duplicate_timestamp_fallback_keeps_in_window_samples_and_latest_reference() {
    let directory = tempfile::tempdir().unwrap();
    let mut accumulator =
        ServerMetricsAccumulator::with_storage(20_000, directory.path(), 16_777_216, 4096);
    assert_duplicate_timestamp_fallback(&mut accumulator);
}

#[test]
fn fallback_admission_rejects_degenerate_window_but_accepts_later_update() {
    for (last_update, admitted) in [(1_000, false), (1_001, true)] {
        let mut accumulator = ServerMetricsAccumulator::new();
        accumulator
            .ingest_record(scrape(
                EP,
                last_update,
                Phase::Warmup,
                PrometheusMetricType::Gauge,
            ))
            .unwrap();
        empty_profiling_boundary(&mut accumulator, 1_000, 1_000);
        let report = accumulated_report(&accumulator, &[EP.to_string()]);
        let cfg = ExportConfig {
            server_metrics: full_policy(),
            ..ExportConfig::default()
        };
        let directory = tempfile::tempdir().unwrap();
        assert_eq!(
            ServerMetricsExporter.announced_files(&report, &cfg).len(),
            if admitted { 2 } else { 0 }
        );
        ServerMetricsExporter
            .export(&report, directory.path(), &cfg)
            .unwrap();
        assert_eq!(directory.path().join(JSON_FILE).exists(), admitted);
        assert_eq!(directory.path().join(CSV_FILE).exists(), admitted);
    }
}

#[test]
fn no_profiling_boundary_uses_post_warmup_or_zero_to_now_window() {
    let mut accumulator = ServerMetricsAccumulator::new();
    warmup_history(&mut accumulator);
    // Cancel between completed warmup and profiling START: never fold warmup
    // counters into profiling, but preserve the oracle's empty histogram.
    let summary = accumulator.summarize_profiling(None, 300, None);
    let boundary = summary.boundary().unwrap();
    assert_eq!((boundary.start_ns, boundary.end_ns), (200, 300));
    assert!(!summary.sidecar_metrics().contains_key("test_counter"));
    assert!(summary.sidecar_metrics().contains_key("test_histogram"));
    let (payload, _, _) =
        production_json_export(&accumulated_report(&accumulator, &[EP.to_string()]));
    assert_eq!(endpoint_info_keys(&payload), [EP]);

    let mut accumulator = ServerMetricsAccumulator::new();
    let mut record = scrape(EP, 100, Phase::Warmup, PrometheusMetricType::Gauge);
    record.benchmark_phase = None;
    accumulator.ingest_record(record).unwrap();
    let summary = accumulator.summarize_profiling(None, 200, None);
    let boundary = summary.boundary().unwrap();
    assert_eq!((boundary.start_ns, boundary.end_ns), (0, 200));
    assert!(summary.sidecar_metrics().contains_key("test_metric"));
    let report = accumulated_report(&ServerMetricsAccumulator::new(), &[EP.to_string()]);
    assert!(
        ServerMetricsExporter
            .announced_files(
                &report,
                &ExportConfig {
                    server_metrics: full_policy(),
                    ..ExportConfig::default()
                }
            )
            .is_empty()
    );
}

#[test]
fn empty_server_metrics_writes_nothing() {
    let mut report = synthetic_report();
    let metadata = report.summary.server_metrics.clone();
    // Missing metadata produces no artifacts.
    report.summary.server_metrics = None;
    let base = std::env::temp_dir().join(format!("aiperf_sm_empty_{}", std::process::id()));
    std::fs::create_dir_all(&base).unwrap();
    let cfg = ExportConfig {
        server_metrics: full_policy(),
        ..ExportConfig::default()
    };
    ServerMetricsExporter.export(&report, &base, &cfg).unwrap();
    assert!(!base.join("server_metrics_export.json").exists());
    assert!(!base.join("server_metrics_export.csv").exists());

    // Without profiling series or any fallback endpoint summary, collection
    // metadata alone still produces no artifact or announcement.
    let mut metadata = metadata.unwrap();
    metadata.endpoint_info.clear();
    report.summary.server_metrics = Some(metadata);
    report.server_metrics.clear();
    assert!(
        ServerMetricsExporter
            .announced_files(&report, &cfg)
            .is_empty()
    );
    ServerMetricsExporter.export(&report, &base, &cfg).unwrap();
    assert!(!base.join("server_metrics_export.json").exists());
    assert!(!base.join("server_metrics_export.csv").exists());
    std::fs::remove_dir_all(&base).ok();
}

#[test]
fn isoformat_omits_fraction_only_when_microseconds_zero() {
    use chrono::NaiveDate;
    let whole = NaiveDate::from_ymd_opt(1970, 1, 1)
        .unwrap()
        .and_hms_opt(0, 0, 1)
        .unwrap();
    assert_eq!(isoformat_naive(whole, 0), "1970-01-01T00:00:01");
    let fractional = NaiveDate::from_ymd_opt(2026, 7, 14)
        .unwrap()
        .and_hms_micro_opt(12, 34, 56, 789_012)
        .unwrap();
    assert_eq!(
        isoformat_naive(fractional, 789_012),
        "2026-07-14T12:34:56.789012"
    );
}

#[test]
fn normalize_endpoint_display_trims_scheme_and_metrics_suffix() {
    assert_eq!(normalize_endpoint_display(EP), "localhost:8081");
    assert_eq!(
        normalize_endpoint_display("https://host:9400/api/metrics"),
        "host:9400/api"
    );
    assert_eq!(
        normalize_endpoint_display("http://host:8000/custom"),
        "host:8000/custom"
    );
}

#[test]
fn empty_histogram_delta_carries_only_count_and_buckets() {
    let series = MetricSeries {
        labels: None,
        endpoint_url: Some(EP.to_string()),
        stats: ReportStats::Histogram(ReportHistogramStats {
            count: 0,
            sum: fin(0.0),
            avg: None,
            count_rate: Some(fin(0.0)),
            sum_rate: Some(fin(0.0)),
            percentiles: BTreeMap::new(),
            buckets: BTreeMap::from([("+Inf".to_string(), 0), ("0.5".to_string(), 0)]),
        }),
        timeslices: Vec::new(),
    };
    assert_eq!(
        build_json_series(&series),
        json!({
            "endpoint_url": EP,
            "stats": {"count": 0},
            "buckets": {"0.5": 0, "+Inf": 0},
        })
    );
    assert!(matches!(csv_stat(&series.stats, "sum"), StatCell::Absent));
}

#[test]
fn phase_server_metrics_preserves_authored_index_separate_from_profiling_ordinal() {
    let report = synthetic_report();
    let meta = report.summary.server_metrics.clone().unwrap();
    for (authored, profiling, kind) in [
        (0, None, "warmup"),
        (1, Some(0), "profiling"),
        (2, Some(1), "profiling"),
        (0, Some(0), "profiling"),
    ] {
        let header = PhaseExportHeader {
            phase_index: authored,
            profiling_index: profiling,
            phase_name: format!("phase-{authored}"),
            phase_kind: kind.into(),
            start_ns: Some(5),
            end_ns: Some(9),
            was_cancelled: false,
        };
        let content = phase_server_metrics_json(&header, report.server_metrics(), &meta, None);
        let parsed: Value = serde_json::from_str(&content).unwrap();
        assert_eq!(parsed["phase"]["phase_index"], authored);
        assert_eq!(
            parsed["phase"]["profiling_index"],
            serde_json::json!(profiling)
        );
        assert_eq!(parsed["data"]["phase_index"], authored);
    }
}

#[test]
fn phase_server_metrics_json_uses_the_oracle_phase_envelope() {
    let report = synthetic_report();
    let meta = report.summary.server_metrics.clone().unwrap();
    let header = PhaseExportHeader {
        phase_index: 0,
        profiling_index: None,
        phase_name: "warmup".to_string(),
        phase_kind: "warmup".to_string(),
        start_ns: Some(5),
        end_ns: Some(9),
        was_cancelled: false,
    };
    let content = phase_server_metrics_json(
        &header,
        report.server_metrics(),
        &meta,
        Some("abc123def456"),
    );
    assert!(content.ends_with("}\n"), "{content}");
    let parsed: serde_json::Value = serde_json::from_str(&content).unwrap();
    let keys = |value: &serde_json::Value| -> Vec<String> {
        value.as_object().unwrap().keys().cloned().collect()
    };
    assert_eq!(
        keys(&parsed),
        ["data", "phase", "schema_version", "warnings"]
    );
    assert_eq!(
        keys(&parsed["phase"]),
        [
            "end_ns",
            "phase_index",
            "phase_kind",
            "phase_name",
            "profiling_index",
            "start_ns",
            "was_cancelled"
        ]
    );
    assert_eq!(parsed["phase"]["profiling_index"], serde_json::Value::Null);
    // A warmup phase's data carries no `profiling_index` (exclude_none).
    assert_eq!(
        keys(&parsed["data"]),
        [
            "benchmark_id",
            "end_ns",
            "endpoint_summaries",
            "endpoints_configured",
            "endpoints_successful",
            "error_summary",
            "phase",
            "phase_index",
            "phase_kind",
            "phase_name",
            "phase_results",
            "start_ns"
        ]
    );
    let summaries = parsed["data"]["endpoint_summaries"].as_object().unwrap();
    assert_eq!(summaries.len(), 1);
    let (display, summary) = summaries.iter().next().unwrap();
    assert_eq!(
        display,
        &aiperf_core::model::report::export_sdk::helpers::normalize_endpoint_display(EP)
    );
    assert_eq!(keys(summary), ["endpoint_url", "info", "metrics"]);
    for metric in summary["metrics"].as_object().unwrap().values() {
        assert_eq!(keys(metric), ["description", "series", "type"]);
        for series in metric["series"].as_array().unwrap() {
            assert!(series.get("endpoint_url").is_none(), "{series}");
        }
    }
}

/// The JSON/CSV sink and the Parquet sink agree that a run with no
/// server-metrics data is an empty export, not a failure, and neither writes an
/// artifact. A genuine error (non-positive profiling window) still fails Parquet.
#[test]
fn json_and_parquet_sinks_agree_on_no_server_metrics_data() {
    use crate::export::parquet::ParquetExporter;
    use aiperf_core::model::metrics::AccumulatorSummary;

    let dir = tempfile::tempdir().unwrap();
    let summary = AccumulatorSummary::new();
    let report = NativeReport::new(&summary, None); // no server_metrics metadata
    let cfg = ExportConfig {
        server_metrics: full_policy(),
        parquet: aiperf_core::model::report::export_config::ParquetExportConfig {
            enabled: true,
            preserve_wire: false,
            stem: None,
        },
        ..ExportConfig::default()
    };

    ServerMetricsExporter
        .export(&report, dir.path(), &cfg)
        .unwrap();
    ParquetExporter.export(&report, dir.path(), &cfg).unwrap();
    assert_eq!(
        std::fs::read_dir(dir.path()).unwrap().count(),
        0,
        "neither sink may write an artifact when no server-metrics data exists"
    );

    // A genuine error still fails: a present but non-positive profiling window.
    let mut bad = NativeReport::new(&summary, None);
    bad.summary.server_metrics = Some(ReportServerMetricsMetadata {
        profiling: Some(ReportServerMetricsPhaseRange {
            start_ns: 5,
            end_ns: 5,
        }),
        ..ReportServerMetricsMetadata::default()
    });
    assert!(ParquetExporter.export(&bad, dir.path(), &cfg).is_err());
}

/// `summary.start_time` / `summary.end_time` must match CPython's
/// `datetime.fromtimestamp(ns / 1_000_000_000)` to the microsecond.
///
/// CPython divides the exact integer by 10^9 once (correctly rounded) and
/// splits the fraction half-to-even. `(ns as f64) / 1e9` rounds twice — the
/// integer conversion above 2^53, then the division — and lands one
/// microsecond away at epoch magnitudes, which is what real profiling windows
/// carry. The expected suffixes are CPython's own output for these inputs.
#[test]
fn local_time_matches_cpython_int_division_rounding() {
    for (ns, micros) in [
        (1_700_000_000_004_164_500_i64, ".004164"),
        (1_730_257_678_620_673_558, ".620674"),
        (1_758_264_056_588_578_648, ".588579"),
    ] {
        let formatted = python_isoformat_from_ns(ns).unwrap();
        assert!(
            formatted.ends_with(micros),
            "{ns} formatted as {formatted}, CPython prints {micros}"
        );
    }
    // The absent-window default is a whole second with no fraction (the local
    // zone supplies the clock fields, so only the fraction is asserted).
    assert!(!python_isoformat_from_ns(0).unwrap().contains('.'));
}

/// Oracle-derived: the `(seconds, microseconds)` pairs are CPython's
/// `math.modf(ns / 1_000_000_000)` split with half-to-even microsecond
/// rounding and negative-fraction normalisation. Negative epochs are real
/// signed timestamps. `floor()` before the fractional split is wrong near a
/// rounding boundary, and the `(ns as f64) / 1e9` fallback is wrong above
/// 2^53; both counterexamples below are CPython's own output. The expected
/// string is rendered through `Local` from the oracle split, so the test is
/// timezone-independent.
#[test]
fn python_isoformat_matches_cpython_for_signed_epochs() {
    use chrono::{Local, TimeZone};

    for (ns, seconds, micros) in [
        (
            -1_700_000_000_004_164_500_i64,
            -1_700_000_001_i64,
            995_836_u32,
        ),
        (-997_500, -1, 999_003),
        (-7_912_173_452_126_928_423, -7_912_173_453, 873_072),
        (-1_500_000_000, -2, 500_000),
        (i64::MIN, -9_223_372_037, 145_224),
        (1_700_000_000_004_164_500, 1_700_000_000, 4_164),
        (1_730_257_678_620_673_558, 1_730_257_678, 620_674),
        (1_758_264_056_588_578_648, 1_758_264_056, 588_579),
        (0, 0, 0),
    ] {
        let base = Local
            .timestamp_opt(seconds, micros * 1_000)
            .single()
            .unwrap()
            .format("%Y-%m-%dT%H:%M:%S")
            .to_string();
        let expected = if micros == 0 {
            base
        } else {
            format!("{base}.{micros:06}")
        };
        assert_eq!(
            python_isoformat_from_ns(ns).unwrap(),
            expected,
            "ns={ns} does not match CPython's fromtimestamp split"
        );
    }
}
