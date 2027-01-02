// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Golden byte-contract tests for the timeslice sink.
//!
//! Fixtures pin JSON field order, omission rules, and CSV formatting.

use std::collections::BTreeMap;

use super::*;
use aiperf_core::model::metrics::{AccumulatorSummary, NativeReport};
use aiperf_core::model::report::export_config::TimesliceExportConfig;
use aiperf_core::model::report::report_output::MetricEntry;
use aiperf_core::model::report::report_output::MetricSeries;
use aiperf_core::model::report::report_output::ReportCounterStats;
use aiperf_core::model::report::report_output::ReportDistributionStats;
use aiperf_core::model::report::report_output::ReportTimeslice;

fn dist(
    count: usize,
    avg: f64,
    min: f64,
    max: f64,
    std: Option<f64>,
    sum: Option<f64>,
    pcts: &[(&str, f64)],
) -> ReportStats {
    ReportStats::Distribution(ReportDistributionStats {
        count: Some(count),
        avg: Some(ReportValue::Finite(avg)),
        min: Some(ReportValue::Finite(min)),
        max: Some(ReportValue::Finite(max)),
        std: std.map(ReportValue::Finite),
        sum: sum.map(ReportValue::Finite),
        percentiles: pcts
            .iter()
            .map(|(key, value)| (key.to_string(), ReportValue::Finite(*value)))
            .collect(),
    })
}

/// The counter total rides as `avg` only in the compatibility shape.
fn counter(total: f64, rate: f64) -> ReportStats {
    ReportStats::Counter(ReportCounterStats {
        total: ReportValue::Finite(total),
        rate: Some(ReportValue::Finite(rate)),
        rate_avg: None,
        rate_min: None,
        rate_max: None,
        rate_std: None,
    })
}

fn slice(start_ns: i64, end_ns: i64, complete: bool, stats: ReportStats) -> ReportTimeslice {
    ReportTimeslice {
        start_ns,
        end_ns,
        complete,
        stats,
    }
}

fn entry(
    unit: &str,
    metric_type: &'static str,
    aggregate: ReportStats,
    timeslices: Vec<ReportTimeslice>,
) -> MetricEntry {
    MetricEntry {
        metric_type,
        unit: unit.to_string(),
        group: "default",
        higher_is_better: false,
        series: vec![MetricSeries {
            labels: None,
            endpoint_url: None,
            stats: aggregate,
            timeslices,
        }],
    }
}

fn two_slice_report() -> NativeReport {
    let mut metrics: BTreeMap<String, MetricEntry> = BTreeMap::new();

    metrics.insert(
        "output_sequence_length".to_string(),
        entry(
            "tokens",
            "distribution",
            dist(
                10,
                128.0,
                100.0,
                150.0,
                Some(12.0),
                Some(1280.0),
                &[("p50", 128.0)],
            ),
            vec![
                slice(
                    1000,
                    2000,
                    true,
                    dist(
                        10,
                        128.0,
                        100.0,
                        150.0,
                        Some(12.0),
                        Some(1280.0),
                        &[("p50", 128.0)],
                    ),
                ),
                slice(
                    2000,
                    3000,
                    false,
                    dist(
                        4,
                        130.0,
                        110.0,
                        140.0,
                        Some(8.0),
                        Some(520.0),
                        &[("p50", 130.0)],
                    ),
                ),
            ],
        ),
    );

    metrics.insert(
        "request_count".to_string(),
        entry(
            "requests",
            "counter",
            counter(14.0, 4.5),
            vec![
                slice(1000, 2000, true, counter(10.0, 5.0)),
                slice(2000, 3000, false, counter(4.0, 4.0)),
            ],
        ),
    );

    metrics.insert(
        "request_latency".to_string(),
        entry(
            "ms",
            "distribution",
            dist(14, 13.0, 8.0, 22.0, Some(3.0), Some(182.0), &[]),
            vec![
                slice(
                    1000,
                    2000,
                    true,
                    dist(
                        10,
                        12.5,
                        8.0,
                        20.0,
                        Some(3.25),
                        Some(125.0),
                        // Scrambled input validates numeric rather than lexical output order.
                        &[
                            ("p99", 20.0),
                            ("p1", 8.0),
                            ("p10", 11.0),
                            ("p5", 9.5),
                            ("p50", 12.0),
                        ],
                    ),
                ),
                slice(
                    2000,
                    3000,
                    false,
                    dist(4, 15.0, 9.0, 22.0, None, Some(60.0), &[("p50", 15.0)]),
                ),
            ],
        ),
    );

    metrics.insert(
        "credit_drop_latency".to_string(),
        entry(
            "ms",
            "distribution",
            dist(4, 1.0, 1.0, 2.0, None, Some(4.0), &[]),
            vec![
                slice(
                    1000,
                    2000,
                    true,
                    dist(3, 1.0, 1.0, 1.0, Some(0.0), Some(3.0), &[("p50", 1.0)]),
                ),
                slice(
                    2000,
                    3000,
                    false,
                    dist(1, 2.0, 2.0, 2.0, None, Some(2.0), &[]),
                ),
            ],
        ),
    );

    let mut report = NativeReport::new(&AccumulatorSummary::new(), None);
    report.metrics = metrics;
    report
}

const EXPECTED_JSON: &str = r#"{
  "timeslices": [
    {
      "start_ns": 1000,
      "end_ns": 2000,
      "output_sequence_length": {
        "unit": "tokens",
        "avg": 128.0,
        "p50": 128.0,
        "min": 100.0,
        "max": 150.0,
        "std": 12.0,
        "count": 10,
        "sum": 1280.0
      },
      "request_count": {
        "unit": "requests",
        "avg": 10.0
      },
      "request_latency": {
        "unit": "ms",
        "avg": 12.5,
        "p1": 8.0,
        "p5": 9.5,
        "p10": 11.0,
        "p50": 12.0,
        "p99": 20.0,
        "min": 8.0,
        "max": 20.0,
        "std": 3.25,
        "count": 10,
        "sum": 125.0
      }
    },
    {
      "start_ns": 2000,
      "end_ns": 3000,
      "is_complete": false,
      "output_sequence_length": {
        "unit": "tokens",
        "avg": 130.0,
        "p50": 130.0,
        "min": 110.0,
        "max": 140.0,
        "std": 8.0,
        "count": 4,
        "sum": 520.0
      },
      "request_count": {
        "unit": "requests",
        "avg": 4.0
      },
      "request_latency": {
        "unit": "ms",
        "avg": 15.0,
        "p50": 15.0,
        "min": 9.0,
        "max": 22.0,
        "count": 4,
        "sum": 60.0
      }
    }
  ]
}"#;

/// Exact CSV bytes with CRLF values and two-decimal floating statistics. `count` is intentionally
/// absent; INTERNAL `credit_drop_latency` is filtered.
fn expected_csv() -> String {
    let rows = [
        "Timeslice,Start_NS,End_NS,Metric,Unit,Stat,Value",
        "0,1000,2000,Output Sequence Length,tokens,avg,128.00",
        "0,1000,2000,Output Sequence Length,tokens,min,100.00",
        "0,1000,2000,Output Sequence Length,tokens,max,150.00",
        "0,1000,2000,Output Sequence Length,tokens,sum,1280.00",
        "0,1000,2000,Output Sequence Length,tokens,p50,128.00",
        "0,1000,2000,Output Sequence Length,tokens,std,12.00",
        "0,1000,2000,Request Count,requests,avg,10.00",
        "0,1000,2000,Request Latency,ms,avg,12.50",
        "0,1000,2000,Request Latency,ms,min,8.00",
        "0,1000,2000,Request Latency,ms,max,20.00",
        "0,1000,2000,Request Latency,ms,sum,125.00",
        "0,1000,2000,Request Latency,ms,p1,8.00",
        "0,1000,2000,Request Latency,ms,p5,9.50",
        "0,1000,2000,Request Latency,ms,p10,11.00",
        "0,1000,2000,Request Latency,ms,p50,12.00",
        "0,1000,2000,Request Latency,ms,p99,20.00",
        "0,1000,2000,Request Latency,ms,std,3.25",
        "1,2000,3000,Output Sequence Length,tokens,avg,130.00",
        "1,2000,3000,Output Sequence Length,tokens,min,110.00",
        "1,2000,3000,Output Sequence Length,tokens,max,140.00",
        "1,2000,3000,Output Sequence Length,tokens,sum,520.00",
        "1,2000,3000,Output Sequence Length,tokens,p50,130.00",
        "1,2000,3000,Output Sequence Length,tokens,std,8.00",
        "1,2000,3000,Request Count,requests,avg,4.00",
        "1,2000,3000,Request Latency,ms,avg,15.00",
        "1,2000,3000,Request Latency,ms,min,9.00",
        "1,2000,3000,Request Latency,ms,max,22.00",
        "1,2000,3000,Request Latency,ms,sum,60.00",
        "1,2000,3000,Request Latency,ms,p50,15.00",
    ];
    let mut out = String::new();
    for row in rows {
        out.push_str(row);
        out.push_str("\r\n");
    }
    out
}

fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("aiperf_ts_test_{}_{}", std::process::id(), name));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn registry_timeslice(json: bool, csv: bool, stem: Option<String>) -> TimesliceExportConfig {
    TimesliceExportConfig {
        json,
        csv,
        stem,
        input_config: Default::default(),
    }
}

fn config(json: bool, csv: bool) -> ExportConfig {
    ExportConfig {
        timeslice: registry_timeslice(json, csv, None),
        ..ExportConfig::default()
    }
}

#[test]
fn json_and_csv_match_python_golden() {
    let dir = scratch("golden");
    let report = two_slice_report();

    TimesliceExporter
        .export(&report, &dir, &config(true, true))
        .unwrap();

    let json = std::fs::read_to_string(dir.join("profile_export_aiperf_timeslices.json")).unwrap();
    assert_eq!(
        json, EXPECTED_JSON,
        "timeslice JSON must match Python bytes"
    );

    let csv = std::fs::read_to_string(dir.join("profile_export_aiperf_timeslices.csv")).unwrap();
    assert_eq!(csv, expected_csv(), "timeslice CSV must match Python bytes");

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn json_only_gating_skips_csv() {
    let dir = scratch("json_only");
    TimesliceExporter
        .export(&two_slice_report(), &dir, &config(true, false))
        .unwrap();

    assert!(dir.join("profile_export_aiperf_timeslices.json").exists());
    assert!(!dir.join("profile_export_aiperf_timeslices.csv").exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn custom_stem_names_both_files() {
    let dir = scratch("stem");
    let cfg = ExportConfig {
        timeslice: registry_timeslice(true, true, Some("run_0001".to_string())),
        ..ExportConfig::default()
    };
    TimesliceExporter
        .export(&two_slice_report(), &dir, &cfg)
        .unwrap();

    assert!(dir.join("run_0001_timeslices.json").exists());
    assert!(dir.join("run_0001_timeslices.csv").exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn no_timeslices_writes_nothing() {
    let dir = scratch("empty");
    let mut report = NativeReport::new(&AccumulatorSummary::new(), None);
    let mut metrics = BTreeMap::new();
    metrics.insert(
        "request_count".to_string(),
        entry("requests", "counter", counter(1.0, 1.0), Vec::new()),
    );
    report.metrics = metrics;

    TimesliceExporter
        .export(&report, &dir, &config(true, true))
        .unwrap();

    assert!(!dir.join("profile_export_aiperf_timeslices.json").exists());
    assert!(!dir.join("profile_export_aiperf_timeslices.csv").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn partial_only_slice_emits_is_complete_false() {
    let dir = scratch("partial");
    let mut report = NativeReport::new(&AccumulatorSummary::new(), None);
    let mut metrics = BTreeMap::new();
    metrics.insert(
        "request_count".to_string(),
        entry(
            "requests",
            "counter",
            counter(4.0, 4.0),
            vec![slice(5000, 6000, false, counter(4.0, 4.0))],
        ),
    );
    report.metrics = metrics;

    TimesliceExporter
        .export(&report, &dir, &config(true, false))
        .unwrap();

    let json = std::fs::read_to_string(dir.join("profile_export_aiperf_timeslices.json")).unwrap();
    let expected = "{\n  \"timeslices\": [\n    {\n      \"start_ns\": 5000,\n      \"end_ns\": 6000,\n      \"is_complete\": false,\n      \"request_count\": {\n        \"unit\": \"requests\",\n        \"avg\": 4.0\n      }\n    }\n  ]\n}";
    assert_eq!(json, expected);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn frontend_input_config_is_wrapped_after_timeslices() {
    let dir = scratch("input_config");
    let cfg = ExportConfig {
        timeslice: TimesliceExportConfig {
            input_config: aiperf_core::model::report::export_config::ProjectedConfigView::new(
                serde_json::json!({"endpoint": {"model_names": ["m"]}}),
                Vec::new(),
                aiperf_core::model::report::export_config::PROJECTED_CONFIG_LIMITS,
            )
            .unwrap(),
            ..registry_timeslice(true, true, None)
        },
        ..ExportConfig::default()
    };
    TimesliceExporter
        .export(&two_slice_report(), &dir, &cfg)
        .unwrap();

    let json = std::fs::read_to_string(dir.join("profile_export_aiperf_timeslices.json")).unwrap();
    assert!(
        json.ends_with("  ],\n  \"input_config\": {\n    \"endpoint\": {\n      \"model_names\": [\n        \"m\"\n      ]\n    }\n  }\n}"),
        "input_config must be wrapped after the timeslices array:\n{json}"
    );
    let csv = std::fs::read_to_string(dir.join("profile_export_aiperf_timeslices.csv")).unwrap();
    assert!(!csv.contains("input_config"));

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn disabled_config_is_not_enabled() {
    assert!(!TimesliceExporter.enabled(&ExportConfig::default()));
    assert!(TimesliceExporter.enabled(&config(true, false)));
    assert!(TimesliceExporter.enabled(&config(false, true)));
}

#[test]
fn required_absent_counter_slot_is_json_null_without_a_csv_row() {
    let counter = |total| {
        ReportStats::Counter(ReportCounterStats {
            total,
            rate: None,
            rate_avg: None,
            rate_min: None,
            rate_max: None,
            rate_std: None,
        })
    };
    let metric = |stats| SliceMetric {
        tag: "request_count".to_owned(),
        header: "Request Count".to_owned(),
        unit: "requests".to_owned(),
        stats,
    };
    let slice = |metric| SliceGroup {
        start_ns: 1,
        end_ns: 2,
        complete: true,
        metrics: vec![metric],
    };

    let absent = metric(lower_stats(&counter(ReportValue::Absent), true, false));
    let absent_json = metric_json(&absent);
    assert_eq!(absent_json.get("avg"), Some(&Value::Null));
    assert!(absent_json.get("min").is_none());
    assert_eq!(
        render_csv(&[slice(absent)]).unwrap(),
        "Timeslice,Start_NS,End_NS,Metric,Unit,Stat,Value\r\n"
    );

    let non_finite = metric(lower_stats(
        &counter(ReportValue::NonFinite(f64::INFINITY)),
        true,
        false,
    ));
    assert_eq!(metric_json(&non_finite).get("avg"), Some(&Value::Null));
    assert!(
        render_csv(&[slice(non_finite)])
            .unwrap()
            .contains(",avg,\r\n")
    );
}

/// Matches Python's floating-point `_format_number` arm for finite values.
#[test]
fn csv_number_formatting_by_slice_state() {
    for (value, expected) in [
        (128.0, "128.00"),
        (0.0, "0.00"),
        (-4.0, "-4.00"),
        (12.5, "12.50"),
        (3.25, "3.25"),
        (9.5, "9.50"),
    ] {
        assert_eq!(
            format_csv_number(SliceValue::Finite(value)),
            expected,
            "finite {value} must keep two decimals"
        );
    }
    // A present non-finite stat keeps its row but renders an empty value cell.
    assert_eq!(format_csv_number(SliceValue::NonFinite), "");
    assert_eq!(format_csv_number(SliceValue::RequiredAbsent), "");
    assert_eq!(format_csv_number(SliceValue::Absent), "");
}

/// A mixed success/failure window leaves the adjusted tail uncomputed. The
/// oracle omits only `std`; its other present non-finite statistics remain JSON
/// nulls and CSV rows. The captured oracle fixture is live input to this test,
/// not just provenance for a hand-written expectation.
#[test]
fn adjusted_nonfinite_std_is_absent_from_json_and_csv() {
    let oracle: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/metrics/fixtures/timeslice_oracle_contract.json"
    ))
    .unwrap();
    let oracle_json: serde_json::Value =
        serde_json::from_str(oracle["artifact_json"].as_str().unwrap()).unwrap();
    let oracle_metric = &oracle_json["timeslices"][1]["adj_request_latency"];
    assert_eq!(oracle_metric["count"], 2);
    assert_eq!(oracle_metric["min"], 90.0);
    assert!(oracle_metric["avg"].is_null());
    assert!(oracle_metric.get("std").is_none());
    let oracle_csv = oracle["artifact_csv"].as_str().unwrap();
    assert!(!oracle_csv.lines().any(|row| {
        row.starts_with("1,3000000000,4000000000,Request Latency (error-adjusted),ms,std,")
    }));

    // Successful responses and at least one failure share this window.
    // Native's adjusted accumulator represents the unavailable tail as non-finite.
    let mut percentiles = BTreeMap::new();
    percentiles.insert("p50".to_owned(), ReportValue::Finite(90.0));
    percentiles.insert("p99".to_owned(), ReportValue::NonFinite(f64::NAN));
    let stats = ReportStats::Distribution(ReportDistributionStats {
        count: Some(2),
        avg: Some(ReportValue::NonFinite(f64::NAN)),
        min: Some(ReportValue::Finite(90.0)),
        max: Some(ReportValue::NonFinite(f64::NAN)),
        std: Some(ReportValue::NonFinite(f64::NAN)),
        sum: Some(ReportValue::NonFinite(f64::NAN)),
        percentiles,
    });
    let mut report = NativeReport::new(&AccumulatorSummary::new(), None);
    report.metrics.insert(
        "adj_request_latency".to_string(),
        entry(
            "ms",
            "distribution",
            stats.clone(),
            vec![slice(3000, 4000, true, stats.clone())],
        ),
    );
    // Negative control: a custom name with a non-adjusted parent must retain
    // its present non-finite std instead of inheriting the latency exception.
    let custom_stats = ReportStats::Distribution(ReportDistributionStats {
        count: None,
        avg: Some(ReportValue::Finite(1.0)),
        min: None,
        max: None,
        std: Some(ReportValue::NonFinite(f64::NAN)),
        sum: None,
        percentiles: BTreeMap::new(),
    });
    report.metrics.insert(
        "adj_request_count".to_string(),
        entry(
            "requests",
            "distribution",
            custom_stats.clone(),
            vec![slice(3000, 4000, true, custom_stats)],
        ),
    );

    let dir = scratch("adjusted_nonfinite_std");
    TimesliceExporter
        .export(&report, &dir, &config(true, true))
        .unwrap();

    let json = std::fs::read_to_string(dir.join("profile_export_aiperf_timeslices.json")).unwrap();
    let value: serde_json::Value = serde_json::from_str(&json).unwrap();
    let metric = &value["timeslices"][0]["adj_request_latency"];
    assert!(metric.get("std").is_none(), "std must be absent: {json}");
    for key in ["avg", "max", "sum", "p99"] {
        assert!(
            metric.get(key).is_some_and(serde_json::Value::is_null),
            "{key} must remain present as null: {json}"
        );
    }
    assert!(metric.get("p1").is_none());
    assert_eq!(metric["min"], 90.0);
    assert_eq!(metric["p50"], 90.0);
    assert_eq!(metric["count"], 2);
    let custom = &value["timeslices"][0]["adj_request_count"];
    assert_eq!(custom["avg"], 1.0);
    assert!(
        custom.get("std").is_some_and(serde_json::Value::is_null),
        "custom adj_ metric must retain non-finite std: {json}"
    );

    let csv = std::fs::read_to_string(dir.join("profile_export_aiperf_timeslices.csv")).unwrap();
    let rows: Vec<&str> = csv.lines().collect();
    assert_eq!(
        rows,
        [
            "Timeslice,Start_NS,End_NS,Metric,Unit,Stat,Value",
            "0,3000,4000,adj_request_count,requests,avg,1.00",
            "0,3000,4000,adj_request_count,requests,std,",
            "0,3000,4000,Request Latency (error-adjusted),ms,avg,",
            "0,3000,4000,Request Latency (error-adjusted),ms,min,90.00",
            "0,3000,4000,Request Latency (error-adjusted),ms,max,",
            "0,3000,4000,Request Latency (error-adjusted),ms,sum,",
            "0,3000,4000,Request Latency (error-adjusted),ms,p50,90.00",
            "0,3000,4000,Request Latency (error-adjusted),ms,p99,",
        ],
        "CSV: {csv}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn developer_visibility_filters_every_timeslice_like_python() {
    let mut report = two_slice_report();
    let hidden = |tag: &str| {
        (
            tag.to_string(),
            entry(
                "ms",
                "distribution",
                dist(10, 4.0, 1.0, 9.0, Some(1.0), Some(40.0), &[("p50", 4.0)]),
                vec![slice(
                    1000,
                    2000,
                    true,
                    dist(10, 4.0, 1.0, 9.0, Some(1.0), Some(40.0), &[("p50", 4.0)]),
                )],
            ),
        )
    };
    report.metrics.extend([
        hidden("replay_send_schedule_offset"),
        hidden("stream_setup_latency"),
    ]);
    // The run's visibility alone must hide them.
    let mut cfg = config(true, true);

    let render = |cfg: &ExportConfig, name: &str| {
        let dir = scratch(name);
        TimesliceExporter.export(&report, &dir, cfg).unwrap();
        let json =
            std::fs::read_to_string(dir.join("profile_export_aiperf_timeslices.json")).unwrap();
        let csv =
            std::fs::read_to_string(dir.join("profile_export_aiperf_timeslices.csv")).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        (json, csv)
    };

    let (json, csv) = render(&cfg, "visibility_default");
    assert_eq!(
        json, EXPECTED_JSON,
        "default visibility must keep the Python bytes"
    );
    assert_eq!(csv, expected_csv());

    cfg.visibility = MetricVisibility {
        dev_mode: true,
        show_internal_metrics: true,
        show_experimental_metrics: false,
    };
    let (json, csv) = render(&cfg, "visibility_internal");
    assert!(json.contains("\"replay_send_schedule_offset\""), "{json}");
    assert!(!json.contains("stream_setup_latency"), "{json}");
    // The CSV carries the catalog display headers, not the tags.
    assert!(csv.contains(",Replay Send Schedule Offset,ms,"), "{csv}");
    assert!(!csv.contains("Stream Setup Latency"), "{csv}");
}

/// INTERNAL metrics reclassified SUMMARY_VISIBLE are EXCLUDED from
/// the default timeslice render: the oracle derives these
/// run-scoped latencies only for the overall summary, never per slice.
/// SUMMARY_VISIBLE admits them to the summary JSON/CSV and console only.
/// Developer visibility still admits them here.
#[test]
fn summary_visible_internal_metrics_are_excluded_from_timeslices_by_default() {
    let mut report = two_slice_report();
    report.metrics.insert(
        "credit_to_start_latency".to_string(),
        entry(
            "ms",
            "distribution",
            dist(10, 4.0, 1.0, 9.0, Some(1.0), Some(40.0), &[("p50", 4.0)]),
            vec![slice(
                1000,
                2000,
                true,
                dist(10, 4.0, 1.0, 9.0, Some(1.0), Some(40.0), &[("p50", 4.0)]),
            )],
        ),
    );
    let dir = scratch("summary_visible_default");
    TimesliceExporter
        .export(&report, &dir, &config(true, true))
        .unwrap();
    let json = std::fs::read_to_string(dir.join("profile_export_aiperf_timeslices.json")).unwrap();
    let csv = std::fs::read_to_string(dir.join("profile_export_aiperf_timeslices.csv")).unwrap();
    assert!(!json.contains("\"credit_to_start_latency\""), "{json}");
    assert!(!csv.contains("Credit-to-Start Latency"), "{csv}");
    std::fs::remove_dir_all(&dir).unwrap();

    // Developer visibility admits them: a native debug affordance the oracle
    // lacks even under its dev flags, because the oracle never derives these
    // metrics per slice in any mode (the exclusion claim covers the default
    // path only).
    let mut dev_cfg = config(true, true);
    dev_cfg.visibility = MetricVisibility {
        dev_mode: true,
        show_internal_metrics: true,
        show_experimental_metrics: false,
    };
    let dir = scratch("summary_visible_dev_mode");
    TimesliceExporter.export(&report, &dir, &dev_cfg).unwrap();
    let json = std::fs::read_to_string(dir.join("profile_export_aiperf_timeslices.json")).unwrap();
    assert!(
        json.contains("\"credit_to_start_latency\""),
        "dev mode admits the derived latency per slice: {json}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}
