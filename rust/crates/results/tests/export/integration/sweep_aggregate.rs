// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet};
use std::fs;

use aiperf_core::model::report::aggregate_output::AggregateNumber;
use aiperf_core::model::report::aggregate_output::ConfidenceAggregate;
use aiperf_core::model::report::aggregate_output::ConfidenceMetric;
use aiperf_core::model::report::aggregate_output::FailedTrial;
use aiperf_core::model::report::aggregate_output::RunSummaryObservation;
use aiperf_core::model::report::aggregate_output::SummaryMetricObservation;
use aiperf_core::model::report::aggregate_output::SummaryStat;
use aiperf_core::model::report::aggregate_output::SweepAggregate;
use aiperf_core::model::report::aggregate_output::SweepBestConfiguration;
use aiperf_core::model::report::aggregate_output::SweepCellAggregate;
use aiperf_results::export::aggregate_sweep::{
    render_sweep_csv, render_sweep_json, write_sweep_pair_at,
};
use serde_json::{Value, json};

fn metric(mean: AggregateNumber, unit: &str) -> ConfidenceMetric {
    ConfidenceMetric {
        mean,
        std: AggregateNumber::Unavailable,
        min: mean,
        max: mean,
        cv: AggregateNumber::Finite(f64::NAN),
        se: AggregateNumber::Unavailable,
        ci_low: AggregateNumber::Unavailable,
        ci_high: AggregateNumber::Unavailable,
        t_critical: AggregateNumber::Unavailable,
        unit: unit.to_owned(),
    }
}

fn successful_cell(
    label: &str,
    concurrency: u64,
    throughput: f64,
    latency: f64,
) -> SweepCellAggregate {
    SweepCellAggregate::from_confidence(
        label,
        vec![(
            "phases.profiling.concurrency".to_owned(),
            json!(concurrency),
        )],
        ConfidenceAggregate {
            dataset_provenance: None,

            submission: None,

            num_runs: 1,
            num_successful_runs: 1,
            failed_runs: Vec::new(),
            confidence_level: 0.95,
            run_labels: vec!["run_0001".to_owned()],
            single_run: true,
            cooldown_seconds: 0.0,
            metrics: BTreeMap::from([
                (
                    "request_throughput_avg".to_owned(),
                    metric(AggregateNumber::Finite(throughput), "requests/sec"),
                ),
                (
                    "time_to_first_token_p99".to_owned(),
                    metric(AggregateNumber::Finite(latency), "ms"),
                ),
            ]),
        },
    )
}

fn sweep() -> SweepAggregate {
    SweepAggregate::from_cells(
        "repeated",
        0.9,
        vec![
            successful_cell("cell-a", 1, 100.0, 10.0),
            successful_cell("cell-b", 2, 200.0, 20.0),
            SweepCellAggregate::failed(
                "cell-c",
                vec![("phases.profiling.concurrency".to_owned(), json!(3))],
                vec![FailedTrial {
                    label: "run_0001".to_owned(),
                    error: Some("cancelled".to_owned()),
                }],
            ),
        ],
    )
    .expect("valid sweep")
}

#[test]
fn renderers_emit_typed_analysis_failures_and_nonfinite_nulls() {
    let value = sweep();
    let json: Value = serde_json::from_slice(&render_sweep_json(&value).expect("render JSON"))
        .expect("valid JSON");

    assert_eq!(json["num_profile_runs"], 3);
    assert_eq!(json["num_successful_runs"], 2);
    assert_eq!(json["failed_runs"][0]["label"], "cell-c:run_0001");
    assert_eq!(
        json["metadata"]["sweep_parameters"],
        json!([{"name": "concurrency", "values": [1, 2, 3]}])
    );
    assert_eq!(json["metadata"]["num_trials_per_value"], 1);
    assert_eq!(json["metadata"]["confidence_level"], 0.9);
    assert_eq!(
        json["metadata"]
            .as_object()
            .expect("metadata object")
            .keys()
            .map(String::as_str)
            .collect::<BTreeSet<_>>(),
        BTreeSet::from([
            "aggregation_type",
            "confidence_level",
            "num_combinations",
            "num_trials_per_value",
            "sweep_mode",
            "sweep_parameters",
        ])
    );
    assert_eq!(json["per_combination_metrics"].as_array().unwrap().len(), 3);
    assert_eq!(
        json["per_combination_metrics"][0]["metrics"]["request_throughput_avg"]["cv"],
        Value::Null
    );
    assert_eq!(
        json["best_configurations"]["best_throughput"]["parameters"]["concurrency"],
        2
    );
    assert_eq!(json["pareto_optimal"].as_array().unwrap().len(), 2);
    assert_eq!(
        json.as_object()
            .expect("root object")
            .keys()
            .map(String::as_str)
            .collect::<BTreeSet<_>>(),
        BTreeSet::from([
            "aggregation_type",
            "best_configurations",
            "failed_runs",
            "metadata",
            "num_profile_runs",
            "num_successful_runs",
            "pareto_optimal",
            "per_combination_metrics",
        ])
    );
    assert_eq!(
        json["per_combination_metrics"][0]["metrics"]["request_throughput_avg"]
            .as_object()
            .expect("confidence metric")
            .keys()
            .map(String::as_str)
            .collect::<BTreeSet<_>>(),
        BTreeSet::from([
            "ci_high", "ci_low", "cv", "max", "mean", "min", "std", "unit",
        ])
    );

    let csv = String::from_utf8(render_sweep_csv(&value).expect("render CSV")).expect("UTF-8");
    assert!(csv.contains("\r\nBest Configurations\r\n"));
    assert!(csv.contains("Best Throughput,2,200.00,requests/sec\r\n"));
    assert!(csv.contains("\r\nPareto Optimal Points\r\nconcurrency\r\n1\r\n2\r\n"));
    assert!(csv.contains("Number of Profile Runs,3\r\n"));
}

#[test]
fn csv_parameter_cells_render_bools_and_floats_the_python_way() {
    // The reference writes each sweep-parameter cell straight into
    // `csv.writer`, which calls Python `str()` on a non-string value: a bool is
    // `True`/`False`, a float is `1.0`/`1e+300`, and a null is an empty field.
    // Rust's JSON `Display` lowercases a bool (`true`/`false`), so the CSV
    // must spell bool axes and small scientific floats the way Python does:
    // 0.00001 becomes 1e-05, while 0.0001 stays fixed notation. Exponents
    // below that switch also need Python's two-digit padding (1e-07).
    // The following simple bool/float/null examples were probed against
    // CPython 3.12:
    //   csv.writer.writerow(["streaming", True]) -> "streaming,True\r\n"
    //   csv.writer.writerow(["rate", 1e300])     -> "rate,1e+300\r\n"
    //   csv.writer.writerow(["tag", None])       -> "tag,\r\n"
    let cell = |label: &str, streaming: bool, rate: f64| {
        SweepCellAggregate::from_confidence(
            label,
            vec![
                ("endpoint.streaming".to_owned(), json!(streaming)),
                ("phases.profiling.rate".to_owned(), json!(rate)),
                ("variables.tag".to_owned(), Value::Null),
            ],
            ConfidenceAggregate {
                dataset_provenance: None,
                submission: None,
                num_runs: 1,
                num_successful_runs: 1,
                failed_runs: Vec::new(),
                confidence_level: 0.95,
                run_labels: vec!["run_0001".to_owned()],
                single_run: true,
                cooldown_seconds: 0.0,
                metrics: BTreeMap::from([(
                    "request_throughput_avg".to_owned(),
                    metric(AggregateNumber::Finite(100.0), "requests/sec"),
                )]),
            },
        )
    };
    let mut value = SweepAggregate::from_cells(
        "independent",
        0.95,
        vec![
            cell("cell-a", true, 0.00001),
            cell("cell-b", false, 0.0001),
            cell("cell-c", true, 1e-7),
        ],
    )
    .expect("valid sweep");
    // Pin all renderer surfaces independently of the winner-selection policy.
    let parameters = value.per_combination_metrics[0].parameters.clone();
    value.best_configurations.best_throughput = Some(
        aiperf_core::model::report::aggregate_output::SweepBestConfiguration {
            parameters: parameters.clone(),
            metric: 100.0,
            unit: "requests/sec".to_owned(),
        },
    );
    value.pareto_optimal = vec![parameters];

    let csv = String::from_utf8(render_sweep_csv(&value).expect("render CSV")).expect("UTF-8");
    // Parameter columns are emitted in first-seen order, then the metric's
    // five stat columns, so the parameter cells are this row's prefix.
    assert!(csv.contains("streaming,rate,tag,"), "{csv}");
    assert!(
        csv.contains("\r\nTrue,1e-05,,"),
        "bool/float/null cells must use the oracle's Python spelling: {csv}"
    );
    assert!(
        csv.contains("\r\nFalse,0.0001,,"),
        "bool/float/null cells must use the oracle's Python spelling: {csv}"
    );
    assert!(
        !csv.contains("\r\ntrue,"),
        "JSON bool spelling leaked: {csv}"
    );
    assert!(csv.contains("\r\nTrue,1e-07,,"), "{csv}");
    assert!(
        !csv.contains("True,0.00001,"),
        "JSON float spelling leaked: {csv}"
    );
    assert!(
        csv.contains("\r\nBest Throughput,True,1e-05,,100.00,requests/sec\r\n"),
        "{csv}"
    );
    assert!(
        csv.contains("\r\nPareto Optimal Points\r\nstreaming,rate,tag\r\nTrue,1e-05,\r\n"),
        "{csv}"
    );
}

/// Container values are renderer inputs, not a claim that grid axes admit them.
#[test]
fn csv_container_parameters_use_python_repr_not_compact_json() {
    let mut cell = successful_cell("containers", 1, 100.0, 10.0);
    cell.parameters = vec![
        ("variables.list".to_owned(), json!(["x", true, null])),
        ("variables.mapping".to_owned(), json!({"a": false})),
    ];
    let value = SweepAggregate::from_cells("independent", 0.95, vec![cell])
        .expect("valid renderer fixture");
    let csv = String::from_utf8(render_sweep_csv(&value).expect("render CSV")).expect("UTF-8");
    assert!(csv.contains("\"['x', True, None]\",{'a': False},"), "{csv}");
    assert!(!csv.contains("[\"\"x\"\",true,null]"), "{csv}");
}

#[test]
fn single_run_renderers_preserve_statistics_without_inventing_a_missing_average() {
    let cell = SweepCellAggregate::from_single_observation(
        "single",
        vec![("phases.profiling.concurrency".to_owned(), json!(1))],
        RunSummaryObservation {
            dataset_provenance: None,

            submission: None,

            metrics: BTreeMap::from([
                (
                    "accuracy.overall".to_owned(),
                    SummaryMetricObservation {
                        unit: "ratio".to_owned(),
                        stats: BTreeMap::from([(SummaryStat::Count, 2.0), (SummaryStat::Sum, 2.0)]),
                    },
                ),
                (
                    "time_to_first_token".to_owned(),
                    SummaryMetricObservation {
                        unit: "ms".to_owned(),
                        stats: BTreeMap::from([
                            (SummaryStat::Avg, 10.0),
                            (SummaryStat::P95, 14.0),
                            (SummaryStat::P99, 16.0),
                            (SummaryStat::Count, 3.0),
                            (SummaryStat::Sum, 30.0),
                        ]),
                    },
                ),
            ]),
        },
        Vec::new(),
    );
    let sweep = SweepAggregate::from_cells("independent", 0.95, vec![cell]).expect("valid sweep");
    let json_text =
        String::from_utf8(render_sweep_json(&sweep).expect("render JSON")).expect("UTF-8 JSON");
    let json: Value = serde_json::from_str(&json_text).expect("valid JSON");
    let metrics = &json["per_combination_metrics"][0]["metrics"];
    let metric = &metrics["time_to_first_token"];

    assert_eq!(metric["mean"], 10.0);
    assert_eq!(metric["avg"], 10.0);
    assert_eq!(metric["std"], 0.0);
    assert_eq!(metric["min"], 10.0);
    assert_eq!(metric["max"], 10.0);
    assert_eq!(metric["cv"], 0.0);
    assert_eq!(metric["ci_low"], 10.0);
    assert_eq!(metric["ci_high"], 10.0);
    assert_eq!(metric["p95"], 14.0);
    assert_eq!(metric["p99"], 16.0);
    assert_eq!(metric["count"], 3);
    assert_eq!(metric["sum"], 30.0);
    assert_eq!(
        metric
            .as_object()
            .expect("single-run metric")
            .keys()
            .map(String::as_str)
            .collect::<BTreeSet<_>>(),
        BTreeSet::from([
            "avg", "ci_high", "ci_low", "count", "cv", "max", "mean", "min", "p95", "p99", "std",
            "sum", "unit",
        ])
    );
    assert_eq!(
        metrics["accuracy.overall"],
        json!({
            "mean": null,
            "avg": null,
            "std": 0.0,
            "min": null,
            "max": null,
            "cv": 0.0,
            "ci_low": null,
            "ci_high": null,
            "unit": "ratio",
            "count": 2,
            "sum": 2.0,
        })
    );
    assert!(
        json_text.contains(concat!(
            "\"accuracy.overall\": {\n",
            "          \"mean\": null,\n",
            "          \"avg\": null,\n",
            "          \"std\": 0.0,\n",
            "          \"min\": null,\n",
            "          \"max\": null,\n",
            "          \"cv\": 0.0,\n",
            "          \"ci_low\": null,\n",
            "          \"ci_high\": null,\n",
            "          \"unit\": \"ratio\",\n",
            "          \"count\": 2,\n",
            "          \"sum\": 2.0\n",
            "        }"
        )),
        "raw JSON must retain null average-derived fields and real count/sum: {json_text}"
    );

    let csv = String::from_utf8(render_sweep_csv(&sweep).expect("render CSV")).expect("UTF-8 CSV");
    assert!(
        csv.starts_with(concat!(
            "concurrency,accuracy.overall_mean,accuracy.overall_std,accuracy.overall_min,",
            "accuracy.overall_max,accuracy.overall_cv,time_to_first_token_mean,",
            "time_to_first_token_std,time_to_first_token_min,time_to_first_token_max,",
            "time_to_first_token_cv\r\n",
            "1,,0.00,,,0.0000,10.00,0.00,10.00,10.00,0.0000\r\n"
        )),
        "raw CSV must leave missing averages blank and preserve present statistics: {csv}"
    );
}

#[test]
fn best_configuration_nonfinite_metric_is_absent_in_both_artifacts() {
    // The published JSON/CSV pair must agree about a best-configuration
    // objective that is not a finite measurement. `best_configuration_json`
    // lowers a non-finite `f64` to JSON `null` (absent), and every
    // per-combination statistic cell in the CSV renders non-finite as an empty
    // cell, so the CSV's best-configuration row must do the same. Emitting the
    // literal `inf`/`NaN` instead makes the pair disagree and hands downstream
    // pandas/duckdb readers a token they parse inconsistently — the exact
    // hazard the reference `_format_number` exists to prevent.
    let mut value = sweep();
    value.best_configurations.best_throughput = Some(SweepBestConfiguration {
        parameters: BTreeMap::from([("concurrency".to_owned(), json!(2))]),
        metric: f64::INFINITY,
        unit: "requests/sec".to_owned(),
    });

    let json: Value = serde_json::from_slice(&render_sweep_json(&value).expect("render JSON"))
        .expect("valid JSON");
    assert_eq!(
        json["best_configurations"]["best_throughput"].get("metric"),
        Some(&Value::Null),
        "JSON retains the metric key and lowers a non-finite objective to null"
    );

    let csv = String::from_utf8(render_sweep_csv(&value).expect("render CSV")).expect("UTF-8");
    assert!(
        csv.contains("Best Throughput,2,,requests/sec\r\n"),
        "CSV best-configuration row must leave a non-finite objective empty: {csv}"
    );
    assert!(
        !csv.contains(",inf,") && !csv.contains(",NaN,"),
        "CSV must not emit a non-finite objective token: {csv}"
    );
}

#[test]
fn writer_atomically_publishes_exact_directory_and_refuses_replacement() {
    let root = tempfile::tempdir().expect("temporary root");
    let parent = root.path().join("aggregate");
    fs::create_dir(&parent).expect("create parent");
    let final_directory = parent.join("sweep_aggregate");

    let paths = write_sweep_pair_at(&final_directory, &sweep()).expect("publish pair");

    assert_eq!(paths.directory, final_directory);
    assert!(paths.json.is_file());
    assert!(paths.csv.is_file());
    assert!(write_sweep_pair_at(&paths.directory, &sweep()).is_err());
}
