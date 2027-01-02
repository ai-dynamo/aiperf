// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native multi-run aggregation and cooldown authoring behavior.

use std::collections::BTreeMap;
use std::path::PathBuf;

use aiperf::sweep::trials::{
    ConvergenceReason, ConvergenceSpec, ProfileRunResult, aggregate_confidence,
    evaluate_convergence, evaluate_distribution_convergence,
};
use aiperf_core::model::report::aggregate_output::AggregateNumber;
use aiperf_core::model::report::aggregate_output::RunSummaryObservation;
use aiperf_core::model::report::aggregate_output::SummaryMetricObservation;
use aiperf_core::model::report::aggregate_output::SummaryStat;
use aiperf_core::model::report::aggregate_output::SweepAggregate;
use aiperf_core::model::report::aggregate_output::SweepCellAggregate;

fn observation(value: f64) -> RunSummaryObservation {
    RunSummaryObservation {
        dataset_provenance: None,

        submission: None,

        metrics: BTreeMap::from([(
            "request_latency".to_owned(),
            SummaryMetricObservation {
                unit: "ms".to_owned(),
                stats: BTreeMap::from([(SummaryStat::Avg, value), (SummaryStat::Count, 7.0)]),
            },
        )]),
    }
}

#[test]
fn confidence_aggregation_uses_successes_and_retains_failed_attempts() {
    let results = vec![
        ProfileRunResult::succeeded(0, "run_0001", PathBuf::from("one"), observation(1.0)),
        ProfileRunResult::failed(
            1,
            "run_0002",
            PathBuf::from("two"),
            Some("timeout".to_owned()),
        ),
        ProfileRunResult::succeeded(2, "run_0003", PathBuf::from("three"), observation(3.0)),
        ProfileRunResult::succeeded(3, "run_0004", PathBuf::from("four"), observation(5.0)),
    ];

    let aggregate = aggregate_confidence(&results, 0.95, 0.0).expect("aggregate observations");

    assert_eq!(aggregate.num_runs, 4);
    assert_eq!(aggregate.num_successful_runs, 3);
    assert_eq!(aggregate.failed_runs.len(), 1);
    assert_eq!(aggregate.failed_runs[0].label, "run_0002");
    let metric = aggregate.metrics.get("request_latency_avg").unwrap();
    assert_eq!(metric.mean, AggregateNumber::Finite(3.0));
    assert_eq!(metric.std, AggregateNumber::Finite(2.0));
    assert_eq!(metric.unit, "ms");
    assert!(
        !aggregate.metrics.contains_key("request_latency_count"),
        "count is a per-run cardinality, not a Python confidence statistic"
    );
}

fn two_metric_observation(extreme: f64, healthy: f64) -> RunSummaryObservation {
    let metric = |unit: &str, value: f64| SummaryMetricObservation {
        unit: unit.to_owned(),
        stats: BTreeMap::from([(SummaryStat::Avg, value)]),
    };
    RunSummaryObservation {
        metrics: BTreeMap::from([
            ("request_latency".to_owned(), metric("ms", extreme)),
            (
                "request_throughput".to_owned(),
                metric("requests/sec", healthy),
            ),
        ]),
        ..Default::default()
    }
}

#[test]
fn overflowed_dispersion_is_absent_for_one_metric_and_keeps_the_others() {
    // `0` and `1e200` are legal finite observations with a finite mean
    // (`5e199`), but their squared deviation overflows `f64`. That metric
    // keeps its mean and range and reports every dispersion-derived field as
    // unavailable; it must neither become a measured zero nor discard the
    // aggregate that an unrelated healthy metric still belongs to.
    let results = vec![
        ProfileRunResult::succeeded(
            0,
            "run_0001",
            PathBuf::from("one"),
            two_metric_observation(0.0, 10.0),
        ),
        ProfileRunResult::succeeded(
            1,
            "run_0002",
            PathBuf::from("two"),
            two_metric_observation(1e200, 20.0),
        ),
    ];
    let aggregate = aggregate_confidence(&results, 0.95, 0.0)
        .expect("an overflowed dispersion must not discard the aggregate");

    let overflowed = &aggregate.metrics["request_latency_avg"];
    assert_eq!(overflowed.mean, AggregateNumber::Finite(5e199));
    assert_eq!(overflowed.min, AggregateNumber::Finite(0.0));
    assert_eq!(overflowed.max, AggregateNumber::Finite(1e200));
    for dispersion in [
        overflowed.std,
        overflowed.cv,
        overflowed.se,
        overflowed.ci_low,
        overflowed.ci_high,
    ] {
        assert_eq!(dispersion, AggregateNumber::Unavailable);
    }
    let healthy = &aggregate.metrics["request_throughput_avg"];
    assert_eq!(healthy.mean, AggregateNumber::Finite(15.0));
    assert!(
        matches!(healthy.std, AggregateNumber::Finite(value) if (value - 50.0_f64.sqrt()).abs() < 1e-9),
        "{healthy:?}"
    );
    assert!(matches!(healthy.ci_low, AggregateNumber::Finite(_)));
    assert!(matches!(healthy.ci_high, AggregateNumber::Finite(_)));

    // Confidence artifacts: absent dispersion is `null` / an empty CSV cell.
    let confidence_json: serde_json::Value = serde_json::from_slice(
        &aiperf_results::export::aggregate_confidence::render_confidence_json(&aggregate).unwrap(),
    )
    .unwrap();
    let json_overflowed = &confidence_json["metrics"]["request_latency_avg"];
    assert_eq!(json_overflowed["mean"], serde_json::json!(5e199));
    assert_eq!(json_overflowed["max"], serde_json::json!(1e200));
    for field in ["std", "cv", "se", "ci_low", "ci_high"] {
        assert_eq!(json_overflowed[field], serde_json::Value::Null, "{field}");
    }
    assert!(confidence_json["metrics"]["request_throughput_avg"]["std"].is_f64());
    let csv = String::from_utf8(
        aiperf_results::export::aggregate_confidence::render_confidence_csv(&aggregate).unwrap(),
    )
    .unwrap();
    let row = csv
        .lines()
        .find(|line| line.starts_with("request_latency_avg,"))
        .expect("overflowed metric row");
    let cells = row.split(',').collect::<Vec<_>>();
    // metric,mean,std,min,max,cv,se,ci_low,ci_high,t_critical,unit
    assert_eq!(cells.len(), 11, "{row}");
    for index in [2, 5, 6, 7, 8] {
        assert_eq!(cells[index], "", "dispersion column {index} of {row}");
    }
    assert_eq!(cells[9], "12.7062");
    assert_eq!(cells[10], "ms");

    // Sweep aggregate over the same cell reports the same absence.
    let cell = SweepCellAggregate::from_confidence(
        "concurrency-1",
        vec![(
            "phases.profiling.concurrency".to_owned(),
            serde_json::json!(1),
        )],
        aggregate,
    );
    let sweep = SweepAggregate::from_cells("repeated", 0.95, vec![cell]).unwrap();
    let sweep_json: serde_json::Value = serde_json::from_slice(
        &aiperf_results::export::aggregate_sweep::render_sweep_json(&sweep).unwrap(),
    )
    .unwrap();
    let metrics = &sweep_json["per_combination_metrics"][0]["metrics"];
    assert_eq!(
        metrics["request_latency_avg"]["mean"],
        serde_json::json!(5e199)
    );
    for field in ["std", "cv", "ci_low", "ci_high"] {
        assert_eq!(
            metrics["request_latency_avg"][field],
            serde_json::Value::Null,
            "{field}"
        );
    }
    assert!(metrics["request_throughput_avg"]["std"].is_f64());
    assert!(
        aiperf_results::export::aggregate_sweep::render_sweep_csv(&sweep).is_ok(),
        "the sweep CSV must still render"
    );
}

#[test]
fn overflowed_mean_is_unavailable_without_dropping_the_metric() {
    let results = vec![
        ProfileRunResult::succeeded(
            0,
            "run_0001",
            PathBuf::from("one"),
            two_metric_observation(f64::MAX, 10.0),
        ),
        ProfileRunResult::succeeded(
            1,
            "run_0002",
            PathBuf::from("two"),
            two_metric_observation(-f64::MAX, 20.0),
        ),
    ];
    let aggregate = aggregate_confidence(&results, 0.95, 0.0)
        .expect("an overflowed mean must not discard the aggregate");

    let overflowed = &aggregate.metrics["request_latency_avg"];
    assert_eq!(overflowed.mean, AggregateNumber::Unavailable);
    assert_eq!(overflowed.min, AggregateNumber::Finite(-f64::MAX));
    assert_eq!(overflowed.max, AggregateNumber::Finite(f64::MAX));
    for unavailable in [
        overflowed.std,
        overflowed.cv,
        overflowed.se,
        overflowed.ci_low,
        overflowed.ci_high,
    ] {
        assert_eq!(unavailable, AggregateNumber::Unavailable);
    }
    assert!(matches!(overflowed.t_critical, AggregateNumber::Finite(_)));
    assert_eq!(
        aggregate.metrics["request_throughput_avg"].mean,
        AggregateNumber::Finite(15.0)
    );

    let confidence_json: serde_json::Value = serde_json::from_slice(
        &aiperf_results::export::aggregate_confidence::render_confidence_json(&aggregate).unwrap(),
    )
    .unwrap();
    let json_overflowed = &confidence_json["metrics"]["request_latency_avg"];
    for field in ["mean", "std", "cv", "se", "ci_low", "ci_high"] {
        assert_eq!(json_overflowed[field], serde_json::Value::Null, "{field}");
    }
    assert_eq!(json_overflowed["min"], serde_json::json!(-f64::MAX));
    assert_eq!(json_overflowed["max"], serde_json::json!(f64::MAX));
    assert!(json_overflowed["t_critical"].is_f64());
    let csv = String::from_utf8(
        aiperf_results::export::aggregate_confidence::render_confidence_csv(&aggregate).unwrap(),
    )
    .unwrap();
    let row = csv
        .lines()
        .find(|line| line.starts_with("request_latency_avg,"))
        .expect("overflowed metric row");
    let cells = row.split(',').collect::<Vec<_>>();
    assert_eq!(cells.len(), 11, "{row}");
    for index in [1, 2, 5, 6, 7, 8] {
        assert_eq!(cells[index], "", "unavailable column {index} of {row}");
    }
    assert!(!cells[3].is_empty());
    assert!(!cells[4].is_empty());
    assert_eq!(cells[9], "12.7062");

    let cell = SweepCellAggregate::from_confidence(
        "concurrency-1",
        vec![(
            "phases.profiling.concurrency".to_owned(),
            serde_json::json!(1),
        )],
        aggregate,
    );
    let sweep = SweepAggregate::from_cells("repeated", 0.95, vec![cell]).unwrap();
    let sweep_json: serde_json::Value = serde_json::from_slice(
        &aiperf_results::export::aggregate_sweep::render_sweep_json(&sweep).unwrap(),
    )
    .unwrap();
    let metric = &sweep_json["per_combination_metrics"][0]["metrics"]["request_latency_avg"];
    for field in ["mean", "std", "cv", "ci_low", "ci_high"] {
        assert_eq!(metric[field], serde_json::Value::Null, "{field}");
    }
    assert_eq!(metric["min"], serde_json::json!(-f64::MAX));
    assert_eq!(metric["max"], serde_json::json!(f64::MAX));
}

#[test]
fn three_run_aggregate_unions_failed_trial_and_plan_submission_reasons() {
    use aiperf_core::model::report::aggregate_output::ScenarioSubmission;
    use aiperf_core::model::report::aggregate_output::ScenarioSubmissionInputs;
    let verdict = |reasons: &[&str]| ScenarioSubmissionInputs {
        validator_submission: ScenarioSubmission {
            scenario: "inferencex-agentx-mvp".into(),
            submission_valid: true,
            submission_invalid_reasons: Vec::new(),
        },
        runtime_invalid_reasons: reasons.iter().map(|reason| (*reason).to_owned()).collect(),
        ..Default::default()
    };
    let results = vec![
        ProfileRunResult::succeeded(0, "run_0001", PathBuf::from("one"), observation(1.0))
            .with_submission(Some(verdict(&["unsafe_override"]))),
        ProfileRunResult::failed(1, "run_0002", PathBuf::from("two"), Some("coverage".into()))
            .with_submission(Some(verdict(&[
                "insufficient_profile_metric_coverage",
                "unsafe_override",
            ]))),
        ProfileRunResult::succeeded(2, "run_0003", PathBuf::from("three"), observation(3.0))
            .with_submission(Some(verdict(&["run_cancelled"]))),
    ];
    let mut aggregate = aggregate_confidence(&results, 0.95, 0.0).unwrap();
    aiperf::sweep::trials::stamp_plan_submission(
        &mut aggregate,
        &results,
        Some("inferencex-agentx-mvp"),
        true,
    );
    let json: serde_json::Value = serde_json::from_slice(
        &aiperf_results::export::aggregate_confidence::render_confidence_json(&aggregate).unwrap(),
    )
    .unwrap();
    assert_eq!(json["metadata"]["submission_valid"], false);
    assert_eq!(
        json["metadata"]["submission_invalid_reasons"],
        serde_json::json!([
            "scenario_with_sweep",
            "unsafe_override",
            "insufficient_profile_metric_coverage",
            "run_cancelled",
        ])
    );
    aiperf::sweep::trials::stamp_plan_submission(
        &mut aggregate,
        &results,
        Some("unregistered-scenario"),
        false,
    );
    assert!(
        aggregate
            .submission
            .unwrap()
            .submission_invalid_reasons
            .contains(&"scenario_reresolve_failed".to_owned())
    );
}

#[test]
fn aggregate_reevaluates_overflow_from_successful_terminal_counts() {
    use aiperf_core::model::report::aggregate_output::ScenarioSubmission;
    use aiperf_core::model::report::aggregate_output::ScenarioSubmissionInputs;
    let inputs = |responses, overflows| ScenarioSubmissionInputs {
        validator_submission: ScenarioSubmission {
            scenario: "inferencex-agentx-mvp".into(),
            submission_valid: true,
            submission_invalid_reasons: Vec::new(),
        },
        total_responses: responses,
        context_overflow_count: overflows,
        ..Default::default()
    };
    let first = inputs(10, 1);
    assert!(!first.evaluate(0.01).submission_valid);
    assert!(inputs(100, 1).evaluate(0.01).submission_valid);
    assert!(inputs(0, 1).evaluate(0.01).submission_valid);
    let mut results = Vec::new();
    for (index, counts) in [first, inputs(1000, 0), inputs(1000, 0)]
        .into_iter()
        .enumerate()
    {
        let mut summary = observation(index as f64);
        summary.submission = Some(counts);
        // Exercise the child-terminal carrier codec before the parent reduction.
        let terminal = aiperf_core::protocol::runner_v2::RunTerminalV2 {
            protocol_version: aiperf_core::protocol::runner_v2::PROTOCOL_V2,
            event: aiperf_core::protocol::runner_v2::RunEventKindV2::RunTerminal,
            sequence: index as u64,
            benchmark_id: None,
            outcome: aiperf_core::protocol::runner_v2::RunOutcomeV2::Succeeded,
            success: true,
            report_path: None,
            summary_observation: Some(summary),
            stage: None,
            errors: Vec::new(),
            diagnostic_artifacts: Vec::new(),
            run_metadata: BTreeMap::new(),
        };
        let decoded: serde_json::Value =
            serde_json::from_slice(&serde_json::to_vec(&terminal).unwrap()).unwrap();
        let summary: RunSummaryObservation =
            serde_json::from_value(decoded["summary_observation"].clone()).unwrap();
        results.push(ProfileRunResult::succeeded(
            index as u32,
            format!("run_{index}"),
            PathBuf::from(format!("run_{index}")),
            summary,
        ));
    }
    results.push(
        ProfileRunResult::failed(3, "failed", PathBuf::from("failed"), None)
            .with_submission(Some(inputs(100, 100))),
    );
    let aggregate = aggregate_confidence(&results, 0.95, 0.0).unwrap();
    let json: serde_json::Value = serde_json::from_slice(
        &aiperf_results::export::aggregate_confidence::render_confidence_json(&aggregate).unwrap(),
    )
    .unwrap();
    assert_eq!(json["metadata"]["submission_valid"], true);
    assert!(json["metadata"].get("submission_invalid_reasons").is_none());

    // Failed counts stay excluded, but static, runtime and cancellation channels survive.
    let mut failed = inputs(100, 100);
    failed.validator_submission.invalidate("unsafe_override");
    failed.was_cancelled = true;
    failed.runtime_invalid_reasons = vec!["insufficient_profile_metric_coverage".into()];
    results[3] = ProfileRunResult::failed(3, "failed", PathBuf::from("failed"), None)
        .with_submission(Some(failed));
    let mut aggregate = aggregate_confidence(&results, 0.95, 0.0).unwrap();
    aiperf::sweep::trials::stamp_plan_submission(
        &mut aggregate,
        &results,
        Some("inferencex-agentx-mvp"),
        true,
    );
    assert_eq!(
        aggregate
            .submission
            .as_ref()
            .unwrap()
            .submission_invalid_reasons,
        vec![
            "unsafe_override",
            "scenario_with_sweep",
            "run_cancelled",
            "insufficient_profile_metric_coverage"
        ]
    );
    aiperf::sweep::trials::stamp_plan_submission(
        &mut aggregate,
        &results,
        Some("unregistered-scenario"),
        false,
    );
    assert_eq!(
        aggregate.submission.unwrap().submission_invalid_reasons,
        vec![
            "scenario_reresolve_failed",
            "run_cancelled",
            "insufficient_profile_metric_coverage"
        ]
    );
}

#[test]
fn convergence_uses_selected_stat_and_strict_thresholds() {
    let results = vec![
        ProfileRunResult::succeeded(0, "run_0001", PathBuf::from("one"), observation(10.0)),
        ProfileRunResult::failed(
            1,
            "run_0002",
            PathBuf::from("two"),
            Some("timeout".to_owned()),
        ),
        ProfileRunResult::succeeded(2, "run_0003", PathBuf::from("three"), observation(12.0)),
    ];

    let converged = evaluate_convergence(
        &ConvergenceSpec::Cv {
            metric: "request_latency".to_owned(),
            stat: SummaryStat::Avg,
            threshold: 0.2,
            min_runs: 2,
        },
        &results,
    )
    .expect("evaluate convergence");
    assert!(converged.converged);
    assert_eq!(converged.usable_runs, 2);
    assert_eq!(converged.reason, ConvergenceReason::ThresholdMet);

    let exact_threshold = evaluate_convergence(
        &ConvergenceSpec::Cv {
            metric: "request_latency".to_owned(),
            stat: SummaryStat::Avg,
            threshold: (2.0_f64.sqrt()) / 11.0,
            min_runs: 2,
        },
        &results,
    )
    .expect("evaluate strict threshold");
    assert!(!exact_threshold.converged);
    assert_eq!(exact_threshold.reason, ConvergenceReason::ThresholdNotMet);
}

#[test]
fn record_jsonl_to_convergence_matches_pinned_ks_oracle() {
    use aiperf_results::records::{SampleReadLimits, read_metric_samples};
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../core/tests/fixtures/statistics/scipy-1.18.1.json"
    ))
    .expect("pinned SciPy vectors");
    for case in fixture["ks"].as_array().expect("KS vectors") {
        let read = |spec: &serde_json::Value| {
            let values = if let Some(values) = spec.as_array() {
                values
                    .iter()
                    .map(|v| v.as_f64().expect("sample"))
                    .collect::<Vec<_>>()
            } else {
                let n = spec["n"].as_u64().expect("size") as usize;
                let bins = spec["bins"].as_u64().expect("bins") as f64;
                (0..n)
                    .map(|i| {
                        let value = i as f64 / n as f64 + spec["shift"].as_f64().expect("shift");
                        if bins == 0.0 {
                            value
                        } else {
                            (value * bins).floor()
                        }
                    })
                    .collect()
            };
            let mut jsonl = String::from("{truncated\n[1,2]\n");
            for value in &values {
                jsonl.push_str(
                    &serde_json::json!({
                        "metadata": {"benchmark_phase": "profiling"},
                        "metrics": {"latency": {"value": value}}, "error": null
                    })
                    .to_string(),
                );
                jsonl.push('\n');
            }
            let samples = read_metric_samples(
                std::io::Cursor::new(jsonl),
                "latency",
                SampleReadLimits::default(),
            )
            .expect("bounded tolerant read");
            assert_eq!(samples, values, "raw metric round trip");
            samples
        };
        let trials = [read(&case["prior"]), read(&case["latest"])];
        let p = case["methods"]["auto"]["p_value"]
            .as_f64()
            .expect("oracle p-value");
        let decision = evaluate_distribution_convergence(0.05, 2, &trials).expect("KS decision");
        assert_eq!(decision.converged, p > 0.05, "{}", case["name"]);
        assert_eq!(decision.usable_runs, 2);
        for threshold in [p - 1e-6, p + 1e-6]
            .into_iter()
            .filter(|p| *p > 0.0 && *p < 1.0)
        {
            let decision = evaluate_distribution_convergence(threshold, 2, &trials)
                .expect("near oracle threshold");
            assert_eq!(
                decision.converged,
                p > threshold,
                "{} at {threshold}",
                case["name"]
            );
        }
    }
}

#[test]
fn convergence_never_reports_an_overflowed_statistic_as_converged() {
    // Both cases keep every observation finite, so the finite-sample filter
    // admits them, yet an accumulator overflows: `f64::MAX` and `-f64::MAX`
    // overflow the mean, and `0` with `1e200` overflows only the squared
    // deviation. Overflow is an absent statistic, not a measured `std == 0.0`,
    // so a maximally divergent trial set must not report `converged == true`.
    for values in [[f64::MAX, -f64::MAX], [0.0, 1e200]] {
        let results = values
            .iter()
            .enumerate()
            .map(|(index, value)| {
                ProfileRunResult::succeeded(
                    index as u32,
                    format!("run_{:04}", index + 1),
                    PathBuf::from(format!("run_{index}")),
                    observation(*value),
                )
            })
            .collect::<Vec<_>>();
        let decision = evaluate_convergence(
            &ConvergenceSpec::Cv {
                metric: "request_latency".to_owned(),
                stat: SummaryStat::Avg,
                threshold: 0.5,
                min_runs: 2,
            },
            &results,
        )
        .expect("an unavailable statistic is a decision, not an error");
        assert!(!decision.converged, "{values:?}");
        assert_eq!(decision.usable_runs, 2, "{values:?}");
        assert_eq!(
            decision.reason,
            ConvergenceReason::StatisticUnavailable,
            "{values:?}"
        );
    }
}

#[test]
fn distribution_convergence_compares_pooled_prior_samples_to_latest_strictly() {
    let converged =
        evaluate_distribution_convergence(0.05, 2, &[vec![1.0, 2.0, 3.0], vec![1.0, 2.0, 3.0]])
            .expect("evaluate identical distribution");
    assert!(converged.converged);
    assert_eq!(converged.reason, ConvergenceReason::ThresholdMet);

    let insufficient = evaluate_distribution_convergence(0.05, 2, &[vec![1.0], vec![1.0]])
        .expect("evaluate bounded samples");
    assert!(!insufficient.converged);
    assert_eq!(
        insufficient.reason,
        ConvergenceReason::InsufficientDistributionSamples
    );
}

#[test]
fn test_profile_cooldown_range_rejected_before_execution() {
    // Both flags refuse an out-of-range argv value as a usage error (`2`) per
    // docs/rust/reference/cli-exit-codes.md, by different routes:
    // `--profile-run-cooldown-seconds` declares `cli(validate = ...)`, which its
    // owner's generated `validate()` applies; the sweep cooldown has no such
    // declaration, so `compile_profile_inner` applies the same rule to the
    // CLI-authored value. A config-file `sweep.cooldownSeconds` is refused
    // earlier, while the config is parsed, and keeps exiting `1`.
    for (name, expected_code, flags) in [
        (
            "parameter-sweep-cooldown-seconds",
            2,
            vec![
                "--concurrency",
                "1,2",
                "--parameter-sweep-cooldown-seconds",
                "1e300",
            ],
        ),
        (
            "profile-run-cooldown-seconds",
            2,
            vec![
                "--concurrency",
                "1",
                "--num-profile-runs",
                "2",
                "--profile-run-cooldown-seconds",
                "1e300",
            ],
        ),
    ] {
        let directory = tempfile::tempdir().expect("artifact parent");
        let artifact_dir = directory.path().join("must-not-exist");
        let output = std::process::Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args([
            "profile",
            "--model",
            "mock-model",
            "--tokenizer",
            "builtin",
            "--url",
            "http://127.0.0.1:1",
            "--request-count",
            "1",
            "--no-gpu-telemetry",
            "--artifact-dir",
        ])
        .arg(&artifact_dir)
        .args(flags)
        .output()
        .expect("run profile authoring validation");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(
            output.status.code(),
            Some(expected_code),
            "{name}: {stderr}"
        );
        assert!(stderr.contains(name), "{stderr}");
        assert!(
            stderr.contains(if name == "profile-run-cooldown-seconds" {
                "86400"
            } else {
                "9223372036.854775807"
            }),
            "{name}: the refusal must state the bound: {stderr}"
        );
        assert!(
            stderr.contains("1e300"),
            "{name}: the refusal must show the offending value: {stderr}"
        );
        assert!(!stderr.contains("panicked"), "{stderr}");
        assert!(!artifact_dir.exists(), "invalid cooldown must not execute");
    }
}

#[test]
fn test_profile_yaml_cooldown_range_rejected_before_execution() {
    // Config-file authored cooldowns get the same named range refusal as CLI
    // flags, before any artifact directory is created.
    let directory = tempfile::tempdir().expect("artifact parent");
    let artifact_dir = directory.path().join("must-not-exist");
    let config_path = directory.path().join("cooldown.yaml");
    std::fs::write(
        &config_path,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: \"http://127.0.0.1:1\", streaming: true}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\nmultiRun: {numRuns: 2, cooldownSeconds: 1.0e300}\n",
    )
    .expect("write cooldown config");
    let output = std::process::Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--config",
        config_path.to_str().expect("utf8 path"),
        "--tokenizer",
        "builtin",
        "--no-gpu-telemetry",
        "--artifact-dir",
    ])
    .arg(&artifact_dir)
    .output()
    .expect("run profile authoring validation");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("multiRun.cooldownSeconds"), "{stderr}");
    assert!(
        stderr.contains("86400"),
        "the refusal must state the bound: {stderr}"
    );
    assert!(
        stderr.contains("1e300"),
        "the refusal must show the offending value: {stderr}"
    );
    assert!(!stderr.contains("panicked"), "{stderr}");
    assert!(!artifact_dir.exists(), "invalid cooldown must not execute");
}

#[test]
fn test_profile_yaml_sweep_cooldown_stays_a_runtime_refusal() {
    // The argv sweep cooldown is a usage error (2). A config-file
    // `sweep.cooldownSeconds` must stay a runtime refusal (1): it is not
    // decided from argv, so it keeps the config-file exit class. This pins the
    // invariant the argv check relies on.
    let directory = tempfile::tempdir().expect("artifact parent");
    let artifact_dir = directory.path().join("must-not-exist");
    let config_path = directory.path().join("sweep-cooldown.yaml");
    std::fs::write(
        &config_path,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: \"http://127.0.0.1:1\", streaming: true}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {name: profiling, type: concurrency, requests: 2, concurrency: 1}\nsweep: {type: grid, cooldownSeconds: 1.0e300, parameters: {phases.profiling.concurrency: [1, 2]}}\n",
    )
    .expect("write sweep cooldown config");
    let output = std::process::Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--config",
        config_path.to_str().expect("utf8 path"),
        "--tokenizer",
        "builtin",
        "--no-gpu-telemetry",
        "--artifact-dir",
    ])
    .arg(&artifact_dir)
    .output()
    .expect("run profile authoring validation");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("cooldownSeconds"), "{stderr}");
    assert!(
        stderr.contains("9223372036.854775807"),
        "the refusal must state the bound: {stderr}"
    );
    assert!(
        stderr.contains("1e300"),
        "the refusal must show the offending value: {stderr}"
    );
    assert!(!stderr.contains("panicked"), "{stderr}");
    assert!(!artifact_dir.exists(), "invalid cooldown must not execute");
}
