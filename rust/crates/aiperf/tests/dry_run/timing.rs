// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Deterministic dry-run ports of the Python timing component-integration suite.

use crate::common;

use std::collections::BTreeMap;

use common::{
    TimingTestConfig, assert_concurrency_limit_hit, assert_concurrency_limit_respected,
    assert_credits_balanced, assert_request_count, assert_session_credits_match,
    assert_test_will_hit_concurrency_limit, assert_test_will_hit_prefill_limit,
    assert_turn_indices_sequential, build_timing_command, run, run_timing,
    verify_no_interleaving_within_session, verify_sessions_can_interleave,
};
use serde_json::Value;

fn credit_issue_times(records: &[Value]) -> Vec<i64> {
    let mut times: Vec<_> = records
        .iter()
        .filter_map(|record| record["metadata"]["credit_issued_monotonic_ns"].as_i64())
        .collect();
    times.sort_unstable();
    times
}

fn session_issue_times(records: &[Value]) -> BTreeMap<String, Vec<i64>> {
    let mut times = BTreeMap::<String, Vec<i64>>::new();
    for record in records {
        let Some(session) = record["metadata"]["x_correlation_id"].as_str() else {
            continue;
        };
        let Some(issued) = record["metadata"]["credit_issued_monotonic_ns"].as_i64() else {
            continue;
        };
        times.entry(session.to_owned()).or_default().push(issued);
    }
    for values in times.values_mut() {
        values.sort_unstable();
    }
    times
}

#[test]
fn constant_rate_completes_with_exact_virtual_issue_intervals() {
    let config = TimingTestConfig::new(20, 100.0);
    let preview = build_timing_command(
        &config,
        common::TimingCommandOptions {
            arrival_pattern: Some("constant"),
            ..Default::default()
        },
    );
    assert!(preview.contains("--request-rate 100"));
    let run = run_timing(
        &config,
        common::TimingCommandOptions {
            arrival_pattern: Some("constant"),
            ..Default::default()
        },
    );
    run.assert_success();
    assert_request_count(&run, config.expected_requests() as usize, "constant rate")
        .expect("completed request count");
    assert_credits_balanced(&run).expect("balanced credits");

    let times = credit_issue_times(&run.artifacts.jsonl());
    assert_eq!(times.len(), 20);
    for gap in times.windows(2).map(|pair| pair[1] - pair[0]) {
        assert_eq!(gap, 10_000_000, "100 QPS must issue every 10ms in SimClock");
    }
}

#[test]
fn rate_series_retargets_pending_arrival_and_exports_terminal_records() {
    let fixture = tempfile::tempdir().expect("create rate-series fixture directory");
    let series = fixture.path().join("series.json");
    std::fs::write(
        &series,
        r#"[{"time_s":0,"qps":0.1},{"time_s":0.1,"qps":100}]"#,
    )
    .expect("write rate series");
    let run = run(&[
        "--request-count",
        "2",
        "--benchmark-duration",
        "0.5",
        "--arrival-pattern",
        "constant",
        "--request-rate-series",
        series.to_str().expect("rate-series path is UTF-8"),
        "--workers-max",
        "1",
        "--worker-groups",
        "1",
        "--random-seed",
        "42",
        "--export-level",
        "raw",
    ]);
    run.assert_success();
    assert_request_count(&run, 2, "rate-series wake").expect("both requests complete");
    assert_credits_balanced(&run).expect("both issued credits settle");

    let expected = vec![110_000_000, 120_000_000];
    assert_eq!(credit_issue_times(&run.artifacts.jsonl()), expected);
    let raw = run.artifacts.raw_jsonl();
    assert_eq!(raw.len(), 2);
    assert_eq!(credit_issue_times(&raw), expected);
    for record in raw {
        let issued = record["metadata"]["credit_issued_monotonic_ns"]
            .as_i64()
            .expect("raw credit issue timestamp");
        assert_eq!(record["start_perf_ns"], issued);
        assert_eq!(record["status"], 200);
        assert_eq!(record["metadata"]["was_cancelled"], false);
        let responses = record["responses"].as_array().expect("raw responses");
        assert_eq!(responses.len(), common::OSL as usize);
        assert_eq!(responses[0]["perf_ns"], issued + 10_000_000);
        assert_eq!(
            responses.last().expect("terminal response")["perf_ns"],
            issued + 16_000_000
        );
        assert_eq!(
            record["metadata"]["request_end_monotonic_ns"],
            issued + 16_000_000
        );
    }
}

#[test]
fn poisson_and_gamma_rate_runs_are_seeded_and_complete() {
    for (pattern, smoothness) in [("poisson", None), ("gamma", Some("2.0"))] {
        let mut args = vec![
            "--num-sessions",
            "40",
            "--request-rate",
            "100",
            "--arrival-pattern",
            pattern,
            "--random-seed",
            "42",
        ];
        if let Some(smoothness) = smoothness {
            args.extend(["--arrival-smoothness", smoothness]);
        }
        let seeded_run = run(&args);
        seeded_run.assert_success();
        assert_request_count(&seeded_run, 40, pattern).expect("completed request count");
        assert_credits_balanced(&seeded_run).expect("balanced credits");

        let times = credit_issue_times(&seeded_run.artifacts.jsonl());
        let gaps: Vec<_> = times.windows(2).map(|pair| pair[1] - pair[0]).collect();
        assert!(
            gaps.iter().any(|gap| *gap != gaps[0]),
            "{pattern} must not collapse to constant arrivals"
        );

        let repeat = run(&args);
        repeat.assert_success();
        assert_eq!(
            credit_issue_times(&repeat.artifacts.jsonl()),
            times,
            "{pattern} must reproduce its SimClock issue schedule with the same seed"
        );

        args[7] = "43";
        let different_seed = run(&args);
        different_seed.assert_success();
        assert_ne!(
            credit_issue_times(&different_seed.artifacts.jsonl()),
            times,
            "{pattern} must use the configured random seed for its issue schedule"
        );
    }
}

#[test]
fn clustered_arrivals_cross_native_cli_engine_and_raw_artifact_boundary() {
    for (pattern, parameters) in [
        (
            "neyman_scott",
            [
                "--arrival-cluster-size",
                "6",
                "--arrival-cluster-span",
                "0.2",
            ],
        ),
        (
            "bartlett_lewis",
            [
                "--arrival-cluster-size",
                "6",
                "--arrival-cluster-span",
                "0.2",
            ],
        ),
        (
            "cox",
            [
                "--arrival-intensity-shape",
                "0.7",
                "--arrival-intensity-interval",
                "0.2",
            ],
        ),
    ] {
        let mut args = vec![
            "--request-count",
            "40",
            "--request-rate",
            "20",
            "--arrival-pattern",
            pattern,
            "--random-seed",
            "42",
            "--workers-max",
            "1",
            "--worker-groups",
            "1",
            "--export-level",
            "raw",
        ];
        args.extend(parameters);
        let first = run(&args);
        first.assert_success();
        assert_request_count(&first, 40, pattern).expect("all clustered requests complete");
        assert_credits_balanced(&first).expect("all clustered credits settle");
        let times = credit_issue_times(&first.artifacts.jsonl());
        assert_eq!(times.len(), 40);
        assert_eq!(credit_issue_times(&first.artifacts.raw_jsonl()), times);
        assert!(times.windows(2).any(|pair| pair[1] - pair[0] != 50_000_000));
        for record in first.artifacts.raw_jsonl() {
            assert_eq!(record["status"], 200);
            assert_eq!(record["metadata"]["was_cancelled"], false);
        }
        let repeated = run(&args);
        repeated.assert_success();
        assert_eq!(credit_issue_times(&repeated.artifacts.raw_jsonl()), times);
        args[7] = "43";
        let different = run(&args);
        different.assert_success();
        assert_ne!(credit_issue_times(&different.artifacts.raw_jsonl()), times);
        args[7] = "42";
        let normalized = pattern.to_ascii_uppercase().replace('_', "-");
        args[5] = &normalized;
        let spelling = run(&args);
        spelling.assert_success();
        assert_eq!(credit_issue_times(&spelling.artifacts.raw_jsonl()), times);
    }
}

#[test]
fn clustered_arrivals_warmup_and_rate_series_cross_native_raw_boundary() {
    let directory = tempfile::tempdir().expect("rate-series directory");
    let series = directory.path().join("series.json");
    let flat_series = directory.path().join("flat-series.json");
    std::fs::write(&series, r#"[{"time_s":0,"qps":2},{"time_s":0.1,"qps":30}]"#)
        .expect("rate-series fixture");
    std::fs::write(
        &flat_series,
        r#"[{"time_s":0,"qps":2},{"time_s":0.1,"qps":2}]"#,
    )
    .expect("flat rate-series control");
    for (pattern, shape_flags) in [
        (
            "neyman_scott",
            ["--arrival-cluster-size", "--warmup-arrival-cluster-size"],
        ),
        (
            "bartlett_lewis",
            ["--arrival-cluster-size", "--warmup-arrival-cluster-size"],
        ),
        (
            "cox",
            [
                "--arrival-intensity-shape",
                "--warmup-arrival-intensity-shape",
            ],
        ),
    ] {
        let args = [
            "--request-count",
            "12",
            "--request-rate-series",
            series.to_str().unwrap(),
            "--arrival-pattern",
            pattern,
            shape_flags[0],
            "2",
            "--warmup-request-count",
            "3",
            "--warmup-request-rate",
            "20",
            "--warmup-arrival-pattern",
            pattern,
            shape_flags[1],
            "3",
            "--random-seed",
            "42",
            "--workers-max",
            "1",
            "--worker-groups",
            "1",
            "--export-level",
            "raw",
        ];
        let first = run(&args);
        first.assert_success();
        assert_request_count(&first, 15, pattern).expect("warmup and profiling complete");
        assert_credits_balanced(&first).expect("warmup and profiling credits settle");
        let times = credit_issue_times(&first.artifacts.raw_jsonl());
        assert_eq!(times.len(), 15);
        let summary = first.artifacts.summary();
        let phases = summary["input_config"]["phases"]
            .as_array()
            .expect("phase exports");
        assert_eq!(phases.len(), 2);
        assert_eq!(phases[0]["type"], pattern);
        assert_eq!(phases[1]["type"], pattern);
        let shape = if pattern == "cox" {
            "intensity_shape"
        } else {
            "cluster_size"
        };
        assert_eq!(phases[0][shape], 3.0);
        assert_eq!(phases[1][shape], 2.0);
        assert!(phases[1]["rate_series"].is_object());
        let repeat = run(&args);
        repeat.assert_success();
        assert_eq!(credit_issue_times(&repeat.artifacts.raw_jsonl()), times);
        // Only the second series value differs: the initial value, series
        // activation, warmup, seed and process shape remain identical.
        let mut flat_args = args;
        flat_args[3] = flat_series.to_str().unwrap();
        let flat = run(&flat_args);
        flat.assert_success();
        assert_request_count(&flat, 15, pattern).expect("flat control completes");
        assert_ne!(
            credit_issue_times(&flat.artifacts.raw_jsonl()),
            times,
            "{pattern} later series value must affect the issued schedule"
        );
    }
}

#[test]
fn ordinary_arrival_pattern_accepts_case_insensitive_rate_variants() {
    for (canonical, spellings) in [
        ("poisson", ["POISSON", "PoIsSoN"]),
        ("gamma", ["GAMMA", "GaMmA"]),
        ("constant", ["CONSTANT", "CoNsTaNt"]),
    ] {
        let args = [
            "--request-count",
            "6",
            "--request-rate",
            "8",
            "--random-seed",
            "42",
            "--arrival-pattern",
            canonical,
        ];
        let baseline = run(&args);
        baseline.assert_success();
        let expected = credit_issue_times(&baseline.artifacts.jsonl());
        for spelling in spellings {
            let mut variant = args;
            variant[7] = spelling;
            let actual = run(&variant);
            actual.assert_success();
            assert_request_count(&actual, 6, spelling).expect("all requests complete");
            assert_eq!(credit_issue_times(&actual.artifacts.jsonl()), expected);
        }
    }
    let gamma = run(&[
        "--request-count",
        "6",
        "--request-rate",
        "8",
        "--arrival-pattern",
        "GAMMA",
        "--arrival-smoothness",
        "2",
    ]);
    gamma.assert_success();
}

#[test]
fn ordinary_arrival_pattern_accepts_concurrency_burst_with_rate_as_poisson() {
    // The pinned converter selects Poisson for concurrency_burst with a rate;
    // the spelling must not switch a rate-controlled run to burst scheduling.
    let args = [
        "--request-count",
        "6",
        "--request-rate",
        "8",
        "--random-seed",
        "42",
        "--arrival-pattern",
        "poisson",
    ];
    let baseline = run(&args);
    baseline.assert_success();
    let expected = credit_issue_times(&baseline.artifacts.jsonl());
    for spelling in [
        "concurrency_burst",
        "CONCURRENCY_BURST",
        "Concurrency-Burst",
    ] {
        let mut variant = args;
        variant[7] = spelling;
        let actual = run(&variant);
        actual.assert_success();
        assert_request_count(&actual, 6, spelling).expect("all requests complete");
        assert_eq!(credit_issue_times(&actual.artifacts.jsonl()), expected);
    }
}

#[test]
fn ordinary_arrival_pattern_inherited_by_triggered_warmup_uses_poisson() {
    let args = [
        "--request-count",
        "6",
        "--request-rate",
        "8",
        "--random-seed",
        "42",
        "--arrival-pattern",
        "poisson",
        "--warmup-request-count",
        "2",
    ];
    let baseline = run(&args);
    baseline.assert_success();
    let expected = credit_issue_times(&baseline.artifacts.jsonl());
    for spelling in ["concurrency_burst", "CONCURRENCY-BURST"] {
        let mut variant = args;
        variant[7] = spelling;
        let actual = run(&variant);
        actual.assert_success();
        assert_request_count(&actual, 8, spelling).expect("warmup and profiling complete");
        assert_eq!(credit_issue_times(&actual.artifacts.jsonl()), expected);
        let summary = actual.artifacts.summary();
        let phases = summary["input_config"]["phases"]
            .as_array()
            .expect("phases");
        assert_eq!(phases.len(), 2);
        for phase in phases {
            assert_eq!(phase["type"], "poisson");
            assert_eq!(phase["rate"], 8.0);
        }
    }
}

#[test]
fn ordinary_arrival_pattern_without_rate_preserves_concurrency() {
    let baseline = run(&["--request-count", "6", "--concurrency", "2"]);
    baseline.assert_success();
    let expected = credit_issue_times(&baseline.artifacts.jsonl());
    assert_eq!(expected.len(), 6, "baseline credit timestamps");
    for spelling in [
        "poisson",
        "POISSON",
        "gamma",
        "GAMMA",
        "constant",
        "CONSTANT",
        "concurrency_burst",
        "CONCURRENCY-BURST",
    ] {
        let actual = run(&[
            "--request-count",
            "6",
            "--concurrency",
            "2",
            "--arrival-pattern",
            spelling,
        ]);
        actual.assert_success();
        assert_request_count(&actual, 6, spelling).expect("all requests complete");
        let issued = credit_issue_times(&actual.artifacts.jsonl());
        assert_eq!(issued.len(), 6, "{spelling} credit timestamps");
        assert_eq!(issued, expected);
        assert_concurrency_limit_respected(&actual, 2, false).expect("concurrency cap");
        let summary = actual.artifacts.summary();
        let phases = summary["input_config"]["phases"]
            .as_array()
            .expect("phases");
        assert_eq!(phases.len(), 1);
        assert_eq!(phases[0]["type"], "concurrency", "{spelling}");
        assert_eq!(phases[0]["concurrency"], 2, "{spelling}");
        assert_eq!(phases[0]["requests"], 6, "{spelling}");
        assert!(phases[0].get("rate").is_none(), "{spelling}");
    }
}

#[test]
fn ordinary_arrival_pattern_rejects_unknown_and_inapplicable_smoothness() {
    for rate in [false, true] {
        for spelling in ["unknown", "concurrencyburst", " poisson "] {
            let mut args = vec!["--arrival-pattern", spelling];
            if rate {
                args.extend(["--request-rate", "8"]);
            }
            let rejected = run(&args);
            assert!(
                !rejected.output.status.success(),
                "{spelling} must be refused"
            );
            let stderr = String::from_utf8_lossy(&rejected.output.stderr);
            assert!(
                stderr.contains(
                    "--arrival-pattern must be one of: poisson, gamma, constant, concurrency_burst"
                ),
                "{spelling}: {stderr}"
            );
        }
    }
    for spelling in ["POISSON", "CONSTANT", "CONCURRENCY-BURST"] {
        let rejected = run(&[
            "--request-rate",
            "8",
            "--arrival-pattern",
            spelling,
            "--arrival-smoothness",
            "2",
        ]);
        assert!(
            !rejected.output.status.success(),
            "smoothness requires gamma"
        );
        let stderr = String::from_utf8_lossy(&rejected.output.stderr);
        assert!(
            stderr.contains("--arrival-smoothness requires --arrival-pattern gamma"),
            "{spelling}: {stderr}"
        );
    }
}

#[test]
fn explicit_warmup_arrival_pattern_accepts_oracle_spellings() {
    for (canonical, spellings) in [
        ("poisson", &["POISSON", "PoIsSoN"][..]),
        ("gamma", &["GAMMA", "GaMmA"][..]),
        ("constant", &["CONSTANT", "CoNsTaNt"][..]),
        (
            "poisson",
            &[
                "concurrency_burst",
                "concurrency-burst",
                "CONCURRENCY_BURST",
                "CoNcUrReNcY-BuRsT",
            ][..],
        ),
    ] {
        for rate_flag in ["--warmup-request-rate", "--request-rate"] {
            let args = [
                "--request-count",
                "2",
                "--warmup-request-count",
                "6",
                rate_flag,
                "8",
                "--warmup-arrival-pattern",
                canonical,
                "--random-seed",
                "42",
                "--export-level",
                "raw",
            ];
            let baseline = run(&args);
            baseline.assert_success();
            let expected = credit_issue_times(&baseline.artifacts.raw_jsonl());
            assert_eq!(expected.len(), 8);
            for spelling in spellings {
                let mut variant = args;
                variant[7] = spelling;
                let actual = run(&variant);
                actual.assert_success();
                assert_request_count(&actual, 8, spelling).expect("both phases complete");
                assert_credits_balanced(&actual).expect("all credits settle");
                let raw = actual.artifacts.raw_jsonl();
                assert_eq!(raw.len(), 8, "{spelling}");
                assert_eq!(credit_issue_times(&raw), expected, "{spelling}");
                for record in raw {
                    assert_eq!(record["status"], 200, "{spelling}");
                    assert_eq!(record["metadata"]["was_cancelled"], false, "{spelling}");
                }
                let summary = actual.artifacts.summary();
                let phases = summary["input_config"]["phases"]
                    .as_array()
                    .expect("phases");
                assert_eq!(phases.len(), 2);
                assert_eq!(phases[0]["type"], canonical, "{spelling}");
                assert_eq!(phases[0]["rate"], 8.0, "{spelling}");
                assert_eq!(phases[0]["requests"], 6, "{spelling}");
                assert_eq!(
                    phases[1]["type"],
                    if rate_flag == "--request-rate" {
                        "poisson"
                    } else {
                        "concurrency"
                    },
                    "warmup spelling must not change profiling"
                );
            }
        }
    }
}

#[test]
fn explicit_warmup_arrival_pattern_rejects_unknown_spellings() {
    for spelling in [
        "unknown",
        "concurrencyburst",
        " poisson ",
        "po-isson",
        "CONCURRENCY--BURST",
    ] {
        let rejected = run(&[
            "--request-count",
            "2",
            "--warmup-request-count",
            "2",
            "--warmup-request-rate",
            "8",
            "--warmup-arrival-pattern",
            spelling,
        ]);
        assert!(
            !rejected.output.status.success(),
            "{spelling} must be refused"
        );
        let stderr = String::from_utf8_lossy(&rejected.output.stderr);
        assert!(stderr.contains("--warmup-arrival-pattern"), "{stderr}");
        assert!(stderr.contains(spelling), "{stderr}");
        assert!(
            stderr.contains("poisson, gamma, constant, concurrency_burst"),
            "{stderr}"
        );
        assert!(
            !rejected
                .artifacts
                .dir
                .join("profile_export_raw.jsonl")
                .exists()
        );
    }
}

#[test]
fn rate_modes_preserve_multiturn_credit_lifecycle() {
    for pattern in ["constant", "poisson", "gamma"] {
        let mut args = vec![
            "--num-sessions",
            "12",
            "--request-rate",
            "75",
            "--arrival-pattern",
            pattern,
            "--session-turns-mean",
            "4",
            "--session-turns-stddev",
            "0",
            "--random-seed",
            "42",
        ];
        if pattern == "gamma" {
            args.extend(["--arrival-smoothness", "2.0"]);
        }
        let run = run(&args);
        run.assert_success();
        assert_request_count(&run, 48, pattern).expect("all turns complete");
        assert_credits_balanced(&run).expect("balanced credits");
        assert_session_credits_match(&run, 4).expect("four turns per session");
        assert_turn_indices_sequential(&run).expect("turn indices");
        verify_no_interleaving_within_session(&run).expect("sequential session credits");
        verify_sessions_can_interleave(&run).expect("sessions interleave");
    }
}

#[test]
fn concurrency_burst_enforces_and_exercises_total_and_prefill_caps() {
    let mut config = TimingTestConfig::new(30, 0.0);
    config.concurrency = Some(6);
    config.prefill_concurrency = Some(3);
    assert_test_will_hit_concurrency_limit(&config, "burst: ").expect("total cap design");
    assert_test_will_hit_prefill_limit(&config, "burst: ").expect("prefill cap design");

    let run = run(&[
        "--num-sessions",
        "30",
        "--concurrency",
        "6",
        "--prefill-concurrency",
        "3",
    ]);
    run.assert_success();
    assert_request_count(&run, 30, "burst").expect("completed request count");
    assert_concurrency_limit_respected(&run, 6, false).expect("total cap respected");
    assert_concurrency_limit_hit(&run, 6, false).expect("total cap hit");
    assert_concurrency_limit_respected(&run, 3, true).expect("prefill cap respected");
    assert_concurrency_limit_hit(&run, 3, true).expect("prefill cap hit");
}

#[test]
fn user_centric_rate_preserves_turn_order_and_per_user_pacing() {
    let run = run(&[
        "--num-users",
        "10",
        "--num-sessions",
        "10",
        "--user-centric-rate",
        "25",
        "--session-turns-mean",
        "4",
        "--session-turns-stddev",
        "0",
    ]);
    run.assert_success();
    assert_credits_balanced(&run).expect("balanced credits");
    assert_turn_indices_sequential(&run).expect("turn ordering");
    verify_no_interleaving_within_session(&run).expect("no user overlap");

    // Python's user-centric test expects `num_users / qps`: 10 / 25 = 400ms.
    for (session, times) in session_issue_times(&run.artifacts.jsonl()) {
        for gap in times.windows(2).map(|pair| pair[1] - pair[0]) {
            assert_eq!(gap, 400_000_000, "session {session} per-user issue gap");
        }
    }
}
