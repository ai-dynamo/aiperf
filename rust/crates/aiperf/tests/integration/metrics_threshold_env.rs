// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The oracle's `AIPERF_METRICS_*` threshold env names override the resolved
//! run's metric thresholds; invalid values fail before expanding.

use std::process::Command;

const CONFIG: &str = "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {url: http://localhost:8000, type: chat}\n  dataset: {type: synthetic, entries: 1, prompts: {isl: 8, osl: 10}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n";
const VARIABLES: [&str; 3] = [
    "AIPERF_METRICS_USAGE_PCT_DIFF_THRESHOLD",
    "AIPERF_METRICS_OSL_MISMATCH_PCT_THRESHOLD",
    "AIPERF_METRICS_OSL_MISMATCH_MAX_TOKEN_THRESHOLD",
];

fn expand(env: &[(&str, &str)]) -> std::process::Output {
    let dir = tempfile::tempdir().expect("config directory");
    let config = dir.path().join("config.yaml");
    std::fs::write(&config, CONFIG).expect("write config");
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command.args(["config", "expand", "--full", "--format", "json"]);
    command.arg(config);
    for variable in VARIABLES {
        command.env_remove(variable);
    }
    for (variable, value) in env {
        command.env(variable, value);
    }
    command.output().expect("expand config")
}

#[test]
fn oracle_threshold_names_override_defaults_in_resolved_run() {
    for (env, expected) in [
        (vec![], [10.0, 5.0, 50.0]),
        (
            vec![
                (VARIABLES[0], "22.5"),
                (VARIABLES[1], "40"),
                (VARIABLES[2], "3"),
            ],
            [22.5, 40.0, 3.0],
        ),
    ] {
        let output = expand(&env);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let expanded: serde_json::Value = serde_json::from_slice(&output.stdout).expect("JSON");
        let benchmark = &expanded["variations"][0]["benchmark"];
        let metrics = &benchmark["metrics"];
        let console = &benchmark["export"]["console_txt"];
        for (key, value) in [
            ("usage_diff_threshold_pct", expected[0]),
            ("osl_mismatch_threshold_pct", expected[1]),
            ("osl_mismatch_max_tokens", expected[2]),
        ] {
            assert_eq!(console[key], value, "{key}: {console}");
            if !env.is_empty() {
                assert_eq!(metrics[key], value, "{key}: {metrics}");
            } else {
                assert!(metrics.get(key).is_none(), "default should remain implicit");
            }
        }
    }
}

#[test]
fn large_positive_oracle_token_caps_remain_accepted() {
    for (value, expected) in [
        ("9007199254740993", 9007199254740993_u64 as f64),
        ("18446744073709551615", u64::MAX as f64),
        (
            "99999999999999999999999999999999999999999999999999999",
            u64::MAX as f64,
        ),
    ] {
        let output = expand(&[(VARIABLES[2], value)]);
        assert!(
            output.status.success(),
            "{value}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let expanded: serde_json::Value = serde_json::from_slice(&output.stdout).expect("JSON");
        let benchmark = &expanded["variations"][0]["benchmark"];
        assert_eq!(
            benchmark["metrics"]["osl_mismatch_max_tokens"].as_f64(),
            Some(expected),
            "{value}: {benchmark}"
        );
        assert_eq!(
            benchmark["export"]["console_txt"]["osl_mismatch_max_tokens"].as_f64(),
            Some(expected),
            "{value}: {benchmark}"
        );
    }
}

#[test]
fn fractional_oracle_token_cap_is_accepted_like_the_cli_flag() {
    // The option is an `f64` and its declaration-owned validator accepts any
    // finite value `>= 1`, so `--osl-mismatch-max-tokens 1.5` is accepted. The
    // environment layer must not be the one authoring surface that refuses the
    // same value, or a container cannot express a configuration the CLI can.
    let output = expand(&[(VARIABLES[2], "1.5")]);
    assert!(
        output.status.success(),
        "1.5: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let expanded: serde_json::Value = serde_json::from_slice(&output.stdout).expect("JSON");
    let benchmark = &expanded["variations"][0]["benchmark"];
    assert_eq!(
        benchmark["metrics"]["osl_mismatch_max_tokens"].as_f64(),
        Some(1.5),
        "{benchmark}"
    );
    assert_eq!(
        benchmark["export"]["console_txt"]["osl_mismatch_max_tokens"].as_f64(),
        Some(1.5),
        "{benchmark}"
    );
}

#[test]
fn invalid_thresholds_fail_before_expanding() {
    for (variable, value) in [
        (VARIABLES[0], "NaN"),
        (VARIABLES[0], "101"),
        (VARIABLES[1], "-1"),
        (VARIABLES[2], "0"),
        (VARIABLES[2], "0.5"),
        (VARIABLES[2], "-1"),
        (VARIABLES[2], "not-an-integer"),
    ] {
        let output = expand(&[(variable, value)]);
        assert!(!output.status.success(), "accepted {variable}={value}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains(variable),
            "missing variable name in: {stderr}"
        );
    }
}
