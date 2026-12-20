// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Telemetry flags and cadence settings must validate like the Python oracle.

use std::path::Path;
use std::process::{Command, Output};

fn run_dry_profile(artifact_dir: &Path, extra: &[&str], env: &[(&str, &str)]) -> Output {
    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--model",
        "mock-model",
        "--tokenizer",
        "builtin",
        "--dry-run",
        "--dry-run-clock",
        "sim",
        "--request-count",
        "1",
        "--concurrency",
        "1",
        "--output-artifact-dir",
        artifact_dir.to_str().expect("UTF-8 artifact path"),
    ])
    .args(extra)
    .env_remove("AIPERF_GPU_COLLECTION_INTERVAL")
    .env_remove("AIPERF_SERVER_METRICS_COLLECTION_INTERVAL")
    .env_remove("AIPERF_SERVER_METRICS_COLLECTION_FLUSH_PERIOD")
    .env_remove("AIPERF_SERVER_METRICS_WARMUP_BOUNDARY_TIMEOUT")
    .envs(env.iter().copied())
    .output()
    .expect("spawn native profile")
}

fn assert_rejected(output: &Output, needle: &str) {
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success(),
        "profile unexpectedly succeeded:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains(needle) || stdout.contains(needle),
        "missing {needle:?}:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
}

#[test]
fn server_metrics_and_no_server_metrics_are_mutually_exclusive() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(
        artifacts.path(),
        &[
            "--server-metrics",
            "http://127.0.0.1:9/metrics",
            "--no-server-metrics",
        ],
        &[],
    );
    assert_rejected(
        &output,
        "Cannot use both --no-server-metrics and --server-metrics together",
    );
}

#[test]
fn unknown_gpu_telemetry_keyword_is_rejected_not_treated_as_a_url() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(artifacts.path(), &["--gpu-telemetry", "pynvm"], &[]);
    assert_rejected(&output, "Invalid GPU telemetry item: pynvm");
}

/// A bare `--gpu-telemetry` is accepted as "enable the default
/// collection" by the binary itself, both as the final argv token and ahead of
/// another flag, and the dry run announces that it suppressed it.
#[test]
fn bare_gpu_telemetry_is_accepted_and_its_dry_run_suppression_is_announced() {
    for extra in [
        &["--gpu-telemetry"][..],
        &["--gpu-telemetry", "--no-server-metrics"],
    ] {
        let artifacts = tempfile::tempdir().expect("artifact directory");
        let output = run_dry_profile(artifacts.path(), extra, &[]);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "{extra:?} must be accepted:\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        // `aiperf profile` routes its console log stream to stdout; the
        // pre-handoff stderr echo only covers the run phase, after planning.
        assert!(
            format!("{stdout}{stderr}").contains("--dry-run suppresses GPU telemetry collection"),
            "{extra:?} must announce the suppressed GPU telemetry:\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
    }
}

#[test]
fn missing_gpu_metrics_csv_is_rejected_at_parse_time() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let missing = artifacts.path().join("absent-metrics.csv");
    let missing = missing.to_str().expect("UTF-8 path");
    let output = run_dry_profile(artifacts.path(), &["--gpu-telemetry", missing], &[]);
    assert_rejected(&output, &format!("GPU metrics file not found: {missing}"));
}

#[test]
fn collection_interval_environment_is_validated_like_python_settings() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(
        artifacts.path(),
        &[],
        &[("AIPERF_GPU_COLLECTION_INTERVAL", "0.001")],
    );
    assert_rejected(&output, "AIPERF_GPU_COLLECTION_INTERVAL must be between");

    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(
        artifacts.path(),
        &[],
        &[("AIPERF_SERVER_METRICS_COLLECTION_INTERVAL", "fast")],
    );
    assert_rejected(
        &output,
        "AIPERF_SERVER_METRICS_COLLECTION_INTERVAL must be a finite number of seconds",
    );

    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(
        artifacts.path(),
        &[],
        &[
            ("AIPERF_GPU_COLLECTION_INTERVAL", "0.5"),
            ("AIPERF_SERVER_METRICS_COLLECTION_INTERVAL", "0.25"),
        ],
    );
    assert!(
        output.status.success(),
        "in-range intervals must be accepted:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );

    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(
        artifacts.path(),
        &[],
        &[("AIPERF_SERVER_METRICS_COLLECTION_FLUSH_PERIOD", "31")],
    );
    assert_rejected(
        &output,
        "AIPERF_SERVER_METRICS_COLLECTION_FLUSH_PERIOD must be between",
    );

    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(
        artifacts.path(),
        &[],
        &[("AIPERF_SERVER_METRICS_WARMUP_BOUNDARY_TIMEOUT", "3601")],
    );
    assert_rejected(
        &output,
        "AIPERF_SERVER_METRICS_WARMUP_BOUNDARY_TIMEOUT must be between",
    );

    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(
        artifacts.path(),
        &[],
        &[
            ("AIPERF_SERVER_METRICS_COLLECTION_FLUSH_PERIOD", "0"),
            ("AIPERF_SERVER_METRICS_WARMUP_BOUNDARY_TIMEOUT", "0"),
        ],
    );
    assert!(
        output.status.success(),
        "zero flush and derived barrier budget must be accepted:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}
