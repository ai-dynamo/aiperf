// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The public timing-plane environment overrides:
//! the oracle's `AIPERF_TIMING_CANCEL_DRAIN_TIMEOUT` (1..=300s, default 10)
//! and `AIPERF_TIMING_RATE_RAMP_UPDATE_INTERVAL` (0.01..=10s, default 0.1)
//! map through `aiperf-env` with the oracle's float() spelling set
//! (underscores/whitespace/exponent forms), are validated at startup
//! regardless of consumption (the oracle's `Environment` initialization
//! semantics), hard-error naming the variable on an invalid value, and leave
//! the default run byte-unchanged when unset.

#[cfg(unix)]
use crate::common::*;

#[cfg(unix)]
use aiperf_mock_server::config::MockServerConfig;

/// Every run constructs phase runners, which read the drain override.
#[cfg(unix)]
const RUN_ARGS: &str = "--endpoint-type chat --streaming --request-count 4 --concurrency 1 \
     --workers-max 1 --ui none --tokenizer builtin --synthetic-input-tokens-mean 32 \
     --synthetic-input-tokens-stddev 0 --output-tokens-mean 8 --output-tokens-stddev 0";

#[cfg(unix)]
#[tokio::test]
async fn cancel_drain_timeout_env_rejects_invalid_values_naming_the_variable() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        workers: 1,
        ..MockServerConfig::default()
    })
    .await;
    let r = h.run_env(
        &format!("--model {DEFAULT_MODEL} --url {} {RUN_ARGS}", h.mock.url),
        &[("AIPERF_TIMING_CANCEL_DRAIN_TIMEOUT", "bogus")],
    );
    assert!(!r.success(), "an invalid drain timeout must fail the run");
    assert!(
        r.stderr.contains("AIPERF_TIMING_CANCEL_DRAIN_TIMEOUT"),
        "the rejection must name the variable; stderr:\n{}",
        r.stderr
    );
}

#[cfg(unix)]
#[tokio::test]
async fn cancel_drain_timeout_env_override_is_accepted_and_out_of_range_rejected() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        workers: 1,
        ..MockServerConfig::default()
    })
    .await;
    let args = format!("--model {DEFAULT_MODEL} --url {} {RUN_ARGS}", h.mock.url);
    let ok = h.run_env(&args, &[("AIPERF_TIMING_CANCEL_DRAIN_TIMEOUT", "2")]);
    assert!(ok.success(), "a valid override runs: {}", ok.stderr);
    // The oracle's range is 1..=300 seconds; 0.5 hard-errors.
    let low = h.run_env(&args, &[("AIPERF_TIMING_CANCEL_DRAIN_TIMEOUT", "0.5")]);
    assert!(!low.success(), "a below-range override must fail the run");
    assert!(
        low.stderr.contains("AIPERF_TIMING_CANCEL_DRAIN_TIMEOUT"),
        "the rejection must name the variable; stderr:\n{}",
        low.stderr
    );
    // The oracle's float() spelling set applies: `1_0` parses as 10.0
    // (probed live against pinned 62510dc2b).
    let underscored = h.run_env(&args, &[("AIPERF_TIMING_CANCEL_DRAIN_TIMEOUT", "1_0")]);
    assert!(
        underscored.success(),
        "the oracle's underscore spelling runs: {}",
        underscored.stderr
    );
}

/// Build run args driving a request-rate series so the profiling phase
/// constructs the rate-series driver that reads the ramp-interval override.
/// The series file lives in the harness-owned artifact tempdir, which
/// outlives the run.
#[cfg(unix)]
fn series_args(h: &AIPerfHarness) -> String {
    let series = h.artifact_dir.path().join("series.json");
    std::fs::write(&series, r#"[{"time_s":0,"qps":4},{"time_s":1,"qps":4}]"#)
        .expect("write rate series");
    format!(
        "--model {DEFAULT_MODEL} --url {} {RUN_ARGS} --arrival-pattern constant \
         --request-rate-series {}",
        h.mock.url,
        series.display()
    )
}

#[cfg(unix)]
#[tokio::test]
async fn rate_ramp_update_interval_env_rejects_invalid_values_naming_the_variable() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        workers: 1,
        ..MockServerConfig::default()
    })
    .await;
    let args = series_args(&h);
    for raw in ["bogus", "0.001", "20"] {
        let r = h.run_env(&args, &[("AIPERF_TIMING_RATE_RAMP_UPDATE_INTERVAL", raw)]);
        assert!(
            !r.success(),
            "an invalid ramp interval ({raw:?}) must fail the run"
        );
        assert!(
            r.stderr.contains("AIPERF_TIMING_RATE_RAMP_UPDATE_INTERVAL"),
            "the rejection must name the variable; stderr:\n{}",
            r.stderr
        );
    }
    // Startup validation (the oracle validates both knobs at `Environment`
    // initialization regardless of consumption): an invalid cadence fails the
    // run even when no ramp or series is configured to consume it.
    let plain = format!("--model {DEFAULT_MODEL} --url {} {RUN_ARGS}", h.mock.url);
    let unconsumed = h.run_env(
        &plain,
        &[("AIPERF_TIMING_RATE_RAMP_UPDATE_INTERVAL", "bogus")],
    );
    assert!(
        !unconsumed.success(),
        "an invalid cadence must fail at startup without any consumer"
    );
    assert!(
        unconsumed
            .stderr
            .contains("AIPERF_TIMING_RATE_RAMP_UPDATE_INTERVAL"),
        "the rejection must name the variable; stderr:\n{}",
        unconsumed.stderr
    );
}

#[cfg(unix)]
#[tokio::test]
async fn rate_ramp_update_interval_env_override_is_accepted() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        workers: 1,
        ..MockServerConfig::default()
    })
    .await;
    let ok = h.run_env(
        &series_args(&h),
        &[("AIPERF_TIMING_RATE_RAMP_UPDATE_INTERVAL", "0.5")],
    );
    assert!(ok.success(), "a valid override runs: {}", ok.stderr);
    // The oracle's float() spelling set applies: `0.0_1` parses as 0.01
    // (probed live against pinned 62510dc2b).
    let underscored = h.run_env(
        &series_args(&h),
        &[("AIPERF_TIMING_RATE_RAMP_UPDATE_INTERVAL", "0.0_1")],
    );
    assert!(
        underscored.success(),
        "the oracle's underscore spelling runs: {}",
        underscored.stderr
    );
}

#[cfg(unix)]
#[tokio::test]
async fn record_checkpoint_interval_env_validates_at_startup_and_zero_is_accepted() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        workers: 1,
        ..MockServerConfig::default()
    })
    .await;
    let args = format!("--model {DEFAULT_MODEL} --url {} {RUN_ARGS}", h.mock.url);
    for raw in ["bogus", "-0.1", "3600.1"] {
        let result = h.run_env(&args, &[("AIPERF_RECORD_CHECKPOINT_INTERVAL", raw)]);
        assert!(
            !result.success(),
            "invalid checkpoint interval {raw:?} must fail even on a non-Kubernetes run"
        );
        assert!(
            result.stderr.contains("AIPERF_RECORD_CHECKPOINT_INTERVAL"),
            "the rejection must name the variable; stderr:\n{}",
            result.stderr
        );
    }
    let disabled = h.run_env(&args, &[("AIPERF_RECORD_CHECKPOINT_INTERVAL", "0")]);
    assert!(
        disabled.success(),
        "zero disables checkpointing without affecting a local run: {}",
        disabled.stderr
    );
    assert!(
        !disabled
            .artifacts
            .dir
            .join("checkpoints/profile_export_partial.json")
            .exists(),
        "a non-Kubernetes run never creates the checkpoint"
    );
}
