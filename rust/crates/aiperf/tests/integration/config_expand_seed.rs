// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `--show-env` preview must report the root seed the run actually uses.
//!
//! `aiperf profile` fills the grouped consistent seed (42) for a sweep or a
//! multi-trial run before it executes. `aiperf config expand --show-env` and
//! `aiperf config validate --show-env` render the same resolved request, so
//! they must agree — a preview that prints `null` where the run uses `42` is
//! the tool telling the user something false.

use std::process::{Command, Output};

/// Minimal valid Config-v2 base shared by this suite.
const BASE: &str = concat!(
    "schemaVersion: \"2.0\"\n",
    "benchmark:\n",
    "  model: mock-model\n",
    "  endpoint: {url: http://localhost:8000}\n",
    "  dataset: {prompts: {isl: 8, osl: 4}}\n",
    "  phases: {type: concurrency, concurrency: 1, requests: 1}\n",
);

const SEED_ENV: &str = "AIPERF_RANDOM_SEED";

/// Run the native binary against `config_text` with `SEED_ENV` set to
/// `seed_env` (or removed when `None`).
fn run_config(args: &[&str], config_text: &str, seed_env: Option<&str>) -> Output {
    let dir = tempfile::tempdir().expect("config directory");
    let path = dir.path().join("config.yaml");
    std::fs::write(&path, config_text).expect("write config");
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command.args(args).arg(path).env_remove(SEED_ENV);
    if let Some(value) = seed_env {
        command.env(SEED_ENV, value);
    }
    command.output().expect("run native config command")
}

fn stdout_of(output: &Output) -> String {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).into_owned()
}

/// A single-cell grid sweep is still a grouped run: both previews must report
/// the seed the run uses.
#[test]
fn expand_and_profile_show_env_agree_on_the_grouped_seed() {
    let config = format!(
        "{BASE}sweep:\n  type: grid\n  parameters:\n    phases.profiling.concurrency: [1]\n"
    );
    let expand = stdout_of(&run_config(
        &["config", "expand", "--show-env"],
        &config,
        None,
    ));
    assert!(
        expand.contains("random_seed = 42"),
        "config expand --show-env must report the seed the run uses: {expand}"
    );
    let profile = stdout_of(&run_config(
        &["profile", "--show-env", "--config"],
        &config,
        None,
    ));
    assert!(
        profile.contains("random_seed = 42"),
        "profile --show-env must report the seed the run uses: {profile}"
    );
}

/// Multiple trials are a grouped run even without a sweep.
#[test]
fn expand_show_env_reports_the_grouped_seed_for_multiple_trials() {
    let config = format!("{BASE}multiRun:\n  numRuns: 2\n");
    let expand = stdout_of(&run_config(
        &["config", "expand", "--show-env"],
        &config,
        None,
    ));
    assert!(
        expand.contains("random_seed = 42"),
        "a multi-trial run uses the consistent seed: {expand}"
    );
}

/// An authored YAML seed always wins over the grouped fallback.
#[test]
fn expand_show_env_preserves_an_authored_seed() {
    let config = format!(
        "{BASE}sweep:\n  type: grid\n  parameters:\n    phases.profiling.concurrency: [1]\nrandomSeed: 7\n"
    );
    let expand = stdout_of(&run_config(
        &["config", "expand", "--show-env"],
        &config,
        None,
    ));
    assert!(
        expand.contains("random_seed = 7"),
        "an authored seed must be preserved: {expand}"
    );
    assert!(
        !expand.contains("random_seed = 42"),
        "the grouped fallback must not override an authored seed: {expand}"
    );
}

/// The environment layer's seed wins over the grouped fallback.
#[test]
fn expand_show_env_reports_an_environment_seed() {
    let config = format!(
        "{BASE}sweep:\n  type: grid\n  parameters:\n    phases.profiling.concurrency: [1]\n"
    );
    let expand = stdout_of(&run_config(
        &["config", "expand", "--show-env"],
        &config,
        Some("9"),
    ));
    assert!(
        expand.contains("random_seed = 9"),
        "an environment seed must be preserved: {expand}"
    );
}

/// `setConsistentSeed: false` is an explicit opt-out; the preview must not
/// invent a seed the run will not use.
#[test]
fn expand_show_env_respects_the_consistent_seed_opt_out() {
    let config = format!(
        "{BASE}sweep:\n  type: grid\n  parameters:\n    phases.profiling.concurrency: [1]\nmultiRun:\n  setConsistentSeed: false\n"
    );
    let expand = stdout_of(&run_config(
        &["config", "expand", "--show-env"],
        &config,
        None,
    ));
    assert!(
        expand.contains("random_seed = null"),
        "the opt-out must leave the seed unauthored: {expand}"
    );
}

/// A plain single run is not grouped, so the preview must keep reporting no
/// seed.
#[test]
fn expand_show_env_leaves_a_plain_single_run_unseeded() {
    let expand = stdout_of(&run_config(&["config", "expand", "--show-env"], BASE, None));
    assert!(
        expand.contains("random_seed = null"),
        "a plain single run authors no seed: {expand}"
    );
}
