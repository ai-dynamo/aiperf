// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public recorded-agent flags reach the native Config-v2 request.

use std::fs;
use std::path::Path;
use std::process::Command;

use serde_json::Value;

fn resolved_input(artifact_dir: &Path) -> Value {
    fs::read_dir(artifact_dir)
        .expect("read artifact directory")
        .filter_map(Result::ok)
        .filter_map(|entry| fs::read(entry.path()).ok())
        .filter_map(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .find_map(|document| document.get("input_config").cloned())
        .expect("find resolved input_config summary")
}

/// A request-bounded recorded-agent replay with an authored timing warmup
/// must not crash: the per-trace `<trace>::warmup` requests run ahead of the
/// admitted profiling trace and stay outside the request budget, so "graph
/// trace `<id>::warmup` issued a node before admission or after completion"
/// never fires.
#[test]
fn request_bounded_trajectory_replay_with_warmup_passes_does_not_crash() {
    let artifacts = tempfile::tempdir().expect("temporary artifact directory");
    let attempt = Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../workloads/tests/input/fixtures/recorded_agent_session_import/aiperf_trajectory/trial-0",
    );
    let config = format!(
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  tokenizer:\n    name: builtin\n  endpoint:\n    url: \"http://127.0.0.1:1/v1\"\n    type: chat\n  dataset:\n    type: file\n    path: \"{}\"\n    format: agent_recording\n    graph:\n      sourceFormat: aiperf_trajectory\n      warmupPasses: 1\n  phases:\n    - type: concurrency\n      concurrency: 1\n      requests: 1\n",
        attempt.display()
    );
    let config_path = artifacts.path().join("config.yaml");
    fs::write(&config_path, config).expect("write config");
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--config",
        config_path.to_str().expect("UTF-8 config path"),
        "--dry-run",
        "--dry-run-clock",
        "sim",
        "--output-artifact-dir",
        artifacts.path().to_str().expect("UTF-8 artifact path"),
    ])
    .output()
    .expect("spawn native profile");

    assert!(
        output.status.success(),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}

/// The native trajectory route's flat flags (`--graph-recording-source
/// aiperf_trajectory` over a committed Full-mode trial directory) resolve
/// and import: the dry run prepares the dataset plan, so the fixture's
/// recorded call lowers into the resolved input.
#[test]
fn public_profile_authors_aiperf_trajectory_replay() {
    let artifacts = tempfile::tempdir().expect("temporary artifact directory");
    let attempt = Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../workloads/tests/input/fixtures/recorded_agent_session_import/aiperf_trajectory/trial-0",
    );
    let output = Command::new(crate::native_executable::binary(env!(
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
        "--concurrency",
        "1",
        "--request-count",
        "1",
        "--output-artifact-dir",
        artifacts.path().to_str().expect("UTF-8 artifact path"),
        "--input-file",
        attempt.to_str().expect("UTF-8 attempt path"),
        "--graph-format",
        "agent_recording",
        "--graph-recording-source",
        "aiperf_trajectory",
    ])
    .output()
    .expect("spawn native profile");

    assert!(
        output.status.success(),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let graph = &resolved_input(artifacts.path())["datasets"][0]["graph"];
    assert_eq!(graph["source_format"], "aiperf_trajectory");
}
