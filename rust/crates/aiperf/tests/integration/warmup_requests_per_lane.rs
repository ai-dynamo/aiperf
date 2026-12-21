// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `--warmup-requests-per-lane` authoring and its exclusivity with
//! `--agentic-cache-warmup-duration`. Ports SemiAnalysis agentx-harness
//! `4437cbe3` (limits are exclusive) and `996eca9d` (additive to primers).

use std::fs;
use std::path::Path;
use std::process::Command;

use serde_json::{Value, json};

fn write_weka_trace(path: &Path) {
    // Ten turns, not two: a conversation short enough that its t*-salted
    // primer rewrite has no boundary content falls back to dispatching the
    // *entire* original graph as the warmup primer (see
    // `GraphPressureRecycle::run`'s `is_primer` fallback in
    // `graph_phase_runtime.rs`), which fully drains it before profiling ever
    // resumes it — an orthogonal, pre-existing graph-engine limitation (it
    // reproduces identically under the older `agentic_cache_warmup_duration`
    // warmup, not just this budget) that this fixture sidesteps rather than
    // fixes.
    let requests: Vec<Value> = (0..10)
        .map(|i| {
            json!({"t": i as f64, "type": "s", "model": "mock-model", "in": 16, "out": 4,
                   "hash_ids": [i + 1], "api_time": 0.05, "ttft": 0.02})
        })
        .collect();
    let trace = json!({
        "id": "trace-1",
        "models": ["mock-model"],
        "block_size": 16,
        "hash_id_scope": "local",
        "requests": requests,
    });
    fs::write(path, format!("{trace}\n")).expect("write weka trace fixture");
}

fn write_config(path: &Path, trace: &Path, artifact_dir: &Path, warmup: &str) {
    fs::write(
        path,
        format!(
            "schemaVersion: \"2.0\"\n\
             benchmark:\n\
             \x20 model: mock-model\n\
             \x20 tokenizer:\n\
             \x20   name: cl100k_base\n\
             \x20 endpoint:\n\
             \x20   type: chat\n\
             \x20   url: http://127.0.0.1:9\n\
             \x20   streaming: true\n\
             \x20 transport:\n\
             \x20   type: dry_run\n\
             \x20   ttft_ms: 1\n\
             \x20   itl_ms: 1\n\
             \x20 dataset:\n\
             \x20   type: file\n\
             \x20   path: {trace}\n\
             \x20   format: weka_trace\n\
             \x20 phases:\n\
             {warmup}\
             \x20   - name: profiling\n\
             \x20     type: concurrency\n\
             \x20     requests: 1\n\
             \x20     concurrency: 1\n\
             \x20 artifacts:\n\
             \x20   dir: {artifacts}\n",
            trace = trace.display(),
            artifacts = artifact_dir.display(),
        ),
    )
    .expect("write config fixture");
}

fn projected_phases(warmup: &str, extra: &[&str]) -> Value {
    let scratch = tempfile::tempdir().expect("tempdir");
    let trace = scratch.path().join("weka.jsonl");
    let config = scratch.path().join("config.yaml");
    let artifact_dir = scratch.path().join("artifacts");
    write_weka_trace(&trace);
    write_config(&config, &trace, &artifact_dir, warmup);

    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command.args([
        "profile",
        "--config",
        config.to_str().expect("config path utf8"),
        "--replay-engine",
        "graph",
    ]);
    command.args(extra);
    // Not asserted here: whether the run as a whole reaches
    // `output.status.success()`. This scope covers authoring and the
    // additive budget math (`total_warmup_requests`, unit-tested in
    // `rust/runtime/tests/warmup_budget.rs`); it does not cover the graph
    // engine's warmup-to-profiling handoff, which can independently fail on
    // a short fixture (see `write_weka_trace`). The projected phase config
    // is written to the summary export before dispatch begins either way.
    let _output = command.output().expect("spawn aiperf profile --config");
    let summary: Value = serde_json::from_slice(
        &fs::read(artifact_dir.join("profile_export_aiperf.json")).expect("read summary export"),
    )
    .expect("summary export is valid JSON");
    summary["input_config"]["phases"].clone()
}

fn phase_named<'a>(phases: &'a Value, name: &str) -> &'a Value {
    phases
        .as_array()
        .expect("resolved phase list")
        .iter()
        .find(|phase| phase["name"] == name)
        .unwrap_or_else(|| panic!("resolved config lacks a {name} phase: {phases}"))
}

#[test]
fn a_flag_authored_budget_reaches_the_phase() {
    // The CLI flag lands on the profiling phase itself: the engine reads
    // `warmup_requests_per_lane` from the profiling phase
    // (the engine's graph phase runtime), and the scheduler-synthesized
    // `agentic.warmup` phase is runtime-only — it never appears in the
    // resolved config.
    let phases = projected_phases("", &["--warmup-requests-per-lane", "4"]);
    assert_eq!(
        phase_named(&phases, "profiling")["warmup_requests_per_lane"],
        4
    );
}

#[test]
fn a_config_authored_budget_reaches_the_phase() {
    let phases = projected_phases(
        "\x20   - name: warmup\n\
         \x20     type: concurrency\n\
         \x20     concurrency: 1\n\
         \x20     warmup_requests_per_lane: 4\n",
        &[],
    );
    assert_eq!(
        phase_named(&phases, "warmup")["warmup_requests_per_lane"],
        4
    );
}

fn assert_mixed_warmup_limits_fail(warmup: &str, extra: &[&str]) {
    let scratch = tempfile::tempdir().expect("tempdir");
    let trace = scratch.path().join("weka.jsonl");
    let config = scratch.path().join("config.yaml");
    let artifact_dir = scratch.path().join("artifacts");
    write_weka_trace(&trace);
    write_config(&config, &trace, &artifact_dir, warmup);

    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command.args([
        "profile",
        "--config",
        config.to_str().expect("config path utf8"),
        "--replay-engine",
        "graph",
    ]);
    command.args(extra);
    let output = command.output().expect("spawn aiperf profile --config");
    assert!(
        !output.status.success(),
        "mutually exclusive limits must fail"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("agentic_cache_warmup_duration")
            && stderr.contains("warmup_requests_per_lane"),
        "error must name both config spellings: {stderr}"
    );
}

#[test]
fn a_yaml_duration_and_cli_budget_are_mutually_exclusive() {
    assert_mixed_warmup_limits_fail(
        "\x20   - name: warmup\n\
         \x20     type: concurrency\n\
         \x20     concurrency: 1\n\
         \x20     agentic_cache_warmup_duration: 30\n",
        &["--warmup-requests-per-lane", "4"],
    );
}

#[test]
fn a_yaml_budget_and_cli_duration_are_mutually_exclusive() {
    assert_mixed_warmup_limits_fail(
        "\x20   - name: warmup\n\
         \x20     type: concurrency\n\
         \x20     concurrency: 1\n\
         \x20     warmup_requests_per_lane: 4\n",
        &["--agentic-cache-warmup-duration", "30"],
    );
}

#[test]
fn the_two_warmup_limits_are_mutually_exclusive() {
    let scratch = tempfile::tempdir().expect("tempdir");
    let trace = scratch.path().join("weka.jsonl");
    let config = scratch.path().join("config.yaml");
    let artifact_dir = scratch.path().join("artifacts");
    write_weka_trace(&trace);
    write_config(&config, &trace, &artifact_dir, "");

    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--config",
        config.to_str().expect("config path utf8"),
        "--replay-engine",
        "graph",
        "--warmup-requests-per-lane",
        "4",
        "--agentic-cache-warmup-duration",
        "30",
    ])
    .output()
    .expect("spawn aiperf profile --config");
    assert!(
        !output.status.success(),
        "mutually exclusive limits must fail"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("agentic_cache_warmup_duration")
            && stderr.contains("warmup_requests_per_lane"),
        "error must name both config spellings: {stderr}"
    );
}
