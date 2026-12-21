// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! A trajectory bound must move the `t*` window and nothing else.
//!
//! The synthesis block preserves recorded gaps by default. Generated trajectory
//! windows must not introduce a cap; explicit WEKA caps are profiling runtime
//! watchdogs, never load-time rewrites. Config, CLI and scenario projections
//! all preserve that contract.

use std::fs;
use std::path::Path;
use std::process::Command;

use serde_json::{Value, json};

/// One WEKA trace whose recorded gaps are short enough that the run completes
/// with or without idle-gap compression; the cap is read off the projection,
/// not inferred from timing.
fn write_weka_trace(path: &Path) {
    let leaf = |t: f64, hash: u64| {
        json!({
            "t": t, "type": "s", "model": "m", "in": 16, "out": 4,
            "hash_ids": [hash], "api_time": 0.05, "ttft": 0.02
        })
    };
    let trace = json!({
        "id": "trace-1",
        "models": ["m"],
        "block_size": 16,
        "hash_id_scope": "local",
        "requests": [leaf(0.0, 1), leaf(1.0, 2), leaf(2.0, 3), leaf(3.0, 4)],
    });
    fs::write(path, format!("{trace}\n")).expect("write weka trace fixture");
}

/// A dry-run WEKA replay, optionally carrying a root-authored window and an
/// authored `dataset.synthesis:` block (given as its body lines).
fn write_config(
    path: &Path,
    trace: &Path,
    artifact_dir: &Path,
    window: bool,
    synthesis_body: Option<&str>,
) {
    let window = if window {
        "\x20 trajectoryStartMinRatio: 0.4\n\x20 trajectoryStartMaxRatio: 0.6\n"
    } else {
        ""
    };
    let synthesis = synthesis_body
        .map(|body| format!("\x20   synthesis:\n\x20     {body}\n"))
        .unwrap_or_default();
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
             {window}\
             \x20 dataset:\n\
             \x20   type: file\n\
             \x20   path: {trace}\n\
             \x20   format: weka_trace\n\
             {synthesis}\
             \x20 phases:\n\
             \x20   type: concurrency\n\
             \x20   requests: 2\n\
             \x20   concurrency: 1\n\
             \x20 artifacts:\n\
             \x20   dir: {artifacts}\n",
            trace = trace.display(),
            artifacts = artifact_dir.display(),
        ),
    )
    .expect("write weka config fixture");
}

/// Run the config and return its exported resolved authoring.
fn projected_input_config(window: bool, synthesis_body: Option<&str>, extra: &[&str]) -> Value {
    let scratch = tempfile::tempdir().expect("tempdir");
    let trace = scratch.path().join("weka.jsonl");
    let config = scratch.path().join("config.yaml");
    let artifact_dir = scratch.path().join("artifacts");
    write_weka_trace(&trace);
    write_config(&config, &trace, &artifact_dir, window, synthesis_body);

    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command.args([
        "profile",
        "--config",
        config.to_str().expect("config path utf8"),
    ]);
    command.args(extra);
    let output = command.output().expect("spawn aiperf profile --config");
    assert!(
        output.status.success(),
        "weka dry-run replay failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );

    let summary: Value = serde_json::from_slice(
        &fs::read(artifact_dir.join("profile_export_aiperf.json")).expect("read summary export"),
    )
    .expect("summary export is valid JSON");
    summary["input_config"].clone()
}

/// The artifact omits unauthored null defaults; neither absence nor null arms a cap.
fn assert_cap_authored_away(synthesis: &Value) {
    assert!(
        synthesis["idle_gap_cap_seconds"].is_null(),
        "moving the t* window must not warp replay timing: {synthesis}"
    );
}

#[test]
fn a_root_authored_window_does_not_arm_the_idle_gap_cap() {
    let config = projected_input_config(true, None, &[]);
    assert_eq!(config["trajectory_start_max_ratio"], 0.6);
    assert_cap_authored_away(&config["datasets"][0]["synthesis"]);
}

#[test]
fn a_flag_authored_window_does_not_arm_the_idle_gap_cap() {
    let config = projected_input_config(
        false,
        None,
        &[
            "--trajectory-start-min-ratio",
            "0.4",
            "--trajectory-start-max-ratio",
            "0.6",
        ],
    );
    assert_eq!(config["trajectory_start_max_ratio"], 0.6);
    assert_cap_authored_away(&config["datasets"][0]["synthesis"]);
}

/// The cap stays authorable: a `dataset.synthesis:` block the user wrote keeps
/// its own value alongside the window.
#[test]
fn an_authored_idle_gap_cap_survives_the_window() {
    let config = projected_input_config(true, Some("idleGapCapSeconds: 9.0"), &[]);
    assert_eq!(
        config["datasets"][0]["synthesis"]["idle_gap_cap_seconds"],
        9.0
    );
    assert_eq!(config["trajectory_start_max_ratio"], 0.6);
}

/// An authored block without a cap preserves the uncapped replay default.
#[test]
fn an_authored_block_without_a_cap_stays_uncapped() {
    let config = projected_input_config(true, Some("speedupRatio: 1.0"), &[]);
    assert_cap_authored_away(&config["datasets"][0]["synthesis"]);
    assert_eq!(config["trajectory_start_max_ratio"], 0.6);
}

#[test]
fn absent_and_null_trace_caps_preserve_a_hundred_second_gap() {
    for synthesis in ["", "    synthesis:\n      idleGapCapSeconds: null\n"] {
        let scratch = tempfile::tempdir().unwrap();
        let trace = scratch.path().join("trace.json");
        let artifacts = scratch.path().join("artifacts");
        let config = scratch.path().join("config.yaml");
        fs::write(
            &trace,
            json!({
                "id": "no-cap-root", "models": ["test-model"], "block_size": 16,
                "hash_id_scope": "local", "tool_tokens": 0, "system_tokens": 0,
                "requests": [
                    {"t":0.0,"type":"s","model":"test-model","in":16,"out":4,
                     "hash_ids":[1],"api_time":0.05,"ttft":0.02},
                    {"t":100.0,"type":"s","model":"test-model","in":32,"out":4,
                     "hash_ids":[1,2],"api_time":0.05,"ttft":0.02}
                ]
            })
            .to_string(),
        )
        .unwrap();
        fs::write(&config, format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: test-model\n  tokenizer:\n    name: builtin\n  endpoint:\n    url: http://127.0.0.1:9\n    type: chat\n    streaming: true\n  transport:\n    type: dry_run\n    clock: sim\n    latency_model: recorded\n    ttft_jitter_cv: 0.0\n    itl_jitter_cv: 0.0\n  trajectoryStartMinRatio: 0.0\n  trajectoryStartMaxRatio: 0.0\n  dataset:\n    type: file\n    path: {}\n    format: weka_trace\n{synthesis}  phases:\n    - name: profiling\n      type: concurrency\n      requests: 2\n      concurrency: 1\n  artifacts:\n    dir: {}\n    records: [jsonl]\n",
            trace.display(), artifacts.display()
        )).unwrap();
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .env("HF_HUB_OFFLINE", "1")
        .args([
            "profile",
            "--config",
            config.to_str().unwrap(),
            "--replay-engine",
            "trajectory",
            "--dispatch",
            "centralized",
            "--ui",
            "none",
        ])
        .output()
        .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let summary: Value = serde_json::from_slice(
            &fs::read(artifacts.join("profile_export_aiperf.json")).unwrap(),
        )
        .unwrap();
        assert!(
            summary["input_config"]["datasets"][0]["synthesis"]["idle_gap_cap_seconds"].is_null()
        );
        let duration = summary["benchmark_duration"]["avg"].as_f64().unwrap();
        assert!(
            (99.9..100.2).contains(&duration),
            "uncapped trajectory duration={duration}; synthesis={synthesis:?}"
        );
    }
}

/// The third door: `--scenario inferencex-agentx-mvp` locks the trajectory pair
/// and the cache-bust target, so it materializes a synthesis block on a run
/// that authored none. That block must author the cap away exactly as the
/// config and flag doors do.
fn scenario_locked_window_projection(inter_turn_cap: Option<&str>) -> Value {
    let scratch = tempfile::tempdir().expect("tempdir");
    let trace = scratch.path().join("weka.jsonl");
    let artifact_dir = scratch.path().join("artifacts");
    write_weka_trace(&trace);

    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command.args([
        "profile",
        "-m",
        "mock-model",
        "--endpoint-type",
        "chat",
        "--url",
        "http://127.0.0.1:9",
        "--tokenizer",
        "cl100k_base",
        "--dry-run",
        "--input-file",
        trace.to_str().expect("trace path utf8"),
        "--custom-dataset-type",
        "weka_trace",
        "--scenario",
        "inferencex-agentx-mvp",
        "--replay-engine",
        // Exercise the trajectory capped override and the graph uncapped baseline.
        if inter_turn_cap.is_some() {
            "trajectory"
        } else {
            "graph"
        },
        // Offline smoke test: the scenario cannot verify corpus identity
        // for a local trace file.
        "--unsafe-override",
        // The scenario locks the window to the whole span and samples t*
        // from it; pin the draw so the replay prefix is the same every run.
        "--random-seed",
        "7",
        "--request-count",
        "2",
        "--concurrency",
        "1",
        "--artifact-dir",
        artifact_dir.to_str().expect("artifact dir utf8"),
    ]);
    if let Some(cap) = inter_turn_cap {
        command.args([
            "--inter-turn-delay-cap-seconds",
            cap,
            "--dispatch",
            "centralized",
        ]);
    }
    let output = command.output().expect("spawn aiperf profile");
    // Two requests deliberately cannot cover the scenario's 1800-second
    // window. Its coverage refusal must still retain the resolved authoring.
    assert_eq!(output.status.code(), Some(1));
    let diagnostics = format!(
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    assert!(
        diagnostics.contains("insufficient_profile_metric_coverage"),
        "scenario weka dry-run replay failed for an unexpected reason:\n{diagnostics}"
    );
    assert!(
        !diagnostics.contains("results_ready_marker_failed"),
        "the coverage verdict must not be masked by a second readiness publication:\n{diagnostics}"
    );
    let ready: Value = serde_json::from_slice(
        &fs::read(artifact_dir.join(".aiperf_results_ready.json"))
            .expect("coverage failure publishes readiness exactly once"),
    )
    .expect("coverage ready marker is valid JSON");
    assert_eq!(ready["partial"], false, "{ready}");
    assert!(
        ready["failed_exporters"].is_null(),
        "a coverage-only marker has no failed exporter field: {ready}"
    );
    serde_json::from_slice(
        &fs::read(artifact_dir.join("profile_export_aiperf.json")).expect("read summary export"),
    )
    .expect("summary export is valid JSON")
}

#[test]
fn a_scenario_locked_window_does_not_arm_the_idle_gap_cap() {
    let summary = scenario_locked_window_projection(None);
    let synthesis = summary["input_config"]["datasets"][0]["synthesis"].clone();
    assert_eq!(
        summary["input_config"]["trajectory_start_max_ratio"], 1.0,
        "{summary}"
    );
    assert!(
        summary["input_config"]["datasets"][0]["options"]["inter_turn_delay_cap_seconds"].is_null(),
        "{summary}"
    );
    assert_cap_authored_away(&synthesis);
}

#[test]
fn mvp_inter_turn_delay_cap_override_exports_submission_invalid() {
    let summary = scenario_locked_window_projection(Some("1.5"));
    assert_eq!(
        summary["input_config"]["datasets"][0]["options"]["inter_turn_delay_cap_seconds"],
        1.5
    );
    assert_eq!(summary["metadata"]["submission_valid"], false, "{summary}");
}
