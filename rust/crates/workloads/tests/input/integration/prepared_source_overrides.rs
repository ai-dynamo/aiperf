// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use aiperf_core::config::model::BenchmarkRun;
use aiperf_workloads::input::prepared_source::PreparedSourceOverrides;

fn file_run() -> BenchmarkRun {
    serde_json::from_value(serde_json::json!({
        "benchmark_id": "source-override",
        "artifact_dir": "/tmp/source-override",
        "cfg": {"datasets": [{
            "type": "file", "format": "agent_recording", "path": "/authored/trace.jsonl",
            "sampling": "sequential", "options": {}, "graph": {"source_format": "auto", "execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "replay_root": "/authored"}
        }]},
        "cli_command": null,
        "label": "",
        "random_seed": null,
        "planned_replay_traces": [],
        "sweep_id": null,
        "trial": 0,
        "variation": null,
        "variables": {}
    }))
    .expect("file run")
}

#[test]
fn landed_source_overrides_only_the_prepared_dataset_input() {
    let run = file_run();
    let overrides = PreparedSourceOverrides::landed_file(
        "/worker/trace.jsonl".into(),
        Some("/worker".into()),
        (),
    )
    .expect("landed file override");
    let raw = overrides
        .dataset_input_for(&run)
        .expect("source override matches authored dataset")
        .expect("landed source produces a preparation input");
    let prepared: serde_json::Value =
        serde_json::from_str(raw.get()).expect("prepared source json");

    assert_eq!(prepared["path"], serde_json::json!("/worker/trace.jsonl"));
    assert_eq!(
        prepared["graph"]["replay_root"],
        serde_json::json!("/worker")
    );
    let authored = serde_json::to_value(&run.cfg.datasets).expect("authored source json");
    assert_eq!(
        authored[0]["path"],
        serde_json::json!("/authored/trace.jsonl")
    );
    assert_eq!(
        authored[0]["graph"]["replay_root"],
        serde_json::json!("/authored")
    );
}

#[test]
fn landed_file_override_rejects_a_non_file_authored_source() {
    let mut run = file_run();
    run.cfg.datasets = Some(vec![
        serde_json::from_value(serde_json::json!({
            "type": "synthetic", "prompts": {"random_corpus_style": "vllm", "batch_size": 1, "isl": {}},
            "sampling": "sequential", "turn_delay_ratio": 1.0
        }))
        .expect("synthetic dataset"),
    ]);
    let overrides = PreparedSourceOverrides::landed_file("/worker/trace.jsonl".into(), None, ())
        .expect("override construction");

    let error = overrides
        .dataset_input_for(&run)
        .expect_err("a file override cannot target synthetic input");
    assert!(
        error.to_string().contains("file-backed"),
        "unexpected error: {error:#}"
    );
}

#[test]
fn landed_source_adds_preparation_replay_root_without_editing_an_authored_absence() {
    let mut run = file_run();
    let aiperf_core::config::model::dataset::Dataset::File(file) =
        &mut run.cfg.datasets.as_mut().expect("file dataset")[0]
    else {
        panic!("fixture must use a file dataset");
    };
    file.graph = None;

    let overrides = PreparedSourceOverrides::landed_file(
        "/worker/trace.jsonl".into(),
        Some("/worker".into()),
        (),
    )
    .expect("landed file override");
    let prepared = overrides
        .dataset_input_for(&run)
        .expect("prepared source")
        .expect("landed source")
        .get()
        .to_owned();
    let prepared: serde_json::Value = serde_json::from_str(&prepared).expect("prepared JSON");

    assert_eq!(
        prepared["graph"]["replay_root"],
        serde_json::json!("/worker")
    );
    assert!(
        serde_json::to_value(&run.cfg.datasets).expect("authored source JSON")[0]["graph"]
            .is_null(),
        "the canonical source remains graph-less"
    );
}
