// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native-binary integration coverage for file-backed random-pool batches.

use crate::common;

use common::{Artifacts, assert_credits_balanced, assert_request_count, run_config};

#[test]
fn yaml_text_batch_reaches_the_real_random_pool_loader() {
    let files = tempfile::tempdir().expect("random-pool fixture directory");
    let path = files.path().join("pool.jsonl");
    std::fs::write(
        &path,
        concat!("{\"text\":\"alpha\"}\n", "{\"text\":\"beta\"}\n",),
    )
    .expect("write random-pool fixture");
    let yaml = format!(
        r#"schemaVersion: "2.0"
randomSeed: 17
benchmark:
  model: openai/gpt-oss-120b
  tokenizer: {{name: cl100k_base}}
  transport:
    type: dry_run
    clock: sim
    ttft_ms: 10
    itl_ms: 2
  endpoint:
    # Match the CLI's dry-run sentinel rather than address a real service.
    # Sim-clock sockets can register, but the driver never turns the IO
    # reactor: real IO would pend until a Clock deadline or deadlock.
    type: chat
    url: http://dry-run.invalid:8000
    streaming: true
  dataset:
    type: file
    format: random_pool
    path: {}
    promptBatchSize: 3
    imageBatchSize: 0
  profiling:
    type: concurrency
    sessions: 1
    concurrency: 1
  artifacts:
    dir: $ARTIFACT_DIR
    raw: true
    records: [jsonl]
"#,
        path.display()
    );

    let run = run_config(&yaml);
    run.assert_success();
    assert_request_count(&run, 1, "random-pool conversation").expect("one request");
    assert_credits_balanced(&run).expect("random-pool credits balance");
    let records = run.artifacts.jsonl();
    assert_eq!(
        Artifacts::metric(&records[0], "input_sequence_length"),
        3.0,
        "three one-token text samples must reach composition"
    );
    let raw = run.artifacts.raw_jsonl();
    let payload = raw[0]["payload"].to_string();
    let sampled_items = payload.matches("alpha").count() + payload.matches("beta").count();
    assert_eq!(sampled_items, 3, "batched request payload: {payload}");
}

fn pool_row_run(source: &str) -> common::Run {
    let files = tempfile::tempdir().unwrap();
    let path = files.path().join("pool.jsonl");
    std::fs::write(&path, source).unwrap();
    run_config(&format!(
        r#"schemaVersion: "2.0"
randomSeed: 17
benchmark:
  model: m
  tokenizer: {{name: cl100k_base}}
  transport: {{type: dry_run, clock: sim, ttft_ms: 10, itl_ms: 2}}
  endpoint: {{type: chat, url: "http://dry-run.invalid:8000"}}
  dataset: {{type: file, format: random_pool, path: {}, entries: 1}}
  profiling: {{type: concurrency, sessions: 1, concurrency: 1}}
  artifacts:
    dir: $ARTIFACT_DIR
    raw: true
    records: [jsonl]
"#,
        path.display()
    ))
}

#[test]
fn object_pool_row_reaches_raw_output() {
    let run = pool_row_run("{\"text\":\"hello\"}\n");
    run.assert_success();
    let rows = run.artifacts.raw_jsonl();
    assert_eq!(rows.len(), 1);
    assert!(rows[0]["payload"].to_string().contains("hello"));
}

#[test]
fn positional_pool_rows_and_groups_are_refused() {
    for (source, message) in [
        (
            "[null,\"hello\"]\n",
            "random_pool row must be a JSON object",
        ),
        (
            "{\"texts\":[[\"query\",[\"hello\"]]]}\n",
            "random_pool texts entries must be strings or JSON objects",
        ),
    ] {
        let run = pool_row_run(source);
        let diagnostic = format!(
            "{}{}",
            String::from_utf8_lossy(&run.output.stdout),
            String::from_utf8_lossy(&run.output.stderr)
        );
        assert!(!run.output.status.success(), "{diagnostic}");
        assert!(
            diagnostic.contains(&format!("pool.jsonl:1: {message}")),
            "{diagnostic}"
        );
        assert!(!run.artifacts.dir.join("profile_export_raw.jsonl").exists());
    }
}

#[test]
fn documented_multimodal_pool_contains_images() {
    let documentation = include_str!("../../../../docs/tutorials/custom-dataset.md");
    let marker = "cat > multimodal_pool.jsonl << 'EOF'\n";
    let fixture = documentation
        .split_once(marker)
        .expect("multimodal random-pool heredoc")
        .1
        .split_once("\nEOF")
        .expect("multimodal random-pool heredoc terminator")
        .0;
    let rows = fixture
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str::<serde_json::Value>(line).expect("documented JSON row"))
        .collect::<Vec<_>>();
    assert!(!rows.is_empty());
    assert!(rows.iter().all(|row| row["image"].is_string()));
}
