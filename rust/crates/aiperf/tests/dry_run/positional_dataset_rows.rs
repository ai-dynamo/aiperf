// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native-binary integration coverage for positional JSON-array row refusal
//! in the single_turn and multi_turn file loaders, mirroring the
//! random_pool guard.

use crate::common;

use common::run_config;

fn row_run(format: &str, source: &str) -> common::Run {
    let files = tempfile::tempdir().unwrap();
    let path = files.path().join("rows.jsonl");
    std::fs::write(&path, source).unwrap();
    run_config(&format!(
        r#"schemaVersion: "2.0"
randomSeed: 17
benchmark:
  model: m
  tokenizer: {{name: cl100k_base}}
  transport: {{type: dry_run, clock: sim, ttft_ms: 10, itl_ms: 2}}
  endpoint: {{type: chat, url: "http://dry-run.invalid:8000"}}
  dataset: {{type: file, format: {format}, path: {}, entries: 1}}
  profiling: {{type: concurrency, sessions: 1, concurrency: 1}}
  artifacts:
    dir: $ARTIFACT_DIR
    raw: true
    records: [jsonl]
"#,
        path.display()
    ))
}

fn assert_refused(run: common::Run, message: &str) {
    let diagnostic = format!(
        "{}{}",
        String::from_utf8_lossy(&run.output.stdout),
        String::from_utf8_lossy(&run.output.stderr)
    );
    assert!(!run.output.status.success(), "{diagnostic}");
    assert!(
        diagnostic.contains(&format!("rows.jsonl:1: {message}")),
        "{diagnostic}"
    );
    assert!(!run.artifacts.dir.join("profile_export_raw.jsonl").exists());
}

#[test]
fn positional_single_turn_rows_and_groups_are_refused() {
    for (source, message) in [
        (
            "[null,null,null,\"hello\"]\n",
            "single_turn row must be a JSON object",
        ),
        (
            "{\"texts\":[[\"gname\",[\"a\",\"b\"]]]}\n",
            "single_turn texts entries must be strings or JSON objects",
        ),
    ] {
        assert_refused(row_run("single_turn", source), message);
    }
}

#[test]
fn positional_multi_turn_rows_and_turns_are_refused() {
    for (source, message) in [
        (
            "[\"sess\",[{\"text\":\"hi\"}]]\n",
            "multi_turn row must be a JSON object",
        ),
        (
            "{\"turns\":[[null,null,null,\"hi\"]]}\n",
            "multi_turn turns entries must be JSON objects",
        ),
    ] {
        assert_refused(row_run("multi_turn", source), message);
    }
}

#[test]
fn object_single_turn_row_reaches_raw_output() {
    let run = row_run("single_turn", "{\"text\":\"hello\"}\n");
    run.assert_success();
    let rows = run.artifacts.raw_jsonl();
    assert_eq!(rows.len(), 1);
    assert!(rows[0]["payload"].to_string().contains("hello"));
}
