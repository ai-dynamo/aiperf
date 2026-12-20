// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end native-binary coverage for the LiveCodeBench code-execution
//! grader.
//!
//! Full pipeline through the shipped `aiperf` binary: cached LCB snapshot →
//! NativeEvaluator → mock server passthrough responses carrying fenced Python
//! → native bubblewrap-executor grading → report, per-record JSONL, and
//! engine-route disclosure assertions. `code_execution` keeps the
//! native-isolated route under both engines; this test pins that route and
//! the graded outcome. Requires `bwrap`; skips without it, matching
//! `code_execution_parity.rs`.

use crate::common;
use common::*;

use aiperf_mock_server::accuracy::AccuracyFormat;
use aiperf_mock_server::config::MockServerConfig;
use serde_json::{Value, json};
use std::path::Path;

/// One LCB source row in the shape `livecodebench/code_generation_lite`
/// publishes: test cases are JSON strings, metadata is a JSON string.
fn lcb_row(question_id: &str, question_content: &str, public_test_cases: &str) -> Value {
    json!({
        "question_id": question_id,
        "question_title": question_id,
        "question_content": question_content,
        "platform": "atcoder",
        "difficulty": "easy",
        "starter_code": "",
        "public_test_cases": public_test_cases,
        "private_test_cases": "",
        "metadata": "{}",
    })
}

/// Cached snapshot at the default release tag (v4_v5 → test4.jsonl +
/// test5.jsonl), one problem per file so multi-file concatenation is
/// exercised.
fn write_lcb_cached_dataset(dir: &Path) {
    let lcb_dir = dir.join("lcb-codegeneration");
    std::fs::create_dir_all(&lcb_dir).unwrap();
    let add = lcb_row(
        "add-two",
        "Add two numbers.",
        r#"[{"input":"2 3\n","output":"5\n","testtype":"stdin"}]"#,
    );
    let square = lcb_row(
        "square-number",
        "Square a number.",
        r#"[{"input":"4\n","output":"16\n","testtype":"stdin"}]"#,
    );
    std::fs::write(
        lcb_dir.join("test4.jsonl"),
        serde_json::to_string_pretty(&json!([add])).unwrap(),
    )
    .unwrap();
    std::fs::write(
        lcb_dir.join("test5.jsonl"),
        serde_json::to_string_pretty(&json!([square])).unwrap(),
    )
    .unwrap();
    let manifest = json!({
        "repository": "livecodebench/code_generation_lite",
        "revision": "0fe84c3912ea0c4d4a78037083943e8f0c4dd505",
        "subset": null,
        "evaluation_splits": ["test"],
        "files": [
            {"split": "test", "path": "test4.jsonl", "format": "jsonl", "config": null},
            {"split": "test", "path": "test5.jsonl", "format": "jsonl", "config": null},
        ],
    });
    std::fs::write(
        lcb_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
}

/// Mock dataset: passthrough responses carrying the fenced solution for each
/// problem. Keys are the bare question contents; the mock's default substring
/// matching finds them inside the prepared LCB scaffold, so this test does not
/// pin the prompt text (the loader's prompt parity is a separate contract).
fn write_lcb_mock_dataset(dir: &Path) -> std::path::PathBuf {
    let records: Vec<Value> = vec![
        json!({
            "prompt": "Add two numbers.",
            "ground_truth": "```python\na,b=map(int,input().split())\nprint(a+b)\n```",
        }),
        json!({
            "prompt": "Square a number.",
            "ground_truth": "```python\nn=int(input())\nprint(n*n)\n```",
        }),
    ];
    write_jsonl(dir, "lcb_mock.jsonl", &records)
}

fn bwrap_available() -> bool {
    // The probe must bind a real root: with no bind, bwrap execs in an empty
    // tmpfs root and `true` is never found, so a bare `--unshare-all true`
    // probe reports "unavailable" even where the sandbox works.
    std::process::Command::new("bwrap")
        .args(["--unshare-all", "--ro-bind", "/", "/", "--", "true"])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// A native LCB run grades both problems correct through the bubblewrap
/// executor and discloses the native-isolated code_execution route.
#[tokio::test(flavor = "multi_thread")]
async fn native_accuracy_lcb_code_execution() {
    if !bwrap_available() {
        eprintln!("skipping native LCB e2e: bubblewrap (bwrap) not available");
        return;
    }

    // 1. Cached evaluator dataset (pinned source identity).
    let cache_dir = tempfile::TempDir::new().unwrap();
    write_lcb_cached_dataset(cache_dir.path());
    let cache_root = cache_dir.path().to_string_lossy().into_owned();

    // 2. Mock accuracy dataset with passthrough fenced-code responses.
    let mock_dir = tempfile::TempDir::new().unwrap();
    let mock_dataset = write_lcb_mock_dataset(mock_dir.path());
    let cfg = MockServerConfig {
        fast: true,
        random_seed: Some(7),
        accuracy_dataset: Some(mock_dataset.to_string_lossy().into_owned()),
        accuracy_format: AccuracyFormat::Passthrough,
        accuracy_correct_rate: 1.0,
        ..MockServerConfig::default()
    };

    // 3. Start harness and run the native-binary profile end to end.
    let h = AIPerfHarness::new_with(cfg).await;
    let r = h.run_env_timeout_in_artifact_dir(
        &format!(
            "--accuracy-benchmark lcb-codegeneration --accuracy-grader-engine native \
             --model gpt-4 --url {} --endpoint-type chat --concurrency 1 --request-count 2 \
             --random-seed 7 --tokenizer builtin --export-level raw --ui simple",
            h.mock.url,
        ),
        &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)],
        600,
        h.artifact_path(),
    );
    assert!(r.success(), "stderr: {}", r.stderr);

    // 4. Both problems graded correct by the native code-execution grader.
    let report = r.artifacts.native_json();
    let accuracy = report
        .get("accuracy")
        .unwrap_or_else(|| panic!("aiperf-v2.json missing 'accuracy': {report:#?}"));
    let overall = &accuracy["summary"]["overall"];
    assert_eq!(overall["n"].as_u64(), Some(2), "graded population");
    assert_eq!(
        overall["correct_count"].as_u64(),
        Some(2),
        "both fenced solutions execute and pass; accuracy_records: {:#?}; stderr: {}",
        report["accuracy_records"],
        r.stderr
    );
    let records = report["accuracy_records"]
        .as_array()
        .unwrap_or_else(|| panic!("missing accuracy_records: {report:#?}"));
    assert_eq!(records.len(), 2, "record count");
    for rec in records {
        assert_eq!(
            rec.pointer("/result/correct").and_then(Value::as_bool),
            Some(true),
            "record should be graded correct: {rec:#?}"
        );
        let reasoning = rec
            .pointer("/result/reasoning")
            .and_then(Value::as_str)
            .unwrap_or_default();
        assert!(
            reasoning.contains("pass@1=1.000"),
            "record reasoning should carry the pass@1 verdict: {rec:#?}"
        );
    }

    // 5. Evaluator identity: native engine, no Python pool, and the
    // per-grader route disclosure for code_execution.
    let evaluator = &report["evaluator"];
    assert_eq!(
        evaluator["python_version"].as_str(),
        Some("none"),
        "native evaluator must report no Python runtime"
    );
    let engine = &evaluator["grader_engine"];
    assert_eq!(engine["engine"].as_str(), Some("native"), "{engine:#?}");
    assert!(
        engine.get("python_pool").is_none(),
        "no oracle pool on the native engine: {engine:#?}"
    );
    assert_eq!(
        engine["grader_routes"]["code_execution"].as_str(),
        Some("native-isolated"),
        "code_execution keeps its native-isolated route: {engine:#?}"
    );
}
