// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The native binary refuses orphaned accuracy authoring with the
//! oracle's field-accurate error (pinned ai-dynamo/aiperf @ 62510dc2b,
//! `AccuracyConfig._require_benchmark_when_accuracy_fields_set`) — on the CLI
//! flag surface through
//! `profile` compilation, and on the document surface through
//! `config validate`. The oracle's accuracy pipeline keys `enabled` off
//! `benchmark is not None`, so dependent flags without the benchmark would be
//! silently ignored; the refusal must fire before any endpoint work.

use crate::common;

use common::*;

use aiperf_mock_server::accuracy::AccuracyFormat;
use aiperf_mock_server::config::MockServerConfig;
use serde_json::{Value, json};
use std::path::Path;

/// The oracle's refusal sentence stem (its available-benchmark list spells
/// the native registry's canonical names natively).
const ORACLE_REFUSAL: &str = "were set but --accuracy-benchmark is not. \
     Accuracy mode requires --accuracy-benchmark to select a benchmark; \
     otherwise these flags are silently ignored. Available benchmarks:";

/// Orphaned CLI flags fail the run during compilation and name the authored
/// flags sorted by field name. The run targets a LIVE mock whose request log
/// (capture capacity enabled, so the assertion is non-vacuous) shows only the
/// harness's own readiness probe: the refusal fires before any endpoint work.
#[tokio::test(flavor = "multi_thread")]
async fn profile_rejects_orphaned_accuracy_flags_with_oracle_message() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        request_capture_capacity: 8,
        ..MockServerConfig::default()
    })
    .await;
    let r = h.run_env(
        &format!(
            "--model gpt-4 --url {} --endpoint-type chat \
             --accuracy-tasks algebra --accuracy-n-shots 2 --ui simple",
            h.mock.url
        ),
        &[],
    );
    assert!(
        !r.success(),
        "orphaned accuracy flags must fail the run\nstdout:\n{}\nstderr:\n{}",
        r.stdout,
        r.stderr
    );
    let output = format!("{}\n{}", r.stdout, r.stderr);
    assert!(
        output.contains("Accuracy options --accuracy-n-shots, --accuracy-tasks were set but"),
        "the refusal names the authored flags sorted by field:\n{output}"
    );
    assert!(
        output.contains(ORACLE_REFUSAL),
        "the refusal carries the oracle's sentence:\n{output}"
    );
    // The capture store records every request, so the harness's own mock
    // readiness probe (GET /health) appears; the refusal must fire before
    // any traffic beyond that probe reaches the endpoint.
    let captures = h.mock.state.request_captures();
    assert!(
        captures
            .iter()
            .all(|capture| capture.method == "GET" && capture.route == "/health"),
        "the orphan refusal fires before any endpoint work; observed beyond the readiness probe: {:?}",
        captures
            .iter()
            .map(|capture| (capture.method.as_str(), capture.route.as_str()))
            .collect::<Vec<_>>()
    );
}

/// The document surface: `config validate` on a section that authors
/// dependent accuracy keys without `benchmark` fails with the same
/// field-accurate refusal.
#[test]
fn config_validate_rejects_orphaned_accuracy_section() {
    let dir = tempfile::tempdir().expect("create fixture directory");
    let path = dir.path().join("orphaned-accuracy.yaml");
    std::fs::write(
        &path,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: gpt-4\n  endpoint:\n    url: http://localhost:8000\n  accuracy:\n    tasks: [algebra]\n  dataset:\n    type: synthetic\n    prompts:\n      isl: 8\n      osl: 4\n  phases:\n    type: concurrency\n    concurrency: 1\n    requests: 1\n",
    )
    .expect("write Config-v2 fixture");

    let output = std::process::Command::new(exec_binary())
        .arg("config")
        .arg("validate")
        .arg(&path)
        .output()
        .expect("spawn aiperf config validate");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(1),
        "an orphaned accuracy section must fail validation:\nstdout:\n{}\nstderr:\n{stderr}",
        String::from_utf8_lossy(&output.stdout),
    );
    let all = format!("{}\n{stderr}", String::from_utf8_lossy(&output.stdout));
    assert!(
        all.contains("Accuracy options --accuracy-tasks were set but"),
        "the refusal names the authored key flag-spelled:\n{all}"
    );
    assert!(
        all.contains(ORACLE_REFUSAL),
        "the refusal carries the oracle's sentence:\n{all}"
    );
}

/// Minimal GSM8K cache snapshot with a validated source manifest (same shape
/// as `test_accuracy_native.rs`): the native evaluator validates the Python
/// source identity before it reads
/// `<cache_dir>/gsm8k/main/test-00000-of-00001.parquet` as cached JSON rows.
fn write_gsm8k_cached_dataset(dir: &Path) {
    let rows: Vec<Value> = vec![
        json!({"question": "Janet's ducks lay 16 eggs per day. She eats three for breakfast and bakes muffins with four. She sells the remainder for $2 each. How much does she make daily?",
               "answer": "Nine eggs remain; at $2 each that is $18.\n#### 18"}),
        json!({"question": "A robe takes 2 bolts of blue fiber and half a bolt of white fiber. How many bolts in total?",
               "answer": "Two plus half a bolt.\n#### 2.5"}),
    ];
    let gsm8k_dir = dir.join("gsm8k");
    let path = gsm8k_dir.join("main/test-00000-of-00001.parquet");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, serde_json::to_string_pretty(&rows).unwrap()).unwrap();
    let manifest = json!({
        "repository": "openai/gsm8k",
        "revision": "740312add88f781978c0658806c59bc2815b9866",
        "subset": "main",
        "evaluation_splits": ["test"],
        "files": [{
            "split": "test",
            "path": "main/test-00000-of-00001.parquet",
            "format": "parquet",
            "config": null,
        }],
    });
    std::fs::write(
        gsm8k_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
}

/// Mock accuracy dataset indexed by the GSM8K prompt text the mock extracts.
fn write_gsm8k_mock_dataset(dir: &Path) -> std::path::PathBuf {
    let records: Vec<Value> = vec![
        json!({"prompt": "Question: Janet's ducks lay 16 eggs per day. She eats three for breakfast and bakes muffins with four. She sells the remainder for $2 each. How much does she make daily?\nAnswer:",
               "ground_truth": "18"}),
        json!({"prompt": "Question: A robe takes 2 bolts of blue fiber and half a bolt of white fiber. How many bolts in total?\nAnswer:",
               "ground_truth": "2.5"}),
    ];
    write_jsonl(dir, "gsm8k_mock.jsonl", &records)
}

/// The gate keeps accepting the supported shape: a benchmark plus dependent
/// flags not only avoids the refusal but COMPILES AND RUNS to completion
/// against a live endpoint — an affirmative post-compilation outcome with
/// observed requests, so an unrelated early failure cannot pass the control.
#[tokio::test(flavor = "multi_thread")]
async fn profile_accepts_benchmark_with_dependent_flags() {
    let cache_dir = tempfile::TempDir::new().unwrap();
    write_gsm8k_cached_dataset(cache_dir.path());
    let cache_root = cache_dir.path().to_string_lossy().into_owned();

    let mock_dir = tempfile::TempDir::new().unwrap();
    let mock_dataset = write_gsm8k_mock_dataset(mock_dir.path());
    let cfg = MockServerConfig {
        fast: true,
        no_tokenizer: true,
        random_seed: Some(7),
        accuracy_dataset: Some(mock_dataset.to_string_lossy().into_owned()),
        accuracy_format: AccuracyFormat::Gsm8k,
        accuracy_correct_rate: 1.0,
        request_capture_capacity: 8,
        ..MockServerConfig::default()
    };
    let h = AIPerfHarness::new_with(cfg).await;
    let r = h.run_env(
        &format!(
            "--accuracy-benchmark gsm8k --accuracy-grader-engine native --accuracy-n-shots 0 \
             --model gpt-4 --url {} --endpoint-type chat --concurrency 1 --request-count 1 \
             --random-seed 7 --tokenizer builtin --export-level raw --ui simple",
            h.mock.url
        ),
        &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)],
    );
    assert!(
        r.success(),
        "a benchmark plus dependent flags compiles and runs to completion:\nstderr: {}",
        r.stderr
    );
    // Affirmative endpoint contact: the readiness probe (GET /health) makes a
    // bare nonempty check vacuous, so require the captured inference POST and
    // inspect its GSM8K body (the mock's capture store records everything).
    let captures = h.mock.state.request_captures();
    let inference: Vec<_> = captures
        .iter()
        .filter(|capture| capture.method == "POST" && capture.route == "/v1/chat/completions")
        .collect();
    assert!(
        inference.len() == 1,
        "the accepted run issued exactly one inference request (request-count 1); observed: {:?}",
        captures
            .iter()
            .map(|capture| (capture.method.as_str(), capture.route.as_str()))
            .collect::<Vec<_>>()
    );
    let body = String::from_utf8_lossy(&inference[0].body);
    assert!(
        body.contains("Question:") && body.contains("Answer:"),
        "the observed request carries the gsm8k prompt shape:\n{body}"
    );
}
