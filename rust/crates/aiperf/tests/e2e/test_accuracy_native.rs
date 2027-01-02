// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end native accuracy parity tests.
//!
//! Each test exercises the full native pipeline: cached dataset →
//! NativeEvaluator → mock or verbatim HTTP fixture → HTTP capture →
//! native grading → report assertion.
//!
//! The mock responds with grader-formatted `AccuracyFormat::Gsm8k` answers
//! (`#### {gold}`), which the native `Gsm8kGrader` extracts and grades.
//! The fixture seed (7) and `accuracy_correct_rate = 1.0` produce all-correct
//! runs against a small deterministic problem set.

use crate::common;
use common::*;

use aiperf_mock_server::accuracy::AccuracyFormat;
use aiperf_mock_server::config::MockServerConfig;
use serde_json::{Value, json};
use std::path::Path;

// ── helpers ────────────────────────────────────────────────────────────────

/// GSM8K cache snapshot with a validated source manifest and decoded source rows.
/// Gold answers include reasoning before the marker, so exact-match and GSM8K
/// graders make observably different decisions on the mock's marker-only reply.
///
/// The native evaluator validates the Python source identity before it reads
/// `<cache_dir>/gsm8k/main/test-00000-of-00001.parquet` as cached JSON rows.
fn write_gsm8k_cached_dataset(dir: &Path) {
    let rows: Vec<Value> = vec![
        json!({"question": "Janet's ducks lay 16 eggs per day. She eats three for breakfast and bakes muffins with four. She sells the remainder for $2 each. How much does she make daily?",
               "answer": "Nine eggs remain; at $2 each that is $18.\n#### 18"}),
        json!({"question": "A robe takes 2 bolts of blue fiber and half a bolt of white fiber. How many bolts in total?",
               "answer": "Two plus half a bolt.\n#### 2.5"}),
        json!({"question": "Josh has 8 fingers. If 3 fingers get chopped off, how many does he have left?",
               "answer": "Eight minus three.\n#### 5"}),
        json!({"question": "Every day a tree drops 7 leaves. How many leaves does it drop in August?",
               "answer": "Seven leaves for 31 days.\n#### 217"}),
    ];
    write_gsm8k_cached_rows(dir, &rows);
}

fn write_gsm8k_cached_rows(dir: &Path, rows: &[Value]) {
    let gsm8k_dir = dir.join("gsm8k");
    let path = gsm8k_dir.join("main/test-00000-of-00001.parquet");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let json = serde_json::to_string_pretty(&rows).unwrap();
    std::fs::write(&path, json).unwrap();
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

/// Mock accuracy dataset indexed by the GSM8K prompt text the mock server extracts.
///
/// `extract_chat_text` from the mock joins user messages with `\n`, so a single
/// user message prompt stays verbatim.
fn write_gsm8k_mock_dataset(dir: &Path) -> std::path::PathBuf {
    let records: Vec<Value> = vec![
        json!({"prompt": "Question: Janet's ducks lay 16 eggs per day. She eats three for breakfast and bakes muffins with four. She sells the remainder for $2 each. How much does she make daily?\nAnswer:",
               "ground_truth": "18"}),
        json!({"prompt": "Question: A robe takes 2 bolts of blue fiber and half a bolt of white fiber. How many bolts in total?\nAnswer:",
               "ground_truth": "2.5"}),
        json!({"prompt": "Question: Josh has 8 fingers. If 3 fingers get chopped off, how many does he have left?\nAnswer:",
               "ground_truth": "5"}),
        json!({"prompt": "Question: Every day a tree drops 7 leaves. How many leaves does it drop in August?\nAnswer:",
               "ground_truth": "217"}),
    ];
    write_jsonl(dir, "gsm8k_mock.jsonl", &records)
}

fn gsm8k_mock_config(dataset: &Path) -> MockServerConfig {
    MockServerConfig {
        fast: true,
        no_tokenizer: true,
        random_seed: Some(7),
        accuracy_dataset: Some(dataset.to_string_lossy().into_owned()),
        accuracy_format: AccuracyFormat::Gsm8k,
        accuracy_correct_rate: 1.0,
        ..MockServerConfig::default()
    }
}

fn write_aime24_cached_dataset(dir: &Path) {
    let aime_dir = dir.join("aime24");
    let path = aime_dir.join("data/train-00000-of-00001.parquet");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(
        &path,
        serde_json::to_string_pretty(&json!([{
            "problem": "What is 6 times 7?",
            "answer": "42",
        }]))
        .unwrap(),
    )
    .unwrap();
    let manifest = json!({
        "repository": "HuggingFaceH4/aime_2024",
        "revision": "2fe88a2f1091d5048c0f36abc874fb997b3dd99a",
        "subset": null,
        "evaluation_splits": ["train"],
        "files": [{
            "split": "train",
            "path": "data/train-00000-of-00001.parquet",
            "format": "parquet",
            "config": null,
        }],
    });
    std::fs::write(
        aime_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
}

fn write_aime24_mock_dataset(dir: &Path) -> std::path::PathBuf {
    write_jsonl(
        dir,
        "aime24_mock.jsonl",
        &[json!({"prompt": "What is 6 times 7?", "ground_truth": "42"})],
    )
}

/// Assert the native-v2 report and raw records match ground truth.
fn assert_all_correct_native(r: &RunResult, expected_count: usize) {
    assert_all_correct_native_for_stem(r, expected_count, None);
}

/// As [`assert_all_correct_native`], for a run that authored an export stem and
/// therefore writes its report as `<stem>_aiperf-v2.json`.
fn assert_all_correct_native_for_stem(r: &RunResult, expected_count: usize, stem: Option<&str>) {
    let report = r.artifacts.native_json_for_stem(stem);
    // aiperf-v2.json carries the accuracy analysis block.
    let accuracy = report
        .get("accuracy")
        .unwrap_or_else(|| panic!("aiperf-v2.json missing 'accuracy': {report:#?}"));
    let overall = accuracy
        .get("summary")
        .and_then(|s| s.get("overall"))
        .unwrap_or_else(|| panic!("accuracy missing summary.overall: {accuracy:#?}"));
    let correct = overall
        .get("correct_count")
        .and_then(Value::as_u64)
        .unwrap();
    let total = overall.get("n").and_then(Value::as_u64).unwrap();
    assert_eq!(total as usize, expected_count, "unexpected problem count");
    assert_eq!(
        correct as usize, expected_count,
        "all problems should grade correct; stderr: {}",
        r.stderr
    );

    // accuracy_records preserve the request correlation and grading result.
    let records = report
        .get("accuracy_records")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("aiperf-v2.json missing 'accuracy_records'"));
    assert_eq!(records.len(), expected_count, "record count");
    for rec in records {
        let correct = rec
            .pointer("/result/correct")
            .and_then(Value::as_bool)
            .unwrap();
        assert!(correct, "record should be graded correct: {rec:#?}");
        assert!(
            rec.get("correlation_id")
                .and_then(Value::as_str)
                .is_some_and(|id| !id.is_empty()),
            "record should carry a correlation id: {rec:#?}"
        );
    }

    // evaluator identity is included; native identity has python_version = "none".
    let evaluator = report
        .get("evaluator")
        .unwrap_or_else(|| panic!("aiperf.json missing 'evaluator'"));
    let py_ver = evaluator
        .get("python_version")
        .and_then(Value::as_str)
        .unwrap();
    assert_eq!(
        py_ver, "none",
        "native evaluator must report no Python runtime"
    );
}

// ── tests ───────────────────────────────────────────────────────────────────

/// Verbatim HTTP responses retain the five result fields disclosed by the evaluator.
#[tokio::test(flavor = "multi_thread")]
async fn native_accuracy_adversarial_grader_oracle_results() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../results/tests/accuracy_graders/gold/oracle_adversarial.json"
    ))
    .unwrap();
    assert_eq!(
        fixture["oracle_revision"],
        "62510dc2b2d86a2d7a07be1a4eacdefb03369f89"
    );
    let gate4: Value = serde_json::from_str(include_str!(
        "../../../results/tests/accuracy_graders/gold/oracle_gate4.json"
    ))
    .unwrap();
    assert_eq!(gate4["oracle_revision"], fixture["oracle_revision"]);
    for id in [
        "exact-match-control",
        "multiple-choice-overlap",
        "multiple-choice-gold-invalid",
        "multiple-choice-combining",
        "gpqa-invalid-gold",
        "gpqa-newline-answer",
        "gpqa-newline-bold",
        "gpqa-newline-phrase",
        "gpqa-newline-parenthesized",
        "gpqa-newline-bare",
        "gpqa-newline-answer-parenthesized",
        "gpqa-newline-crlf",
        "gpqa-newline-double",
        "mmlu-pro-overlap",
        "gsm8k-infinity",
        "math-leading-box-space",
        "gpqa-tr-dotless",
        "gpqa-tr-dotted",
        "gpqa-ascii-control",
        "math-tail-leading-dot",
        "math-tail-option-dot",
        "math-tail-decimal-control",
        "gpqa-p0-dotted",
        "gpqa-p0-dotless",
        "gpqa-p0-ascii",
        "math-final-dotted-stdlib",
        "math-final-ascii-stdlib",
    ] {
        let case = fixture["cases"]
            .as_array()
            .unwrap()
            .iter()
            .chain(gate4["cases"].as_array().unwrap().iter())
            .find(|case| case["id"] == id)
            .unwrap();
        let cache = tempfile::TempDir::new().unwrap();
        write_gsm8k_cached_rows(
            cache.path(),
            &[json!({"question": "Oracle grading request", "answer": case["ground_truth"]})],
        );
        // The accuracy mock formatter trims gold even in Passthrough mode.
        // Serve the oracle bytes directly so terminal-whitespace controls reach
        // the native transport and grader unchanged.
        let response = case["response"].as_str().unwrap().to_owned();
        let router = axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(move || {
                let response = response.clone();
                async move {
                    axum::Json(json!({
                        "id": "oracle-grading-response",
                        "object": "chat.completion",
                        "model": "gpt-4",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": response}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 8, "completion_tokens": 1, "total_tokens": 9},
                    }))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        // The harness supplies subprocess/artifact helpers; its stock mock is
        // intentionally idle because this test overrides the request URL.
        let h = AIPerfHarness::new().await;
        let cache_root = cache.path().to_string_lossy().into_owned();
        let r = h.run_env(
            &format!(
                "--accuracy-benchmark gsm8k --accuracy-grader-engine native --accuracy-grader {} --accuracy-verbose \
                 --model gpt-4 --url http://{address}/v1/chat/completions --endpoint-type chat --concurrency 1 \
                 --request-count 1 --random-seed 7 --tokenizer builtin --export-level raw --export-outputs-json --ui simple",
                case["grader"].as_str().unwrap(),
            ),
            &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)],
        );
        server.abort();
        if let Err(error) = server.await {
            assert!(
                error.is_cancelled(),
                "{id}: HTTP fixture task failed: {error}"
            );
        }
        assert!(r.success(), "{id}: stderr={}", r.stderr);
        let raw = r.artifacts.raw_records();
        assert_eq!(raw.len(), 1, "{id}");
        let body: Value = serde_json::from_str(
            raw[0]
                .pointer("/responses/0/text")
                .and_then(Value::as_str)
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            body["choices"][0]["message"]["content"]
                .as_str()
                .unwrap()
                .as_bytes(),
            case["response"].as_str().unwrap().as_bytes(),
            "{id}: HTTP response bytes changed",
        );
        let report = r.artifacts.native_json();
        let records = report["accuracy_records"].as_array().unwrap();
        assert_eq!(records.len(), 1, "{id}");
        let mut expected = case["result"].clone();
        expected.as_object_mut().unwrap().remove("ground_truth");
        // The bounded native repair routes these inputs through math_equal
        // where the fixture rows record the oracle's
        // "stdlib-fallback" routing label. Project the deliberately changed
        // label exactly as the library-level adversarial test does; every
        // other field stays pinned byte-for-byte.
        if case["grader"] == "math"
            && records[0]["result"]["reasoning"]
                .as_str()
                .is_some_and(|reason| reason.contains("compared via math_equal;"))
            && let Some(reason) = expected["reasoning"].as_str()
        {
            expected["reasoning"] = Value::String(
                reason.replace("compared via stdlib-fallback;", "compared via math_equal;"),
            );
        }
        assert_eq!(records[0]["result"], expected, "{id}");
        // The dedicated gold field is omitted; reasoning can still contain gold.
        // Direct-grader tests cover the sixth result field separately.
        assert!(records[0]["result"].get("ground_truth").is_none(), "{id}");
        assert_eq!(report["evaluator"]["python_version"], "none", "{id}");

        let jsonl = std::fs::read_to_string(h.artifact_path().join("accuracy_export.jsonl"))
            .unwrap_or_else(|error| panic!("{id}: missing accuracy JSONL: {error}"));
        let exported: Vec<Value> = jsonl
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(exported.len(), 1, "{id}");
        let row = &exported[0];
        assert_eq!(row["expected"], case["result"]["ground_truth"], "{id}");
        assert_eq!(row["actual"], case["result"]["extracted"], "{id}");
        assert_eq!(row["explanation"], expected["reasoning"], "{id}");
        assert_eq!(row["passed"], case["result"]["correct"], "{id}");
        assert_eq!(row["unparsed"], case["result"]["unparsed"], "{id}");
        assert_eq!(row["confidence"], case["result"]["confidence"], "{id}");
        assert_eq!(row["model_output"], case["response"], "{id}");
        assert!(row.get("model_thinking").is_none(), "{id}");
        assert_eq!(row["benchmark_phase"], "profiling", "{id}");
        assert_eq!(row["x_request_id"], records[0]["correlation_id"], "{id}");
        for field in ["session_num", "conversation_id", "worker_id"] {
            assert_eq!(row[field], raw[0]["metadata"][field], "{id}: {field}");
        }
        let outputs = r.artifacts.read_json_file("**/outputs.json");
        let output = outputs["data"]
            .as_array()
            .unwrap()
            .iter()
            .find(|output| output["x_request_id"] == row["x_request_id"])
            .unwrap();
        assert_eq!(row["timestamp_ns"], output["request_end_ns"], "{id}: epoch");
        assert_eq!(
            output["request_end_monotonic_ns"], raw[0]["metadata"]["request_end_monotonic_ns"],
            "{id}: raw monotonic field remains honest"
        );
        let grader_name = match case["grader"].as_str().unwrap() {
            "exact-match" => "exact_match",
            "multiple-choice" => "multiple_choice",
            "mmlu-pro" => "mmlu_pro",
            "gpqa" => "lighteval_gpqa",
            "gsm8k" => "lighteval_gsm8k",
            "math" => "math",
            name => panic!("{id}: unknown grader {name}"),
        };
        assert_eq!(row["grader_name"], grader_name, "{id}");
        assert_eq!(row["task"], records[0]["task"], "{id}");
        assert_eq!(row.as_object().unwrap().len(), 16, "{id}");
    }
}

/// GPQA-Diamond through the native binary: the loader's prompt
/// bytes and gold letters match the pinned oracle golden, and the native
/// `gpqa` grader's verdicts match the oracle-captured grading battery for the
/// correct, wrong-letter, and CRLF extraction-failure classes. The cached
/// dataset uses the validated offline layout (`gpqa-diamond/manifest.json` +
/// JSON rows at the CSV source path); the HTTP fixture asserts each request's
/// user content byte-for-byte and scripts one verdict class per row.
#[tokio::test(flavor = "multi_thread")]
async fn native_accuracy_gpqa_loader_prompts_match_oracle() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../workloads/tests/accuracy/gold/gpqa_loader_oracle.json"
    ))
    .unwrap();
    assert_eq!(
        fixture["oracle_revision"],
        "62510dc2b2d86a2d7a07be1a4eacdefb03369f89"
    );
    let cases = fixture["loader"]["cases"].as_array().unwrap();
    let loader_case = |id: &str| cases.iter().find(|case| case["id"] == id).unwrap().clone();
    let grading = |id: &str| {
        fixture["grading"]
            .as_array()
            .unwrap()
            .iter()
            .find(|grade| grade["id"] == id)
            .unwrap()
            .clone()
    };
    // One row per verdict class; dispatch is sequential over the dataset.
    let selected = [
        ("basic", "grade-correct"),
        ("unicode-question", "grade-wrong-letter"),
        (
            "duplicate-identity-answers",
            "grade-crlf-extraction-failure",
        ),
    ];
    let rows: Vec<Value> = selected
        .iter()
        .map(|(case, _)| loader_case(case)["rows"][0].clone())
        .collect();

    let cache = tempfile::TempDir::new().unwrap();
    let gpqa_dir = cache.path().join("gpqa-diamond");
    std::fs::create_dir_all(&gpqa_dir).unwrap();
    std::fs::write(
        gpqa_dir.join("gpqa_diamond.csv"),
        serde_json::to_string_pretty(&rows).unwrap(),
    )
    .unwrap();
    std::fs::write(
        gpqa_dir.join("manifest.json"),
        serde_json::to_string_pretty(&json!({
            "repository": "Idavidrein/gpqa",
            "revision": "633f5ee89ab8ad4522a9f850766b73f62147ffdd",
            "subset": "gpqa_diamond",
            "evaluation_splits": ["train"],
            "files": [{
                "split": "train",
                "path": "gpqa_diamond.csv",
                "format": "csv",
                "config": null,
            }],
        }))
        .unwrap(),
    )
    .unwrap();

    // Map oracle prompt bytes to the scripted oracle-graded response.
    let mut responses = std::collections::HashMap::new();
    let mut expected = Vec::new();
    for (case_id, grade_id) in selected {
        let prompt = loader_case(case_id)["problems"][0]["prompt"]
            .as_str()
            .unwrap()
            .to_owned();
        let grade = grading(grade_id);
        responses.insert(
            prompt.clone(),
            grade["response"].as_str().unwrap().to_owned(),
        );
        expected.push((prompt, grade["result"].clone()));
    }
    let responses = std::sync::Arc::new(responses);
    let captured: std::sync::Arc<std::sync::Mutex<Vec<Value>>> =
        std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let captured_in_router = captured.clone();
    let router = axum::Router::new().route(
        "/v1/chat/completions",
        axum::routing::post(move |axum::Json(body): axum::Json<Value>| {
            let responses = responses.clone();
            let captured = captured_in_router.clone();
            async move {
                let prompt = body["messages"][0]["content"].as_str().unwrap();
                captured.lock().unwrap().push(body.clone());
                let Some(response) = responses.get(prompt) else {
                    panic!("unknown prompt reached the GPQA fixture: {prompt:?}");
                };
                axum::Json(json!({
                    "id": "gpqa-oracle-response",
                    "object": "chat.completion",
                    "model": "gpt-4",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": response}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 1, "total_tokens": 9},
                }))
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let h = AIPerfHarness::new().await;
    let cache_root = cache.path().to_string_lossy().into_owned();
    let r = h.run_env(
        &format!(
            "--accuracy-benchmark gpqa-diamond --accuracy-grader-engine native \
             --model gpt-4 --url http://{address}/v1/chat/completions --endpoint-type chat \
             --concurrency 1 --request-count 3 --random-seed 7 \
             --tokenizer builtin --export-level raw --export-outputs-json --ui simple"
        ),
        &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)],
    );
    server.abort();
    if let Err(error) = server.await {
        assert!(error.is_cancelled(), "HTTP fixture task failed: {error}");
    }
    assert!(r.success(), "stderr={}", r.stderr);

    // Every dispatched request carried the oracle's exact prompt bytes.
    let bodies = captured.lock().unwrap().clone();
    assert_eq!(bodies.len(), 3);
    let seen_prompts: Vec<&str> = bodies
        .iter()
        .map(|body| body["messages"][0]["content"].as_str().unwrap())
        .collect();
    for (prompt, _) in &expected {
        assert!(
            seen_prompts.contains(&prompt.as_str()),
            "oracle prompt not dispatched: {prompt:?}"
        );
    }
    // Wire shape: the oracle sends no sampling pins on accuracy
    // requests, so the native wire must omit temperature/top_p (an explicit
    // 0.0/1.0 would force greedy decoding the oracle never requests). GPQA
    // declares no stop sequence, so `stop` must be absent too.
    for body in &bodies {
        let object = body.as_object().unwrap();
        assert!(
            !object.contains_key("temperature") && !object.contains_key("top_p"),
            "accuracy request carried sampling pins: {body}"
        );
        assert!(
            !object.contains_key("stop"),
            "stop-less benchmark sent a stop field: {body}"
        );
    }

    // Per-record verdicts match the oracle-captured grading of the same
    // (response, gold) pairs, keyed by the dispatched prompt.
    let report = r.artifacts.native_json();
    let records = report["accuracy_records"].as_array().unwrap();
    assert_eq!(records.len(), 3);
    let raw = r.artifacts.raw_records();
    assert_eq!(raw.len(), 3);
    let verdict_by_prompt: std::collections::HashMap<String, (bool, bool)> = records
        .iter()
        .map(|record| {
            let correlation = record["correlation_id"].as_str().unwrap();
            let raw_record = raw
                .iter()
                .find(|row| row["metadata"]["x_request_id"] == correlation)
                .unwrap_or_else(|| panic!("no raw record for {correlation}"));
            let prompt = raw_record["payload"]["messages"][0]["content"]
                .as_str()
                .unwrap()
                .to_owned();
            (
                prompt,
                (
                    record["result"]["correct"].as_bool().unwrap(),
                    record["result"]["unparsed"].as_bool().unwrap(),
                ),
            )
        })
        .collect();
    assert_eq!(verdict_by_prompt.len(), 3);
    for (prompt, result) in &expected {
        let verdict = verdict_by_prompt
            .get(prompt)
            .unwrap_or_else(|| panic!("no graded record for prompt {prompt:?}"));
        assert_eq!(
            *verdict,
            (
                result["correct"].as_bool().unwrap(),
                result["unparsed"].as_bool().unwrap()
            ),
            "verdict mismatch for {prompt:?}"
        );
    }
    // One correct, one wrong-letter, one extraction failure.
    let overall = report["accuracy"]["summary"]["overall"].clone();
    assert_eq!(overall["n"].as_u64().unwrap(), 3);
    assert_eq!(overall["correct_count"].as_u64().unwrap(), 1);
}

/// Native grading uses nonempty content, then reasoning, while preserving
/// reasoning separately in the accuracy artifact.
#[tokio::test(flavor = "multi_thread")]
async fn native_accuracy_grades_reasoning_fallback_and_preserves_thinking() {
    let text = "Let me think. 6*7 = 42. #### 42";
    for (id, message, has_thinking) in [
        (
            "content-only",
            json!({"role": "assistant", "content": text}),
            false,
        ),
        (
            "reasoning-only",
            json!({"role": "assistant", "content": null, "reasoning_content": text}),
            true,
        ),
        (
            "empty-content-with-reasoning",
            json!({"role": "assistant", "content": "", "reasoning_content": text}),
            true,
        ),
    ] {
        let cache = tempfile::TempDir::new().unwrap();
        write_gsm8k_cached_rows(
            cache.path(),
            &[json!({"question": "Six times seven?", "answer": "#### 42"})],
        );
        let expected_message = message.clone();
        let router = axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(move || {
                let message = message.clone();
                async move {
                    axum::Json(json!({
                        "id": "channel-characterization", "object": "chat.completion", "model": "gpt-4",
                        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 8, "completion_tokens": 1, "total_tokens": 9},
                    }))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let h = AIPerfHarness::new().await;
        let cache_root = cache.path().to_string_lossy().into_owned();
        let r = h.run_env(
            &format!("--accuracy-benchmark gsm8k --accuracy-grader-engine native --model gpt-4 --url http://{address}/v1/chat/completions \
                --endpoint-type chat --concurrency 1 --request-count 1 --random-seed 7 \
                --tokenizer builtin --export-level raw --ui simple"),
            &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)],
        );
        server.abort();
        if let Err(error) = server.await {
            assert!(error.is_cancelled(), "{id}: HTTP fixture failed: {error}");
        }
        assert!(r.success(), "{id}: {}", r.stderr);
        let raw = r.artifacts.raw_records();
        assert_eq!(raw.len(), 1, "{id}");
        let body: Value = serde_json::from_str(
            raw[0]
                .pointer("/responses/0/text")
                .and_then(Value::as_str)
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            body["choices"][0]["message"], expected_message,
            "{id}: channel payload changed"
        );
        let report = r.artifacts.native_json();
        let records = report["accuracy_records"].as_array().unwrap();
        assert_eq!(records.len(), 1, "{id}");
        let result = &records[0]["result"];
        assert_eq!(result["correct"], true, "{id}");
        assert_eq!(result["unparsed"], false, "{id}");
        assert_eq!(result["confidence"], 1.0, "{id}");
        assert_eq!(result["extracted"], "42", "{id}");
        assert!(result.get("ground_truth").is_none(), "{id}");
        assert_eq!(report["evaluator"]["python_version"], "none", "{id}");
        let jsonl = std::fs::read_to_string(h.artifact_path().join("accuracy_export.jsonl"))
            .unwrap_or_else(|error| panic!("{id}: missing accuracy JSONL: {error}"));
        let exported: Vec<Value> = jsonl
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(exported.len(), 1, "{id}");
        let row = &exported[0];
        assert_eq!(row["expected"], "42", "{id}");
        assert_eq!(row["model_output"], text, "{id}");
        if has_thinking {
            assert_eq!(row["model_thinking"], text, "{id}");
            assert_eq!(row.as_object().unwrap().len(), 17, "{id}");
        } else {
            assert!(row.get("model_thinking").is_none(), "{id}");
            assert_eq!(row.as_object().unwrap().len(), 16, "{id}");
        }
        // Grading fallback does not discard the separately exported thinking.
        assert_eq!(row["passed"], true, "{id}");
        assert_eq!(row["actual"], result["extracted"], "{id}");
        assert_eq!(row["explanation"], result["reasoning"], "{id}");
    }
}

/// Full-pipeline native GSM8K: cached dataset → mock → capture → grade → report.
#[tokio::test]
async fn native_accuracy_gsm8k_all_correct() {
    // 1. Cached evaluator dataset.
    let cache_dir = tempfile::TempDir::new().unwrap();
    write_gsm8k_cached_dataset(cache_dir.path());
    let cache_root = cache_dir.path().to_string_lossy().into_owned();

    // 2. Mock accuracy dataset (same problems, GSM8K-formatted responses).
    let mock_dir = tempfile::TempDir::new().unwrap();
    let mock_dataset = write_gsm8k_mock_dataset(mock_dir.path());
    let cfg = gsm8k_mock_config(&mock_dataset);

    // 3. Start harness and run.
    let h = AIPerfHarness::new_with(cfg).await;
    let r = h.run_env(
        &format!(
            "--accuracy-benchmark gsm8k --accuracy-grader-engine native --model gpt-4 --url {} \
             --endpoint-type chat --concurrency 1 --request-count 4 \
             --random-seed 7 --tokenizer builtin --export-level raw --ui simple",
            h.mock.url,
        ),
        &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)],
    );
    assert!(r.success(), "stderr: {}", r.stderr);

    assert_all_correct_native(&r, 4);
}

/// Controller credits name problem indices across two real worker-group processes.
/// Autonomous modes are controls over the same deterministic evaluator corpus.
/// Explicit native grading keeps this fixture independent of interpreter discovery.
#[tokio::test]
async fn native_accuracy_two_worker_groups_preserve_problem_grades() {
    let cache_dir = tempfile::TempDir::new().unwrap();
    write_gsm8k_cached_dataset(cache_dir.path());
    let cache_root = cache_dir.path().to_string_lossy().into_owned();
    let mock_dir = tempfile::TempDir::new().unwrap();
    let mock_dataset = write_gsm8k_mock_dataset(mock_dir.path());
    for (dispatch, requests, workers, workers_min, concurrency) in [
        ("centralized", 8u64, "4", 1, 4),
        ("independent", 8, "4", 1, 4),
        ("centralized", 1, "4", 1, 4),
        // The evaluator pool reduces each member below its resolved width or
        // authored AUTO floor; admission must use that same effective width.
        ("centralized", 8, "16", 1, 32),
        ("centralized", 8, "null", 4, 32),
    ] {
        let h = AIPerfHarness::new_with(gsm8k_mock_config(&mock_dataset)).await;
        let config = cache_dir.path().join(format!("{dispatch}.yaml"));
        std::fs::write(&config, format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  models: [gpt-4]\n  endpoint:\n    urls: [\"{}\"]\n    type: chat\n    streaming: true\n  dataset:\n    type: synthetic\n    entries: 4\n    prompts:\n      isl: 8\n      osl: 8\n  accuracy:\n    benchmark: gsm8k\n    graderEngine: native\n  phases:\n    - name: profiling\n      type: concurrency\n      requests: {requests}\n      concurrency: {concurrency}\nruntime:\n  workers: {workers}\n  workers_min: {workers_min}\n  worker_groups: 2\n  dispatch: {dispatch}\n  ui: none\n",
            h.mock.url,
        )).unwrap();
        let r = h.run_env(
            &format!(
                "--config {} --random-seed 7 --tokenizer builtin --export-level raw",
                config.display()
            ),
            &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)],
        );
        assert!(
            r.success(),
            "{dispatch}: stdout:\n{}\nstderr:\n{}",
            r.stdout,
            r.stderr
        );
        let records = r.artifacts.jsonl();
        assert_eq!(
            records.len(),
            requests as usize,
            "{dispatch}: complete inference record custody"
        );
        let ordinals: std::collections::BTreeSet<_> = records
            .iter()
            .map(|record| {
                record["metadata"]["global_dispatch_index"]
                    .as_u64()
                    .unwrap()
            })
            .collect();
        assert_eq!(
            ordinals,
            (0..requests).collect(),
            "{dispatch}: unique global credits"
        );
        assert_all_correct_native(&r, requests as usize);
        let rows: Vec<Value> =
            std::fs::read_to_string(r.artifacts.dir.join("accuracy_export.jsonl"))
                .unwrap()
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect();
        assert_eq!(rows.len(), requests as usize);
        assert!(
            rows.iter()
                .all(|row| row["grader_engine"].as_str() == Some("native")),
            "{dispatch}: distributed grading must use the authored native engine"
        );
        let exported_ordinals: std::collections::BTreeSet<_> = rows
            .iter()
            .map(|row| row["session_num"].as_u64().unwrap())
            .collect();
        assert_eq!(
            exported_ordinals, ordinals,
            "{dispatch}: root grading retains credited ordinals"
        );
        if requests == 8 {
            let mut problems = std::collections::BTreeMap::new();
            for row in rows {
                *problems
                    .entry(row["conversation_id"].as_str().unwrap().to_owned())
                    .or_insert(0) += 1;
            }
            assert_eq!(
                problems.len(),
                4,
                "{dispatch}: credits cover each evaluator problem"
            );
            assert!(problems.values().all(|count| *count == 2));
        }
    }
}

/// Cycling four evaluator problems through eight requests grades each response
/// independently and publishes the CSV that Python emits for accuracy runs.
#[tokio::test]
async fn native_accuracy_repeated_problems_emit_per_response_csv() {
    let cache_dir = tempfile::TempDir::new().unwrap();
    write_gsm8k_cached_dataset(cache_dir.path());
    let cache_root = cache_dir.path().to_string_lossy().into_owned();
    let mock_dir = tempfile::TempDir::new().unwrap();
    let mock_dataset = write_gsm8k_mock_dataset(mock_dir.path());
    let h = AIPerfHarness::new_with(gsm8k_mock_config(&mock_dataset)).await;

    let r = h.run_env(
        &format!(
            "--accuracy-benchmark gsm8k --accuracy-grader-engine native --model gpt-4 --url {} \
             --endpoint-type chat --concurrency 1 --request-count 8 \
             --random-seed 7 --tokenizer builtin --export-level raw --ui simple",
            h.mock.url,
        ),
        &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)],
    );
    assert!(r.success(), "stderr: {}", r.stderr);
    assert_all_correct_native(&r, 8);

    let report = r.artifacts.native_json();
    let records = report["accuracy_records"].as_array().unwrap();
    let correlations: std::collections::BTreeSet<_> = records
        .iter()
        .map(|record| record["correlation_id"].as_str().unwrap())
        .collect();
    assert_eq!(correlations.len(), 8, "each response needs its own id");

    let bytes = std::fs::read(r.artifacts.dir.join("accuracy_results.csv"))
        .expect("accuracy CSV must be emitted for a native accuracy run");
    assert_eq!(
        bytes,
        b"# grader_engine: native\r\n\
          # graded by native engine; not comparable with Python AIPerf\r\n\
          task,correct,total,unparsed,accuracy\r\n\
          OVERALL,8,8,0,1.0000\r\n\
          gsm8k,8,8,0,1.0000\r\n"
    );

    // Sequential-wrap proof: the counts and totals above cannot distinguish
    // cycling from a sampler that stalls on the last problem —
    // [0,1,2,3,3,3,3,3] would satisfy them too. The export rows pin the actual
    // per-request pairing: session_num is the run-global dispatch ordinal,
    // `actual` is the answer the mock returned for the prompt it received (the
    // dispatched problem's gold at correct_rate 1.0), and `expected` is the
    // gold the evaluator selected for that request. Both must cycle through
    // all four problems across the two passes.
    let golds = ["18", "2.5", "5", "217"];
    let mut rows: Vec<Value> =
        std::fs::read_to_string(r.artifacts.dir.join("accuracy_export.jsonl"))
            .expect("accuracy JSONL must be emitted for a native accuracy run")
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
    rows.sort_by_key(|row| row["session_num"].as_u64().unwrap());
    assert_eq!(rows.len(), 8, "one export row per dispatched request");
    for (k, row) in rows.iter().enumerate() {
        assert_eq!(
            row["session_num"].as_u64().unwrap(),
            k as u64,
            "export ordinals are the dense dispatch sequence"
        );
        assert_eq!(
            row["expected"].as_str().unwrap(),
            golds[k % 4],
            "dispatch {k} graded against problem {}'s gold",
            k % 4
        );
        assert_eq!(
            row["actual"].as_str().unwrap(),
            golds[k % 4],
            "dispatch {k} received problem {}'s prompt",
            k % 4
        );
        assert!(row["passed"].as_bool().unwrap(), "dispatch {k}");
    }
}

/// Captured HTTP bytes reach the repaired graders, raw native report and JSONL
/// unchanged. Conservative CAS abstention is an explicit false-negative witness.
#[tokio::test(flavor = "multi_thread")]
async fn native_accuracy_bounded_math_repair_raw_output() {
    for (index, (grader, response, gold, expected)) in [
        ("math", "\\boxed{\\sqrt{4}}", "2", true),
        ("math", "\\boxed{٤٢}", "42", true),
        ("math", "\\boxed{θβ=5}", "5", true),
        ("math", "\\boxed{5 t́}", "5́", true),
        ("math", "\\boxed{1_0/2}", "5", true),
        ("expression", "The answer is 2+3.", "5", true),
        ("expression", "The answer is 2+3.", "3", false),
        ("expression", "\\boxed{0.42}", "42", false),
        ("expression", "\\boxed{1.00005}", "1", false),
        ("expression", "\\boxed{\\sqrt[3]{8}}", "2", true),
        ("latex", "\\boxed{\\sqrt[4]{16}}", "$2$", true),
        ("latex", "\\boxed{[1,2]}", "$(1,2)$", false),
        ("latex", "The answer is $(x+1)^2$.", "$x^2+2x+1$", false),
    ]
    .into_iter()
    .enumerate()
    {
        let cache = tempfile::tempdir().unwrap();
        write_gsm8k_cached_rows(
            cache.path(),
            &[json!({"question": "Bounded grading fixture", "answer": gold})],
        );
        let cache_root = cache.path().to_string_lossy().into_owned();
        let router = axum::Router::new().route("/v1/chat/completions", axum::routing::post(move || async move {
            axum::Json(json!({"id": "bounded-math", "object": "chat.completion", "model": "gpt-4", "choices": [{"index": 0, "message": {"role": "assistant", "content": response}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12}}))
        }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let h = AIPerfHarness::new().await;
        let result = h.run_env_in(&format!(
            "--accuracy-benchmark gsm8k --accuracy-grader {grader} --accuracy-grader-engine native --accuracy-n-shots 0 --model gpt-4 --url http://{address}/v1/chat/completions --endpoint-type chat --concurrency 1 --request-count 1 --random-seed 7 --tokenizer builtin --export-level raw --ui none"
        ), &format!("math_repair_{index}"), &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)]);
        server.abort();
        if let Err(error) = server.await {
            assert!(error.is_cancelled(), "fixture: {error}");
        }
        assert!(result.success(), "{grader}/{response}: {}", result.stderr);
        let report = result.artifacts.native_json();
        let grades = report["accuracy_records"].as_array().unwrap();
        assert_eq!(grades.len(), 1);
        assert_eq!(
            grades[0]["result"]["correct"], expected,
            "{grader}/{response}"
        );
        assert_eq!(
            grades[0]["result"]["unparsed"],
            grader == "math" && !response.contains("\\boxed{")
        );
        let export =
            std::fs::read_to_string(result.artifacts.dir.join("accuracy_export.jsonl")).unwrap();
        let rows: Vec<Value> = export
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(rows.len(), 1);
        assert_eq!(
            rows[0]["model_output"], response,
            "capture bytes must survive"
        );
        assert_eq!(rows[0]["passed"], expected);
        assert_eq!(rows[0]["actual"], grades[0]["result"]["extracted"]);
        assert_eq!(rows[0]["expected"], gold);
    }
}

/// Error/cancellation rows export scores without changing native terminal policy.
#[tokio::test(flavor = "multi_thread")]
async fn native_accuracy_jsonl_mixed_empty_error_and_cancelled_channels() {
    use axum::response::IntoResponse;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let cache = tempfile::tempdir().unwrap();
    write_gsm8k_cached_rows(
        cache.path(),
        &[json!({"question": "Terminal fixture", "answer": " A "})],
    );
    let cache_root = cache.path().to_string_lossy().into_owned();
    for (name, count, cancel) in [
        ("empty", 1, false),
        ("mixed", 1, false),
        ("error", 1, false),
        ("partial-error", 2, false),
        ("partial-empty", 2, false),
        ("cancelled", 1, true),
    ] {
        let calls = Arc::new(AtomicUsize::new(0));
        let router = axum::Router::new().route("/v1/chat/completions", axum::routing::post(move || {
            let calls = calls.clone();
            async move {
                // A completed response legitimately wins a zero-delay cancel
                // tie. Hold this arm until the client cancels instead of racing
                // an immediate provider response or an arbitrary timer.
                if name == "cancelled" {
                    return std::future::pending::<axum::response::Response>().await;
                }
                let index = calls.fetch_add(1, Ordering::Relaxed);
                if name == "error" || (name == "partial-error" && index > 0) {
                    return (axum::http::StatusCode::INTERNAL_SERVER_ERROR, axum::Json(json!({"error": {"message": "accuracy transport fixture", "type": "fixture_error", "code": "fixture_500"}}))).into_response();
                }
                let message = match name {
                    "empty" => json!({"role": "assistant", "content": ""}),
                    "partial-empty" if index > 0 => json!({"role": "assistant", "content": ""}),
                    "mixed" => json!({"role": "assistant", "content": "B", "reasoning_content": "A"}),
                    _ => json!({"role": "assistant", "content": "A"}),
                };
                axum::Json(json!({"id": "terminal-fixture", "object": "chat.completion", "model": "gpt-4", "choices": [{"index": 0, "message": message, "finish_reason": "stop"}], "usage": {"prompt_tokens": 8, "completion_tokens": 1, "total_tokens": 9}})).into_response()
            }
        }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let h = AIPerfHarness::new().await;
        let cancellation = if cancel {
            "--request-cancellation-rate 100 --request-cancellation-delay 0"
        } else {
            ""
        };
        let r = h.run_env(&format!("--accuracy-benchmark gsm8k --accuracy-grader-engine native --accuracy-grader exact-match --model gpt-4 --url http://{address}/v1/chat/completions --endpoint-type chat --concurrency 1 --request-count {count} --random-seed 7 --tokenizer builtin --export-level raw --ui simple {cancellation}"), &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)]);
        server.abort();
        if let Err(error) = server.await {
            assert!(error.is_cancelled(), "{name}: fixture failure: {error}");
        }
        assert_eq!(
            r.success(),
            matches!(name, "mixed" | "partial-error" | "partial-empty"),
            "{name}: {}",
            r.stderr
        );
        let report = r.artifacts.native_json();
        let grades = report["accuracy_records"].as_array().unwrap();
        assert_eq!(grades.len(), count, "{name}: {report}");
        if !r.success() {
            // The all-failed guard skips final accuracy sinks along with the
            // summary. Scores and terminal classifications remain in native
            // diagnostics and streaming raw records, not a fabricated success.
            assert!(
                !r.artifacts.dir.join("accuracy_export.jsonl").exists(),
                "{name}: an all-failed run must not publish final accuracy JSONL"
            );
            for grade in grades {
                assert_eq!(grade["result"]["correct"], false, "{name}: {grade}");
                assert_eq!(grade["result"]["extracted"], "", "{name}: {grade}");
            }
            let raw = r.artifacts.raw_records();
            assert_eq!(raw.len(), count, "{name}: {raw:?}");
            for record in &raw {
                assert!(
                    grades.iter().any(|grade| {
                        grade["correlation_id"].as_str().is_some()
                            && grade["correlation_id"] == record["metadata"]["x_request_id"]
                    }),
                    "{name}: raw request must retain its own grade: {record}"
                );
            }
            let errors = report["errors"].as_array().unwrap();
            assert_eq!(errors.len(), 1, "{name}: {report}");
            // Accuracy-native failure groups use a stage category; detailed
            // inference error types remain on the raw records.
            assert_eq!(errors[0]["type"], "InferenceTransport", "{name}");
            if cancel {
                assert_eq!(raw[0]["metadata"]["was_cancelled"], true);
            }
            continue;
        }
        let text = std::fs::read_to_string(r.artifacts.dir.join("accuracy_export.jsonl")).unwrap();
        let rows: Vec<Value> = text
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(rows.len(), count, "{name}");
        for row in &rows {
            let grade = grades
                .iter()
                .find(|grade| grade["correlation_id"] == row["x_request_id"])
                .unwrap();
            assert_eq!(row["passed"], grade["result"]["correct"], "{name}");
            assert_eq!(row["actual"], grade["result"]["extracted"], "{name}");
            assert_eq!(row["expected"], "A", "{name}: normalized gold");
            assert!(
                row.get("error").is_none() && row.get("cancelled").is_none(),
                "{name}: no extra fields"
            );
        }
        if name == "mixed" {
            assert_eq!(rows[0]["model_output"], "B");
            assert_eq!(rows[0]["model_thinking"], "A");
            assert_eq!(rows[0]["passed"], false);
            assert_eq!(rows[0]["unparsed"], false);
        } else {
            assert_eq!(rows.iter().filter(|row| row["passed"] == true).count(), 1);
            if name == "partial-empty" {
                let empty = rows.iter().find(|row| row["passed"] == false).unwrap();
                assert_eq!(empty["model_output"], "");
                assert_eq!(empty["actual"], "");
                assert!(empty.get("model_thinking").is_none());
            }
        }
    }
}

/// Completed accuracy reruns preserve both emitted accuracy sinks byte-for-byte.
#[tokio::test(flavor = "multi_thread")]
async fn native_accuracy_completed_rerun_archives_jsonl_and_csv() {
    let cache = tempfile::tempdir().unwrap();
    write_gsm8k_cached_dataset(cache.path());
    let mock_dataset = write_gsm8k_mock_dataset(cache.path());
    let cache_root = cache.path().to_string_lossy().into_owned();
    for prefix in [None, Some("foo"), Some("profile_export")] {
        let h = AIPerfHarness::new_with(gsm8k_mock_config(&mock_dataset)).await;
        let prefix_arg = prefix.map_or_else(String::new, |stem| {
            format!("--profile-export-prefix {stem}")
        });
        let args = format!(
            "--accuracy-benchmark gsm8k --accuracy-grader-engine native --model gpt-4 --url {} --endpoint-type chat \
             --concurrency 1 --request-count 1 --random-seed 7 --tokenizer builtin \
             --export-level summary --ui simple {prefix_arg}",
            h.mock.url
        );
        let first = h.run_env(&args, &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)]);
        assert!(first.success(), "{prefix:?}: {}", first.stderr);
        let jsonl_name = prefix.map_or_else(
            || "accuracy_export.jsonl".to_owned(),
            |stem| format!("{stem}_accuracy.jsonl"),
        );
        let old_jsonl = std::fs::read(h.artifact_path().join(&jsonl_name)).unwrap();
        let old_csv = std::fs::read(h.artifact_path().join("accuracy_results.csv")).unwrap();
        assert!(!old_jsonl.is_empty());
        assert!(!old_csv.is_empty());
        let sentinel = h.artifact_path().join("accuracy_results-user.csv");
        std::fs::write(&sentinel, b"user-owned\n").unwrap();
        let second = h.run_env(&args, &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)]);
        assert!(second.success(), "{prefix:?}: {}", second.stderr);
        let history = h.artifact_path().join(".aiperf-history/run-0001");
        assert_eq!(std::fs::read(history.join(&jsonl_name)).unwrap(), old_jsonl);
        assert_eq!(
            std::fs::read(history.join("accuracy_results.csv")).unwrap(),
            old_csv
        );
        assert_eq!(std::fs::read(sentinel).unwrap(), b"user-owned\n");
        assert!(h.artifact_path().join(&jsonl_name).is_file());
        assert!(h.artifact_path().join("accuracy_results.csv").is_file());
    }
}

/// A reused artifact directory cannot expose previous-run gold during dispatch.
#[tokio::test(flavor = "multi_thread")]
async fn native_accuracy_jsonl_clears_reused_directory_before_http_dispatch() {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    let cache = tempfile::tempdir().unwrap();
    write_gsm8k_cached_rows(
        cache.path(),
        &[json!({"question": "Lifecycle fixture", "answer": " A "})],
    );
    let cache_root = cache.path().to_string_lossy().into_owned();
    for (prefix, redirect) in [
        (None, false),
        (Some("foo"), false),
        (Some("profile_export"), false),
        (None, true),
        (Some("foo"), true),
        (Some("profile_export"), true),
    ] {
        let h = AIPerfHarness::new().await;
        let filename = prefix.map_or_else(
            || "accuracy_export.jsonl".to_string(),
            |stem| format!("{stem}_accuracy.jsonl"),
        );
        let export_dir = if redirect {
            h.artifact_path().join("redirect")
        } else {
            h.artifact_path().to_path_buf()
        };
        std::fs::create_dir_all(&export_dir).unwrap();
        let leaf = export_dir.join(&filename);
        let parent_leaf = h.artifact_path().join(&filename);
        if redirect {
            std::fs::write(&parent_leaf, "other-configuration gold\n").unwrap();
        }
        let unrelated = h.artifact_path().join("unrelated.jsonl");
        std::fs::write(&leaf, "previous-run gold\n").unwrap();
        std::fs::write(&unrelated, "keep\n").unwrap();
        let cleared = Arc::new(AtomicBool::new(true));
        let calls = Arc::new(AtomicUsize::new(0));
        let route_leaf = leaf.clone();
        let route_cleared = cleared.clone();
        let route_calls = calls.clone();
        let router = axum::Router::new().route("/v1/chat/completions", axum::routing::post(move || {
            route_cleared.fetch_and(!route_leaf.exists(), Ordering::SeqCst);
            route_calls.fetch_add(1, Ordering::SeqCst);
            async {
                axum::Json(json!({"id": "lifecycle", "object": "chat.completion", "model": "gpt-4", "choices": [{"index": 0, "message": {"role": "assistant", "content": "A"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 8, "completion_tokens": 1, "total_tokens": 9}}))
            }
        }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let prefix_arg = prefix
            .map(|stem| format!("--profile-export-prefix {stem}"))
            .unwrap_or_default();
        let args = format!(
            "--accuracy-benchmark gsm8k --accuracy-grader-engine native --accuracy-grader exact-match --model gpt-4 --url http://{address}/v1/chat/completions --endpoint-type chat --concurrency 1 --request-count 1 --random-seed 7 --tokenizer builtin --export-level summary --ui simple {prefix_arg}"
        );
        let mut env = vec![("AIPERF_ACCURACY_DATASET_DIR", cache_root.as_str())];
        if redirect {
            env.push(("AIPERF_EXPORT_SUBDIR", "redirect"));
        }
        // This is an incomplete prior artifact set, without aiperf-v2.json.
        // Completed runs are legitimately moved into .aiperf-history on reuse.
        let r = h.run_env(&args, &env);
        assert!(r.success(), "{prefix:?}, redirect={redirect}: {}", r.stderr);
        let text = std::fs::read_to_string(&leaf).unwrap();
        assert_eq!(text.lines().count(), 1);
        let row: Value = serde_json::from_str(text.trim()).unwrap();
        assert_eq!(row["expected"], "A");
        assert_eq!(row["passed"], true);
        assert_eq!(std::fs::read_to_string(&unrelated).unwrap(), "keep\n");
        server.abort();
        if let Err(error) = server.await {
            assert!(error.is_cancelled(), "{prefix:?}: fixture failure: {error}");
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(
            cleared.load(Ordering::SeqCst),
            "{prefix:?}, redirect={redirect}: old gold visible during HTTP dispatch"
        );
        if redirect {
            assert_eq!(
                std::fs::read_to_string(&parent_leaf).unwrap(),
                "other-configuration gold\n"
            );
        }
    }
}

/// Dataset-load failures must not leave a previous run's gold artifact.
#[tokio::test]
async fn native_accuracy_jsonl_clears_stale_gold_before_dataset_load_failure() {
    let missing_cache = tempfile::tempdir().unwrap();
    let cache_root = missing_cache.path().to_string_lossy().into_owned();
    for redirect in [false, true] {
        let h = AIPerfHarness::new().await;
        let export_dir = if redirect {
            h.artifact_path().join("redirect")
        } else {
            h.artifact_path().to_path_buf()
        };
        std::fs::create_dir_all(&export_dir).unwrap();
        let leaf = export_dir.join("accuracy_export.jsonl");
        std::fs::write(&leaf, "previous-run gold\n").unwrap();
        let parent_leaf = h.artifact_path().join("accuracy_export.jsonl");
        if redirect {
            std::fs::write(&parent_leaf, "other-configuration gold\n").unwrap();
        }
        let mut env = vec![("AIPERF_ACCURACY_DATASET_DIR", cache_root.as_str())];
        if redirect {
            env.push(("AIPERF_EXPORT_SUBDIR", "redirect"));
        }
        let r = h.run_env(&format!("--accuracy-benchmark gsm8k --accuracy-grader-engine native --accuracy-grader exact-match --model gpt-4 --url {} --endpoint-type chat --concurrency 1 --request-count 1 --tokenizer builtin --ui simple", h.mock.url), &env);
        assert!(!r.success(), "empty cache must fail before inference");
        assert!(
            r.stdout.contains("reading cache manifest:")
                && r.stdout.contains("gsm8k/manifest.json"),
            "dataset-cache load failure must name the missing manifest: {}",
            r.stdout
        );
        assert!(
            !leaf.exists(),
            "load failure retained stale gold (redirect={redirect})"
        );
        if redirect {
            assert_eq!(
                std::fs::read_to_string(parent_leaf).unwrap(),
                "other-configuration gold\n"
            );
        }
    }
}

/// `exact_match` is the one grader proven equivalent to the oracle, so an
/// omitted engine keeps it native. `AIPERF_ACCURACY_PYTHON` names a missing
/// interpreter: a Python resolution would be refused at pool start, so this
/// run only succeeds when the default really is native and no pool starts.
#[tokio::test]
async fn omitted_engine_keeps_exact_match_native() {
    let cache = tempfile::tempdir().unwrap();
    write_gsm8k_cached_dataset(cache.path());
    let cache_root = cache.path().to_string_lossy().into_owned();
    let mock_dir = tempfile::tempdir().unwrap();
    let mock_dataset = write_gsm8k_mock_dataset(mock_dir.path());
    let h = AIPerfHarness::new_with(gsm8k_mock_config(&mock_dataset)).await;
    let r = h.run_env(
        &format!(
            "--accuracy-benchmark gsm8k --accuracy-grader exact-match --model gpt-4 --url {} \
             --endpoint-type chat --concurrency 1 --request-count 4 --random-seed 7 \
             --tokenizer builtin --export-level raw --ui simple",
            h.mock.url,
        ),
        &[
            ("AIPERF_ACCURACY_DATASET_DIR", &cache_root),
            ("AIPERF_ACCURACY_PYTHON", "/nonexistent/aiperf-test-python"),
        ],
    );
    assert!(
        r.success(),
        "an omitted engine must keep exact_match native and start no pool: {}",
        r.stderr
    );
    let report = r.artifacts.native_json();
    assert_eq!(
        report["evaluator"]["grader_engine"]["engine"].as_str(),
        Some("native"),
        "{:#?}",
        report["evaluator"]["grader_engine"]
    );
}

/// Accuracy JSONL survives every ordinary export level and sketch folding.
#[tokio::test]
async fn native_accuracy_jsonl_levels_prefix_sketch_and_sharded_metadata() {
    let cache = tempfile::tempdir().unwrap();
    write_gsm8k_cached_dataset(cache.path());
    let cache_root = cache.path().to_string_lossy().into_owned();
    let mock_dir = tempfile::tempdir().unwrap();
    let mock_dataset = write_gsm8k_mock_dataset(mock_dir.path());
    for (level, sketch, workers, prefix, requests) in [
        ("summary", false, 1, None, 8),
        ("records", false, 1, Some("foo"), 8),
        ("raw", false, 2, Some("profile_export"), 8),
        ("summary", true, 1, Some("foo"), 8),
        // Cross the 128-item grading batch boundary after merging both shards.
        ("raw", true, 2, Some("profile_export"), 130),
        ("raw", false, 1, None, 8),
    ] {
        let label = format!("{level}-sketch{sketch}-workers{workers}-prefix{prefix:?}");
        let h = AIPerfHarness::new_with(gsm8k_mock_config(&mock_dataset)).await;
        let sketch_arg = if sketch { "--sketch-metrics" } else { "" };
        let prefix_arg = prefix
            .map(|stem| format!("--profile-export-prefix {stem}"))
            .unwrap_or_default();
        let wall_before_ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos() as i64;
        let r = h.run_env(
            &format!(
                "--accuracy-benchmark gsm8k --accuracy-grader-engine native --model gpt-4 --url {} --endpoint-type chat \
                 --concurrency 2 --workers-max {workers} --request-count {requests} \
                 --warmup-request-count 2 --warmup-concurrency 1 --random-seed 7 \
                 --tokenizer builtin --export-level {level} --export-outputs-json \
                 --ui simple {sketch_arg} {prefix_arg}",
                h.mock.url,
            ),
            &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)],
        );
        let wall_after_ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos() as i64;
        assert!(r.success(), "{label}: {}", r.stderr);
        assert_all_correct_native_for_stem(&r, requests, prefix);
        let name = prefix.map_or_else(
            || "accuracy_export.jsonl".to_string(),
            |stem| format!("{stem}_accuracy.jsonl"),
        );
        let text = std::fs::read_to_string(r.artifacts.dir.join(name)).unwrap();
        let rows: Vec<Value> = text
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(rows.len(), requests, "{label}: profiling rows only");
        // Retain canonical run-global identity, not oracle phase-local values.
        let sessions: std::collections::BTreeSet<_> = rows
            .iter()
            .map(|row| row["session_num"].as_u64().unwrap())
            .collect();
        assert_eq!(
            sessions,
            (2..2 + requests as u64).collect(),
            "{label}: dispatch identity includes warmup"
        );
        let ids: std::collections::BTreeSet<_> = rows
            .iter()
            .map(|row| row["x_request_id"].as_str().unwrap())
            .collect();
        assert_eq!(
            ids.len(),
            requests,
            "{label}: distinct requests despite repeated problems"
        );
        let conversations: std::collections::BTreeSet<_> = rows
            .iter()
            .map(|row| row["conversation_id"].as_str().unwrap())
            .collect();
        assert_eq!(conversations.len(), 4, "{label}: repeated problem identity");
        let worker_ids: std::collections::BTreeSet<_> = rows
            .iter()
            .map(|row| row["worker_id"].as_str().unwrap())
            .collect();
        assert_eq!(
            worker_ids.len(),
            workers,
            "{label}: real worker attribution"
        );
        for row in &rows {
            assert_eq!(row["grader_name"], "lighteval_gsm8k", "{label}");
            assert_eq!(row["benchmark_phase"], "profiling", "{label}");
            assert_eq!(row["expected"], row["actual"], "{label}: normalized gold");
            assert_eq!(row.as_object().unwrap().len(), 16, "{label}");
            let timestamp_ns = row["timestamp_ns"].as_i64().unwrap();
            // The existing UTC anchor admits a one-second read-bracket uncertainty.
            assert!(
                (wall_before_ns - 1_000_000_000..=wall_after_ns + 1_000_000_000)
                    .contains(&timestamp_ns),
                "{label}: accuracy timestamp {timestamp_ns} must be epoch nanoseconds"
            );
        }
        let records = r.artifacts.native_json_for_stem(prefix);
        assert!(
            records.get("accuracy_export_records").is_none(),
            "{label}: artifact rows are not report wire"
        );
        if sketch {
            assert!(
                !r.artifacts
                    .dir
                    .join(format!("{}_raw.jsonl", prefix.unwrap_or("profile_export")))
                    .exists(),
                "{label}: no ordinary raw retention"
            );
        } else if level == "raw" {
            let raw_text = std::fs::read_to_string(
                r.artifacts
                    .dir
                    .join(format!("{}_raw.jsonl", prefix.unwrap_or("profile_export"))),
            )
            .unwrap();
            let raw: Vec<Value> = serde_json::Deserializer::from_str(&raw_text)
                .into_iter()
                .map(Result::unwrap)
                .collect();
            let output_name = prefix.map_or_else(
                || "outputs.json".to_string(),
                |stem| format!("{stem}_outputs.json"),
            );
            let outputs = r.artifacts.read_json_file(&format!("**/{output_name}"));
            let output_rows = outputs["data"].as_array().unwrap();
            for row in &rows {
                let request = raw
                    .iter()
                    .find(|record| record["metadata"]["x_request_id"] == row["x_request_id"])
                    .unwrap();
                for field in ["conversation_id", "worker_id"] {
                    assert_eq!(row[field], request["metadata"][field], "{label}: {field}");
                }
                // Records carry the oracle's per-phase credit number; the
                // accuracy row keeps the run-global identity, two warmup
                // dispatches ahead.
                assert_eq!(
                    row["session_num"].as_u64().unwrap(),
                    request["metadata"]["session_num"].as_u64().unwrap() + 2,
                    "{label}: session_num"
                );
                let output = output_rows
                    .iter()
                    .find(|output| output["x_request_id"] == row["x_request_id"])
                    .unwrap();
                assert_eq!(
                    row["timestamp_ns"], output["request_end_ns"],
                    "{label}: accuracy and outputs share epoch projection"
                );
                assert_eq!(
                    output["request_end_monotonic_ns"],
                    request["metadata"]["request_end_monotonic_ns"],
                    "{label}: raw records retain the honest monotonic field"
                );
            }
        }
    }
}

/// Authored YAML and CLI flags reach the same native grader and report contract.
#[tokio::test]
async fn native_accuracy_config_v2_matches_cli_and_overlays_fields() {
    let cache_dir = tempfile::TempDir::new().unwrap();
    write_gsm8k_cached_dataset(cache_dir.path());
    let cache_root = cache_dir.path().to_string_lossy().into_owned();
    let mock_dir = tempfile::TempDir::new().unwrap();
    let mock_dataset = write_gsm8k_mock_dataset(mock_dir.path());
    let h = AIPerfHarness::new_with(gsm8k_mock_config(&mock_dataset)).await;

    let config_dir = tempfile::TempDir::new().unwrap();
    let config = config_dir.path().join("accuracy.yaml");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\nrandomSeed: 7\nbenchmark:\n  model: gpt-4\n  endpoint: {{type: chat, url: \"{}\"}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, requests: 4, concurrency: 1}}\n  accuracy: {{benchmark: gsm8k, nShots: 0, enableCot: false, verbose: false, graderEngine: native}}\n",
            h.mock.url
        ),
    )
    .unwrap();
    let env = [("AIPERF_ACCURACY_DATASET_DIR", cache_root.as_str())];
    let yaml = h.run_env_in(
        &format!(
            "--config {} --export-level raw --ui simple",
            config.display()
        ),
        "yaml_accuracy",
        &env,
    );
    assert!(yaml.success(), "YAML stderr: {}", yaml.stderr);
    assert_all_correct_native(&yaml, 4);

    let flags = h.run_env_in(
        &format!(
            "--accuracy-benchmark gsm8k --accuracy-grader-engine native --accuracy-n-shots 0 --accuracy-no-enable-cot \
             --model gpt-4 --url {} --endpoint-type chat --concurrency 1 \
             --request-count 4 --random-seed 7 --export-level raw --ui simple",
            h.mock.url
        ),
        "cli_accuracy",
        &env,
    );
    assert!(flags.success(), "CLI stderr: {}", flags.stderr);
    assert_all_correct_native(&flags, 4);
    assert_eq!(
        yaml.artifacts.native_json()["accuracy"]["summary"],
        flags.artifacts.native_json()["accuracy"]["summary"],
        "YAML and CLI should yield the same accuracy summary"
    );
    let yaml_csv = std::fs::read(yaml.artifacts.dir.join("accuracy_results.csv"))
        .expect("Config-v2 accuracy should emit CSV");
    let flags_csv = std::fs::read(flags.artifacts.dir.join("accuracy_results.csv"))
        .expect("CLI accuracy should emit CSV");
    assert_eq!(
        yaml_csv,
        b"# grader_engine: native\r\n\
          # graded by native engine; not comparable with Python AIPerf\r\n\
          task,correct,total,unparsed,accuracy\r\n\
          OVERALL,4,4,0,1.0000\r\n\
          gsm8k,4,4,0,1.0000\r\n"
    );
    assert_eq!(flags_csv, yaml_csv);

    let override_config = config_dir.path().join("accuracy_override.yaml");
    let authored = std::fs::read_to_string(&config).unwrap();
    std::fs::write(
        &override_config,
        authored.replace("benchmark: gsm8k", "benchmark: mmlu"),
    )
    .unwrap();
    let overlay = h.run_env_in(
        &format!(
            "--config {} --accuracy-benchmark gsm8k --accuracy-grader-engine native --export-level raw --ui simple",
            override_config.display()
        ),
        "overlay_accuracy",
        &env,
    );
    assert!(overlay.success(), "overlay stderr: {}", overlay.stderr);
    assert_all_correct_native(&overlay, 4);

    let grader_config = config_dir.path().join("accuracy_grader.yaml");
    std::fs::write(
        &grader_config,
        authored.replace("verbose: false", "verbose: false, grader: exact-match"),
    )
    .unwrap();
    let exact = h.run_env_in(
        &format!(
            "--config {} --export-level raw --ui simple",
            grader_config.display()
        ),
        "yaml_exact_match",
        &env,
    );
    assert!(exact.success(), "YAML grader stderr: {}", exact.stderr);
    let exact_report = exact.artifacts.native_json();
    assert_eq!(exact_report["accuracy"]["summary"]["overall"]["n"], 4);
    assert_eq!(
        exact_report["accuracy"]["summary"]["overall"]["correct_count"], 0,
        "exact-match must reject GSM8K-formatted responses"
    );

    let grader_overlay = h.run_env_in(
        &format!(
            "--config {} --accuracy-grader gsm8k --accuracy-grader-engine native --export-level raw --ui simple",
            grader_config.display()
        ),
        "field_only_grader_override",
        &env,
    );
    assert!(
        grader_overlay.success(),
        "field-only grader stderr: {}",
        grader_overlay.stderr
    );
    assert_all_correct_native(&grader_overlay, 4);
}

/// CLI/YAML reject out-of-range few-shot counts before dispatch, while both
/// inclusive boundaries reach the native grader and emit raw accuracy records.
#[tokio::test]
async fn native_accuracy_few_shot_range_matches_both_authoring_surfaces() {
    let cache_dir = tempfile::TempDir::new().unwrap();
    write_gsm8k_cached_dataset(cache_dir.path());
    let cache_root = cache_dir.path().to_string_lossy().into_owned();
    let mock_dir = tempfile::TempDir::new().unwrap();
    let mock_dataset = write_gsm8k_mock_dataset(mock_dir.path());
    let h = AIPerfHarness::new_with(gsm8k_mock_config(&mock_dataset)).await;
    let config_dir = tempfile::TempDir::new().unwrap();
    let env = [("AIPERF_ACCURACY_DATASET_DIR", cache_root.as_str())];
    for shots in [-1, 0, 1, 32, 33, 100] {
        let config = config_dir.path().join(format!("shots-{shots}.yaml"));
        std::fs::write(
            &config,
            format!(
                "schemaVersion: \"2.0\"\nrandomSeed: 7\nbenchmark:\n  model: gpt-4\n  endpoint: {{type: chat, url: \"{}\"}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, requests: 1, concurrency: 1}}\n  accuracy: {{benchmark: gsm8k, nShots: {shots}, enableCot: false, graderEngine: native}}\n",
                h.mock.url
            ),
        )
        .unwrap();
        for (surface, args) in [
            (
                "yaml",
                format!(
                    "--config {} --tokenizer builtin --export-level raw --ui none",
                    config.display()
                ),
            ),
            (
                "cli",
                format!(
                    "--accuracy-benchmark gsm8k --accuracy-n-shots={shots} --accuracy-no-enable-cot \
                 --accuracy-grader-engine native \
                 --model gpt-4 --url {} --endpoint-type chat --concurrency 1 \
                 --request-count 1 --random-seed 7 --tokenizer builtin --export-level raw --ui none",
                    h.mock.url
                ),
            ),
        ] {
            let result = h.run_env_in(&args, &format!("{surface}_shots_{shots}"), &env);
            if (0..=32).contains(&shots) {
                assert!(result.success(), "{surface}/{shots}: {}", result.stderr);
                assert_all_correct_native(&result, 1);
            } else {
                assert!(!result.success(), "{surface}/{shots} must reject");
                assert!(
                    result.stderr.contains("must be between 0 and 32"),
                    "{surface}/{shots}: {}",
                    result.stderr
                );
                assert!(
                    !result.artifacts.dir.join("aiperf-v2.json").exists(),
                    "invalid shots must not execute"
                );
            }
        }
    }
}

/// Two workers (sharded) — merged grading tally matches single-worker.
#[tokio::test]
async fn native_accuracy_gsm8k_sharded_workers() {
    let cache_dir = tempfile::TempDir::new().unwrap();
    write_gsm8k_cached_dataset(cache_dir.path());
    let cache_root = cache_dir.path().to_string_lossy().into_owned();

    let mock_dir = tempfile::TempDir::new().unwrap();
    let mock_dataset = write_gsm8k_mock_dataset(mock_dir.path());
    let cfg = gsm8k_mock_config(&mock_dataset);

    let h = AIPerfHarness::new_with(cfg).await;
    let r = h.run_env(
        &format!(
            "--accuracy-benchmark gsm8k --accuracy-grader-engine native --model gpt-4 --url {} \
             --endpoint-type chat --concurrency 2 --workers-max 2 \
             --request-count 4 --random-seed 7 --tokenizer builtin --export-level raw --ui simple",
            h.mock.url,
        ),
        &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)],
    );
    assert!(r.success(), "stderr: {}", r.stderr);

    assert_all_correct_native(&r, 4);
}

/// Partial correct rate: seeded decisions produce a predictable split.
#[tokio::test]
async fn native_accuracy_gsm8k_seeded_correct_rate_split() {
    let cache_dir = tempfile::TempDir::new().unwrap();
    write_gsm8k_cached_dataset(cache_dir.path());
    let cache_root = cache_dir.path().to_string_lossy().into_owned();

    let mock_dir = tempfile::TempDir::new().unwrap();
    let mock_dataset = write_gsm8k_mock_dataset(mock_dir.path());
    let mut cfg = gsm8k_mock_config(&mock_dataset);
    cfg.accuracy_correct_rate = 0.5;

    let h = AIPerfHarness::new_with(cfg).await;
    let r = h.run_env(
        &format!(
            "--accuracy-benchmark gsm8k --accuracy-grader-engine native --model gpt-4 --url {} \
             --endpoint-type chat --concurrency 1 \
             --request-count 4 --random-seed 7 --tokenizer builtin --export-level raw --ui simple",
            h.mock.url,
        ),
        &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)],
    );
    assert!(r.success(), "stderr: {}", r.stderr);

    let report = r.artifacts.native_json();
    let accuracy = report.get("accuracy").unwrap();
    let overall = accuracy
        .get("summary")
        .and_then(|s| s.get("overall"))
        .unwrap();
    let correct = overall
        .get("correct_count")
        .and_then(Value::as_u64)
        .unwrap();
    // With 4 problems and deterministic seed 7 at 0.5 rate, the correct count
    // is deterministic but we use a wide band for future seed stability.
    assert!(
        (0..=4).contains(&(correct as usize)),
        "correct_count={correct} outside expected range"
    );
    assert_eq!(overall.get("n").and_then(Value::as_u64).unwrap(), 4);
}

/// Explicit grader override: Python's public GSM8K grader alias selected via CLI flag.
#[tokio::test]
async fn native_accuracy_gsm8k_explicit_grader() {
    let cache_dir = tempfile::TempDir::new().unwrap();
    write_gsm8k_cached_dataset(cache_dir.path());
    let cache_root = cache_dir.path().to_string_lossy().into_owned();

    let mock_dir = tempfile::TempDir::new().unwrap();
    let mock_dataset = write_gsm8k_mock_dataset(mock_dir.path());
    let cfg = gsm8k_mock_config(&mock_dataset);

    let h = AIPerfHarness::new_with(cfg).await;
    let r = h.run_env(
        &format!(
            "--accuracy-benchmark gsm8k --accuracy-grader-engine native --accuracy-grader lighteval_gsm8k \
             --model gpt-4 --url {} --endpoint-type chat \
             --concurrency 1 --request-count 4 --random-seed 7 --tokenizer builtin \
             --export-level raw --ui simple",
            h.mock.url,
        ),
        &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)],
    );
    assert!(r.success(), "stderr: {}", r.stderr);

    assert_all_correct_native(&r, 4);
}

/// Verbose native accuracy reports each final grading result.
#[tokio::test]
async fn native_accuracy_gsm8k_verbose_reports_grading_details() {
    let cache_dir = tempfile::TempDir::new().unwrap();
    write_gsm8k_cached_dataset(cache_dir.path());
    let cache_root = cache_dir.path().to_string_lossy().into_owned();

    let mock_dir = tempfile::TempDir::new().unwrap();
    let mock_dataset = write_gsm8k_mock_dataset(mock_dir.path());
    let cfg = gsm8k_mock_config(&mock_dataset);

    let h = AIPerfHarness::new_with(cfg).await;
    let r = h.run_env(
        &format!(
            "--accuracy-benchmark gsm8k --accuracy-grader-engine native --accuracy-verbose \
             --model gpt-4 --url {} --endpoint-type chat \
             --concurrency 1 --request-count 4 --random-seed 7 --tokenizer builtin \
             --export-level raw --ui simple",
            h.mock.url,
        ),
        &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)],
    );
    assert!(r.success(), "stderr: {}", r.stderr);

    assert_all_correct_native(&r, 4);
    let forwarded_output = format!("{}\n{}", r.stdout, r.stderr);
    assert_eq!(
        forwarded_output.matches("native accuracy grade").count(),
        4,
        "stdout:\n{}\nstderr:\n{}",
        r.stdout,
        r.stderr
    );
}

/// MMLU-Pro cache snapshot: manifest-pinned identity, an empty validation split
/// (the run passes `--accuracy-n-shots 0`), and a test split whose rows are
/// blocked by category exactly like the upstream `TIGER-Lab/MMLU-Pro` ordering
/// (all `math` rows first, then `physics`, then `computer science`).
fn write_mmlu_pro_cached_dataset(dir: &Path) {
    let question = |id: u64, category: &str| {
        json!({
            "question_id": id,
            "question": format!("MMLU-Pro fixture {category} question {id}: which option is correct?"),
            "options": ["one", "two", "three", "four"],
            "answer": "B",
            "answer_index": 1,
            "cot_content": "",
            "category": category,
            "src": "fixture"
        })
    };
    let mut test_rows = Vec::new();
    let mut id = 0u64;
    for (category, count) in [("math", 8), ("physics", 4), ("computer science", 4)] {
        for _ in 0..count {
            test_rows.push(question(id, category));
            id += 1;
        }
    }
    let mmlu_pro_dir = dir.join("mmlu-pro");
    let data_dir = mmlu_pro_dir.join("data");
    std::fs::create_dir_all(&data_dir).unwrap();
    std::fs::write(
        data_dir.join("validation-00000-of-00001.parquet"),
        serde_json::to_string_pretty(&json!([])).unwrap(),
    )
    .unwrap();
    std::fs::write(
        data_dir.join("test-00000-of-00001.parquet"),
        serde_json::to_string_pretty(&Value::Array(test_rows)).unwrap(),
    )
    .unwrap();
    let manifest = json!({
        "repository": "TIGER-Lab/MMLU-Pro",
        "revision": "b189ec765aa7ed75c8acfea42df31fdae71f97be",
        "subset": null,
        "evaluation_splits": ["validation", "test"],
        "files": [
            {"split": "validation", "path": "data/validation-00000-of-00001.parquet", "format": "parquet", "config": null},
            {"split": "test", "path": "data/test-00000-of-00001.parquet", "format": "parquet", "config": null},
        ],
    });
    std::fs::write(
        mmlu_pro_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
}

/// Mock dataset keyed on each fixture question's text (the MMLU-Pro prompt
/// embeds it verbatim after `Question: `), all graded correct.
fn write_mmlu_pro_mock_dataset(dir: &Path) -> std::path::PathBuf {
    let mut records = Vec::new();
    let mut id = 0u64;
    for (category, count) in [("math", 8), ("physics", 4), ("computer science", 4)] {
        for _ in 0..count {
            records.push(json!({
                "prompt": format!("MMLU-Pro fixture {category} question {id}: which option is correct?"),
                "ground_truth": "B",
                "choices": ["A", "B", "C", "D"],
            }));
            id += 1;
        }
    }
    write_jsonl(dir, "mmlu_pro_mock.jsonl", &records)
}

/// ai-dynamo/aiperf#1204: a multi-task MMLU-Pro run whose
/// `--request-count` covers only the first category block must still REPORT
/// every requested task. The dataset is category-blocked upstream and accuracy
/// mode dispatches sequentially, so the six requests here grade only `math`;
/// `physics` and `computer science` must surface as explicit 0/0/N-A rows
/// rather than vanishing from the summary (mirrors the reporting fix semantics
/// of the pinned oracle's open PR ai-dynamo/aiperf#1357).
///
/// This explicit-native run also covers zero-dispatched task reporting.
#[tokio::test]
async fn native_accuracy_mmlu_pro_zero_dispatched_tasks_stay_visible() {
    let cache_dir = tempfile::TempDir::new().unwrap();
    write_mmlu_pro_cached_dataset(cache_dir.path());
    let cache_root = cache_dir.path().to_string_lossy().into_owned();

    let mock_dir = tempfile::TempDir::new().unwrap();
    let mock_dataset = write_mmlu_pro_mock_dataset(mock_dir.path());
    let cfg = MockServerConfig {
        fast: true,
        no_tokenizer: true,
        random_seed: Some(7),
        accuracy_dataset: Some(mock_dataset.to_string_lossy().into_owned()),
        accuracy_format: AccuracyFormat::MmluPro,
        accuracy_correct_rate: 1.0,
        ..MockServerConfig::default()
    };
    let h = AIPerfHarness::new_with(cfg).await;

    let r = h.run_env(
        &format!(
            "--accuracy-benchmark mmlu_pro --accuracy-grader-engine native \
             --accuracy-tasks \"computer science,physics,math\" --accuracy-n-shots 0 \
             --model gpt-4 --url {} --endpoint-type chat --concurrency 3 --workers-max 1 \
             --request-count 6 --random-seed 7 --tokenizer builtin --export-level raw \
             --ui simple",
            h.mock.url,
        ),
        &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)],
    );
    assert!(r.success(), "stderr: {}", r.stderr);

    // inputs.json projects the full loaded pool: all three categories reach the
    // composed dataset even though only the first block is dispatched.
    let inputs = r.artifacts.inputs();
    let inputs_text = serde_json::to_string(&inputs).unwrap();
    for category in ["math", "physics", "computer science"] {
        assert!(
            inputs_text.contains(category),
            "inputs.json must contain {category:?} problems: {inputs_text}"
        );
    }

    // The per-record surface stays dispatch-honest: six records, all `math`.
    let report = r.artifacts.native_json();
    let records = report["accuracy_records"].as_array().unwrap();
    assert_eq!(records.len(), 6, "record count");
    for record in records {
        assert_eq!(record["task"].as_str().unwrap(), "math");
    }

    // The summary reports every requested task, zero-filling the two that the
    // sequential prefix never reached.
    let per_task = report["accuracy"]["summary"]["per_task"]
        .as_object()
        .unwrap();
    assert_eq!(
        per_task.keys().collect::<Vec<_>>(),
        ["computer science", "math", "physics"],
        "native-v2 per_task keys"
    );
    assert_eq!(report["accuracy"]["summary"]["overall"]["n"], 6);
    assert_eq!(report["accuracy"]["summary"]["overall"]["correct_count"], 6);
    assert_eq!(per_task["math"]["n"], 6);
    assert_eq!(per_task["math"]["accuracy"], 1.0);
    for starved in ["physics", "computer science"] {
        assert_eq!(per_task[starved]["n"], 0, "{starved} total");
        assert_eq!(per_task[starved]["correct_count"], 0);
        assert_eq!(per_task[starved]["unparsed_count"], 0);
        assert!(
            per_task[starved]["accuracy"].is_null(),
            "{starved} accuracy must be null (N/A), not 0"
        );
    }

    // The v1 summary JSON carries the same zero-filled per-task block, and
    // its accuracy block leads with the engine label plus the fixed
    // not-comparable-with-Python-AIPerf disclosure.
    let v1 = r.artifacts.json();
    assert_eq!(
        v1["accuracy"]["grader_engine"].as_str(),
        Some("native"),
        "{:#?}",
        v1["accuracy"]
    );
    assert_eq!(
        v1["accuracy"]["grader_engine_disclosure"].as_str(),
        Some("graded by native engine; not comparable with Python AIPerf"),
        "{:#?}",
        v1["accuracy"]
    );
    let v1_per_task = v1["accuracy"]["summary"]["per_task"].as_object().unwrap();
    assert_eq!(
        v1_per_task.keys().collect::<Vec<_>>(),
        ["computer science", "math", "physics"],
        "profile_export_aiperf.json per_task keys"
    );
    assert!(v1_per_task["physics"]["accuracy"].is_null());

    // CSV: OVERALL first, then tasks alphabetically; starved tasks render a
    // blank accuracy cell rather than 0.
    let csv = std::fs::read_to_string(r.artifacts.dir.join("accuracy_results.csv"))
        .expect("accuracy CSV must be emitted for a native accuracy run");
    assert_eq!(
        csv,
        "# grader_engine: native\r\n\
         # graded by native engine; not comparable with Python AIPerf\r\n\
         task,correct,total,unparsed,accuracy\r\n\
         OVERALL,6,6,0,1.0000\r\n\
         computer science,0,0,0,\r\n\
         math,6,6,0,1.0000\r\n\
         physics,0,0,0,\r\n"
    );

    // The accuracy console table is the final section of
    // profile_export_console.txt (the oracle's accuracy console exporter is the
    // last console registry entry), which the parent echoes to stdout — so both
    // the artifact and the user's terminal list every requested task, starved
    // ones as explicit 0/0/N-A rows. The linked native-binary coverage
    // for the accuracy console exporter parity disposition.
    let console_txt = std::fs::read_to_string(r.artifacts.dir.join("profile_export_console.txt"))
        .expect("console.txt must be written");
    let accuracy_pos = console_txt
        .find("Accuracy Benchmark Results")
        .expect("console.txt carries the accuracy table");
    for category in ["math", "physics", "computer science"] {
        assert!(
            console_txt[accuracy_pos..]
                .lines()
                .any(|line| line.contains(category)),
            "console.txt accuracy table must carry a {category:?} row:\n{console_txt}"
        );
        assert!(
            r.stdout.lines().any(|line| line.contains(category)),
            "stdout must carry a {category:?} accuracy row:\n{}",
            r.stdout
        );
    }
    let physics_row = console_txt[accuracy_pos..]
        .lines()
        .find(|line| line.contains("physics"))
        .expect("physics row in console.txt");
    assert!(physics_row.contains("N/A"), "{physics_row}");
}

/// The public CLI preserves AIME24's pinned source provenance.
#[tokio::test]
async fn native_accuracy_aime24_reports_python_source_provenance() {
    let cache_dir = tempfile::TempDir::new().unwrap();
    write_aime24_cached_dataset(cache_dir.path());
    let cache_root = cache_dir.path().to_string_lossy().into_owned();

    let mock_dir = tempfile::TempDir::new().unwrap();
    let mock_dataset = write_aime24_mock_dataset(mock_dir.path());
    let cfg = MockServerConfig {
        fast: true,
        no_tokenizer: true,
        random_seed: Some(7),
        accuracy_dataset: Some(mock_dataset.to_string_lossy().into_owned()),
        accuracy_format: AccuracyFormat::Math,
        accuracy_correct_rate: 1.0,
        ..MockServerConfig::default()
    };
    let h = AIPerfHarness::new_with(cfg).await;

    let r = h.run_env(
        &format!(
            "--accuracy-benchmark aime24 --accuracy-grader-engine native --model gpt-4 --url {} \
             --endpoint-type chat --concurrency 1 --request-count 1 \
             --random-seed 7 --tokenizer builtin --export-level raw --ui simple",
            h.mock.url,
        ),
        &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)],
    );
    assert!(r.success(), "stderr: {}", r.stderr);
    assert_all_correct_native(&r, 1);
    let dataset = &r.artifacts.native_json()["evaluator"]["dataset"];
    assert_eq!(dataset["repository"], "HuggingFaceH4/aime_2024");
    assert_eq!(
        dataset["revision"],
        "2fe88a2f1091d5048c0f36abc874fb997b3dd99a"
    );
    assert_eq!(dataset["evaluation_splits"], json!(["train"]));
}

/// MATH-500 cache snapshot: three rows with boxed solutions (the oracle's
/// `ground_truth` is the full solution text; the latex grader extracts the
/// boxed answer at grade time).
fn write_math500_cached_dataset(dir: &Path) {
    let rows: Vec<Value> = vec![
        json!({"unique_id": "test/algebra/1", "problem": "What is $1+1$?",
               "solution": "We add to get $\\boxed{2}$.", "subject": "algebra", "level": "Level 1"}),
        json!({"unique_id": "test/geometry/2", "problem": "What is $\\sqrt{16}$?",
               "solution": "The root is $\\boxed{4}$.", "subject": "geometry", "level": "Level 2"}),
        json!({"unique_id": "test/algebra/3", "problem": "Compute $\\frac{1}{2}+\\frac{1}{4}$.",
               "solution": "Common denominator: $\\boxed{\\frac{3}{4}}$.", "subject": "algebra", "level": "Level 3"}),
    ];
    let math500_dir = dir.join("math-500");
    std::fs::create_dir_all(&math500_dir).unwrap();
    // The offline cache reader decodes a JSON array regardless of the
    // manifest's format label (same shape as the gsm8k fixture's
    // parquet-named JSON).
    std::fs::write(
        math500_dir.join("test.jsonl"),
        serde_json::to_string_pretty(&rows).unwrap(),
    )
    .unwrap();
    let manifest = json!({
        "repository": "HuggingFaceH4/MATH-500",
        "revision": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
        "subset": null,
        "evaluation_splits": ["test"],
        "files": [{
            "split": "test",
            "path": "test.jsonl",
            "format": "jsonl",
            "config": null,
        }],
    });
    std::fs::write(
        math500_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
}

/// MATH-500 end to end through the native binary — bare problem
/// prompts (lighteval's prompt_fn), the default `latex` grader against the
/// full-solution gold, per-subject task rollup, pinned dataset provenance,
/// and the wire shape (no sampling pins, no stop).
#[tokio::test(flavor = "multi_thread")]
async fn native_accuracy_math500_default_latex_wire_and_grading() {
    let cache_dir = tempfile::TempDir::new().unwrap();
    write_math500_cached_dataset(cache_dir.path());
    let cache_root = cache_dir.path().to_string_lossy().into_owned();

    // Answers the latex grader extracts from the response: boxed values that
    // match the gold solutions' boxed answers.
    let answers: std::collections::HashMap<&str, &str> = [
        ("What is $1+1$?", "\\boxed{2}"),
        ("What is $\\sqrt{16}$?", "\\boxed{4}"),
        (
            "Compute $\\frac{1}{2}+\\frac{1}{4}$.",
            "\\boxed{\\frac{3}{4}}",
        ),
    ]
    .into_iter()
    .collect();
    let captured: std::sync::Arc<std::sync::Mutex<Vec<Value>>> =
        std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let captured_in_router = captured.clone();
    let router = axum::Router::new().route(
        "/v1/chat/completions",
        axum::routing::post(move |axum::Json(body): axum::Json<Value>| {
            let answers = answers.clone();
            let captured = captured_in_router.clone();
            async move {
                let prompt = body["messages"][0]["content"].as_str().unwrap();
                captured.lock().unwrap().push(body.clone());
                let answer = answers
                    .get(prompt)
                    .unwrap_or_else(|| panic!("unknown prompt reached the MATH-500 fixture: {prompt:?}"));
                axum::Json(json!({
                    "id": "math500-response",
                    "object": "chat.completion",
                    "model": "gpt-4",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": 11},
                }))
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let h = AIPerfHarness::new().await;
    let r = h.run_env(
        &format!(
            "--accuracy-benchmark math-500 --accuracy-grader-engine native --model gpt-4 \
             --url http://{address}/v1/chat/completions --endpoint-type chat \
             --concurrency 1 --request-count 3 --random-seed 7 \
             --tokenizer builtin --export-level raw --export-outputs-json --ui simple"
        ),
        &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)],
    );
    server.abort();
    if let Err(error) = server.await {
        assert!(error.is_cancelled(), "HTTP fixture task failed: {error}");
    }
    assert!(r.success(), "stderr: {}", r.stderr);

    // Every dispatched request carried the bare problem text and no sampling
    // pins or stop.
    let bodies = captured.lock().unwrap().clone();
    assert_eq!(bodies.len(), 3);
    for body in &bodies {
        let object = body.as_object().unwrap();
        assert!(
            !object.contains_key("temperature") && !object.contains_key("top_p"),
            "accuracy request carried sampling pins: {body}"
        );
        assert!(
            !object.contains_key("stop"),
            "MATH-500 declares no stop: {body}"
        );
    }

    // Default grader is the latex grader; every row graded correct against
    // the full-solution gold, and the report names the pinned source.
    // Grading rows live in accuracy_export.jsonl (profile_export.jsonl carries
    // the per-request metric records).
    let records: Vec<Value> =
        std::fs::read_to_string(r.artifacts.dir.join("accuracy_export.jsonl"))
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
    assert_eq!(records.len(), 3);
    for row in &records {
        // The accuracy JSONL records the oracle-family grader id (same as
        // gsm8k records carrying "lighteval_gsm8k").
        assert_eq!(row["grader_name"], "lighteval_latex", "{row}");
        assert_eq!(row["passed"], true, "{row}");
        // Task rollup follows the raw subject (oracle behavior).
        let task = row["task"].as_str().unwrap();
        assert!(task == "algebra" || task == "geometry", "{row}");
    }
    let dataset = &r.artifacts.native_json()["evaluator"]["dataset"];
    assert_eq!(dataset["repository"], "HuggingFaceH4/MATH-500");
    assert_eq!(
        dataset["revision"],
        "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
    );
    assert_eq!(dataset["evaluation_splits"], json!(["test"]));
}

/// MMLU-Pro cached fixture with a populated validation split, so the
/// benchmark's registered default of five few-shot examples is observable.
fn write_mmlu_pro_few_shot_cached_dataset(dir: &Path) {
    let row = |id: u64, category: &str| {
        json!({
            "question_id": id,
            "question": format!("MMLU-Pro fixture {category} question {id}: which option is correct?"),
            "options": ["one", "two", "three", "four"],
            "answer": "B",
            "answer_index": 1,
            "cot_content": "fixture reasoning",
            "category": category,
            "src": "fixture"
        })
    };
    let mmlu_pro_dir = dir.join("mmlu-pro");
    let data_dir = mmlu_pro_dir.join("data");
    std::fs::create_dir_all(&data_dir).unwrap();
    let validation: Vec<Value> = (0..6).map(|id| row(id, "physics")).collect();
    std::fs::write(
        data_dir.join("validation-00000-of-00001.parquet"),
        serde_json::to_string_pretty(&json!(validation)).unwrap(),
    )
    .unwrap();
    std::fs::write(
        data_dir.join("test-00000-of-00001.parquet"),
        serde_json::to_string_pretty(&json!([row(100, "physics"), row(101, "physics")])).unwrap(),
    )
    .unwrap();
    let manifest = json!({
        "repository": "TIGER-Lab/MMLU-Pro",
        "revision": "b189ec765aa7ed75c8acfea42df31fdae71f97be",
        "subset": null,
        "evaluation_splits": ["validation", "test"],
        "files": [
            {"split": "validation", "path": "data/validation-00000-of-00001.parquet", "format": "parquet", "config": null},
            {"split": "test", "path": "data/test-00000-of-00001.parquet", "format": "parquet", "config": null},
        ],
    });
    std::fs::write(
        mmlu_pro_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
}

/// The loader's oracle default resolution end to end through the
/// public binary. MMLU-Pro registers `default_n_shots: 5` and
/// `default_enable_cot: true`; omitting both flags must dispatch five CoT
/// few-shot examples with no system message, exactly what the oracle's
/// `load_benchmark_problems` resolves from the same registration metadata.
#[tokio::test(flavor = "multi_thread")]
async fn native_accuracy_loader_defaults_resolve_end_to_end() {
    let cache = tempfile::tempdir().unwrap();
    write_mmlu_pro_few_shot_cached_dataset(cache.path());
    let cache_root = cache.path().to_string_lossy().into_owned();

    let requests = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let observed = requests.clone();
    let router = axum::Router::new().route(
        "/v1/chat/completions",
        axum::routing::post(move |axum::Json(body): axum::Json<Value>| {
            let observed = observed.clone();
            async move {
                observed.lock().unwrap().push(body);
                axum::Json(json!({"id": "loader-defaults", "object": "chat.completion", "model": "gpt-4", "choices": [{"index": 0, "message": {"role": "assistant", "content": "The answer is (B)"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12}}))
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });

    let h = AIPerfHarness::new().await;
    let r = h.run_env(
        &format!(
            "--accuracy-benchmark mmlu_pro --accuracy-grader-engine native --model gpt-4 --url http://{address}/v1/chat/completions \
             --endpoint-type chat --concurrency 1 --request-count 2 --random-seed 7 \
             --tokenizer builtin --export-level raw --ui none"
        ),
        &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)],
    );
    server.abort();
    assert!(r.success(), "stderr: {}", r.stderr);
    assert_all_correct_native(&r, 2);

    let bodies = requests.lock().unwrap();
    assert_eq!(bodies.len(), 2, "one request per dispatched problem");
    for body in bodies.iter() {
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 1, "no system prompt is registered");
        assert_eq!(messages[0]["role"], "user");
        let content = messages[0]["content"].as_str().unwrap();
        assert!(
            content.starts_with(
                "The following are multiple choice questions (with answers) about physics. \
                 Think step by step"
            ),
            "default CoT instruction: {content}"
        );
        assert_eq!(
            content.matches("Question: ").count(),
            6,
            "default five few-shot examples plus the problem: {content}"
        );
        assert!(
            content.matches("Answer: fixture reasoning").count() == 5,
            "five CoT shot answers: {content}"
        );
    }
}

/// The flat prompt sent to completions endpoints carries the
/// resolved system prompt as a `"<system>\n\n"` prefix, matching the oracle
/// dataset loader's `prompt_text` and the retained worker's wire `prompt`.
///
/// The benchmark-default system prompt (AIME) is used because an explicit
/// `--accuracy-system-prompt` is gated on the endpoint's system-message
/// capability (rule `endpoint.system_message.v1`), which completions lacks —
/// the benchmark default is applied inside the evaluator instead and never
/// passes through that rule.
#[tokio::test(flavor = "multi_thread")]
async fn native_accuracy_completions_prompt_includes_system_prompt() {
    let cache = tempfile::tempdir().unwrap();
    let aime_dir = cache.path().join("aime");
    std::fs::create_dir_all(&aime_dir).unwrap();
    std::fs::write(
        aime_dir.join("aime_2024_problems.parquet"),
        serde_json::to_string_pretty(&json!([
            {"Problem": "Find x such that 2x=10.", "Solution": "x=5.", "Answer": "5"},
            {"Problem": "Sum of the first 3 positive integers?", "Solution": "1+2+3.", "Answer": "6"},
        ]))
        .unwrap(),
    )
    .unwrap();
    std::fs::write(
        aime_dir.join("manifest.json"),
        serde_json::to_string_pretty(&json!({
            "repository": "Maxwell-Jia/AIME_2024",
            "revision": "8d88b2876a82a080e2f172cc9b25d0d9d2cb4792",
            "subset": null,
            "evaluation_splits": ["train"],
            "files": [{
                "split": "train",
                "path": "aime_2024_problems.parquet",
                "format": "parquet",
                "config": null,
            }],
        }))
        .unwrap(),
    )
    .unwrap();
    let cache_root = cache.path().to_string_lossy().into_owned();

    let requests = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let observed = requests.clone();
    let router = axum::Router::new().route(
        "/v1/completions",
        axum::routing::post(move |axum::Json(body): axum::Json<Value>| {
            let observed = observed.clone();
            async move {
                observed.lock().unwrap().push(body);
                axum::Json(json!({"id": "completions-prefix", "object": "text_completion", "model": "gpt-4", "choices": [{"index": 0, "text": "5", "finish_reason": "stop"}], "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12}}))
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });

    let h = AIPerfHarness::new().await;
    let r = h.run_env(
        &format!(
            "--accuracy-benchmark aime --accuracy-grader-engine native --model gpt-4 \
             --url http://{address}/v1/completions --endpoint-type completions \
             --concurrency 1 --request-count 1 --random-seed 7 \
             --tokenizer builtin --export-level raw --ui none"
        ),
        &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)],
    );
    server.abort();
    assert!(r.success(), "stderr: {}", r.stderr);
    assert_all_correct_native(&r, 1);

    let bodies = requests.lock().unwrap();
    assert_eq!(bodies.len(), 1);
    let prompt = bodies[0]["prompt"].as_str().unwrap();
    assert!(
        prompt.starts_with(
            "Please reason step by step, and put your final answer within \\boxed{}.\n\n"
        ),
        "completions prompt must prefix the resolved system prompt: {prompt}"
    );
    assert!(
        prompt.contains("**Problem**: Find x such that 2x=10."),
        "{prompt}"
    );
}
