// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common;
use common::*;

use aiperf_mock_server::accuracy::AccuracyFormat;
use aiperf_mock_server::config::MockServerConfig;
use serde_json::{Value, json};

fn record_content(record: &Value) -> String {
    let mut out = String::new();
    if let Some(responses) = record.get("responses").and_then(Value::as_array) {
        for resp in responses {
            let Some(packets) = resp.get("packets").and_then(Value::as_array) else {
                continue;
            };
            for packet in packets {
                if packet.get("name").and_then(Value::as_str) != Some("data") {
                    continue;
                }
                let Some(raw) = packet.get("value").and_then(Value::as_str) else {
                    continue;
                };
                let trimmed = raw.trim();
                if trimmed == "[DONE]" {
                    continue;
                }
                if let Ok(obj) = serde_json::from_str::<Value>(trimmed)
                    && let Some(c) = obj
                        .pointer("/choices/0/delta/content")
                        .and_then(Value::as_str)
                {
                    out.push_str(c);
                }
            }
        }
    }
    out
}

fn record_reasoning(record: &Value) -> String {
    let mut out = String::new();
    if let Some(responses) = record.get("responses").and_then(Value::as_array) {
        for resp in responses {
            let Some(packets) = resp.get("packets").and_then(Value::as_array) else {
                continue;
            };
            for packet in packets {
                if packet.get("name").and_then(Value::as_str) != Some("data") {
                    continue;
                }
                let Some(raw) = packet.get("value").and_then(Value::as_str) else {
                    continue;
                };
                if let Ok(obj) = serde_json::from_str::<Value>(raw.trim())
                    && let Some(c) = obj
                        .pointer("/choices/0/delta/reasoning_content")
                        .and_then(Value::as_str)
                {
                    out.push_str(c);
                }
            }
        }
    }
    out
}

fn write_accuracy_dataset(dir: &std::path::Path, n: usize) -> std::path::PathBuf {
    let records: Vec<Value> = (0..n)
        .map(|i| {
            json!({
                "text": format!("Question {i}: which option is correct, A, B, C, or D?"),
                "ground_truth": "B",
                "task": "demo",
            })
        })
        .collect();
    write_jsonl(dir, "accuracy.jsonl", &records)
}

/// The single-turn `--input-file` aiperf replays for an accuracy answer file.
///
/// The mock reads `ground_truth`, `task` and `match_key` from the answer file
/// it is configured with; they are not authored single-turn row fields, and
/// aiperf rejects unknown row fields at preparation (`dataset/loaders/
/// authored_fields.rs`, 7d98c198190). The prompt text is the only member both
/// consumers share, so aiperf gets a sibling file carrying exactly that.
fn aiperf_prompts(answers: &std::path::Path) -> std::path::PathBuf {
    let records: Vec<Value> = std::fs::read_to_string(answers)
        .unwrap()
        .lines()
        .map(|line| {
            let record: Value = serde_json::from_str(line).unwrap();
            json!({"text": record["text"]})
        })
        .collect();
    write_jsonl(answers.parent().unwrap(), "prompts.jsonl", &records)
}

fn accuracy_cfg(dataset: &std::path::Path) -> MockServerConfig {
    MockServerConfig {
        fast: true,
        no_tokenizer: true,
        random_seed: Some(7),
        accuracy_dataset: Some(dataset.to_string_lossy().into_owned()),
        accuracy_format: AccuracyFormat::Mmlu,
        ..MockServerConfig::default()
    }
}

#[tokio::test]
async fn accuracy_correct_ground_truth_in_raw_records() {
    let ds_dir = tempfile::TempDir::new().unwrap();
    let dataset = write_accuracy_dataset(ds_dir.path(), 6);
    let mut cfg = accuracy_cfg(&dataset);
    cfg.accuracy_correct_rate = 1.0;

    let h = AIPerfHarness::new_with(cfg).await;
    let r = h.run(&format!(
        "--model gpt-4 --url {} --endpoint-type chat --streaming \
         --input-file {} --custom-dataset-type single_turn \
         --request-count 6 --concurrency 2 --workers-max 1 \
         --random-seed 7 --export-level raw --ui simple",
        h.mock.url,
        aiperf_prompts(&dataset).display(),
    ));
    assert!(r.success(), "stderr: {}", r.stderr);

    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), 6, "expected 6 raw records");
    for rec in &records {
        assert_eq!(
            record_content(rec),
            "The answer is (B)",
            "record content should be the correct grader-formatted answer"
        );
    }
}

#[tokio::test]
async fn accuracy_correct_ground_truth_sharded_workers() {
    let ds_dir = tempfile::TempDir::new().unwrap();
    let dataset = write_accuracy_dataset(ds_dir.path(), 6);
    let mut cfg = accuracy_cfg(&dataset);
    cfg.accuracy_correct_rate = 1.0;

    let h = AIPerfHarness::new_with(cfg).await;
    let r = h.run(&format!(
        "--model gpt-4 --url {} --endpoint-type chat --streaming \
         --input-file {} --custom-dataset-type single_turn \
         --request-count 6 --concurrency 4 --workers-max 4 \
         --random-seed 7 --export-level raw --ui simple",
        h.mock.url,
        aiperf_prompts(&dataset).display(),
    ));
    assert!(r.success(), "stderr: {}", r.stderr);

    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), 6, "expected 6 raw records (sharded)");
    for rec in &records {
        assert_eq!(
            record_content(rec),
            "The answer is (B)",
            "sharded per-record content must match the single-worker tally"
        );
    }
}

#[tokio::test]
async fn accuracy_seeded_correct_rate_split() {
    let ds_dir = tempfile::TempDir::new().unwrap();
    let n = 24;
    let dataset = write_accuracy_dataset(ds_dir.path(), n);
    let mut cfg = accuracy_cfg(&dataset);
    cfg.accuracy_correct_rate = 0.5;

    let h = AIPerfHarness::new_with(cfg).await;
    let r = h.run(&format!(
        "--model gpt-4 --url {} --endpoint-type chat --streaming \
         --input-file {} --custom-dataset-type single_turn \
         --request-count {n} --concurrency 4 --workers-max 1 \
         --random-seed 7 --export-level raw --ui simple",
        h.mock.url,
        aiperf_prompts(&dataset).display(),
    ));
    assert!(r.success(), "stderr: {}", r.stderr);

    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), n);
    let mut correct = 0usize;
    for rec in &records {
        let content = record_content(rec);
        assert!(
            content.starts_with("The answer is ("),
            "malformed answer: {content:?}"
        );
        if content == "The answer is (B)" {
            correct += 1;
        }
    }
    // The wide band avoids flakiness from a small binomial sample.
    assert!(
        (5..=19).contains(&correct),
        "correct={correct}/{n} outside expected band"
    );
}

#[tokio::test]
async fn accuracy_cot_streams_reasoning_separately() {
    let ds_dir = tempfile::TempDir::new().unwrap();
    let dataset = write_accuracy_dataset(ds_dir.path(), 6);
    let mut cfg = accuracy_cfg(&dataset);
    cfg.accuracy_correct_rate = 1.0;
    cfg.accuracy_cot_rate = 1.0;
    cfg.accuracy_reasoning_field = true;

    let h = AIPerfHarness::new_with(cfg).await;
    let r = h.run(&format!(
        "--model gpt-4 --url {} --endpoint-type chat --streaming \
         --input-file {} --custom-dataset-type single_turn \
         --request-count 6 --concurrency 2 --workers-max 1 \
         --random-seed 7 --export-level raw --ui simple",
        h.mock.url,
        aiperf_prompts(&dataset).display(),
    ));
    assert!(r.success(), "stderr: {}", r.stderr);

    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), 6);
    for rec in &records {
        assert_eq!(record_content(rec), "The answer is (B)");
        let reasoning = record_reasoning(rec);
        assert!(
            reasoning.contains("The answer is (B)"),
            "reasoning should carry the answer, got {reasoning:?}"
        );
    }
}

#[tokio::test]
async fn accuracy_match_key_matches_embedded_fragment() {
    let ds_dir = tempfile::TempDir::new().unwrap();
    let records: Vec<Value> = (0..6)
        .map(|i| {
            json!({
                "text": format!(
                    "Here are some worked examples ... now solve this. \
                     Question [q_id_{i}]: choose A, B, C, or D. Answer:"
                ),
                "match_key": format!("q_id_{i}"),
                "ground_truth": "B",
                "task": "keyed",
            })
        })
        .collect();
    let dataset = write_jsonl(ds_dir.path(), "keyed.jsonl", &records);

    let mut cfg = accuracy_cfg(&dataset);
    cfg.accuracy_correct_rate = 1.0;
    cfg.accuracy_match = aiperf_mock_server::accuracy::AccuracyMatch::Substring;

    let h = AIPerfHarness::new_with(cfg).await;
    let r = h.run(&format!(
        "--model gpt-4 --url {} --endpoint-type chat --streaming \
         --input-file {} --custom-dataset-type single_turn \
         --request-count 6 --concurrency 2 --workers-max 1 \
         --random-seed 7 --export-level raw --ui simple",
        h.mock.url,
        aiperf_prompts(&dataset).display(),
    ));
    assert!(r.success(), "stderr: {}", r.stderr);

    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), 6);
    for rec in &records {
        assert_eq!(
            record_content(rec),
            "The answer is (B)",
            "match_key fragment should have matched and returned the correct answer"
        );
    }
}

#[tokio::test]
async fn accuracy_live_endpoint_matches_raw_records() {
    let ds_dir = tempfile::TempDir::new().unwrap();
    let n = 24;
    let dataset = write_accuracy_dataset(ds_dir.path(), n);
    let mut cfg = accuracy_cfg(&dataset);
    cfg.accuracy_correct_rate = 0.5;

    let h = AIPerfHarness::new_with(cfg).await;
    let url = h.mock.url.clone();
    let r = h.run(&format!(
        "--model gpt-4 --url {url} --endpoint-type chat --streaming \
         --input-file {} --custom-dataset-type single_turn \
         --request-count {n} --concurrency 4 --workers-max 1 \
         --random-seed 7 --export-level raw --ui simple",
        aiperf_prompts(&dataset).display(),
    ));
    assert!(r.success(), "stderr: {}", r.stderr);

    let records = r.artifacts.raw_records();
    let raw_correct = records
        .iter()
        .filter(|rec| record_content(rec) == "The answer is (B)")
        .count();

    let acc: serde_json::Value = reqwest::Client::builder()
        .no_proxy()
        .build()
        .unwrap()
        .get(format!("{url}/accuracy"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    assert_eq!(acc["enabled"], true);
    assert_eq!(
        acc["matched"].as_u64().unwrap() as usize,
        records.len(),
        "live matched should equal raw-record count"
    );
    assert_eq!(
        acc["correct"].as_u64().unwrap() as usize,
        raw_correct,
        "live correct should equal raw records carrying the correct answer"
    );
}

#[tokio::test]
async fn accuracy_adversarial_responses_do_not_crash_the_run() {
    let ds_dir = tempfile::TempDir::new().unwrap();
    let n = 24;
    let dataset = write_accuracy_dataset(ds_dir.path(), n);
    let mut cfg = accuracy_cfg(&dataset);
    cfg.fast = false;
    cfg.ttft = 0.0;
    cfg.itl = 0.0;
    cfg.accuracy_correct_rate = 1.0;
    cfg.accuracy_adversarial_rate = 1.0;

    let h = AIPerfHarness::new_with(cfg).await;
    let r = h.run(&format!(
        "--model gpt-4 --url {} --endpoint-type chat --streaming \
         --input-file {} --custom-dataset-type single_turn \
         --request-count {n} --concurrency 4 --workers-max 1 \
         --random-seed 7 --export-level raw --ui simple",
        h.mock.url,
        aiperf_prompts(&dataset).display(),
    ));
    assert!(
        r.success(),
        "adversarial run crashed (parser not robust): {}",
        r.stderr
    );
    let records = r.artifacts.raw_records();
    assert_eq!(
        records.len(),
        n,
        "every request should still produce a record"
    );
}
