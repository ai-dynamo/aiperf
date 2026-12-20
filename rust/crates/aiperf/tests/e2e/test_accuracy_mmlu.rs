// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native-binary end-to-end coverage of the MMLU benchmark.
//!
//! The oracle's MMLU loader (`aiperf.accuracy.benchmarks.mmlu:MMLUBenchmark`,
//! default grader `multiple_choice`, `default_n_shots: 5`, pin
//! `62510dc2b2d86a2d7a07be1a4eacdefb03369f89`) loads `lighteval/mmlu` per
//! subject, prompts in the lighteval instruction/choices shape, samples
//! few-shot examples with the balanced strategy, and carries
//! `generation_size`/`stop_sequence` metadata per problem. The loader-level
//! byte/field parity is pinned by the workloads accuracy
//! loader-oracle test (`mmlu_loader_oracle.rs`)
//! against the captured oracle golden; grader parity for `multiple_choice`
//! is pinned by the shared oracle goldens. These tests pin the native-binary
//! pipeline end to end: cached dataset → native loader → mock endpoint →
//! native grading → report.
//!
//! The mock answers in MMLU form (`The answer is (B)`) with
//! `accuracy_correct_rate = 1.0`, so every problem grades correct.

use crate::common;
use common::*;

use aiperf_mock_server::accuracy::AccuracyFormat;
use aiperf_mock_server::config::MockServerConfig;
use serde_json::{Value, json};
use std::path::Path;

const SUBJECTS: [&str; 2] = ["abstract_algebra", "anatomy"];

fn dev_rows() -> Vec<Value> {
    (0..3)
        .map(|i| {
            json!({
                "question": format!("Dev question {i}?"),
                "choices": ["zero", "one", "two", "three"],
                "answer": i % 4,
            })
        })
        .collect()
}

fn test_rows() -> Vec<Value> {
    (0..2)
        .map(|i| {
            json!({
                "question": format!("Test question {i}: which option is correct?"),
                "choices": ["alpha", "beta", "gamma", "delta"],
                "answer": 1,
            })
        })
        .collect()
}

/// Cached lighteval/mmlu snapshot: per-subject dev+test parquet-shaped JSON
/// for ALL 57 subjects (the cache inventory validates the full manifest),
/// with real rows only for the two exercised subjects and empty splits for
/// the rest, plus the manifest carrying the per-subject `config` (the cache
/// layer's `_subject` decoration source).
fn write_mmlu_cached_dataset(dir: &Path) {
    let mmlu_dir = dir.join("mmlu");
    let mut files = Vec::new();
    // Inventory order mirrors SourceFiles::MmluSubjects: dev for every
    // subject, then test for every subject.
    for split in ["dev", "test"] {
        for subject in aiperf_workloads::accuracy::benchmarks::MMLU_SUBJECTS {
            let rows = if SUBJECTS.contains(subject) {
                if split == "dev" {
                    dev_rows()
                } else {
                    test_rows()
                }
            } else {
                Vec::new()
            };
            let subject_dir = mmlu_dir.join(subject);
            std::fs::create_dir_all(&subject_dir).unwrap();
            std::fs::write(
                subject_dir.join(format!("{split}-00000-of-00001.parquet")),
                serde_json::to_string_pretty(&Value::Array(rows)).unwrap(),
            )
            .unwrap();
            files.push(json!({
                "split": split,
                "path": format!("{subject}/{split}-00000-of-00001.parquet"),
                "format": "parquet",
                "config": subject,
            }));
        }
    }
    let manifest = json!({
        "repository": "lighteval/mmlu",
        "revision": "31d46ab06e6934bb0d95f6918668716d1db6f921",
        "subset": null,
        "evaluation_splits": ["dev", "test"],
        "files": files,
    });
    std::fs::write(
        mmlu_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
}

/// The exact prompt the native loader composes for a zero-shot test row
/// (lighteval's instruction/choices shape; pinned against the oracle golden
/// by the loader replay test).
fn expected_prompt(subject: &str, question: &str) -> String {
    format!(
        "The following are multiple choice questions (with answers) about {}.\n\n\
         Question: {question}\nA. alpha\nB. beta\nC. gamma\nD. delta\nAnswer:",
        subject.replace('_', " ")
    )
}

/// Mock dataset keyed on the exact composed prompts, all graded correct.
fn write_mmlu_mock_dataset(dir: &Path) -> std::path::PathBuf {
    let mut records = Vec::new();
    for subject in SUBJECTS {
        for i in 0..2 {
            records.push(json!({
                "prompt": expected_prompt(
                    subject,
                    &format!("Test question {i}: which option is correct?")
                ),
                "ground_truth": "B",
            }));
        }
    }
    write_jsonl(dir, "mmlu_mock.jsonl", &records)
}

/// The full native pipeline on two subjects: per-task summaries grade every
/// problem correct and the composed prompts reach the dataset inputs.
#[tokio::test]
async fn native_accuracy_mmlu_two_subjects_all_correct() {
    let cache_dir = tempfile::TempDir::new().unwrap();
    write_mmlu_cached_dataset(cache_dir.path());
    let cache_root = cache_dir.path().to_string_lossy().into_owned();

    let mock_dir = tempfile::TempDir::new().unwrap();
    let mock_dataset = write_mmlu_mock_dataset(mock_dir.path());
    let cfg = MockServerConfig {
        fast: true,
        no_tokenizer: true,
        random_seed: Some(7),
        accuracy_dataset: Some(mock_dataset.to_string_lossy().into_owned()),
        accuracy_format: AccuracyFormat::Mmlu,
        accuracy_correct_rate: 1.0,
        ..MockServerConfig::default()
    };
    let h = AIPerfHarness::new_with(cfg).await;
    let r = h.run_env(
        &format!(
            "--accuracy-benchmark mmlu --accuracy-tasks abstract_algebra,anatomy \
             --accuracy-n-shots 0 --accuracy-grader-engine native --model gpt-4 \
             --url {} --endpoint-type chat --concurrency 1 --request-count 4 \
             --random-seed 7 --tokenizer builtin --export-level raw --ui simple",
            h.mock.url
        ),
        &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)],
    );
    assert!(r.success(), "stderr: {}", r.stderr);

    let report = r.artifacts.native_json();
    let accuracy = report
        .get("accuracy")
        .unwrap_or_else(|| panic!("aiperf-v2.json missing 'accuracy': {report:#?}"));
    let overall = accuracy
        .get("summary")
        .and_then(|s| s.get("overall"))
        .unwrap_or_else(|| panic!("accuracy missing summary.overall: {accuracy:#?}"));
    assert_eq!(overall["n"].as_u64().unwrap(), 4, "problem count");
    assert_eq!(
        overall["correct_count"].as_u64().unwrap(),
        4,
        "all problems grade correct; stderr: {}",
        r.stderr
    );
    let per_task = accuracy["summary"]["per_task"].as_object().unwrap();
    assert_eq!(
        per_task.keys().collect::<Vec<_>>(),
        ["abstract_algebra", "anatomy"],
        "per_task keys"
    );

    // The composed zero-shot prompts reach the dataset inputs verbatim.
    let inputs_text = serde_json::to_string(&r.artifacts.inputs()).unwrap();
    assert!(
        inputs_text.contains(
            "The following are multiple choice questions (with answers) about abstract algebra."
        ),
        "inputs carry the lighteval instruction: {inputs_text}"
    );
    assert!(
        inputs_text.contains("Question: Test question 0: which option is correct?"),
        "inputs carry the composed question: {inputs_text}"
    );
}
