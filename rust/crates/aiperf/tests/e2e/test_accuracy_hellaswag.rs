// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native-binary end-to-end coverage of the HellaSwag benchmark.
//!
//! The oracle's HellaSwag loader
//! (`aiperf.accuracy.benchmarks.hellaswag:HellaSwagBenchmark`, default grader
//! `exact_match`, default 10 shots, pin
//! `62510dc2b2d86a2d7a07be1a4eacdefb03369f89`) renders DeepEval-shaped
//! sentence-completion prompts with the confinement suffix, one few-shot per
//! unique activity label from train. The loader-level byte/field parity is
//! pinned by
//! the workloads crate's `hellaswag_loader_oracle` accuracy test
//! against the captured oracle golden; `exact_match` grader parity rides the
//! shared oracle goldens. These tests pin the native-binary pipeline end to
//! end: cached dataset → native loader → mock endpoint → native grading →
//! report.
//!
//! The mock answers with the bare gold letter (strict strip-equality),
//! `accuracy_correct_rate = 1.0`, so every problem grades correct.

use crate::common;
use common::*;

use aiperf_mock_server::accuracy::AccuracyFormat;
use aiperf_mock_server::config::MockServerConfig;
use serde_json::{Value, json};
use std::path::Path;

const LABEL: &str = "Sailing";
const CONFINEMENT: &str = "Output 'A', 'B', 'C', or 'D'. Full answer not needed.";

fn train_rows() -> Vec<Value> {
    vec![
        json!({"activity_label": LABEL, "ctx": "A boat cuts across the water.", "endings": ["x", "y", "z", "w"], "label": 1}),
        json!({"activity_label": "Wakeboarding", "ctx": "A rider carves a wake.", "endings": ["x", "y", "z", "w"], "label": 2}),
    ]
}

fn validation_rows() -> Vec<Value> {
    (0..2)
        .map(|i| {
            json!({
                "activity_label": LABEL,
                "ctx": format!("Validation context {i}."),
                "endings": ["alpha", "beta", "gamma", "delta"],
                "label": 1,
            })
        })
        .collect()
}

/// Cached Rowan/hellaswag snapshot: train + validation parquet-shaped JSON
/// under data/, plus the manifest.
fn write_hellaswag_cached_dataset(dir: &Path) {
    let data_dir = dir.join("hellaswag").join("data");
    std::fs::create_dir_all(&data_dir).unwrap();
    std::fs::write(
        data_dir.join("train-00000-of-00001.parquet"),
        serde_json::to_string_pretty(&Value::Array(train_rows())).unwrap(),
    )
    .unwrap();
    std::fs::write(
        data_dir.join("validation-00000-of-00001.parquet"),
        serde_json::to_string_pretty(&Value::Array(validation_rows())).unwrap(),
    )
    .unwrap();
    let manifest = json!({
        "repository": "Rowan/hellaswag",
        "revision": "218ec52e09a7e7462a5400043bb9a69a41d06b76",
        "subset": null,
        "evaluation_splits": ["train", "validation"],
        "files": [
            {"split": "train", "path": "data/train-00000-of-00001.parquet", "format": "parquet", "config": null},
            {"split": "validation", "path": "data/validation-00000-of-00001.parquet", "format": "parquet", "config": null},
        ],
    });
    std::fs::write(
        dir.join("hellaswag").join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
}

/// The exact zero-shot prompt the native loader composes (DeepEval's
/// instruction + ctx + endings + confinement; pinned against the oracle
/// golden by the loader replay test).
fn expected_prompt(context: &str) -> String {
    format!(
        "The following are multiple choice questions (with answers) are \
         sentence completion problems about {LABEL}.\n\n{context}\n\
         A. alpha\nB. beta\nC. gamma\nD. delta\nAnswer:\n\n{CONFINEMENT}"
    )
}

/// Mock dataset keyed on the exact composed prompts, all graded correct.
fn write_hellaswag_mock_dataset(dir: &Path) -> std::path::PathBuf {
    let records: Vec<Value> = (0..2)
        .map(|i| {
            json!({
                "prompt": expected_prompt(&format!("Validation context {i}.")),
                "ground_truth": "B",
            })
        })
        .collect();
    write_jsonl(dir, "hellaswag_mock.jsonl", &records)
}

/// The full native pipeline: per-task summary grades every problem correct
/// and the composed prompts reach the dataset inputs.
#[tokio::test]
async fn native_accuracy_hellaswag_all_correct() {
    let cache_dir = tempfile::TempDir::new().unwrap();
    write_hellaswag_cached_dataset(cache_dir.path());
    let cache_root = cache_dir.path().to_string_lossy().into_owned();

    let mock_dir = tempfile::TempDir::new().unwrap();
    let mock_dataset = write_hellaswag_mock_dataset(mock_dir.path());
    let cfg = MockServerConfig {
        fast: true,
        no_tokenizer: true,
        random_seed: Some(7),
        accuracy_dataset: Some(mock_dataset.to_string_lossy().into_owned()),
        accuracy_format: AccuracyFormat::ExactMatch,
        accuracy_correct_rate: 1.0,
        ..MockServerConfig::default()
    };
    let h = AIPerfHarness::new_with(cfg).await;
    let r = h.run_env(
        &format!(
            "--accuracy-benchmark hellaswag --accuracy-tasks Sailing \
             --accuracy-n-shots 0 --accuracy-grader-engine native --model gpt-4 \
             --url {} --endpoint-type chat --concurrency 1 --request-count 2 \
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
    assert_eq!(overall["n"].as_u64().unwrap(), 2, "problem count");
    assert_eq!(
        overall["correct_count"].as_u64().unwrap(),
        2,
        "all problems grade correct; stderr: {}",
        r.stderr
    );
    let per_task = accuracy["summary"]["per_task"].as_object().unwrap();
    assert_eq!(
        per_task.keys().collect::<Vec<_>>(),
        [LABEL],
        "per_task keys"
    );

    // The composed zero-shot prompt (with the confinement suffix) reaches the
    // dataset inputs verbatim.
    let inputs_text = serde_json::to_string(&r.artifacts.inputs()).unwrap();
    assert!(
        inputs_text.contains("sentence completion problems about Sailing."),
        "inputs carry the DeepEval instruction: {inputs_text}"
    );
    assert!(
        inputs_text.contains("Answer:\\n\\nOutput 'A', 'B', 'C', or 'D'."),
        "inputs carry the confinement suffix: {inputs_text}"
    );
}

/// The standard summary CSV/JSON carry the oracle's `accuracy.*` metric rows.
///
/// The oracle materializes its dedicated-channel accuracy summary into
/// its `ProfileResults.records` before export, in the system controller's
/// summary publication step, so `AccuracySummary.to_metric_results` from its
/// accuracy models renders those rows as ordinary metrics that appear in
/// the standard summary export,
/// `profile_export_aiperf.{json,csv}`. At the pin that is four rows for this
/// run — overall, the sorted task row, unparsed overall, the sorted unparsed
/// task row — each `{"unit":"ratio","count":<population>,"sum":<numerator>}`
/// in JSON and `<header> (ratio),` with an empty value cell in the CSV system
/// section, because the `MetricResult` never sets `avg`.
#[tokio::test]
async fn native_accuracy_rows_reach_the_standard_metrics_export() {
    let cache_dir = tempfile::TempDir::new().unwrap();
    write_hellaswag_cached_dataset(cache_dir.path());
    let cache_root = cache_dir.path().to_string_lossy().into_owned();

    let mock_dir = tempfile::TempDir::new().unwrap();
    let mock_dataset = write_hellaswag_mock_dataset(mock_dir.path());
    let cfg = MockServerConfig {
        fast: true,
        no_tokenizer: true,
        random_seed: Some(7),
        accuracy_dataset: Some(mock_dataset.to_string_lossy().into_owned()),
        accuracy_format: AccuracyFormat::ExactMatch,
        accuracy_correct_rate: 1.0,
        ..MockServerConfig::default()
    };
    let h = AIPerfHarness::new_with(cfg).await;
    let r = h.run_env(
        &format!(
            "--accuracy-benchmark hellaswag --accuracy-tasks Sailing \
             --accuracy-n-shots 0 --accuracy-grader-engine native --model gpt-4 \
             --url {} --endpoint-type chat --concurrency 1 --request-count 2 \
             --random-seed 7 --tokenizer builtin --export-level raw --ui simple",
            h.mock.url
        ),
        &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)],
    );
    assert!(r.success(), "stderr: {}", r.stderr);

    // Both problems graded correct, none unparsed: the population is 2 and the
    // correct numerator is 2 in every accuracy row.
    let expected: [(&str, u64, u64); 4] = [
        ("accuracy.overall", 2, 2),
        ("accuracy.task.Sailing", 2, 2),
        ("accuracy.unparsed", 2, 0),
        ("accuracy.unparsed.task.Sailing", 2, 0),
    ];

    let json = r.artifacts.json();
    let object = json
        .as_object()
        .unwrap_or_else(|| panic!("summary JSON is not an object: {json:#?}"));
    let keys: Vec<&str> = object.keys().map(String::as_str).collect();
    for (tag, count, sum) in expected {
        let row = object
            .get(tag)
            .unwrap_or_else(|| panic!("summary JSON missing {tag}: {keys:?}"));
        assert_eq!(
            row,
            &json!({"unit": "ratio", "count": count, "sum": sum}),
            "{tag} row shape"
        );
    }
    // Oracle order: overall, tasks sorted, unparsed overall, unparsed tasks
    // sorted. The rows are pydantic extras there, so they trail the declared
    // metric keys.
    let positions: Vec<usize> = expected
        .iter()
        .map(|(tag, _, _)| {
            keys.iter()
                .position(|key| key == tag)
                .unwrap_or_else(|| panic!("{tag} absent from {keys:?}"))
        })
        .collect();
    assert!(
        positions.windows(2).all(|pair| pair[0] < pair[1]),
        "accuracy rows out of oracle order: {keys:?}"
    );
    let request_count = keys
        .iter()
        .position(|key| *key == "request_count")
        .unwrap_or_else(|| panic!("request_count absent from {keys:?}"));
    assert!(
        positions[0] > request_count,
        "accuracy rows must follow the declared metrics: {keys:?}"
    );

    // CSV: the same four rows in the system section, sorted by tag, each with
    // an empty value cell (the row has no `avg`).
    let csv = r.artifacts.csv();
    let lines: Vec<&str> = csv
        .split('\n')
        .map(|line| line.trim_end_matches('\r'))
        .collect();
    let csv_positions: Vec<usize> = [
        "Accuracy (Overall) (ratio),",
        "Accuracy (Sailing) (ratio),",
        "Accuracy Unparsed (Overall) (ratio),",
        "Accuracy Unparsed (Sailing) (ratio),",
    ]
    .iter()
    .map(|row| {
        lines
            .iter()
            .position(|line| line == row)
            .unwrap_or_else(|| panic!("CSV missing row {row:?}: {csv}"))
    })
    .collect();
    assert!(
        csv_positions.windows(2).all(|pair| pair[0] < pair[1]),
        "accuracy CSV rows out of oracle order: {csv}"
    );
}
