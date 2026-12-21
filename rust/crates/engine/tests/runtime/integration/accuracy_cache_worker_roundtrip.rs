// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Source-independent evaluator export/import across two native worker processes.

use std::ffi::OsString;
use std::path::Path;

use aiperf_results::accuracy::protocol::{
    EvaluatorGradeItem, EvaluatorLoadConfig, EvaluatorPreparedArchive, ProblemId,
};
use aiperf_results::accuracy::{AccuracyEvaluator, PythonEvaluator, WorkerProcessConfig};

fn worker(source: &Path) -> WorkerProcessConfig {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let python_path = std::env::join_paths([root.join("tests/fixtures"), root.join("src")])
        .expect("join source paths");
    let python = std::env::var_os("PYTHON").unwrap_or_else(|| OsString::from("python3"));
    WorkerProcessConfig::new(python)
        .arg("-u")
        .arg("-m")
        .arg("accuracy_cache_fixture")
        .env("PYTHONPATH", python_path)
        .env("AIPERF_ACCURACY_FIXTURE_PATH", source.as_os_str())
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "requires the canonical Python accuracy worker environment"]
async fn private_grading_truth_survives_source_deletion_between_processes() {
    let directory = tempfile::tempdir().expect("test directory");
    let source = directory.path().join("private-problems.json");
    std::fs::write(
        &source,
        r#"[{"prompt":"What is two plus two?","answer":"4"}]"#,
    )
    .expect("fixture dataset");
    let config = EvaluatorLoadConfig {
        seed: 7,
        ..EvaluatorLoadConfig::default()
    };
    let mut creator = PythonEvaluator::spawn(worker(&source))
        .await
        .expect("start first native worker");
    let loaded = creator
        .load_with_grader("fixture-cache", &config, None)
        .await
        .expect("load source once");
    let page = creator
        .export_prepared_page(0, 16)
        .await
        .expect("export private grading input");
    assert!(page.done);
    assert_eq!(page.items.len(), loaded.problem_count);
    assert_eq!(page.items[0].ground_truth, "4");
    let archive = EvaluatorPreparedArchive {
        identity: creator.identity().clone(),
        loaded,
        config,
        grader_override: None,
        items: page.items,
    };
    let artifact = directory.path().join("accuracy-input.json");
    std::fs::write(
        &artifact,
        serde_json::to_vec(&archive).expect("encode private archive"),
    )
    .expect("write archive");
    creator.shutdown().await.expect("reap first worker");
    std::fs::remove_file(&source).expect("make original source unavailable");

    let mut restorer = PythonEvaluator::spawn(worker(&source))
        .await
        .expect("start distinct worker without source");
    let restored: EvaluatorPreparedArchive =
        serde_json::from_slice(&std::fs::read(&artifact).expect("read archive"))
            .expect("decode archive");
    let receipt = restorer
        .import_prepared(&restored)
        .await
        .expect("restore without invoking source loader");
    assert_eq!(receipt.problem_count, 1);
    let problems = restorer
        .next_problems(0, 16)
        .await
        .expect("public problem page");
    assert_eq!(problems.items.len(), 1);
    let public_json = serde_json::to_string(&problems.items).expect("public DTO");
    assert!(!public_json.contains("ground_truth"));
    let result = restorer
        .grade_batch(&[EvaluatorGradeItem {
            problem_id: ProblemId::new(problems.items[0].problem_id.as_str()).unwrap(),
            response: "4".to_owned(),
        }])
        .await
        .expect("grade archived private answer");
    assert!(result.items[0].correct);
    restorer.shutdown().await.expect("reap second worker");
}
