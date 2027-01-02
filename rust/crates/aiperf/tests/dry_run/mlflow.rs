// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Dry-run MLflow initialization is skipped without invalidating the report.

use crate::common;

#[test]
fn sim_clock_mlflow_preserves_report() {
    // common::run pins --dry-run-clock sim, independently of the CLI default.
    let run = common::run(&[
        "--mlflow-tracking-uri",
        "http://127.0.0.1:1",
        "--request-count",
        "2",
        "--ui",
        "none",
    ]);
    run.assert_success();
    let diagnostics = run.diagnostics();
    assert!(!diagnostics.contains("internal_panic"), "{diagnostics}");
    assert!(!diagnostics.contains("IO is disabled"), "{diagnostics}");
    // A virtual clock never turns the IO reactor, so live HTTP MLflow can never
    // initialize. The run must say that up front and name the remedy rather
    // than reporting a timeout for a request it never sent.
    assert!(
        diagnostics.contains("native MLflow live streaming is skipped on a virtual clock"),
        "{diagnostics}"
    );
    assert!(
        diagnostics.contains("--dry-run-clock real"),
        "the diagnostic must name the remedy: {diagnostics}"
    );
    // The shared remedy covers the native profile surface only; no flag that
    // surface does not accept may be advertised as a live-export remedy.
    assert!(
        !diagnostics.contains("--mode online"),
        "the native profile remedy must not advertise a flag it does not accept: {diagnostics}"
    );
    assert!(
        !diagnostics.contains("MLflow initialization timed out"),
        "a virtual-clock run must not report a timeout for a request it never sent: {diagnostics}"
    );
    let report = run.artifacts.summary();
    assert_eq!(report["request_count"]["avg"], 2.0);
    assert_eq!(report["error_summary"], serde_json::json!([]));
    let records = run.artifacts.jsonl();
    assert_eq!(records.len(), 2);
    for record in records {
        assert!(record["error"].is_null(), "{record}");
        assert_eq!(record["metadata"]["was_cancelled"], false);
        assert_eq!(record["metrics"]["output_token_count"]["value"], 4);
    }
    assert!(!run.artifacts.dir.join("mlflow_export.json").exists());
}

/// The skip is backend-independent. A `file://` FileStore looks like it should
/// work on a virtual clock — it needs no IO reactor — but its `spawn_blocking`
/// work completes on a blocking thread whose wake the virtual driver never
/// delivers, so live initialization reaches the deadline anyway and leaves a
/// stray run directory in the store: two runs per experiment (one from the
/// doomed live attempt, one from the final export) unless it is skipped.
#[test]
fn sim_clock_file_store_mlflow_is_skipped_and_leaves_no_stray_run() {
    let temp = tempfile::tempdir().expect("temp dir");
    let store = temp.path().join("mlruns");
    let uri = format!("file://{}", store.display());
    let run = common::run(&[
        "--mlflow-tracking-uri",
        &uri,
        "--mlflow-experiment",
        "mlflow-dry-run",
        "--request-count",
        "2",
        "--ui",
        "none",
    ]);
    run.assert_success();
    let diagnostics = run.diagnostics();
    assert!(
        diagnostics.contains("native MLflow live streaming is skipped on a virtual clock"),
        "{diagnostics}"
    );
    assert!(
        !diagnostics.contains("MLflow initialization timed out"),
        "a FileStore dry run must not report a live timeout either: {diagnostics}"
    );

    // The final export still writes exactly one run; the skipped live attempt
    // must not have created a second one.
    let mut runs = 0_usize;
    for experiment in std::fs::read_dir(&store).expect("FileStore root") {
        let experiment = experiment.expect("experiment entry").path();
        if !experiment.is_dir() {
            continue;
        }
        for entry in std::fs::read_dir(&experiment).expect("experiment dir") {
            if entry.expect("run entry").path().join("meta.yaml").is_file() {
                runs += 1;
            }
        }
    }
    assert_eq!(
        runs, 1,
        "a dry run must leave exactly the final export's run, not a stray live one"
    );
}
