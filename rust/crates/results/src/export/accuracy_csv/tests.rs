// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Golden byte-contract tests for the accuracy CSV sink.
//!
//! Fixtures pin minimal quoting, CRLF terminators, and four-decimal ratios.

use std::collections::BTreeMap;

use super::*;
use aiperf_core::model::metrics::{AccumulatorSummary, NativeReport};
use aiperf_core::model::report::accuracy_output::AccuracyAnalysis;
use aiperf_core::model::report::accuracy_output::AccuracyRollup;
use aiperf_core::model::report::accuracy_output::AccuracySummary;
use aiperf_core::model::report::accuracy_output::ConfidenceInterval;
use aiperf_core::model::report::accuracy_output::TaskId;
use aiperf_core::model::report::export_config::AccuracyCsvExportConfig;

/// Build a rollup with the fields the CSV consumes; ancillary stats are filled
/// with plausible values the sink never reads.
fn rollup(n: usize, correct: usize, unparsed: usize) -> AccuracyRollup {
    let accuracy = (n > 0).then(|| correct as f64 / n as f64);
    let unparsed_rate = (n > 0).then(|| unparsed as f64 / n as f64);
    AccuracyRollup {
        n,
        correct_count: correct,
        unparsed_count: unparsed,
        accuracy,
        unparsed_rate,
        mean_confidence: None,
        ci: Some(ConfidenceInterval {
            low: 0.0,
            high: 1.0,
        }),
    }
}

fn report_with(summary: AccuracySummary) -> NativeReport {
    let metrics = AccumulatorSummary::new();
    let analysis = AccuracyAnalysis {
        summary,
        accuracy_at_load: None,
        correct_answers_per_kwh: None,
    };
    NativeReport::new(&metrics, Some(analysis))
}

fn csv_cfg() -> ExportConfig {
    ExportConfig {
        accuracy_csv: AccuracyCsvExportConfig { enabled: true },
        ..ExportConfig::default()
    }
}

fn export_to_temp(report: &NativeReport) -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::tempdir().expect("tempdir");
    let cfg = csv_cfg();
    AccuracyCsvExporter
        .export(report, dir.path(), &cfg)
        .expect("export");
    let path = dir.path().join(ACCURACY_CSV_FILE);
    (dir, path)
}

#[test]
fn overall_and_sorted_tasks_match_python_bytes() {
    // Out-of-order insertion validates alphabetical task order.
    let mut per_task = BTreeMap::new();
    per_task.insert(TaskId::new("math"), rollup(6, 5, 1));
    per_task.insert(TaskId::new("code"), rollup(4, 2, 1));
    let summary = AccuracySummary {
        overall: rollup(10, 7, 2),
        per_task,
    };
    let report = report_with(summary);
    let (_dir, path) = export_to_temp(&report);
    let bytes = std::fs::read(&path).expect("read csv");

    // Values use four decimals and rows use CRLF.
    let expected = "task,correct,total,unparsed,accuracy\r\n\
         OVERALL,7,10,2,0.7000\r\n\
         code,2,4,1,0.5000\r\n\
         math,5,6,1,0.8333\r\n";
    assert_eq!(String::from_utf8(bytes).unwrap(), expected);
}

#[test]
fn registry_emits_overall_before_tasks_in_raw_csv() {
    let mut per_task = BTreeMap::new();
    per_task.insert(TaskId::new("zeta"), rollup(3, 2, 0));
    per_task.insert(TaskId::new("alpha"), rollup(2, 1, 1));
    let summary = AccuracySummary {
        overall: rollup(5, 3, 1),
        per_task,
    };
    let console =
        crate::export::accuracy_console::render_accuracy_table(&summary, 140).expect("render");
    let alpha = console.find("alpha").expect("alpha console row");
    let zeta = console.find("zeta").expect("zeta console row");
    let overall = console.find("OVERALL").expect("overall console row");
    assert!(alpha < zeta && zeta < overall, "{console}");

    let report = report_with(summary);
    let dir = tempfile::tempdir().expect("artifact dir");
    let cfg = csv_cfg();
    let outcomes = crate::export::ExporterRegistry::with_builtin_exporters()
        .expect("built-in exporters register")
        .run_collect(&report, dir.path(), &cfg);
    assert_eq!(outcomes.len(), 1);
    assert_eq!(outcomes[0].descriptor_id, "accuracy_csv");
    assert!(outcomes[0].success, "{outcomes:?}");

    let bytes = std::fs::read(dir.path().join(ACCURACY_CSV_FILE)).expect("read artifact");
    assert_eq!(
        bytes,
        b"task,correct,total,unparsed,accuracy\r\n\
          OVERALL,3,5,1,0.6000\r\n\
          alpha,1,2,1,0.5000\r\n\
          zeta,2,3,0,0.6667\r\n"
    );
}

#[test]
fn overall_only_no_tasks() {
    let summary = AccuracySummary {
        overall: rollup(3, 1, 0),
        per_task: BTreeMap::new(),
    };
    let report = report_with(summary);
    let (_dir, path) = export_to_temp(&report);
    let bytes = std::fs::read(&path).expect("read csv");

    // f"{1/3:.4f}" == "0.3333".
    let expected = "task,correct,total,unparsed,accuracy\r\n\
         OVERALL,1,3,0,0.3333\r\n";
    assert_eq!(String::from_utf8(bytes).unwrap(), expected);
}

#[cfg(unix)]
#[test]
fn existing_csv_symlink_does_not_truncate_its_target() {
    let report = report_with(AccuracySummary {
        overall: rollup(1, 1, 0),
        per_task: BTreeMap::new(),
    });
    let dir = tempfile::tempdir().expect("artifact dir");
    let target = dir.path().join("other-file.txt");
    std::fs::write(&target, b"keep this file").expect("write target");
    std::os::unix::fs::symlink(&target, dir.path().join(ACCURACY_CSV_FILE)).expect("plant symlink");
    let cfg = csv_cfg();
    assert!(
        AccuracyCsvExporter
            .export(&report, dir.path(), &cfg)
            .is_err()
    );
    assert_eq!(std::fs::read(target).unwrap(), b"keep this file");
}

#[cfg(unix)]
#[test]
fn symlinked_csv_root_is_followed_like_other_sinks() {
    let report = report_with(AccuracySummary {
        overall: rollup(1, 1, 0),
        per_task: BTreeMap::new(),
    });
    let outer = tempfile::tempdir().expect("artifact parent");
    let real = outer.path().join("real");
    std::fs::create_dir(&real).expect("real artifact dir");
    let linked = outer.path().join("linked");
    std::os::unix::fs::symlink(&real, &linked).expect("plant directory symlink");
    AccuracyCsvExporter
        .export(&report, &linked, &csv_cfg())
        .expect("symlinked artifact root is followed");
    assert_eq!(
        std::fs::read(real.join(ACCURACY_CSV_FILE)).unwrap(),
        b"task,correct,total,unparsed,accuracy\r\nOVERALL,1,1,0,1.0000\r\n"
    );
}

#[test]
fn existing_regular_csv_is_replaced() {
    let report = report_with(AccuracySummary {
        overall: rollup(2, 1, 0),
        per_task: BTreeMap::new(),
    });
    let dir = tempfile::tempdir().expect("artifact dir");
    let path = dir.path().join(ACCURACY_CSV_FILE);
    std::fs::write(&path, b"stale CSV").expect("existing CSV");
    let cfg = csv_cfg();
    AccuracyCsvExporter
        .export(&report, dir.path(), &cfg)
        .expect("replace regular CSV");
    assert_eq!(
        std::fs::read(path).unwrap(),
        b"task,correct,total,unparsed,accuracy\r\nOVERALL,1,2,0,0.5000\r\n"
    );
    let entries: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(entries, [std::ffi::OsString::from(ACCURACY_CSV_FILE)]);
}

#[test]
fn existing_csv_directory_is_refused_without_leftover_temporary() {
    let report = report_with(AccuracySummary {
        overall: rollup(1, 1, 0),
        per_task: BTreeMap::new(),
    });
    let dir = tempfile::tempdir().expect("artifact dir");
    std::fs::create_dir(dir.path().join(ACCURACY_CSV_FILE)).expect("plant directory");
    let cfg = csv_cfg();
    assert!(
        AccuracyCsvExporter
            .export(&report, dir.path(), &cfg)
            .is_err()
    );
    let entries: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(entries, [std::ffi::OsString::from(ACCURACY_CSV_FILE)]);
    assert!(dir.path().join(ACCURACY_CSV_FILE).is_dir());
}

#[test]
fn zero_total_task_row_renders_blank_accuracy() {
    // A zero-filled task rollup (registered task universe, no dispatched
    // records) renders `0,0,0,` with a blank accuracy cell, never a misleading
    // `0.0000`, following ai-dynamo/aiperf#1357 (`current=None`).
    let mut per_task = BTreeMap::new();
    per_task.insert(TaskId::new("math"), rollup(6, 6, 0));
    per_task.insert(TaskId::new("physics"), AccuracyRollup::default());
    let summary = AccuracySummary {
        overall: rollup(6, 6, 0),
        per_task,
    };
    let report = report_with(summary);
    let (_dir, path) = export_to_temp(&report);
    let bytes = std::fs::read(&path).expect("read csv");
    assert_eq!(
        String::from_utf8(bytes).unwrap(),
        "task,correct,total,unparsed,accuracy\r\n\
         OVERALL,6,6,0,1.0000\r\n\
         math,6,6,0,1.0000\r\n\
         physics,0,0,0,\r\n"
    );
}

#[test]
fn all_zero_registered_tasks_retain_overall_and_blank_rates() {
    // The task-universe zero-fill produces per-task rows even when no record
    // was dispatched. Their absent rates stay blank, and the zero-population
    // OVERALL row remains ahead of them rather than being omitted.
    let mut per_task = BTreeMap::new();
    per_task.insert(TaskId::new("physics"), AccuracyRollup::default());
    per_task.insert(TaskId::new("math"), AccuracyRollup::default());
    let summary = AccuracySummary {
        overall: rollup(0, 0, 0),
        per_task,
    };
    let report = report_with(summary);
    let (_dir, path) = export_to_temp(&report);
    let bytes = std::fs::read(&path).expect("read csv");
    assert_eq!(
        String::from_utf8(bytes).unwrap(),
        "task,correct,total,unparsed,accuracy\r\n\
         OVERALL,0,0,0,\r\n\
         math,0,0,0,\r\n\
         physics,0,0,0,\r\n"
    );
}

#[test]
fn nonfinite_accuracy_renders_blank_not_a_literal_token() {
    // Accepted-different disposition:
    // accuracy blanking is a deliberate rendering policy, not `ReportValue`'s
    // kind-erasing limitation. `AccuracyRollup` stores `Option<f64>`, so these
    // three inputs remain distinguishable even though every CSV cell is empty.
    // This is the public-exporter probe case (`AccuracyRollup { n: 1,
    // accuracy: Some(f64::INFINITY), .. }`), which must not render
    // `OVERALL,0,1,0,inf`.
    for rate in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        let mut overall = rollup(1, 0, 0);
        overall.accuracy = Some(rate);
        let summary = AccuracySummary {
            overall,
            per_task: BTreeMap::new(),
        };
        let report = report_with(summary);
        let (_dir, path) = export_to_temp(&report);
        let bytes = std::fs::read(&path).expect("read csv");
        assert_eq!(
            String::from_utf8(bytes).unwrap(),
            "task,correct,total,unparsed,accuracy\r\n\
             OVERALL,0,1,0,\r\n",
            "rate {rate} must render an empty accuracy cell"
        );
    }
}

#[test]
fn absent_accuracy_writes_no_file() {
    let metrics = AccumulatorSummary::new();
    let report = NativeReport::new(&metrics, None);
    let dir = tempfile::tempdir().expect("tempdir");
    let cfg = csv_cfg();
    AccuracyCsvExporter
        .export(&report, dir.path(), &cfg)
        .expect("export");
    assert!(!dir.path().join(ACCURACY_CSV_FILE).exists());
}

#[test]
fn empty_population_writes_no_file() {
    let summary = AccuracySummary {
        overall: rollup(0, 0, 0),
        per_task: BTreeMap::new(),
    };
    let report = report_with(summary);
    let dir = tempfile::tempdir().expect("tempdir");
    let cfg = csv_cfg();
    AccuracyCsvExporter
        .export(&report, dir.path(), &cfg)
        .expect("export");
    assert!(!dir.path().join(ACCURACY_CSV_FILE).exists());
}

/// A report whose evaluator block carries the given grading-engine identity.
fn report_with_engine(
    summary: AccuracySummary,
    grader_engine: aiperf_core::model::report::report_output::GraderEngineReportInfo,
) -> NativeReport {
    let metrics = AccumulatorSummary::new();
    let analysis = AccuracyAnalysis {
        summary,
        accuracy_at_load: None,
        correct_answers_per_kwh: None,
    };
    let evaluator = aiperf_core::model::report::report_output::EvaluatorReportInfo {
        protocol: 2,
        worker_version: "test".to_string(),
        python_version: "none".to_string(),
        python_executable: "none".to_string(),
        packages: BTreeMap::new(),
        worker_source_sha256: "native".to_string(),
        dependency_lock_sha256: None,
        container_digest: None,
        capabilities: Vec::new(),
        benchmark: "gsm8k".to_string(),
        grader: "gsm8k".to_string(),
        dataset: aiperf_core::model::report::report_output::EvaluatorDatasetReportInfo {
            provider: "test".to_string(),
            benchmark: None,
            repository: None,
            subset: None,
            revision: None,
            evaluation_splits: Vec::new(),
            task_version: None,
        },
        grader_engine: Some(grader_engine),
    };
    let outcome = aiperf_core::model::metrics::RunOutcome {
        accuracy: Some(analysis),
        evaluator: Some(evaluator),
        ..aiperf_core::model::metrics::RunOutcome::default()
    };
    NativeReport::from_outcome(&metrics, &outcome)
}

#[test]
fn python_engine_labels_the_header_region_and_preserves_the_five_columns() {
    let summary = AccuracySummary {
        overall: rollup(4, 4, 0),
        per_task: BTreeMap::new(),
    };
    let engine = aiperf_core::model::report::report_output::GraderEngineReportInfo {
        engine: "python".to_string(),
        python_pool: None,
        native: None,
        grader_routes: BTreeMap::new(),
    };
    let report = report_with_engine(summary, engine);
    let (_dir, path) = export_to_temp(&report);
    let bytes = std::fs::read(&path).expect("read csv");
    // One engine row, no disclosure (that label belongs to `native`), then
    // the oracle's five-column contract byte-exactly below it.
    assert_eq!(
        bytes,
        b"# grader_engine: python\r\n\
          task,correct,total,unparsed,accuracy\r\n\
          OVERALL,4,4,0,1.0000\r\n"
    );
}

#[test]
fn native_engine_adds_the_fixed_disclosure_row() {
    let summary = AccuracySummary {
        overall: rollup(4, 4, 0),
        per_task: BTreeMap::new(),
    };
    let engine = aiperf_core::model::report::report_output::GraderEngineReportInfo {
        engine: "native".to_string(),
        python_pool: None,
        native: Some(
            aiperf_core::model::report::report_output::NativeEngineIdentityInfo {
                crate_version: "0.13.0".to_string(),
                disclosure: aiperf_core::model::report::report_output::NATIVE_ENGINE_DISCLOSURE
                    .to_string(),
            },
        ),
        grader_routes: BTreeMap::new(),
    };
    let report = report_with_engine(summary, engine);
    let (_dir, path) = export_to_temp(&report);
    let bytes = std::fs::read(&path).expect("read csv");
    assert_eq!(
        bytes,
        b"# grader_engine: native\r\n\
          # graded by native engine; not comparable with Python AIPerf\r\n\
          task,correct,total,unparsed,accuracy\r\n\
          OVERALL,4,4,0,1.0000\r\n"
    );
}
