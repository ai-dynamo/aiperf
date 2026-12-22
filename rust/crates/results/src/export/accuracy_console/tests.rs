// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the accuracy console table projection.

use std::collections::BTreeMap;

use super::*;
use aiperf_core::model::report::accuracy_output::AccuracyRollup;
use aiperf_core::model::report::accuracy_output::AccuracySummary;
use aiperf_core::model::report::accuracy_output::ConfidenceInterval;
use aiperf_core::model::report::accuracy_output::TaskId;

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
            low: 0.4,
            high: 0.9,
        }),
    }
}

#[test]
fn overall_row_follows_tasks_in_alphabetical_order() {
    let mut per_task = BTreeMap::new();
    per_task.insert(TaskId::new("math"), rollup(6, 5, 1));
    per_task.insert(TaskId::new("code"), rollup(4, 2, 1));
    let summary = AccuracySummary {
        overall: rollup(10, 7, 2),
        per_task,
    };

    let table = render_accuracy_table(&summary, 140).expect("render");
    let overall_pos = table.find("OVERALL").expect("overall row present");
    let code_pos = table.find("code").expect("code row present");
    let math_pos = table.find("math").expect("math row present");
    assert!(code_pos < math_pos);
    assert!(math_pos < overall_pos);
    assert!(table.contains("70.00%"));
}

#[test]
fn table_has_no_confidence_interval_column() {
    let summary = AccuracySummary {
        overall: rollup(10, 7, 2),
        per_task: BTreeMap::new(),
    };
    let table = render_accuracy_table(&summary, 140).expect("render");
    assert!(table.contains("Accuracy Benchmark Results"));
    assert!(table.contains("Task"));
    assert!(table.contains("Accuracy"));
    assert!(!table.contains("95% CI"));
    assert!(!table.contains("Confidence"));
}

#[test]
fn missing_accuracy_renders_n_a() {
    let summary = AccuracySummary {
        overall: AccuracyRollup {
            n: 1,
            ..AccuracyRollup::default()
        },
        per_task: BTreeMap::new(),
    };
    let table = render_accuracy_table(&summary, 140).expect("render");
    let overall = table
        .lines()
        .find(|line| line.contains("OVERALL"))
        .expect("overall row");
    assert!(overall.trim_end().ends_with("N/A │"), "{overall}");
}

#[test]
fn all_unparsed_runs_print_the_oracle_warning_line() {
    let summary = AccuracySummary {
        overall: rollup(4, 0, 4),
        per_task: BTreeMap::new(),
    };
    let table = render_accuracy_table(&summary, 200).expect("render");
    assert!(
        table.contains("Warning: every accuracy response was unparsed (accuracy=0)."),
        "{table}"
    );
    let summary = AccuracySummary {
        overall: rollup(4, 0, 3),
        per_task: BTreeMap::new(),
    };
    assert!(
        !render_accuracy_table(&summary, 200)
            .unwrap()
            .contains("Warning:")
    );
}

#[test]
fn task_names_are_escaped_before_entering_markup() {
    let mut per_task = BTreeMap::new();
    per_task.insert(TaskId::new("[bold]x"), rollup(1, 1, 0));
    let summary = AccuracySummary {
        overall: rollup(1, 1, 0),
        per_task,
    };
    assert!(
        render_accuracy_table(&summary, 140)
            .unwrap()
            .contains("[bold]x")
    );
}

#[test]
fn all_zero_task_universe_retains_overall_without_an_unparsed_warning() {
    let summary = AccuracySummary {
        overall: AccuracyRollup::default(),
        per_task: BTreeMap::from([
            (TaskId::new("math"), AccuracyRollup::default()),
            (TaskId::new("physics"), AccuracyRollup::default()),
        ]),
    };

    let table = render_accuracy_table(&summary, 140).expect("render");
    for task in ["math", "physics", "OVERALL"] {
        let line = table
            .lines()
            .find(|line| line.contains(task))
            .unwrap_or_else(|| panic!("{task} row present: {table}"));
        let cells: Vec<&str> = line
            .split(['│', '┃'])
            .map(str::trim)
            .filter(|cell| !cell.is_empty())
            .collect();
        assert_eq!(cells, [task, "0", "0", "0", "N/A"], "{line}");
    }
    assert!(!table.contains("Warning:"), "{table}");

    let empty = AccuracySummary {
        overall: AccuracyRollup::default(),
        per_task: BTreeMap::new(),
    };
    assert!(accuracy_prints(&empty, None).is_empty());
}

#[test]
fn zero_total_task_row_renders_zero_counts_and_n_a() {
    // A zero-filled task (requested but never dispatched) renders as
    // an explicit `0 / 0 / 0 / N/A` row, matching the oracle fix in
    // ai-dynamo/aiperf#1357, instead of vanishing from the table.
    let mut per_task = BTreeMap::new();
    per_task.insert(TaskId::new("math"), rollup(6, 6, 0));
    per_task.insert(TaskId::new("physics"), AccuracyRollup::default());
    let summary = AccuracySummary {
        overall: rollup(6, 6, 0),
        per_task,
    };

    let table = render_accuracy_table(&summary, 140).expect("render");
    let physics_line = table
        .lines()
        .find(|line| line.contains("physics"))
        .expect("physics row present");
    let cells: Vec<&str> = physics_line
        .split(['│', '┃'])
        .map(str::trim)
        .filter(|cell| !cell.is_empty())
        .collect();
    assert_eq!(cells, ["physics", "0", "0", "0", "N/A"], "{physics_line}");
    let math_pos = table.find("math").expect("math row");
    let physics_pos = table.find("physics").expect("physics row");
    let overall_pos = table.find("OVERALL").expect("overall row");
    assert!(
        math_pos < physics_pos && physics_pos < overall_pos,
        "{table}"
    );
}

/// Render the accuracy prints with an engine label attached.
fn render_with_engine(
    summary: &AccuracySummary,
    engine: aiperf_core::model::report::report_output::GraderEngineReportInfo,
    width: usize,
) -> String {
    let mut document = crate::rich::document::Document::new();
    document.prints = accuracy_prints(summary, Some(&engine));
    crate::export::console_txt::render_plain(&document, width).expect("render")
}

fn engine(
    name: &str,
    disclosure: Option<&str>,
) -> aiperf_core::model::report::report_output::GraderEngineReportInfo {
    aiperf_core::model::report::report_output::GraderEngineReportInfo {
        engine: name.to_string(),
        python_pool: None,
        native: disclosure.map(|text| {
            aiperf_core::model::report::report_output::NativeEngineIdentityInfo {
                crate_version: "0.13.0".to_string(),
                disclosure: text.to_string(),
            }
        }),
        grader_routes: BTreeMap::new(),
    }
}

#[test]
fn python_engine_prints_a_plain_engine_line() {
    let summary = AccuracySummary {
        overall: rollup(4, 4, 0),
        per_task: BTreeMap::new(),
    };
    let rendered = render_with_engine(&summary, engine("python", None), 140);
    assert!(rendered.contains("Grading engine: python"), "{rendered}");
    assert!(
        !rendered.contains("not comparable with Python AIPerf"),
        "the comparability disclosure labels only the native engine:\n{rendered}"
    );
    // The line leads the table.
    assert!(
        rendered.find("Grading engine: python").unwrap()
            < rendered.find("Accuracy Benchmark Results").unwrap(),
        "{rendered}"
    );
}

#[test]
fn native_engine_prints_the_fixed_disclosure() {
    let summary = AccuracySummary {
        overall: rollup(4, 4, 0),
        per_task: BTreeMap::new(),
    };
    let rendered = render_with_engine(
        &summary,
        engine(
            "native",
            Some(aiperf_core::model::report::report_output::NATIVE_ENGINE_DISCLOSURE),
        ),
        140,
    );
    assert!(
        rendered.contains(
            "Grading engine: native — graded by native engine; not comparable with Python AIPerf"
        ),
        "{rendered}"
    );
}

#[test]
fn no_engine_block_prints_no_engine_line() {
    let summary = AccuracySummary {
        overall: rollup(4, 4, 0),
        per_task: BTreeMap::new(),
    };
    let rendered = render_accuracy_table(&summary, 140).expect("render");
    assert!(!rendered.contains("Grading engine:"), "{rendered}");
}
