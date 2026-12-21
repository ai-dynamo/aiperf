// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The oracle's accuracy console table (`AccuracyConsoleExporter`, pinned
//! ai-dynamo/aiperf @ 62510dc2b) as console-document prints.
//!
//! `accuracy_prints` builds the oracle's prints: a bare `console.print()`,
//! the `Accuracy Benchmark Results` table (per-task rows in alphabetical
//! task-id order, then the `OVERALL` row on `dark_green`), and — when every
//! response was unparsed — the bold-yellow warning line. The end-of-run
//! console document (`console_txt`) ends with them, which is the only place
//! the table is rendered. Nothing renders when accuracy analysis has neither
//! an overall population nor per-task rows. Task names are escaped before
//! entering markup.
//!
//! Discrepancy: a requested task with no graded records
//! renders `N/A` accuracy, following ai-dynamo/aiperf#1357; the pinned oracle
//! would print `0.00%` for a zero-total task.

use crate::export::console_txt::{column, escape_data, print_blank, print_markup, print_object};
use crate::rich::document::{DocRenderable, DocRow, PrintCall};
use crate::rich::text::Justify;
use aiperf_core::model::report::accuracy_output::AccuracyRollup;
use aiperf_core::model::report::accuracy_output::AccuracySummary;

/// Render the accuracy prints as plain text at `width`; empty when there is
/// neither a graded population nor task-row data.
#[cfg(test)]
pub(crate) fn render_accuracy_table(
    summary: &AccuracySummary,
    width: usize,
) -> Result<String, crate::rich::error::RichError> {
    let mut document = crate::rich::document::Document::new();
    document.prints = accuracy_prints(summary, None);
    crate::export::console_txt::render_plain(&document, width)
}

/// The accuracy prints, empty without overall or task-row data (selected
/// ai-dynamo/aiperf#1357 zero-fill). The engine line states the
/// grading engine on every accuracy run; the native engine additionally
/// carries the fixed not-comparable-with-Python-AIPerf disclosure (engine names are `python`/`native`).
pub(crate) fn accuracy_prints(
    summary: &AccuracySummary,
    engine: Option<&aiperf_core::model::report::report_output::GraderEngineReportInfo>,
) -> Vec<PrintCall> {
    let overall = &summary.overall;
    if overall.n == 0 && summary.per_task.is_empty() {
        return Vec::new();
    }
    let mut table = crate::export::console_txt::titled_table("Accuracy Benchmark Results");
    table.show_lines = true;
    let mut task = column("Task", Justify::Left, Some("cyan"));
    task.min_width = Some(30);
    table.columns = vec![
        task,
        column("Correct", Justify::Right, None),
        column("Total", Justify::Right, None),
        column("Unparsed", Justify::Right, Some("yellow")),
        column("Accuracy", Justify::Right, Some("bold")),
    ];
    for (task, rollup) in &summary.per_task {
        table.rows.push(DocRow::new(rollup_cells(
            escape_data(task.as_str()),
            rollup,
            accuracy_percent(rollup),
        )));
    }
    let mut overall_row = DocRow::new(rollup_cells(
        "[bold]OVERALL[/bold]".to_string(),
        overall,
        format!("[bold green]{}[/bold green]", accuracy_percent(overall)),
    ));
    overall_row.style = Some("on dark_green".to_string());
    table.rows.push(overall_row);

    let mut prints = vec![print_blank()];
    if let Some(engine) = engine {
        let line = match engine.engine.as_str() {
            "native" => format!(
                "Grading engine: native — {}",
                engine
                    .native
                    .as_ref()
                    .map(|identity| identity.disclosure.as_str())
                    .unwrap_or(aiperf_core::model::report::report_output::NATIVE_ENGINE_DISCLOSURE)
            ),
            other => format!("Grading engine: {other}"),
        };
        prints.push(print_markup(format!("[dim]{}[/dim]", escape_data(&line))));
    }
    prints.push(print_object(DocRenderable::Table(table)));
    // `_maybe_warn_all_unparsed`: every graded response was unparsed.
    if overall.n > 0 && overall.unparsed_count >= overall.n {
        prints.push(print_markup(
            "[bold yellow]Warning:[/bold yellow] every accuracy response was unparsed \
             (accuracy=0). The grader could not extract an answer from any model output. \
             Verify the inference server returns valid completions for this benchmark \
             before trusting the accuracy CSV.",
        ));
    }
    prints
}

/// Python `f"{rate:.2%}"`, `N/A` when the rate is undefined.
fn accuracy_percent(rollup: &AccuracyRollup) -> String {
    rollup
        .accuracy
        .map_or_else(|| "N/A".to_string(), |rate| format!("{:.2}%", rate * 100.0))
}

/// `[task, correct, total, unparsed, accuracy]` with plain `str()` integers.
fn rollup_cells(task: String, rollup: &AccuracyRollup, accuracy: String) -> Vec<DocRenderable> {
    vec![
        DocRenderable::markup(task),
        DocRenderable::markup(rollup.correct_count.to_string()),
        DocRenderable::markup(rollup.n.to_string()),
        DocRenderable::markup(rollup.unparsed_count.to_string()),
        DocRenderable::markup(accuracy),
    ]
}

#[cfg(test)]
mod tests;
