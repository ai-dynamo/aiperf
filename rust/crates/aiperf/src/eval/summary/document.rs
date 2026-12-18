// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The suite completion display: a rich console document (banner,
//! per-profile result tables, task breakdowns, caveats, artifact paths)
//! that the summary seam renders with the live terminal's width and color
//! system, and as plain box-drawn tables on a pipe.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use aiperf_eval::model::report::run_report::{
    ProfileReport, RepetitionRow, ReportTaskRow, RunCompletion, RunReport,
};
use aiperf_results::rich::boxes::BoxStyle;
use aiperf_results::rich::document::{
    DocColumn, DocGroup, DocPanel, DocRenderable, DocRow, DocRule, DocTable, Document, PrintCall,
};
use aiperf_results::rich::markup::escape_tags;
use aiperf_results::rich::text::Justify;
use serde_json::Value;

use super::{metric, number};

/// Task rows beyond this count collapse into the aggregate tables; a
/// 500-task suite would bury the terminal in per-task lines.
const MAX_TASK_ROWS: usize = 25;
/// At most this many distinct reward values draw a bar before the rest
/// fold into an ellipsis note.
const MAX_REWARD_BARS: usize = 10;
/// A reward bar's block-character length cap.
const MAX_REWARD_BAR_CELLS: usize = 20;

/// The whole completion display: the run banner, one block per profile,
/// the caveats, and the artifact paths. Every fact in it comes from the
/// report (or the metrics beside it), so a regenerated report regenerates
/// an agreeing artifact.
pub(super) fn run_summary_document(
    run_dir: &Path,
    report: &RunReport,
    metrics: &BTreeMap<String, Value>,
) -> Document {
    let mut document = Document::new();
    // The banner hard-wraps: soft wrap would crop the run directory inside
    // the panel with no ellipsis (rich's own panel behavior).
    document.push(display_call(banner(run_dir, report), false));
    for (profile, data) in &report.profiles {
        document.push(PrintCall::new(Vec::new()));
        for object in profile_section(profile, data, metrics.get(profile)) {
            document.push(display_call(object, true));
        }
    }
    if !report.caveats.is_empty() {
        document.push(PrintCall::new(Vec::new()));
        document.push(display_call(section_rule("Caveats"), true));
        document.push(display_call(
            DocRenderable::Group(caveats_group(&report.caveats)),
            true,
        ));
    }
    document.push(PrintCall::new(Vec::new()));
    document.push(display_call(section_rule("Artifacts"), true));
    document.push(display_call(
        DocRenderable::Group(artifacts_group(run_dir)),
        true,
    ));
    document
}

/// One print of display content, with emoji codes off (`escape_tags`
/// neutralizes markup, not `:emoji:`) and the number highlighter off — the
/// display styles its own text. `soft_wrap` keeps a quoted path or command
/// on one logical line (a folded quoted path would paste back wrong);
/// anything that must wrap instead of being cropped passes `false`.
fn display_call(object: DocRenderable, soft_wrap: bool) -> PrintCall {
    let mut call = PrintCall::new(vec![object]);
    call.soft_wrap = Some(soft_wrap);
    call.emoji = Some(false);
    call.highlight = Some(false);
    call
}

/// The rounded cyan run banner: run directory, the suite-level status, and
/// the repetition counts summed from the profiles — consistent by
/// construction with the per-profile tables beneath.
fn banner(run_dir: &Path, report: &RunReport) -> DocRenderable {
    let counts = eval_run_counts(report);
    let mut body = String::new();
    let _ = writeln!(
        body,
        "[cyan]{}[/cyan]",
        escape_tags(&run_dir.display().to_string())
    );
    if counts.is_complete {
        let _ = writeln!(body, "[bold green]✓ complete[/bold green]");
    } else if counts.is_unknown {
        // Unknown completeness is not an affirmative incomplete close: no
        // lifecycle record established either outcome.
        let _ = writeln!(body, "[bold yellow]? unknown[/bold yellow]");
    } else {
        let _ = writeln!(body, "[bold red]✗ incomplete[/bold red]");
    }
    let _ = write!(
        body,
        "[bold]{}[/bold] {} · [green]{}[/green] scored · [green]{}[/green] passed",
        counts.repetitions,
        if counts.repetitions == 1 {
            "repetition"
        } else {
            "repetitions"
        },
        counts.scored,
        counts.passed
    );
    for (label, count, color) in [
        ("infrastructure-failed", counts.infra, "red"),
        ("harness-faulted", counts.harness, "red"),
        ("not run", counts.not_run, "yellow"),
    ] {
        if count > 0 {
            let _ = write!(body, " · [{color}]{count} {label}[/{color}]");
        }
    }
    let mut panel = DocPanel::new(DocRenderable::markup(body));
    panel.border_style = Some("cyan".to_owned());
    panel.title = Some(Box::new(DocRenderable::markup("[bold]aiperf eval[/bold]")));
    DocRenderable::Panel(panel)
}

/// The suite-level repetition counts, summed from the same per-profile
/// aggregates the tables below display, so the banner cannot drift from
/// them.
struct EvalRunCounts {
    repetitions: usize,
    scored: usize,
    passed: usize,
    infra: usize,
    harness: usize,
    not_run: usize,
    is_complete: bool,
    is_unknown: bool,
}

fn eval_run_counts(report: &RunReport) -> EvalRunCounts {
    let mut counts = EvalRunCounts {
        repetitions: 0,
        scored: 0,
        passed: 0,
        infra: 0,
        harness: 0,
        not_run: 0,
        is_complete: true,
        is_unknown: false,
    };
    let mut any_incomplete = false;
    let mut any_unknown = false;
    for data in report.profiles.values() {
        match data.completion {
            RunCompletion::Complete => {}
            RunCompletion::Incomplete => any_incomplete = true,
            RunCompletion::Unknown => any_unknown = true,
        }
        let aggregates = ProfileAggregates::collect(data);
        counts.repetitions += aggregates.repetitions;
        counts.scored += aggregates.scored;
        counts.passed += aggregates.passed;
        counts.infra += aggregates.infra;
        counts.harness += aggregates.harness;
        counts.not_run += aggregates.not_run;
    }
    counts.is_complete = !any_incomplete && !any_unknown;
    counts.is_unknown = !any_incomplete && any_unknown;
    counts
}

/// One profile's blocks: results, task accounting, reward and exception
/// lines, repository breakdown, per-task rows, timing and usage.
fn profile_section(
    profile: &str,
    data: &ProfileReport,
    metrics: Option<&Value>,
) -> Vec<DocRenderable> {
    let aggregates = ProfileAggregates::collect(data);
    let mut objects = vec![
        results_table(profile, data, &aggregates),
        disposition_objects(data, &aggregates),
    ];
    if !data.by_repo.is_empty() {
        objects.push(by_repo_table(data));
    }
    if data.tasks.len() <= MAX_TASK_ROWS {
        objects.push(tasks_table(data));
    } else {
        // The per-task rows live in `report.json`'s `tasks` array; the
        // Markdown form carries the aggregate tables and the non-scored task
        // lists, never one row per task.
        objects.push(DocRenderable::markup(format!(
            "[dim]{n} tasks; per-task outcomes in report.json[/dim]",
            n = data.tasks.len()
        )));
    }
    objects.extend(metrics_objects(metrics));
    objects
}

/// The headline estimator table with the profile's completion state.
fn results_table(
    profile: &str,
    data: &ProfileReport,
    aggregates: &ProfileAggregates,
) -> DocRenderable {
    // An estimator over zero tasks has no value at all — unknown, never 0;
    // one contributing task has no sample standard deviation, so the error
    // term is `n/a` rather than a zero-width interval.
    let pass_at_1 = match (data.pass_at_1.estimate, data.pass_at_1.standard_error) {
        (Some(estimate), Some(standard_error)) => {
            format!(
                "{}±{}",
                number(Some(estimate)),
                number(Some(standard_error))
            )
        }
        (Some(estimate), None) => format!("{}±n/a", number(Some(estimate))),
        (None, _) => "unknown".to_owned(),
    };
    let mut columns = vec![
        column("Repetitions", Justify::Right),
        column("Infra/harness", Justify::Right),
        column("Scored-repetition mean", Justify::Right),
        column("Pass@1", Justify::Right),
    ];
    if data.pass_at_k.k > 1 {
        columns.push(column(format!("Pass@{}", data.pass_at_k.k), Justify::Right));
    }
    columns.push(column("Not run", Justify::Right));
    let mut cells = vec![
        cell_markup(format!("{}", aggregates.repetitions)),
        infra_harness_cell(aggregates),
        cell_markup(number(aggregates.scored_mean())),
        cell_markup(pass_at_1),
    ];
    if data.pass_at_k.k > 1 {
        cells.push(cell_markup(number(data.pass_at_k.estimate)));
    }
    cells.push(cell_markup(format!("{}", aggregates.not_run)));
    let table = DocTable {
        box_style: Some(BoxStyle::Rounded),
        header_style: Some("bold cyan".to_owned()),
        border_style: Some("cyan".to_owned()),
        title: Some(Box::new(DocRenderable::markup(format!(
            "[bold]Profile {}[/bold] · {}",
            escape_tags(profile),
            if data.complete {
                "[green]complete[/green]"
            } else if data.completion == RunCompletion::Unknown {
                "[yellow]unknown[/yellow]"
            } else {
                "[red]incomplete[/red]"
            }
        )))),
        columns,
        rows: vec![DocRow::new(cells)],
        ..DocTable::default()
    };
    // The sample bases are a full-width dim line, not the table caption: a
    // caption wraps at the table's own (narrower) width.
    let bases = format!(
        "[dim]estimator bases: scored-repetition mean n={} repetitions · Pass@1 n={} tasks{}[/dim]",
        aggregates.scored,
        data.pass_at_1.tasks,
        if data.pass_at_k.k > 1 {
            format!(
                " · Pass@{} n={} tasks",
                data.pass_at_k.k, data.pass_at_k.tasks
            )
        } else {
            String::new()
        }
    );
    DocRenderable::Group(DocGroup {
        renderables: vec![DocRenderable::Table(table), DocRenderable::markup(bases)],
        fit: true,
    })
}

/// Task accounting (task-level counts, unlike the repetition counts in the
/// results table), reward distribution, and exception lines.
fn disposition_objects(data: &ProfileReport, aggregates: &ProfileAggregates) -> DocRenderable {
    let cells = [
        (data.passed, Some("green")),
        (data.eligible, None),
        (data.ineligible_tasks.len(), Some("dim")),
        (data.excluded, Some("yellow")),
        (data.unscored, Some("yellow")),
        (data.infrastructure_failed, Some("red")),
        (data.harness_faults, Some("red")),
    ]
    .into_iter()
    .map(|(value, color)| cell_markup(styled_count(value, color)))
    .collect();
    let table = DocTable {
        box_style: Some(BoxStyle::SimpleHead),
        header_style: Some("dim".to_owned()),
        title: Some(Box::new(DocRenderable::markup(
            "[bold]Task accounting[/bold]",
        ))),
        show_edge: false,
        columns: vec![
            column("Passed", Justify::Right),
            column("Eligible", Justify::Right),
            column("Ineligible", Justify::Right),
            column("Excluded", Justify::Right),
            column("Unscored", Justify::Right),
            column("Infra-failed", Justify::Right),
            column("Harness-faulted", Justify::Right),
        ],
        rows: vec![DocRow::new(cells)],
        ..DocTable::default()
    };
    // One accounting block: the counts table, the pass-rule note, and the
    // reward/exception lines.
    let mut block = DocGroup {
        renderables: vec![
            DocRenderable::Table(table),
            DocRenderable::markup(format!(
                "[dim]tasks pass when their pass fraction reaches 0.5 · never-run tasks count as infrastructure failures (the report's task rule) · eligibility from {}[/dim]",
                escape_tags(&data.eligibility_source)
            )),
        ],
        fit: true,
    };
    if !aggregates.rewards.is_empty() {
        let mut line = String::from("[bold]Rewards[/bold]  ");
        let sorted = aggregates.sorted_rewards();
        // The scale is the largest bucket's count — not the top reward's,
        // or a failure-heavy suite would blow the bars past the cap.
        let scale = aggregates
            .rewards
            .values()
            .map(|(count, _)| *count)
            .max()
            .unwrap_or(1);
        for (index, (key, (count, reward))) in sorted.iter().enumerate() {
            if index >= MAX_REWARD_BARS {
                let _ = write!(
                    line,
                    " · [dim]and {} more values[/dim]",
                    sorted.len() - index
                );
                break;
            }
            if index > 0 {
                line.push_str(" · ");
            }
            let color = reward_color(*reward);
            // Bars scale to the largest bucket so a big suite's distribution
            // still shows, instead of saturating every bucket at the cap.
            let bar_len = (*count * MAX_REWARD_BAR_CELLS).div_ceil(scale);
            let bar = "█".repeat(bar_len);
            let _ = write!(
                line,
                "[{color}]{key}[/{color}] ×{count} [{color}]{bar}[/{color}]"
            );
        }
        block.renderables.push(DocRenderable::markup(line));
    }
    if !aggregates.exceptions.is_empty() {
        let mut line = String::from("[bold]Exceptions[/bold]  ");
        for (index, (classification, reasons)) in aggregates.exceptions.iter().enumerate() {
            if index > 0 {
                line.push_str(" · ");
            }
            let color = exception_color(classification);
            let _ = write!(line, "[{color}]{}[/{color}]", escape_tags(classification));
            for (reason, count) in reasons {
                if reason.is_empty() {
                    // The not_run bucket has no per-reason note: the count
                    // rides the label itself.
                    let _ = write!(line, " ×{count}");
                } else {
                    let _ = write!(line, " {} ×{count}", escape_tags(reason));
                }
            }
        }
        block.renderables.push(DocRenderable::markup(line));
    }
    DocRenderable::Group(block)
}

/// The repository breakdown over eligible scored tasks.
fn by_repo_table(data: &ProfileReport) -> DocRenderable {
    let table = DocTable {
        box_style: Some(BoxStyle::SimpleHead),
        header_style: Some("dim".to_owned()),
        title: Some(Box::new(DocRenderable::markup(
            "[bold]Repository breakdown[/bold]",
        ))),
        show_edge: false,
        columns: vec![
            column("Repository", Justify::Default),
            column("Tasks", Justify::Right),
            column("Passed", Justify::Right),
            column("Pass@1", Justify::Right),
        ],
        rows: data
            .by_repo
            .iter()
            .map(|(repo, row)| {
                DocRow::new(vec![
                    cell_markup(escape_tags(repo)),
                    cell_markup(row.tasks.to_string()),
                    cell_markup(styled_count(row.passed, Some("green"))),
                    cell_markup(format!("{:.3}", row.pass_at_1)),
                ])
            })
            .collect(),
        ..DocTable::default()
    };
    DocRenderable::Table(table)
}

/// Per-task rows with one glyph per recorded repetition.
fn tasks_table(data: &ProfileReport) -> DocRenderable {
    let table = DocTable {
        box_style: Some(BoxStyle::SimpleHead),
        header_style: Some("dim".to_owned()),
        show_edge: false,
        columns: vec![
            column("Task", Justify::Default),
            column("Repetitions", Justify::Default),
            column("Reward", Justify::Right),
            column("Outcome", Justify::Default),
        ],
        rows: data.tasks.iter().map(|task| task_row(task, data)).collect(),
        ..DocTable::default()
    };
    // The glyph legend is a full-width dim line; a caption would wrap at the
    // table's own width.
    DocRenderable::Group(DocGroup {
        renderables: vec![
            DocRenderable::Table(table),
            DocRenderable::markup(
                "[dim]✓ passed · ✗ failed · ~ partial · ! infrastructure · ⚠ harness fault · – excluded · ? unscored/unknown · · not run[/dim]",
            ),
        ],
        fit: true,
    })
}

/// One task row: per-repetition glyphs, the scored-reward mean, and the
/// non-scored outcome under the report's task-level severity rule.
fn task_row(task: &ReportTaskRow, data: &ProfileReport) -> DocRow {
    let glyphs: String = task.repetitions.iter().map(repetition_glyph).collect();
    let scored: Vec<f64> = task
        .repetitions
        .iter()
        .filter(|rep| rep.classification == "scored")
        .filter_map(|rep| rep.reward)
        .collect();
    let reward = if scored.is_empty() {
        "[dim]—[/dim]".to_owned()
    } else {
        format!("{:.3}", scored.iter().sum::<f64>() / scored.len() as f64)
    };
    let outcome = task_outcome(task, data);
    let is_ineligible = task.eligible == Some(false);
    let mut row = DocRow::new(vec![
        cell_markup(if is_ineligible {
            format!("[dim]{}[/dim]", escape_tags(&task.task))
        } else {
            escape_tags(&task.task)
        }),
        cell_markup(if glyphs.is_empty() {
            "[dim]·[/dim]".to_owned()
        } else {
            glyphs
        }),
        cell_markup(reward),
        cell_markup(outcome),
    ]);
    if is_ineligible {
        row.style = Some("dim".to_owned());
    }
    row
}

/// One repetition's outcome glyph, colored by what it says about the trial.
/// The reader marks a never-run repetition `infrastructure_failed` with reason
/// `not_run`; the reason is checked first so it keeps the dim not-run glyph
/// the legend promises.
fn repetition_glyph(rep: &RepetitionRow) -> &'static str {
    if is_not_run(rep) {
        return "[dim]·[/dim]";
    }
    match rep.classification.as_str() {
        // The report's own `passed` flag decides the glyphs, so a partial
        // reward above zero (or above one) follows its rule, not ours.
        "scored" => match (rep.passed, rep.reward) {
            (Some(true), _) => "[green]✓[/green]",
            (Some(false), _) => "[red]✗[/red]",
            (None, Some(reward)) if (0.0..1.0).contains(&reward) => "[yellow]~[/yellow]",
            // A scored trial without its verdict or retained reward is
            // unknown.
            _ => "[dim]?[/dim]",
        },
        "harness_fault" => "[red]⚠[/red]",
        "infrastructure_failed" => "[red]![/red]",
        "excluded" => "[dim]–[/dim]",
        "unscored" => "[dim]?[/dim]",
        _ => "[dim]·[/dim]",
    }
}

/// The non-scored task's outcome under the report's own task-level severity
/// rule (harness fault > infrastructure failure > excluded > unscored),
/// with the reason the report recorded for it. Scored tasks stay blank;
/// their reward column already carries the result.
fn task_outcome(task: &ReportTaskRow, data: &ProfileReport) -> String {
    let has_scored = task
        .repetitions
        .iter()
        .any(|rep| rep.classification == "scored");
    if has_scored {
        return String::new();
    }
    if task.eligible == Some(false) {
        let label = task
            .ineligible_reason
            .clone()
            .unwrap_or_else(|| "ineligible".to_owned());
        return format!("[dim]ineligible ({})[/dim]", escape_tags(&label));
    }
    let buckets = [
        (&data.harness_fault_tasks, "harness_fault"),
        (&data.infrastructure_failed_tasks, "infrastructure_failed"),
        (&data.excluded_tasks, "excluded"),
        (&data.unscored_tasks, "unscored"),
    ];
    let recorded = buckets
        .into_iter()
        .find_map(|(bucket, classification)| {
            bucket
                .iter()
                .find(|entry| entry.task == task.task)
                .map(|entry| (classification, entry.reason.clone()))
        })
        .unwrap_or_else(|| {
            // Defensive: the report lists every non-scored task; the
            // first repetition stands in if one is ever missing.
            let first = task.repetitions.first();
            (
                first.map_or("unscored", |rep| rep.classification.as_str()),
                first.and_then(|rep| rep.reason.clone()).unwrap_or_default(),
            )
        });
    let (classification, reason) = recorded;
    let color = exception_color(classification);
    if reason.is_empty() {
        format!("[{color}]{}[/{color}]", escape_tags(classification))
    } else {
        format!(
            "[{color}]{}[/{color}] [dim]({})[/dim]",
            escape_tags(classification),
            escape_tags(&reason)
        )
    }
}

/// Timing, records, calls, and token usage from the eval run metrics
/// artifact, or the honest unknown line without one.
fn metrics_objects(metrics: Option<&Value>) -> Vec<DocRenderable> {
    let Some(value) = metrics else {
        return vec![DocRenderable::markup(
            "[yellow]timing and usage: unknown (no usable eval run metrics artifact)[/yellow]",
        )];
    };
    let mut objects = Vec::new();
    // The metrics artifact is untrusted JSON: counts render through a
    // u64-or-unknown read (never a raw `null` or markup-bearing string).
    let timing_rows = [
        ("Time to first token", "time_to_first_token"),
        ("Inter-token latency (per call)", "inter_token_latency"),
        ("Request latency", "request_latency"),
    ]
    .into_iter()
    .map(|(label, tag)| {
        DocRow::new(vec![
            cell_markup(label),
            cell_markup(metric(value, tag, "p50")),
            cell_markup(metric(value, tag, "p90")),
        ])
    })
    .collect();
    let table = DocTable {
        box_style: Some(BoxStyle::SimpleHead),
        header_style: Some("dim".to_owned()),
        title: Some(Box::new(DocRenderable::markup(
            "[bold]Timing[/bold] [dim](client plane, co-tenancy unmeasured)[/dim]",
        ))),
        show_edge: false,
        columns: vec![
            column("Metric", Justify::Default),
            column("p50", Justify::Right),
            column("p90", Justify::Right),
        ],
        rows: timing_rows,
        ..DocTable::default()
    };
    objects.push(DocRenderable::Table(table));

    let coverage = &value["eval"];
    let records = format!(
        "[bold]Records[/bold]  {} trials with records · {} trials missing",
        count(coverage["trials_with_records"].as_u64()),
        count(coverage["trials_missing_records"].as_u64()),
    );
    let calls = format!(
        "[bold]Calls[/bold]  {} finished/journaled-trial retained-record calls (failed {}, linked retries {} lower bound) · {} calls/recorded trial",
        count(coverage["calls"].as_u64()),
        count(coverage["failed_calls"].as_u64()),
        count(coverage["linked_retry_calls"].as_u64()),
        number(coverage["calls_per_trial"].as_f64())
    );
    let token_rows = [
        ("Prompt", "usage_prompt_tokens"),
        ("Completion", "usage_completion_tokens"),
        ("Cached read", "usage_prompt_cache_read_tokens"),
    ]
    .into_iter()
    .map(|(label, tag)| {
        let usage = &coverage["usage"][tag];
        DocRow::new(vec![
            cell_markup(label),
            cell_markup(number(usage["total"].as_f64())),
            cell_markup(number(usage["known_total"].as_f64())),
            cell_markup(count(usage["unknown_calls"].as_u64())),
        ])
    })
    .collect();
    let tokens = DocTable {
        box_style: Some(BoxStyle::SimpleHead),
        header_style: Some("dim".to_owned()),
        title: Some(Box::new(DocRenderable::markup(
            "[bold]Retained-record tokens[/bold]",
        ))),
        show_edge: false,
        columns: vec![
            column("Kind", Justify::Default),
            column("Total", Justify::Right),
            column("Known-only", Justify::Right),
            column("Unknown calls", Justify::Right),
        ],
        rows: token_rows,
        ..DocTable::default()
    };
    objects.push(DocRenderable::markup(records));
    objects.push(DocRenderable::markup(calls));
    objects.push(DocRenderable::Table(tokens));
    objects
}

/// An untrusted count from the metrics artifact: its integer, or `unknown`.
fn count(value: Option<u64>) -> String {
    value.map_or_else(|| "unknown".to_owned(), |value| value.to_string())
}

/// The pinned report caveats, one dim line each with its label bolded.
fn caveats_group(caveats: &[String]) -> DocGroup {
    let mut group = DocGroup {
        renderables: Vec::new(),
        fit: true,
    };
    for caveat in caveats {
        let line = match caveat.split_once(": ") {
            Some((label, text)) => format!(
                "[yellow]⚠[/yellow] [dim bold]{}:[/dim bold] [dim]{}[/dim]",
                escape_tags(label),
                escape_tags(text)
            ),
            None => format!("[yellow]⚠[/yellow] [dim]{}[/dim]", escape_tags(caveat)),
        };
        group.renderables.push(DocRenderable::markup(line));
    }
    group
}

/// Where the durable evidence lives: the report, metrics, and the inspect
/// command that opens any single trial.
fn artifacts_group(run_dir: &Path) -> DocGroup {
    let quoted = run_dir.display().to_string().replace('\'', "'\\''");
    let mut group = DocGroup {
        renderables: Vec::new(),
        fit: true,
    };
    group.renderables.push(DocRenderable::markup(format!(
        "[bold]report[/bold]    [cyan]{}[/cyan]",
        escape_tags(&run_dir.join("report.md").display().to_string())
    )));
    group.renderables.push(DocRenderable::markup(format!(
        "[bold]metrics[/bold]   [cyan]{}[/cyan]",
        escape_tags(&run_dir.join("metrics").display().to_string())
    )));
    group.renderables.push(DocRenderable::markup(format!(
        "[bold]inspect[/bold]   [cyan]aiperf eval inspect '{}'[/cyan] [dim]{}[/dim]",
        escape_tags(&quoted),
        escape_tags("--trial 'PROFILE/TASK/rep-N[/trial-M]'")
    )));
    group
}

/// A dim divider with a bold in-line title for the tail sections.
fn section_rule(title: &str) -> DocRenderable {
    let mut rule = DocRule::new();
    rule.title = Some(Box::new(DocRenderable::markup(format!(
        "[bold]{title}[/bold]"
    ))));
    rule.style = Some("dim".to_owned());
    DocRenderable::Rule(rule)
}

/// A count in its significance color; zero and uncolored counts stay plain.
fn styled_count(value: usize, color: Option<&str>) -> String {
    match color {
        Some(color) if value > 0 => format!("[{color}]{value}[/{color}]"),
        _ => value.to_string(),
    }
}

fn reward_color(reward: f64) -> &'static str {
    if reward >= 1.0 {
        "green"
    } else if reward <= 0.0 {
        "red"
    } else {
        "yellow"
    }
}

fn exception_color(classification: &str) -> &'static str {
    match classification {
        "infrastructure_failed" | "harness_fault" => "red",
        "excluded" | "unscored" => "yellow",
        _ => "dim",
    }
}

fn column(header: impl Into<String>, justify: Justify) -> DocColumn {
    let mut column = DocColumn::new(DocRenderable::markup(header));
    column.justify = justify;
    column
}

fn cell_markup(markup: impl Into<String>) -> DocRenderable {
    DocRenderable::markup(markup)
}

/// The `infra/harness` cell; not-run carries its own column and never
/// appears here. Both faults are red — a harness fault is the worst
/// outcome the suite reports.
fn infra_harness_cell(aggregates: &ProfileAggregates) -> DocRenderable {
    let markup = if aggregates.infra > 0 || aggregates.harness > 0 {
        format!("[red]{}/{}[/red]", aggregates.infra, aggregates.harness)
    } else {
        "0/0".to_owned()
    };
    cell_markup(markup)
}

/// The repetition-derived aggregates behind the displayed counts; the
/// reported statistics stay the source of truth for every estimate.
struct ProfileAggregates {
    repetitions: usize,
    infra: usize,
    harness: usize,
    not_run: usize,
    scored: usize,
    /// Scored repetitions the report marked passed (`RepetitionRow.passed`,
    /// the report's own rule, not a reward threshold).
    passed: usize,
    total_reward: f64,
    /// Formatted reward value → (repetition count, raw value).
    rewards: BTreeMap<String, (usize, f64)>,
    /// Classification → reason counts.
    exceptions: BTreeMap<String, BTreeMap<String, usize>>,
}

/// The reader marks a never-run repetition `infrastructure_failed` with reason
/// `not_run`; every place that classifies a repetition checks this first.
fn is_not_run(rep: &RepetitionRow) -> bool {
    rep.reason.as_deref() == Some("not_run")
}

impl ProfileAggregates {
    fn collect(data: &ProfileReport) -> Self {
        let mut aggregates = Self {
            repetitions: 0,
            infra: 0,
            harness: 0,
            not_run: 0,
            scored: 0,
            passed: 0,
            total_reward: 0.0,
            rewards: BTreeMap::new(),
            exceptions: BTreeMap::new(),
        };
        for task in &data.tasks {
            for rep in &task.repetitions {
                aggregates.repetitions += 1;
                if rep.classification == "scored" {
                    if let Some(reward) = rep.reward {
                        aggregates.scored += 1;
                        aggregates.total_reward += reward;
                        if rep.passed == Some(true) {
                            aggregates.passed += 1;
                        }
                        let entry = aggregates
                            .rewards
                            .entry(format!("{reward:.3}"))
                            .or_insert((0, reward));
                        entry.0 += 1;
                    }
                } else {
                    // A never-run trial is its own dim bucket here, not a
                    // red infra failure.
                    let bucket = if is_not_run(rep) {
                        "not_run".to_owned()
                    } else {
                        rep.classification.clone()
                    };
                    let reason = if is_not_run(rep) {
                        String::new()
                    } else {
                        rep.reason
                            .clone()
                            .unwrap_or_else(|| rep.classification.clone())
                    };
                    *aggregates
                        .exceptions
                        .entry(bucket)
                        .or_default()
                        .entry(reason)
                        .or_default() += 1;
                }
                if is_not_run(rep) {
                    aggregates.not_run += 1;
                } else if rep.classification == "infrastructure_failed" {
                    aggregates.infra += 1;
                }
                if rep.classification == "harness_fault" {
                    aggregates.harness += 1;
                }
            }
        }
        aggregates
    }

    /// The scored-repetition mean, or `None` when nothing was scored.
    fn scored_mean(&self) -> Option<f64> {
        (self.scored != 0).then(|| self.total_reward / self.scored as f64)
    }

    /// Distinct rewards by raw value, best first.
    fn sorted_rewards(&self) -> Vec<(&String, &(usize, f64))> {
        let mut rewards: Vec<_> = self.rewards.iter().collect();
        rewards.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
        rewards
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_eval::model::report::run_report::{
        FidelityPosture, ProfileInput, build_report, render_markdown,
    };
    use aiperf_results::rich::document::RenderTarget;

    fn row(task: &str) -> ReportTaskRow {
        ReportTaskRow {
            task: task.to_owned(),
            repo: "org__repo".to_owned(),
            eligible: None,
            ineligible_reason: None,
            repetitions: vec![RepetitionRow {
                classification: "scored".to_owned(),
                reason: None,
                passed: Some(true),
                reward: Some(1.0),
                stop: Some("submitted".to_owned()),
                limit: None,
                model_calls: Some(3),
                format_errors: Some(0),
            }],
        }
    }

    /// A suite with more tasks than the display prints individually must
    /// point the reader at an artifact that actually holds the per-task rows.
    /// `report.md` carries the aggregate tables and the non-scored task lists
    /// only; `report.json`'s `tasks` array is the per-task record.
    #[test]
    fn large_suite_points_at_report_json_for_per_task_outcomes() {
        let tasks: Vec<ReportTaskRow> = (0..MAX_TASK_ROWS + 1)
            .map(|index| row(&format!("org__repo-{index}")))
            .collect();
        let report = build_report(
            "test",
            BTreeMap::from([(
                "p".to_owned(),
                ProfileInput {
                    configured_repetitions: 1,
                    journal_complete: Some(true),
                    eligibility_source: "plan".to_owned(),
                    tasks,
                },
            )]),
            &FidelityPosture::default(),
        );
        let document = run_summary_document(Path::new("/run"), &report, &BTreeMap::new());
        let plain = document
            .render(&RenderTarget {
                width: 120,
                color_system: None,
                no_color: false,
                is_terminal: false,
            })
            .unwrap();
        assert!(
            plain.contains(&format!(
                "{} tasks; per-task outcomes in report.json",
                MAX_TASK_ROWS + 1
            )),
            "{plain}"
        );
        assert!(!plain.contains("per-task outcomes in report.md"), "{plain}");
        // The claim is true: report.md carries no per-task row.
        let markdown = render_markdown(&report);
        assert!(!markdown.contains("org__repo-0"), "{markdown}");
        // And report.json does carry them.
        let json = serde_json::to_value(&report).unwrap();
        assert_eq!(
            json["profiles"]["p"]["tasks"].as_array().unwrap().len(),
            MAX_TASK_ROWS + 1
        );
    }

    /// The `? unknown` banner and the per-profile `unknown` cell are the only
    /// displayed states this three-state change adds. Unknown is not an
    /// affirmative incomplete close, so the console must not print the
    /// incomplete banner for it, and must print it for a recorded incomplete
    /// close.
    #[test]
    fn the_console_distinguishes_unknown_from_an_incomplete_close() {
        let render = |journal_complete: Option<bool>| {
            let report = build_report(
                "test",
                BTreeMap::from([(
                    "p".to_owned(),
                    ProfileInput {
                        configured_repetitions: 1,
                        journal_complete,
                        eligibility_source: "plan".to_owned(),
                        tasks: vec![row("org__repo-0")],
                    },
                )]),
                &FidelityPosture::default(),
            );
            let document = run_summary_document(Path::new("/run"), &report, &BTreeMap::new());
            document
                .render(&RenderTarget {
                    width: 120,
                    color_system: None,
                    no_color: false,
                    is_terminal: false,
                })
                .unwrap()
        };
        let unknown = render(None);
        assert!(unknown.contains("? unknown"), "{unknown}");
        assert!(!unknown.contains("✗ incomplete"), "{unknown}");
        assert!(!unknown.contains("✓ complete"), "{unknown}");
        let incomplete = render(Some(false));
        assert!(incomplete.contains("✗ incomplete"), "{incomplete}");
        assert!(!incomplete.contains("? unknown"), "{incomplete}");
        let complete = render(Some(true));
        assert!(complete.contains("✓ complete"), "{complete}");
    }
}
