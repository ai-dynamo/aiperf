// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `--ui dashboard` screen for a sweep or multi-run profile.
//!
//! One [`DashboardSession`] owns the terminal for the whole sweep; each run's
//! [`crate::dashboard_view::DashboardView`] attaches to it, so the screen never
//! leaves the alternate screen between runs or during cooldowns. The parent's
//! trial results feed the TUI's sweep page through ordered sweep events.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use crate::tui::sweep::model::{
    CellPlan, CellReport, CellStat, RunOutcome, RunReport, RunStart, SweepEvent, SweepOrder,
    SweepPlan,
};
use aiperf_core::model::report::aggregate_output::RunSummaryObservation;
use serde_json::Value;

use aiperf_core::cpython_compat::repr::value_str;

use crate::dashboard_view::DashboardSession;
use crate::sweep::table::{cell_headline_stats, run_headline_values};
use crate::sweep::trials::ProfileRunResult;

/// One sweep cell as the host knows it.
pub(crate) struct SweepCellSpec<'a> {
    /// Full parameter paths and values.
    pub(crate) values: &'a BTreeMap<String, Value>,
}

/// Display names for parameter paths: the last dotted segment
/// (`phases.profiling.concurrency` → `concurrency`) unless two would collide.
fn short_names(paths: &[String]) -> Vec<String> {
    let last = |path: &str| path.rsplit('.').next().unwrap_or(path).to_owned();
    paths
        .iter()
        .map(|path| {
            let short = last(path);
            let collides = paths.iter().filter(|other| last(other) == short).count() > 1;
            if collides { path.clone() } else { short }
        })
        .collect()
}

/// One cell's label and parameter values for display.
fn cell_plan(paths: &[String], names: &[String], values: &BTreeMap<String, Value>) -> CellPlan {
    let label = names
        .iter()
        .zip(paths)
        .filter_map(|(name, path)| Some(format!("{name}={}", value_str(values.get(path)?))))
        .collect::<Vec<_>>()
        .join(", ");
    CellPlan {
        // A multi-run without a sweep has one unnamed cell.
        label: if label.is_empty() {
            "base".to_owned()
        } else {
            label
        },
        values: paths
            .iter()
            .map(|path| values.get(path).map(value_str).unwrap_or_default())
            .collect(),
    }
}

/// Parameter paths and display names for an adaptive search space.
pub(crate) struct SearchColumns {
    paths: Vec<String>,
    names: Vec<String>,
}

impl SearchColumns {
    /// Columns for the searched parameter `paths`.
    pub(crate) fn new(mut paths: Vec<String>) -> Self {
        paths.sort();
        paths.dedup();
        let names = short_names(&paths);
        Self { paths, names }
    }

    /// The cell a proposal's `values` become.
    pub(crate) fn cell(&self, values: &BTreeMap<String, Value>) -> CellPlan {
        cell_plan(&self.paths, &self.names, values)
    }

    /// The display column names, aligned with each cell's positional values.
    pub(crate) fn names(&self) -> &[String] {
        &self.names
    }
}

/// The open plan an adaptive search starts from: no cells yet, up to
/// `max_proposals` of `trials` runs each.
pub(crate) fn search_plan(
    columns: &SearchColumns,
    max_proposals: usize,
    trials: u32,
    confidence_level: f64,
) -> SweepPlan {
    SweepPlan {
        params: columns.names.clone(),
        cells: Vec::new(),
        trials,
        order: SweepOrder::Independent,
        confidence_level,
        max_cells: Some(max_proposals),
    }
}

/// The plan the sweep page starts from.
pub(crate) fn sweep_plan(
    cells: &[SweepCellSpec<'_>],
    trials: u32,
    is_independent: bool,
    confidence_level: f64,
) -> SweepPlan {
    let paths: Vec<String> = cells
        .iter()
        .flat_map(|cell| cell.values.keys().cloned())
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    let names = short_names(&paths);
    SweepPlan {
        cells: cells
            .iter()
            .map(|cell| cell_plan(&paths, &names, cell.values))
            .collect(),
        params: names,
        trials,
        order: if is_independent {
            SweepOrder::Independent
        } else {
            SweepOrder::Repeated
        },
        confidence_level,
        max_cells: None,
    }
}

/// How a run ended, as the sweep loop saw it.
pub(crate) enum RunEnd<'a> {
    /// Succeeded with this summary.
    Succeeded(&'a RunSummaryObservation),
    /// Failed (or succeeded without a summary).
    Failed(String),
    /// Cancelled by the user.
    Cancelled,
}

/// The sweep's dashboard screen.
pub(crate) struct SweepDashboard {
    session: Arc<DashboardSession>,
}

impl SweepDashboard {
    /// Take over the terminal for the sweep and show its plan.
    pub(crate) fn start(screenshot_dir: PathBuf, plan: SweepPlan) -> std::io::Result<Self> {
        let session = Arc::new(DashboardSession::start(screenshot_dir, false)?);
        session.inbox().sweep(SweepEvent::Plan(plan));
        Ok(Self { session })
    }

    /// The session each run's view attaches to.
    pub(crate) fn session(&self) -> Arc<DashboardSession> {
        Arc::clone(&self.session)
    }

    /// An open plan's next proposal.
    pub(crate) fn cell_added(&self, cell: CellPlan) {
        self.session.inbox().sweep(SweepEvent::CellAdded(cell));
    }

    /// Run `trial` of `cell` is starting with its authored telemetry mode.
    pub(crate) fn run_started(&self, cell: usize, trial: u32, is_realtime_dashboard_mode: bool) {
        self.session.inbox().sweep(SweepEvent::RunStarted(RunStart {
            cell,
            trial,
            is_realtime_dashboard_mode,
        }));
    }

    /// Run `trial` of `cell` ended.
    pub(crate) fn run_finished(&self, cell: usize, trial: u32, end: RunEnd<'_>) {
        let (outcome, values) = match end {
            RunEnd::Succeeded(summary) => (RunOutcome::Succeeded, run_headline_values(summary)),
            RunEnd::Failed(error) => (RunOutcome::Failed(error), [None; 4]),
            RunEnd::Cancelled => (RunOutcome::Cancelled, [None; 4]),
        };
        self.session
            .inbox()
            .sweep(SweepEvent::RunFinished(RunReport {
                cell,
                trial,
                outcome,
                values,
            }));
    }

    /// Every trial of `cell` ended, or it converged early.
    pub(crate) fn cell_complete(
        &self,
        cell: usize,
        results: &[ProfileRunResult],
        confidence_level: f64,
        is_converged: bool,
    ) {
        let stats = cell_headline_stats(results, confidence_level)
            .map(|stat| stat.map(|(value, cv)| CellStat { value, cv }));
        self.session
            .inbox()
            .sweep(SweepEvent::CellComplete(CellReport {
                cell,
                stats,
                is_converged,
            }));
    }

    /// Sleeping `seconds` before the next run.
    pub(crate) fn cooldown(&self, seconds: f64) {
        self.session.inbox().sweep(SweepEvent::Cooldown(seconds));
    }

    /// No more runs; hand the terminal back, then print what the runs left
    /// for the console (each adaptive phase's outcome).
    pub(crate) fn finish(&self) {
        self.session.inbox().sweep(SweepEvent::Finished);
        self.session.release();
        if crate::tui::terminal::restore_was_degraded() {
            // The shared stdout may still be wedged: the summaries that follow
            // take the degraded path, so note the outcome on the bounded
            // channel the restore used instead.
            crate::tui::terminal::report_degraded_restore();
        }
        let lines = self.session.take_console_lines();
        if !lines.is_empty() {
            crate::dashboard_view::emit_post_release(&format!("{}\n", lines.join("\n")));
        }
    }
}

/// How a sweep, multi-run, or search ended, for its console summary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SweepEnd {
    /// Every planned run ran (or converged early).
    Completed,
    /// Cancelled (ctrl+c or SIGTERM); `not_run` planned runs never started
    /// (unknown for an open search plan).
    Cancelled { not_run: Option<usize> },
}

/// What a sweep or multi-run leaves on the console once the dashboard has
/// released the screen: the run counts and how it ended, per configuration
/// its headline means (with CV across trials) unless `has_sweep_table` (the
/// held sweep table prints them), then where the results are.
pub(crate) fn summary_text(
    cells: &[(&str, &[ProfileRunResult])],
    confidence_level: f64,
    artifact_root: &std::path::Path,
    has_sweep_table: bool,
    end: SweepEnd,
) -> String {
    use crate::sweep::trials::ProfileRunOutcome;
    use crate::tui::sweep::model::HEADLINES;
    let count = |pick: fn(&ProfileRunOutcome) -> bool| {
        cells
            .iter()
            .flat_map(|(_, results)| results.iter())
            .filter(|result| pick(&result.outcome))
            .count()
    };
    let succeeded = count(|outcome| matches!(outcome, ProfileRunOutcome::Succeeded(_)));
    let cancelled = count(|outcome| matches!(outcome, ProfileRunOutcome::Cancelled { .. }));
    let total: usize = cells.iter().map(|(_, results)| results.len()).sum();
    let heading = if cells.len() > 1 {
        "Sweep results"
    } else {
        "Results"
    };
    let mut text = format!("{heading}: {succeeded} of {total} runs succeeded");
    if cancelled > 0 {
        text.push_str(&format!(" ({cancelled} cancelled)"));
    }
    match end {
        SweepEnd::Completed => {}
        SweepEnd::Cancelled {
            not_run: Some(0) | None,
        } => text.push_str(" — cancelled"),
        SweepEnd::Cancelled {
            not_run: Some(not_run),
        } => text.push_str(&format!(
            " — cancelled; {not_run} planned run{} not run",
            if not_run == 1 { "" } else { "s" }
        )),
    }
    text.push('\n');
    let saved = format!("Results saved to: {}\n", artifact_root.display());
    if has_sweep_table {
        text.push_str(&saved);
        return text;
    }
    let ran = cells.iter().filter(|(_, results)| !results.is_empty());
    let width = ran
        .clone()
        .map(|(label, _)| label.chars().count())
        .max()
        .unwrap_or(0);
    for (label, results) in ran {
        let stats = cell_headline_stats(results, confidence_level);
        let values: Vec<String> = HEADLINES
            .iter()
            .zip(stats)
            .map(|(headline, stat)| {
                let value = stat.map_or_else(
                    || "—".to_owned(),
                    |(value, cv)| {
                        let mut text = format!("{value:.2} {}", headline.unit);
                        if let Some(cv) = cv {
                            text.push_str(&format!(" (CV {:.1}%)", cv * 100.0));
                        }
                        text
                    },
                );
                format!("{} {value}", headline.header)
            })
            .collect();
        text.push_str(&format!("  {label:<width$}  {}\n", values.join(" · ")));
    }
    text.push_str(&saved);
    text
}

impl Drop for SweepDashboard {
    fn drop(&mut self) {
        self.session.release();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_summary_names_each_configuration_and_the_artifact_root() {
        let text = summary_text(
            &[("concurrency=1", &[]), ("concurrency=2", &[])],
            0.95,
            std::path::Path::new("/tmp/artifacts"),
            false,
            SweepEnd::Completed,
        );
        assert!(
            text.starts_with("Sweep results: 0 of 0 runs succeeded\n"),
            "{text}"
        );
        // Configurations that never ran are left out.
        assert!(!text.contains("concurrency=1"), "{text}");
        assert!(
            text.ends_with("Results saved to: /tmp/artifacts\n"),
            "{text}"
        );
        // A plain multi-run is one configuration, not a sweep.
        let text = summary_text(
            &[("base", &[])],
            0.95,
            std::path::Path::new("/a"),
            true,
            SweepEnd::Completed,
        );
        assert!(
            text.starts_with("Results: 0 of 0 runs succeeded\n"),
            "{text}"
        );
        // A cancelled sweep says so, and how much of the plan never ran.
        let text = summary_text(
            &[("base", &[])],
            0.95,
            std::path::Path::new("/a"),
            true,
            SweepEnd::Cancelled { not_run: Some(2) },
        );
        assert!(
            text.starts_with(
                "Results: 0 of 0 runs succeeded — cancelled; 2 planned runs not run\n"
            ),
            "{text}"
        );
    }

    #[test]
    fn parameter_names_shorten_unless_they_collide() {
        let paths = [
            "phases.profiling.concurrency".to_owned(),
            "datasets.main.prompts.osl".to_owned(),
            "phases.warmup.osl".to_owned(),
        ];
        assert_eq!(
            short_names(&paths),
            vec![
                "concurrency",
                "datasets.main.prompts.osl",
                "phases.warmup.osl"
            ]
        );
    }

    #[test]
    fn plan_labels_use_short_names_and_python_values() {
        let a = BTreeMap::from([("phases.profiling.concurrency".to_owned(), Value::from(8))]);
        let empty = BTreeMap::new();
        let plan = sweep_plan(
            &[
                SweepCellSpec { values: &a },
                SweepCellSpec { values: &empty },
            ],
            3,
            false,
            0.95,
        );
        assert_eq!(plan.params, vec!["concurrency"]);
        assert_eq!(plan.cells[0].label, "concurrency=8");
        assert_eq!(plan.cells[0].values, vec!["8"]);
        assert_eq!(plan.cells[1].label, "base");
        let columns = SearchColumns::new(vec!["phases.profiling.concurrency".to_owned()]);
        let open = search_plan(&columns, 4, 2, 0.95);
        assert_eq!(
            (open.params.clone(), open.planned_runs()),
            (vec!["concurrency".to_owned()], 8)
        );
        assert_eq!(columns.cell(&a).label, "concurrency=8");
        assert_eq!(plan.planned_runs(), 6);
    }
}
