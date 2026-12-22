// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sweep progress and results derived from [`SweepEvent`]s: the one source the
//! sweep panels read.

use super::model::{
    CellReport, HEADLINES, HeadlineValues, RunOutcome, RunReport, RunStart, SweepEvent, SweepPlan,
    THROUGHPUT,
};

/// One trial slot of a cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SweepRunStatus {
    /// Not started.
    Pending,
    /// Running now.
    Running,
    /// Completed with a summary.
    Succeeded,
    /// Failed.
    Failed,
    /// Cancelled.
    Cancelled,
    /// Not needed: the cell converged first.
    Skipped,
}

impl CellState {
    /// Mean of `headline` over the succeeded trials so far (an incomplete
    /// cell's provisional value).
    #[must_use]
    pub fn provisional(&self, headline: usize) -> Option<f64> {
        let present: Vec<f64> = self
            .trial_values
            .iter()
            .filter_map(|v| v[headline])
            .collect();
        #[allow(clippy::cast_precision_loss)]
        (!present.is_empty()).then(|| present.iter().sum::<f64>() / present.len() as f64)
    }

    /// The coefficient of variation of the trials so far (sample standard
    /// deviation over |mean|) for `headline`, once two trials have a value.
    #[must_use]
    pub fn provisional_cv(&self, headline: usize) -> Option<f64> {
        let present: Vec<f64> = self
            .trial_values
            .iter()
            .filter_map(|v| v[headline])
            .collect();
        if present.len() < 2 {
            return None;
        }
        #[allow(clippy::cast_precision_loss)]
        let n = present.len() as f64;
        let mean = present.iter().sum::<f64>() / n;
        let variance = present.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
        (mean != 0.0).then(|| variance.sqrt() / mean.abs())
    }
}

impl SweepRunStatus {
    const fn is_done(self) -> bool {
        matches!(self, Self::Succeeded | Self::Failed | Self::Cancelled)
    }
}

/// Per-cell progress and results.
#[derive(Clone, Debug, PartialEq)]
pub struct CellState {
    /// One slot per planned trial.
    pub trials: Vec<SweepRunStatus>,
    /// Headline values of each succeeded trial, in completion order.
    pub trial_values: Vec<HeadlineValues>,
    /// Final statistics once the cell completed.
    pub report: Option<CellReport>,
    /// The latest failure message.
    pub last_error: Option<String>,
}

/// Where the sweep is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Stage {
    /// A run is executing (or about to start).
    Running,
    /// Sleeping until the monotonic deadline before the next run.
    Cooldown {
        /// Monotonic seconds the cooldown ends.
        until: f64,
    },
    /// No more runs will start.
    Finished,
}

/// A finished run.
#[derive(Clone, Debug, PartialEq)]
pub struct RunRecord {
    /// One-based run number in execution order.
    pub number: usize,
    /// The report.
    pub report: RunReport,
    /// Wall seconds from start to finish.
    pub seconds: f64,
}

/// Sweep state.
#[derive(Clone, Debug, PartialEq)]
pub struct SweepState {
    /// The plan.
    pub plan: SweepPlan,
    /// Cells in plan order.
    pub cells: Vec<CellState>,
    /// The run executing now.
    pub current: Option<RunStart>,
    /// Lifecycle stage.
    pub stage: Stage,
    /// A run was cancelled (the sweep stops).
    pub is_cancelled: bool,
    /// Finished runs in completion order.
    pub history: Vec<RunRecord>,
    started: f64,
    finished: Option<f64>,
    run_started: Option<f64>,
}

impl SweepState {
    /// A sweep that starts at monotonic `mono`.
    #[must_use]
    pub fn new(plan: SweepPlan, mono: f64) -> Self {
        let cells = plan
            .cells
            .iter()
            .map(|_| CellState {
                trials: vec![SweepRunStatus::Pending; plan.trials as usize],
                trial_values: Vec::new(),
                report: None,
                last_error: None,
            })
            .collect();
        Self {
            plan,
            cells,
            current: None,
            stage: Stage::Running,
            is_cancelled: false,
            history: Vec::new(),
            started: mono,
            finished: None,
            run_started: None,
        }
    }

    /// Apply one event observed at monotonic `mono`. A new plan replaces the state.
    pub fn apply(&mut self, event: SweepEvent, mono: f64) {
        match event {
            SweepEvent::Plan(plan) => *self = Self::new(plan, mono),
            SweepEvent::CellAdded(cell) => {
                self.cells.push(CellState {
                    trials: vec![SweepRunStatus::Pending; self.plan.trials as usize],
                    trial_values: Vec::new(),
                    report: None,
                    last_error: None,
                });
                self.plan.cells.push(cell);
            }
            SweepEvent::RunStarted(start) => {
                self.stage = Stage::Running;
                if let Some(slot) = self.slot(start.cell, start.trial) {
                    *slot = SweepRunStatus::Running;
                }
                self.current = Some(start);
                self.run_started = Some(mono);
            }
            SweepEvent::RunFinished(report) => {
                let status = match &report.outcome {
                    RunOutcome::Succeeded => SweepRunStatus::Succeeded,
                    RunOutcome::Failed(_) => SweepRunStatus::Failed,
                    RunOutcome::Cancelled => SweepRunStatus::Cancelled,
                };
                if let Some(slot) = self.slot(report.cell, report.trial) {
                    *slot = status;
                }
                if let Some(cell) = self.cells.get_mut(report.cell) {
                    match &report.outcome {
                        RunOutcome::Succeeded => cell.trial_values.push(report.values),
                        RunOutcome::Failed(error) => cell.last_error = Some(error.clone()),
                        RunOutcome::Cancelled => self.is_cancelled = true,
                    }
                }
                let seconds = self
                    .run_started
                    .take()
                    .map_or(0.0, |start| (mono - start).max(0.0));
                self.history.push(RunRecord {
                    number: self.history.len() + 1,
                    report,
                    seconds,
                });
                self.current = None;
            }
            SweepEvent::CellComplete(report) => {
                if let Some(cell) = self.cells.get_mut(report.cell) {
                    if report.is_converged {
                        for slot in &mut cell.trials {
                            if *slot == SweepRunStatus::Pending {
                                *slot = SweepRunStatus::Skipped;
                            }
                        }
                    }
                    cell.report = Some(report);
                }
            }
            SweepEvent::Cooldown(seconds) => {
                self.stage = Stage::Cooldown {
                    until: mono + seconds.max(0.0),
                };
            }
            SweepEvent::Finished => {
                self.stage = Stage::Finished;
                self.current = None;
                self.finished = Some(mono);
            }
        }
    }

    fn slot(&mut self, cell: usize, trial: u32) -> Option<&mut SweepRunStatus> {
        self.cells.get_mut(cell)?.trials.get_mut(trial as usize)
    }

    fn count(&self, status: SweepRunStatus) -> usize {
        self.cells
            .iter()
            .flat_map(|c| &c.trials)
            .filter(|t| **t == status)
            .count()
    }

    /// Runs that ended (any outcome).
    #[must_use]
    pub fn completed_runs(&self) -> usize {
        self.cells
            .iter()
            .flat_map(|c| &c.trials)
            .filter(|t| t.is_done())
            .count()
    }

    /// Runs that succeeded.
    #[must_use]
    pub fn succeeded_runs(&self) -> usize {
        self.count(SweepRunStatus::Succeeded)
    }

    /// Runs that failed.
    #[must_use]
    pub fn failed_runs(&self) -> usize {
        self.count(SweepRunStatus::Failed)
    }

    /// Runs the sweep will execute: the plan minus converged skips. An open
    /// plan's total is an upper bound until it finishes, then what ran.
    #[must_use]
    pub fn total_runs(&self) -> usize {
        if self.plan.is_open() && self.stage == Stage::Finished {
            return self.completed_runs();
        }
        self.plan
            .planned_runs()
            .saturating_sub(self.count(SweepRunStatus::Skipped))
    }

    /// The run total for display: `up to N` while an open plan runs.
    #[must_use]
    pub fn total_label(&self) -> String {
        if self.plan.is_open() && self.stage != Stage::Finished {
            format!("up to {}", self.total_runs())
        } else {
            self.total_runs().to_string()
        }
    }

    /// Completed cells.
    #[must_use]
    pub fn completed_cells(&self) -> usize {
        self.cells.iter().filter(|c| c.report.is_some()).count()
    }

    /// Seconds since the plan arrived (frozen once finished).
    #[must_use]
    pub fn elapsed(&self, mono: f64) -> f64 {
        (self.finished.unwrap_or(mono) - self.started).max(0.0)
    }

    /// Seconds left at the observed per-run pace (cooldowns included).
    #[must_use]
    pub fn eta(&self, mono: f64) -> Option<f64> {
        let done = self.completed_runs();
        if done == 0 || self.stage == Stage::Finished {
            return None;
        }
        let remaining = self.total_runs().saturating_sub(done);
        #[allow(clippy::cast_precision_loss)]
        Some(self.elapsed(mono) / done as f64 * remaining as f64)
    }

    /// A completed cell's `(throughput, headline[latency])` point.
    #[must_use]
    pub fn cell_point(&self, cell: usize, latency: usize) -> Option<(f64, f64)> {
        let stats = &self.cells.get(cell)?.report.as_ref()?.stats;
        Some((
            stats[THROUGHPUT]?.value,
            stats.get(latency).copied()??.value,
        ))
    }

    /// A cell's chart point: its final statistics once complete, else the
    /// provisional mean of its succeeded trials so far.
    #[must_use]
    pub fn display_point(&self, cell: usize, latency: usize) -> Option<(f64, f64)> {
        self.cell_point(cell, latency).or_else(|| {
            let state = self.cells.get(cell)?;
            if state.report.is_some() {
                return None;
            }
            Some((state.provisional(THROUGHPUT)?, state.provisional(latency)?))
        })
    }

    /// Whether each cell's [`Self::display_point`] is on the
    /// throughput-vs-`latency` Pareto frontier (maximize throughput, minimize
    /// latency); cells without a point never are.
    #[must_use]
    pub fn frontier(&self, latency: usize) -> Vec<bool> {
        let points: Vec<Option<(f64, f64)>> = (0..self.cells.len())
            .map(|cell| self.display_point(cell, latency))
            .collect();
        points
            .iter()
            .enumerate()
            .map(|(i, point)| {
                let Some((x, y)) = point else { return false };
                !points.iter().enumerate().any(|(j, other)| {
                    let Some((ox, oy)) = other else { return false };
                    j != i && *ox >= *x && *oy <= *y && (*ox > *x || *oy < *y)
                })
            })
            .collect()
    }

    /// The completed cell with the best value of `headline`, if any.
    #[must_use]
    pub fn best(&self, headline: usize) -> Option<usize> {
        let higher = HEADLINES[headline].is_higher_better;
        self.cells
            .iter()
            .enumerate()
            .filter_map(|(i, c)| Some((i, c.report.as_ref()?.stats[headline]?.value)))
            .filter(|(_, v)| v.is_finite())
            .reduce(|best, next| {
                let is_better = if higher {
                    next.1 > best.1
                } else {
                    next.1 < best.1
                };
                if is_better { next } else { best }
            })
            .map(|(i, _)| i)
    }

    /// Fraction of the sweep done, by runs.
    #[must_use]
    pub fn fraction(&self) -> f64 {
        let total = self.total_runs();
        if total == 0 {
            return 1.0;
        }
        #[allow(clippy::cast_precision_loss)]
        let fraction = self.completed_runs() as f64 / total as f64;
        fraction.clamp(0.0, 1.0)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::tui::sweep::model::{CellPlan, CellStat, SweepOrder};

    pub(crate) fn plan(cells: usize, trials: u32) -> SweepPlan {
        SweepPlan {
            params: vec!["concurrency".into()],
            cells: (0..cells)
                .map(|i| CellPlan {
                    label: format!("concurrency={}", 1 << i),
                    values: vec![(1 << i).to_string()],
                })
                .collect(),
            trials,
            order: SweepOrder::Repeated,
            confidence_level: 0.95,
            max_cells: None,
        }
    }

    pub(crate) fn complete(cell: usize, throughput: f64, ttft: f64) -> SweepEvent {
        let stat = |value| Some(CellStat { value, cv: None });
        SweepEvent::CellComplete(CellReport {
            cell,
            stats: [
                stat(throughput),
                stat(ttft),
                stat(ttft / 10.0),
                stat(ttft * 4.0),
            ],
            is_converged: false,
        })
    }

    fn finish(cell: usize, trial: u32, outcome: RunOutcome) -> SweepEvent {
        SweepEvent::RunFinished(RunReport {
            cell,
            trial,
            outcome,
            values: [Some(1.0); 4],
        })
    }

    #[test]
    fn runs_progress_through_trial_slots() {
        let mut s = SweepState::new(plan(2, 2), 0.0);
        assert_eq!((s.total_runs(), s.completed_runs()), (4, 0));
        s.apply(
            SweepEvent::RunStarted(RunStart {
                cell: 1,
                trial: 0,
                is_realtime_dashboard_mode: false,
            }),
            1.0,
        );
        assert_eq!(s.cells[1].trials[0], SweepRunStatus::Running);
        s.apply(finish(1, 0, RunOutcome::Succeeded), 3.0);
        s.apply(finish(0, 0, RunOutcome::Failed("boom".into())), 5.0);
        assert_eq!((s.succeeded_runs(), s.failed_runs()), (1, 1));
        assert_eq!(s.cells[0].last_error.as_deref(), Some("boom"));
        assert_eq!(
            s.history
                .iter()
                .map(|r| (r.number, r.seconds))
                .collect::<Vec<_>>(),
            vec![(1, 2.0), (2, 0.0)]
        );
        // Two runs in 5s: two more take 5s.
        assert_eq!(s.eta(5.0), Some(5.0));
        assert_eq!(s.fraction(), 0.5);
    }

    #[test]
    fn open_plans_grow_by_proposal_and_settle_when_finished() {
        let mut open = plan(0, 2);
        open.max_cells = Some(5);
        let mut s = SweepState::new(open, 0.0);
        assert_eq!(
            (s.total_runs(), s.total_label()),
            (10, "up to 10".to_owned())
        );
        s.apply(
            SweepEvent::CellAdded(CellPlan {
                label: "concurrency=3".into(),
                values: vec!["3".into()],
            }),
            1.0,
        );
        assert_eq!(s.cells.len(), 1);
        assert_eq!(s.cells[0].trials, vec![SweepRunStatus::Pending; 2]);
        s.apply(finish(0, 0, RunOutcome::Succeeded), 2.0);
        s.apply(finish(0, 1, RunOutcome::Succeeded), 3.0);
        s.apply(SweepEvent::Finished, 4.0);
        assert_eq!((s.total_runs(), s.total_label()), (2, "2".to_owned()));
        assert_eq!(s.fraction(), 1.0);
    }

    #[test]
    fn convergence_skips_remaining_trials() {
        let mut s = SweepState::new(plan(1, 5), 0.0);
        s.apply(finish(0, 0, RunOutcome::Succeeded), 1.0);
        s.apply(finish(0, 1, RunOutcome::Succeeded), 2.0);
        s.apply(
            SweepEvent::CellComplete(CellReport {
                cell: 0,
                stats: [None; 4],
                is_converged: true,
            }),
            2.0,
        );
        assert_eq!(s.total_runs(), 2);
        assert_eq!(s.fraction(), 1.0);
    }

    #[test]
    fn frontier_and_best_follow_metric_direction() {
        let mut s = SweepState::new(plan(4, 1), 0.0);
        s.apply(complete(0, 100.0, 10.0), 1.0);
        s.apply(complete(1, 200.0, 20.0), 1.0);
        s.apply(complete(2, 150.0, 30.0), 1.0); // dominated by cell 1
        assert_eq!(s.frontier(1), vec![true, true, false, false]);
        // An incomplete cell joins at its provisional mean: (1, 1) has the
        // lowest latency and dominates no one, so all of 0, 1, and 3 stay on.
        s.apply(finish(3, 0, RunOutcome::Succeeded), 2.0);
        assert_eq!(s.display_point(3, 1), Some((1.0, 1.0)));
        assert_eq!(s.cell_point(3, 1), None);
        assert_eq!(s.frontier(1), vec![true, true, false, true]);
        assert_eq!(s.best(THROUGHPUT), Some(1));
        assert_eq!(s.best(1), Some(0));
    }

    #[test]
    fn cancel_and_finish_freeze_the_clock() {
        let mut s = SweepState::new(plan(2, 1), 0.0);
        s.apply(finish(0, 0, RunOutcome::Cancelled), 2.0);
        s.apply(SweepEvent::Finished, 4.0);
        assert!(s.is_cancelled);
        assert_eq!(s.elapsed(100.0), 4.0);
        assert_eq!(s.eta(100.0), None);
    }
}
