// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reviewed native snapshots of the sweep page across deterministic scenarios.
//!
//! The oracle has no sweep dashboard (it rejects `--ui dashboard` for sweeps),
//! so these snapshots are reviewed and blessed rather than captured from it:
//! `AIPERF_TUI_BLESS=1` rewrites them, and `AIPERF_TUI_SVG_DIR=<dir>` also
//! writes each frame as an SVG for visual review. Every cell's colors and
//! modifiers and all non-trailing-whitespace glyphs are compared; trailing row
//! whitespace is canonicalized.

use crate::tui_integration::snapshot;

use aiperf::tui::keymap::Key;
use aiperf::tui::shell::Shell;
use aiperf::tui::sweep::model::{
    CellPlan, CellReport, CellStat, HeadlineValues, RunOutcome, RunReport, RunStart, SweepEvent,
    SweepOrder, SweepPlan,
};

const TITLE: &str = "NVIDIA AIPerf";

/// A synthetic serving curve: throughput saturates, latency grows with load.
fn values(concurrency: f64, trial: u32, cell: usize) -> HeadlineValues {
    #[allow(clippy::cast_precision_loss)]
    let noise = 1.0 + 0.03 * ((cell * 7 + trial as usize * 3) as f64).sin();
    let throughput = 2600.0 * concurrency / (concurrency + 14.0) * noise;
    let ttft = (22.0 + 2.1 * concurrency) * noise;
    let itl = (4.8 + 0.09 * concurrency) * noise;
    [
        Some(throughput),
        Some(ttft),
        Some(itl),
        Some(ttft + 100.0 * itl),
    ]
}

fn plan(concurrencies: &[u32], trials: u32) -> SweepPlan {
    SweepPlan {
        params: vec!["concurrency".to_owned()],
        cells: concurrencies
            .iter()
            .map(|c| CellPlan {
                label: format!("concurrency={c}"),
                values: vec![c.to_string()],
            })
            .collect(),
        trials,
        order: SweepOrder::Repeated,
        confidence_level: 0.95,
        max_cells: None,
    }
}

/// Drives a shell through a sweep at a fixed monotonic pace.
struct Driver {
    shell: Shell,
    plan: SweepPlan,
    concurrencies: Vec<f64>,
    mono: f64,
    trial_values: Vec<Vec<HeadlineValues>>,
}

impl Driver {
    fn new(concurrencies: &[u32], trials: u32) -> Self {
        let plan = plan(concurrencies, trials);
        let mut shell = Shell::new(TITLE);
        shell.on_sweep_event(SweepEvent::Plan(plan.clone()), 0.0);
        Self {
            shell,
            concurrencies: concurrencies.iter().map(|c| f64::from(*c)).collect(),
            trial_values: vec![Vec::new(); plan.cells.len()],
            plan,
            mono: 0.0,
        }
    }

    fn start(&mut self, cell: usize, trial: u32) {
        self.mono += 1.0;
        self.shell.on_sweep_event(
            SweepEvent::RunStarted(RunStart {
                cell,
                trial,
                is_realtime_dashboard_mode: false,
            }),
            self.mono,
        );
    }

    fn finish(&mut self, cell: usize, trial: u32, outcome: RunOutcome) {
        self.mono += 41.0;
        let values = if outcome == RunOutcome::Succeeded {
            let v = values(self.concurrencies[cell], trial, cell);
            self.trial_values[cell].push(v);
            v
        } else {
            [None; 4]
        };
        self.shell.on_sweep_event(
            SweepEvent::RunFinished(RunReport {
                cell,
                trial,
                outcome,
                values,
            }),
            self.mono,
        );
    }

    /// Report a cell from its succeeded trials (mean and CV like the host).
    fn complete(&mut self, cell: usize, is_converged: bool) {
        let trials = &self.trial_values[cell];
        let stats = std::array::from_fn(|h| {
            let xs: Vec<f64> = trials.iter().filter_map(|v| v[h]).collect();
            if xs.is_empty() {
                return None;
            }
            #[allow(clippy::cast_precision_loss)]
            let n = xs.len() as f64;
            let mean = xs.iter().sum::<f64>() / n;
            let cv = (xs.len() > 1).then(|| {
                let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
                var.sqrt() / mean
            });
            Some(CellStat { value: mean, cv })
        });
        self.shell.on_sweep_event(
            SweepEvent::CellComplete(CellReport {
                cell,
                stats,
                is_converged,
            }),
            self.mono,
        );
    }

    /// Run every trial of `cells` in repeated order (trials outer).
    fn run_all(&mut self, cells: std::ops::Range<usize>) {
        for trial in 0..self.plan.trials {
            for cell in cells.clone() {
                self.start(cell, trial);
                self.finish(cell, trial, RunOutcome::Succeeded);
                if trial + 1 == self.plan.trials {
                    self.complete(cell, false);
                }
            }
        }
    }
}

const SWEEP: [u32; 8] = [1, 2, 4, 8, 16, 32, 64, 128];

#[test]
fn sweep_running_mid_trial() {
    let mut d = Driver::new(&SWEEP, 3);
    // Trials 1 and 2 of every cell are done; trial 3 reached cell 5.
    for trial in 0..2 {
        for cell in 0..SWEEP.len() {
            d.start(cell, trial);
            d.finish(cell, trial, RunOutcome::Succeeded);
        }
    }
    for cell in 0..5 {
        d.start(cell, 2);
        d.finish(cell, 2, RunOutcome::Succeeded);
        d.complete(cell, false);
    }
    d.start(5, 2);
    let mono = d.mono + 12.0;
    snapshot::check(
        "sweep_snapshots",
        "sweep_running_240x100",
        &mut d.shell,
        (240, 100),
        mono,
    );
    snapshot::check(
        "sweep_snapshots",
        "sweep_running_200x50",
        &mut d.shell,
        (200, 50),
        mono,
    );
}

#[test]
fn sweep_complete_with_failure_and_convergence() {
    let mut d = Driver::new(&SWEEP, 3);
    d.run_all(0..6);
    // Cell 7 converged after two trials; cell 8 failed every trial.
    for trial in 0..2 {
        d.start(6, trial);
        d.finish(6, trial, RunOutcome::Succeeded);
    }
    d.complete(6, true);
    for trial in 0..3 {
        d.start(7, trial);
        d.finish(7, trial, RunOutcome::Failed("connection refused".into()));
    }
    d.complete(7, false);
    d.shell.on_sweep_event(SweepEvent::Finished, d.mono);
    let mono = d.mono + 30.0;
    snapshot::check(
        "sweep_snapshots",
        "sweep_complete_240x100",
        &mut d.shell,
        (240, 100),
        mono,
    );
    // `y` moves the chart (and frontier) to ITL p99.
    d.shell.on_key(Key::Char('y'), mono);
    snapshot::check(
        "sweep_snapshots",
        "sweep_complete_itl_200x50",
        &mut d.shell,
        (200, 50),
        mono,
    );
}

#[test]
fn multi_run_confidence_trials() {
    let mut d = Driver::new(&[32], 5);
    for trial in 0..3 {
        d.start(0, trial);
        d.finish(0, trial, RunOutcome::Succeeded);
    }
    d.shell.on_sweep_event(SweepEvent::Cooldown(10.0), d.mono);
    snapshot::check(
        "sweep_snapshots",
        "multirun_cooldown_200x50",
        &mut d.shell,
        (200, 50),
        d.mono + 3.5,
    );
}

#[test]
fn cancelled_sweep_and_run_page_switch() {
    let mut d = Driver::new(&SWEEP[..4], 1);
    d.run_all(0..2);
    d.start(2, 0);
    d.finish(2, 0, RunOutcome::Cancelled);
    d.shell.on_sweep_event(SweepEvent::Finished, d.mono);
    snapshot::check(
        "sweep_snapshots",
        "sweep_cancelled_160x45",
        &mut d.shell,
        (160, 45),
        d.mono,
    );
    // `tab` shows the run page titled with its sweep position.
    d.shell.on_key(Key::Tab, d.mono);
    snapshot::check(
        "sweep_snapshots",
        "run_page_in_sweep_200x50",
        &mut d.shell,
        (200, 50),
        d.mono,
    );
}

#[test]
fn empty_sweep_before_the_first_run() {
    let mut d = Driver::new(&SWEEP, 1);
    d.start(0, 0);
    snapshot::check(
        "sweep_snapshots",
        "sweep_first_run_200x50",
        &mut d.shell,
        (200, 50),
        d.mono + 0.4,
    );
}

#[test]
fn adaptive_search_grows_its_plan_per_proposal() {
    let mut open = plan(&[], 2);
    open.max_cells = Some(6);
    let mut shell = Shell::new(TITLE);
    shell.on_sweep_event(SweepEvent::Plan(open), 0.0);
    let proposals = [5u32, 37, 21];
    let mut mono = 0.0;
    for (cell, concurrency) in proposals.iter().enumerate() {
        shell.on_sweep_event(
            SweepEvent::CellAdded(CellPlan {
                label: format!("concurrency={concurrency}"),
                values: vec![concurrency.to_string()],
            }),
            mono,
        );
        let trials = if cell + 1 == proposals.len() { 1 } else { 2 };
        let mut values_seen = Vec::new();
        for trial in 0..trials {
            mono += 1.0;
            shell.on_sweep_event(
                SweepEvent::RunStarted(RunStart {
                    cell,
                    trial,
                    is_realtime_dashboard_mode: false,
                }),
                mono,
            );
            mono += 30.0;
            let v = values(f64::from(*concurrency), trial, cell);
            values_seen.push(v);
            shell.on_sweep_event(
                SweepEvent::RunFinished(RunReport {
                    cell,
                    trial,
                    outcome: RunOutcome::Succeeded,
                    values: v,
                }),
                mono,
            );
        }
        if trials == 2 {
            let stats = std::array::from_fn(|h| {
                let xs: Vec<f64> = values_seen.iter().filter_map(|v| v[h]).collect();
                #[allow(clippy::cast_precision_loss)]
                let mean = xs.iter().sum::<f64>() / xs.len() as f64;
                Some(CellStat {
                    value: mean,
                    cv: Some(0.01),
                })
            });
            shell.on_sweep_event(
                SweepEvent::CellComplete(CellReport {
                    cell,
                    stats,
                    is_converged: false,
                }),
                mono,
            );
        }
    }
    shell.on_sweep_event(
        SweepEvent::RunStarted(RunStart {
            cell: 2,
            trial: 1,
            is_realtime_dashboard_mode: false,
        }),
        mono,
    );
    snapshot::check(
        "sweep_snapshots",
        "adaptive_search_open_plan_200x50",
        &mut shell,
        (200, 50),
        mono + 5.0,
    );
}
