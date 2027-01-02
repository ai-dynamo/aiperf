// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host-supplied sweep inputs: the plan known up front and per-run/per-cell
//! reports as they complete. Hosts compute every number; the page only lays
//! them out.

/// A headline metric the sweep page compares across cells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Headline {
    /// Metric tag (`time_to_first_token`).
    pub tag: &'static str,
    /// Statistic (`p99`).
    pub stat: &'static str,
    /// Short column header (`TTFT p99`).
    pub header: &'static str,
    /// Unit (`ms`).
    pub unit: &'static str,
    /// Whether a larger value is better.
    pub is_higher_better: bool,
}

/// The sweep table's headline columns, in the oracle `HEADLINE_METRICS` order.
pub const HEADLINES: [Headline; 4] = [
    Headline {
        tag: "output_token_throughput",
        stat: "avg",
        header: "Throughput",
        unit: "tokens/sec",
        is_higher_better: true,
    },
    Headline {
        tag: "time_to_first_token",
        stat: "p99",
        header: "TTFT p99",
        unit: "ms",
        is_higher_better: false,
    },
    Headline {
        tag: "inter_token_latency",
        stat: "p99",
        header: "ITL p99",
        unit: "ms",
        is_higher_better: false,
    },
    Headline {
        tag: "request_latency",
        stat: "p95",
        header: "Latency p95",
        unit: "ms",
        is_higher_better: false,
    },
];

/// Index of the throughput headline (the chart's x axis).
pub const THROUGHPUT: usize = 0;

/// One value per [`HEADLINES`] entry.
pub type HeadlineValues = [Option<f64>; 4];

/// Trial ordering across cells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SweepOrder {
    /// Every cell once per trial (trials outer).
    Repeated,
    /// All trials of a cell before the next (cells outer).
    Independent,
}

/// One sweep cell (variation) in plan order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CellPlan {
    /// Display label (`concurrency=8`).
    pub label: String,
    /// Parameter values aligned with [`SweepPlan::params`].
    pub values: Vec<String>,
}

/// Everything known before the first run.
#[derive(Clone, Debug, PartialEq)]
pub struct SweepPlan {
    /// Swept parameter names (table columns).
    pub params: Vec<String>,
    /// Cells in plan order.
    pub cells: Vec<CellPlan>,
    /// Trials per cell (the ceiling when convergence may stop early).
    pub trials: u32,
    /// Trial ordering.
    pub order: SweepOrder,
    /// Confidence level for multi-trial statistics (`0.95`).
    pub confidence_level: f64,
    /// An open plan (adaptive search) starts with no cells and adds each
    /// proposal as a cell, up to this many; `None` for a fixed plan.
    pub max_cells: Option<usize>,
}

impl SweepPlan {
    /// Whether cells arrive as they are proposed.
    #[must_use]
    pub const fn is_open(&self) -> bool {
        self.max_cells.is_some()
    }

    /// Planned run count before any early stop (an upper bound for open plans).
    #[must_use]
    pub fn planned_runs(&self) -> usize {
        self.max_cells.unwrap_or(0).max(self.cells.len()) * self.trials as usize
    }
}

/// A run is starting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunStart {
    /// Cell index into [`SweepPlan::cells`].
    pub cell: usize,
    /// Zero-based trial.
    pub trial: u32,
    /// Whether this run starts in the oracle's preconfigured realtime-dashboard mode.
    pub is_realtime_dashboard_mode: bool,
}

/// How a run ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RunOutcome {
    /// Completed with a summary.
    Succeeded,
    /// Failed with an error.
    Failed(String),
    /// Cancelled by the user.
    Cancelled,
}

/// A run finished.
#[derive(Clone, Debug, PartialEq)]
pub struct RunReport {
    /// Cell index.
    pub cell: usize,
    /// Zero-based trial.
    pub trial: u32,
    /// Outcome.
    pub outcome: RunOutcome,
    /// The run's own headline values (absent when it failed).
    pub values: HeadlineValues,
}

/// A headline statistic across a cell's trials.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellStat {
    /// The single run's value, or the mean across trials.
    pub value: f64,
    /// Coefficient of variation across trials (multi-trial cells).
    pub cv: Option<f64>,
}

/// A cell's trials are all done (or it converged early).
#[derive(Clone, Debug, PartialEq)]
pub struct CellReport {
    /// Cell index.
    pub cell: usize,
    /// One statistic per [`HEADLINES`] entry.
    pub stats: [Option<CellStat>; 4],
    /// Stopped before its trial ceiling because its metric converged.
    pub is_converged: bool,
}

/// A sweep lifecycle event, applied in order.
#[derive(Clone, Debug, PartialEq)]
pub enum SweepEvent {
    /// The plan; starts the sweep page.
    Plan(SweepPlan),
    /// An open plan's next proposal, appended as a cell.
    CellAdded(CellPlan),
    /// A run is starting (the run page resets for it).
    RunStarted(RunStart),
    /// A run finished.
    RunFinished(RunReport),
    /// A cell completed.
    CellComplete(CellReport),
    /// Waiting this many seconds before the next run.
    Cooldown(f64),
    /// No more runs will start.
    Finished,
}
