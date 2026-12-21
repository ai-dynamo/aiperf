// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Keyed projection updates.
//!
//! A diff names the exact base cursor it applies to and carries bounded keyed
//! replacement/removal operations. It never carries semantic increments such
//! as "one trial completed": the client applies rows, not interpretation, so a
//! dropped or replayed frame can never double-count.

use serde::{Deserialize, Serialize};

use crate::live_view::bounds::MAX_DIFF_OPS;
use crate::live_view::cursor::UpstreamCoverage;
use crate::live_view::error::LiveViewError;
use crate::live_view::sweep::{CellRow, PlannerVerdict, SweepMeta, SweepRunRow, SweepSpec};
use crate::live_view::view::{
    GpuRow, MetricRow, MetricsCoverage, PhaseRow, RecordsRow, RunMeta, Series, WorkerRow,
};

/// One keyed operation in a projection diff.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum DiffOp {
    /// Replace the run-level facts.
    ReplaceRun {
        /// The new run facts.
        row: Box<RunMeta>,
    },
    /// Replace the record-processing row.
    ReplaceRecords {
        /// The new records row.
        row: Box<RecordsRow>,
    },
    /// Insert or replace one phase row.
    ReplacePhase {
        /// Decimal phase index.
        key: String,
        /// The row.
        row: Box<PhaseRow>,
    },
    /// Remove one phase row.
    RemovePhase {
        /// Decimal phase index.
        key: String,
    },
    /// Insert or replace one metric row.
    ReplaceMetric {
        /// Scope-qualified metric key.
        key: String,
        /// The row.
        row: Box<MetricRow>,
    },
    /// Remove one metric row.
    RemoveMetric {
        /// Scope-qualified metric key.
        key: String,
    },
    /// Replace one metric's bounded series.
    ReplaceSeries {
        /// Catalog tag.
        tag: String,
        /// The series.
        series: Box<Series>,
    },
    /// Insert or replace one worker row.
    ReplaceWorker {
        /// Worker id.
        key: String,
        /// The row.
        row: Box<WorkerRow>,
    },
    /// Remove one worker row.
    RemoveWorker {
        /// Worker id.
        key: String,
    },
    /// Insert or replace one GPU row.
    ReplaceGpu {
        /// `endpoint#index` key.
        key: String,
        /// The row.
        row: Box<GpuRow>,
    },
    /// Remove one GPU row.
    RemoveGpu {
        /// `endpoint#index` key.
        key: String,
    },
    /// Replace the upstream coverage report.
    ReplaceCoverage {
        /// The coverage.
        coverage: Box<UpstreamCoverage>,
    },
    /// Replace the metrics-coverage report of the latest metrics observation.
    ReplaceMetricsCoverage {
        /// The coverage.
        coverage: Box<MetricsCoverage>,
    },
    /// Replace the count of GPUs the producer reported but could not carry.
    ReplaceOmittedGpus {
        /// The omitted-GPU count.
        omitted_gpus: u32,
    },
    /// Insert or replace one sweep cell row.
    ReplaceSweepCell {
        /// Decimal plan index.
        key: String,
        /// The row.
        row: Box<CellRow>,
    },
    /// Remove one sweep cell row.
    RemoveSweepCell {
        /// Decimal plan index.
        key: String,
    },
    /// Insert or replace one sweep trial row.
    ReplaceSweepRun {
        /// Child identity.
        key: String,
        /// The row.
        row: Box<SweepRunRow>,
    },
    /// Remove one sweep trial row.
    RemoveSweepRun {
        /// Child identity.
        key: String,
    },
    /// Replace the sweep's plan-level facts.
    ReplaceSweepPlan {
        /// Swept parameter names, in plan order.
        params: Vec<String>,
        /// Trial ordering the plan declares.
        order: Option<String>,
        /// Trials per cell the plan declares.
        trials_per_cell: Option<u32>,
        /// Whether the controller declared the sweep finished.
        finished: bool,
    },
    /// Replace the sweep's identity and lifecycle facts.
    ReplaceSweepMeta {
        /// The facts.
        meta: Box<SweepMeta>,
    },
    /// Replace the sweep's declared spec facts.
    ReplaceSweepSpec {
        /// The facts.
        spec: Box<SweepSpec>,
    },
    /// Replace the planner's verdict.
    ReplaceSweepVerdict {
        /// The verdict.
        verdict: Box<PlannerVerdict>,
    },
}

impl DiffOp {
    /// The bounded-update key this operation addresses, for diagnostics.
    #[must_use]
    pub fn key(&self) -> &str {
        match self {
            Self::ReplaceRun { .. } => "run",
            Self::ReplaceRecords { .. } => "records",
            Self::ReplacePhase { key, .. }
            | Self::RemovePhase { key }
            | Self::ReplaceMetric { key, .. }
            | Self::RemoveMetric { key }
            | Self::ReplaceWorker { key, .. }
            | Self::RemoveWorker { key }
            | Self::ReplaceGpu { key, .. }
            | Self::RemoveGpu { key } => key,
            Self::ReplaceSeries { tag, .. } => tag,
            Self::ReplaceCoverage { .. } => "coverage",
            Self::ReplaceMetricsCoverage { .. } => "metrics_coverage",
            Self::ReplaceOmittedGpus { .. } => "omitted_gpus",
            Self::ReplaceSweepCell { key, .. }
            | Self::RemoveSweepCell { key }
            | Self::ReplaceSweepRun { key, .. }
            | Self::RemoveSweepRun { key } => key,
            Self::ReplaceSweepPlan { .. } => "sweep_plan",
            Self::ReplaceSweepMeta { .. } => "sweep_meta",
            Self::ReplaceSweepSpec { .. } => "sweep_spec",
            Self::ReplaceSweepVerdict { .. } => "sweep_verdict",
        }
    }
}

/// One bounded batch of keyed operations.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiffBatch {
    /// Operations, applied in order.
    pub ops: Vec<DiffOp>,
}

impl DiffBatch {
    /// Validates the batch against the contract's operation bound.
    ///
    /// # Errors
    ///
    /// [`LiveViewError::BoundExceeded`] when the batch carries more operations
    /// than [`crate::live_view::bounds::MAX_DIFF_OPS`].
    pub fn validate(&self) -> Result<(), LiveViewError> {
        if self.ops.len() > MAX_DIFF_OPS {
            return Err(LiveViewError::BoundExceeded { bound: "diff ops" });
        }
        Ok(())
    }
}
