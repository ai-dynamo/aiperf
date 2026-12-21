// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit access to native accuracy capture and finalization owners.

use aiperf_core::clock::UtcMonotonicAnchor;
use aiperf_core::model::metrics::AccumulatorSummary;
use aiperf_core::model::report::accuracy_output::TaskId;
use std::collections::BTreeSet;
use {
    aiperf_results::accuracy::AccuracyEvaluation, aiperf_results::accuracy::AccuracyEvaluator,
    aiperf_results::accuracy::EvaluatorLoadResult,
};

/// Captures transferred from the actual record processor without exposing their internals.
pub struct CapturedResponses(Vec<super::CapturedResponse>);

impl super::AccuracyRecordProcessor {
    /// Transfer the actual terminal captures with the original completion checks.
    pub fn take_captures_for_probe(&self) -> anyhow::Result<CapturedResponses> {
        self.take_captures().map(CapturedResponses)
    }
}

impl super::AccuracyDataset {
    /// Read the full dataset's resolved task universe.
    pub fn task_universe_for_probe(&self) -> BTreeSet<TaskId> {
        self.task_universe()
    }
}

/// Explicit finalization inputs; no fixture policy is selected by this owner.
pub struct FinalizeContext<'a> {
    /// Proven run origin, when available.
    pub run_origin_anchor: Option<&'a UtcMonotonicAnchor>,
    /// Whether the caller's partition contract permits an empty result.
    pub allows_empty_partition: bool,
}

/// Invoke the production grader with the caller's complete finalization inputs.
pub async fn grade_captures_for_probe(
    captures: CapturedResponses,
    evaluator: &mut dyn AccuracyEvaluator,
    loaded: &EvaluatorLoadResult,
    native_summary: &AccumulatorSummary,
    verbose: bool,
    task_universe: &BTreeSet<TaskId>,
    context: FinalizeContext<'_>,
) -> anyhow::Result<AccuracyEvaluation> {
    super::grade_accuracy_captures(
        captures.0,
        evaluator,
        loaded,
        native_summary,
        verbose,
        task_universe,
        super::AccuracyFinalizeContext {
            run_origin_anchor: context.run_origin_anchor,
            allows_empty_partition: context.allows_empty_partition,
        },
    )
    .await
}
