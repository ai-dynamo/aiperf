// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Recorded-task classification and content-free failure artifact projection.

use std::collections::BTreeMap;

use crate::graph::errors::TraceFailureCause;
use aiperf_core::model::graph::driver::{ReplayTaskIdentity, ReplayTraceMetadata};

use super::{ReplayTaskClassification, ReplayTraceSupplement, TraceTerminalReason};

/// Task facts established by corpus admission, independent of selected instances.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayTaskFacts {
    /// Stable source task identity, never inferred from a runtime trace identifier.
    pub identity: ReplayTaskIdentity,
    /// Model-call count required by an exhausted recorded trajectory.
    pub expected_call_count: u64,
    /// Whether the source recording itself has a verified terminal stop.
    pub recorded_stop_verified: bool,
}

impl ReplayTaskFacts {
    /// Retain the classification inputs from an admitted recording.
    pub fn from_metadata(metadata: &ReplayTraceMetadata) -> Self {
        Self {
            identity: metadata.identity.clone(),
            expected_call_count: metadata.expected_llm_node_count,
            recorded_stop_verified: recorded_stop_is_verified(metadata),
        }
    }
}

/// A source recording without a verified stop cannot become a successful task.
pub fn recorded_stop_is_verified(metadata: &ReplayTraceMetadata) -> bool {
    metadata
        .comparability_annotations
        .get("recorded_stop_unverified")
        != Some(&serde_json::Value::Bool(true))
}

/// Final task outcome after all selected trials have been considered.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayTaskOutcome {
    /// Successful trials take precedence over partial and failed retries.
    pub classification: ReplayTaskClassification,
    /// Call count of a verified success, or the largest observed trial.
    pub successful_call_count: u64,
    /// Terminal reason of the selected successful or largest trial.
    pub terminal_reason: TraceTerminalReason,
    /// First bounded causal failure in stable trace order, when present.
    pub failure_cause: Option<TraceFailureCause>,
}

/// Classify one admitted task, including tasks with no selected terminal trial.
pub fn classify_replay_task(
    task: &ReplayTaskFacts,
    terminals: &[&ReplayTraceSupplement],
) -> ReplayTaskOutcome {
    let mut terminals = terminals.to_vec();
    terminals.sort_by(|left, right| {
        (&left.trace_id, &left.trajectory_id, left.worker_id).cmp(&(
            &right.trace_id,
            &right.trajectory_id,
            right.worker_id,
        ))
    });
    let successful = terminals.iter().copied().find(|trace| {
        task.recorded_stop_verified
            && trace.terminal_reason.verifies_success(
                trace.completed,
                trace.calls.len() as u64,
                task.expected_call_count,
            )
    });
    let selected = successful.or_else(|| {
        terminals
            .iter()
            .copied()
            .max_by_key(|trace| trace.calls.len())
    });
    ReplayTaskOutcome {
        classification: if successful.is_some() {
            ReplayTaskClassification::Successful
        } else if terminals.iter().any(|trace| trace.completed) {
            ReplayTaskClassification::Partial
        } else {
            ReplayTaskClassification::Failed
        },
        successful_call_count: selected.map_or(0, |trace| trace.calls.len() as u64),
        terminal_reason: selected
            .map_or_else(TraceTerminalReason::default, |trace| trace.terminal_reason),
        failure_cause: terminals.iter().find_map(|trace| trace.failure_cause),
    }
}

/// Render the local and controller failure TSV with stable typed task ordering.
pub fn render_replay_failures(tasks: &BTreeMap<ReplayTaskIdentity, ReplayTaskOutcome>) -> String {
    let rows = tasks
        .iter()
        .filter(|(_, outcome)| outcome.classification != ReplayTaskClassification::Successful)
        .map(|(task, outcome)| {
            format!(
                "{}\t{}\t{:?}\t{}",
                tsv_cell(&task.adapter),
                tsv_cell(&task.task_id),
                outcome.classification,
                outcome
                    .failure_cause
                    .map(|cause| cause.to_string())
                    .unwrap_or_default(),
            )
        })
        .collect::<Vec<_>>();
    format!(
        "adapter\ttask_id\tclassification\tcause\n{}",
        rows.join("\n")
    )
}

fn tsv_cell(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('\t', "\\t")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::supplement::TraceTerminalSupplement;

    fn task() -> ReplayTaskFacts {
        ReplayTaskFacts {
            identity: ReplayTaskIdentity {
                adapter: "recorded".into(),
                family: "fixture".into(),
                task_id: "task".into(),
                primary_role: None,
            },
            expected_call_count: 0,
            recorded_stop_verified: true,
        }
    }

    fn terminal(id: &str, completed: bool, reason: TraceTerminalReason) -> ReplayTraceSupplement {
        let mut trace = TraceTerminalSupplement::new(
            "run".into(),
            "trajectory".into(),
            id.into(),
            0,
            "recorded_replay",
        );
        trace.completed = completed;
        ReplayTraceSupplement::from_graph_terminal(&trace, reason)
    }

    #[test]
    fn replay_terminal_projection_preserves_the_original_typed_cause() {
        let mut trace = TraceTerminalSupplement::new(
            "run".into(),
            "trajectory".into(),
            "trace".into(),
            0,
            "recorded_replay",
        );
        trace.failure_cause = Some(TraceFailureCause::ToolEnvironmentExec);
        let projected =
            ReplayTraceSupplement::from_graph_terminal(&trace, TraceTerminalReason::Exhausted);
        assert_eq!(projected.failure_cause, trace.failure_cause);
    }

    #[test]
    fn replay_task_classification_requires_both_recorded_and_live_completion() {
        let successful = terminal("success", true, TraceTerminalReason::Exhausted);
        let unverified = terminal(
            "unverified",
            true,
            TraceTerminalReason::UnverifiedNodeCompletion,
        );
        let failed = terminal("failure", false, TraceTerminalReason::Exhausted);
        assert_eq!(
            classify_replay_task(&task(), &[&successful]).classification,
            ReplayTaskClassification::Successful
        );
        assert_eq!(
            classify_replay_task(&task(), &[&unverified]).classification,
            ReplayTaskClassification::Partial
        );
        assert_eq!(
            classify_replay_task(&task(), &[&failed]).classification,
            ReplayTaskClassification::Failed
        );
        assert_eq!(
            classify_replay_task(&task(), &[]).classification,
            ReplayTaskClassification::Failed
        );
        let mut task = task();
        task.recorded_stop_verified = false;
        assert_eq!(
            classify_replay_task(&task, &[&successful]).classification,
            ReplayTaskClassification::Partial
        );
    }

    #[test]
    fn replay_task_call_counts_distinguish_exhaustion_from_submission() {
        for (reason, count, classification) in [
            (
                TraceTerminalReason::Exhausted,
                1,
                ReplayTaskClassification::Partial,
            ),
            (
                TraceTerminalReason::Exhausted,
                2,
                ReplayTaskClassification::Successful,
            ),
            (
                TraceTerminalReason::Exhausted,
                3,
                ReplayTaskClassification::Partial,
            ),
            (
                TraceTerminalReason::Submitted,
                1,
                ReplayTaskClassification::Successful,
            ),
            (
                TraceTerminalReason::Submitted,
                3,
                ReplayTaskClassification::Partial,
            ),
        ] {
            let mut task = task();
            task.expected_call_count = 2;
            let mut trace = terminal("attempt", true, reason);
            trace.calls = (0..count)
                .map(|index| {
                    crate::graph::supplement::TraceCallMeasurement::completed("attempt", index)
                })
                .collect();
            let outcome = classify_replay_task(&task, &[&trace]);
            assert_eq!(
                outcome.classification, classification,
                "{reason:?}: {count}"
            );
            assert_eq!(outcome.successful_call_count, count as u64);
        }
    }

    #[test]
    fn replay_task_successful_retry_wins_without_losing_original_cause() {
        let mut failure = terminal("attempt-a", false, TraceTerminalReason::Exhausted);
        failure.failure_cause = Some(TraceFailureCause::ToolEnvironmentExec);
        let success = terminal("attempt-b", true, TraceTerminalReason::Submitted);
        let outcome = classify_replay_task(&task(), &[&success, &failure]);
        assert_eq!(outcome.classification, ReplayTaskClassification::Successful);
        assert_eq!(
            outcome.failure_cause,
            Some(TraceFailureCause::ToolEnvironmentExec)
        );
        assert_eq!(
            render_replay_failures(&BTreeMap::from([(task().identity, outcome)])),
            "adapter\ttask_id\tclassification\tcause\n"
        );
    }

    #[test]
    fn replay_failure_tsv_preserves_escaped_identity_and_bounded_cause() {
        let mut failure = terminal("attempt", false, TraceTerminalReason::Exhausted);
        failure.failure_cause = Some(TraceFailureCause::ToolEnvironmentStart);
        let mut task = task();
        task.identity.adapter = "a\\\t".into();
        task.identity.task_id = "b\n\r".into();
        let outcome = classify_replay_task(&task, &[&failure]);
        assert_eq!(
            render_replay_failures(&BTreeMap::from([(task.identity, outcome)])),
            "adapter\ttask_id\tclassification\tcause\na\\\\\\t\tb\\n\\r\tFailed\ttool_environment_start"
        );
    }
}
