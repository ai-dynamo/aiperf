// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Distributed execution classification for scheduled and graph runs.

use aiperf_core::config::model::workload_kind::is_graph_dataset;
#[cfg(test)]
use aiperf_core::config::model::workload_kind::is_graph_format;

/// Whether the run targets a graph program (`dag_jsonl`, recorded traces such as
/// `weka_trace`/`tracelab`, or another registered graph format), as opposed to a
/// scheduled synthetic/linear dataset. Graph programs partition cleanly by whole
/// trace, so they take the concatenation merge and bypass scheduled request-budget
/// guards.
#[cfg(test)]
pub(crate) fn is_graph_dataset_envelope(envelope: &serde_json::Value) -> bool {
    envelope
        .pointer("/run/cfg/datasets")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|datasets| datasets.iter().any(is_graph_dataset_value))
}

/// Whether one dataset value selects whole-trace graph distributed execution.
#[cfg(test)]
pub(crate) fn is_graph_dataset_value(dataset: &serde_json::Value) -> bool {
    is_graph_format(dataset.get("format").and_then(serde_json::Value::as_str))
}

/// The distributed execution path selected by the dataset format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DistributedRunKind {
    /// Synthetic/linear scheduled runs: request-bounded phases, pre-tiled global
    /// dispatch ordinals, byte-exact global-order merge.
    Scheduled,
    /// Graph programs: trace-partitioned, concatenation-merged.
    Graph,
    /// Legacy WEKA `agentic_replay` (a `weka_trace` dataset on the default
    /// engine): controller-driven node credits only, merged in the controller's
    /// pre-tiled global dispatch order. Never a whole-trace graph run.
    AgenticReplay,
}

impl DistributedRunKind {
    /// Classify the canonical run without probing a serialized controller
    /// envelope.
    pub fn detect_run(run: &aiperf_core::config::model::BenchmarkRun) -> Self {
        let graph = run
            .cfg
            .datasets
            .as_ref()
            .into_iter()
            .flatten()
            .any(is_graph_dataset);
        if !graph {
            return Self::Scheduled;
        }
        // An invalid engine selector is refused at admission with its own
        // message; classification only needs to never call it a graph run.
        match aiperf_core::config::model::workload_kind::selects_trajectory_replay_engine(&run.cfg)
        {
            Ok(false) => Self::Graph,
            Ok(true) | Err(_) => Self::AgenticReplay,
        }
    }

    #[cfg(test)]
    /// Test-only classifier for JSON fixture envelopes. Production only
    /// accepts [`Self::detect_run`].
    pub fn detect(envelope: &serde_json::Value) -> Self {
        if is_graph_dataset_envelope(envelope) {
            Self::Graph
        } else {
            Self::Scheduled
        }
    }

    /// The `workload` label for the terminal envelope.
    pub fn workload_label(&self) -> &'static str {
        match self {
            Self::Scheduled => "scheduled",
            Self::Graph => "graph",
            Self::AgenticReplay => "agentic_replay",
        }
    }

    /// Whether the controller must reject a retain-path multi-turn run for this kind.
    ///
    /// A scheduled multi-turn conversation dispatches a variable number of turns, so
    /// its per-turn dispatch ordinal diverges from the sampler's per-conversation
    /// draw index that the retain (global-order) merge orders by — merging those in
    /// global dispatch order would silently reorder / re-sample the report, so the
    /// controller fails loud unless every worker group shipped a folded store (exact-fold).
    /// A graph run partitions by whole trace and concatenation-merges regardless of
    /// turn count, so it is exempt.
    pub(crate) fn enforces_multiturn_retain_backstop(&self) -> bool {
        matches!(self, Self::Scheduled)
    }

    /// Whether the controller slices the per-worker-group SESSION (conversation) budget for
    /// this kind.
    ///
    /// A scheduled multi-turn run tiles its `sessions` budget across worker groups — worker group `k`
    /// owns `owned_positions(total, k, C)` conversations, aligned with that worker group's
    /// fixed owned-corpus conversation giver. A graph run gets the whole `sessions`
    /// budget WHOLE and partitions the trace at runtime (`PartitionedGraphTraceSource`
    /// over the session space), so slicing the budget here would double-partition.
    pub(crate) fn slices_session_budget(&self) -> bool {
        matches!(self, Self::Scheduled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn detects_graph_and_scheduled_kinds() {
        let graph = json!({"run": {"cfg": {"datasets": [
            {"sampling": "sequential", "options": {}, "type": "file", "format": "dag_jsonl", "path": "/t.jsonl"}
        ]}}});
        let recorded_agent = json!({"run": {"cfg": {"datasets": [
            {"sampling": "sequential", "options": {}, "type": "file", "format": "agent_recording", "path": "/manifest.json"}
        ]}}});
        let tracelab = json!({"run": {"cfg": {"datasets": [
            {"sampling": "sequential", "options": {}, "type": "file", "format": "tracelab", "path": "/trace.jsonl.gz"}
        ]}}});
        let scheduled = json!({"run": {"cfg": {"datasets": [{"prompts": {"batch_size": 1, "isl": {"mean": 550.0, "stddev": 0.0}, "random_corpus_style": "vllm"}, "sampling": "sequential", "turn_delay_ratio": 1.0, "type": "synthetic"}]}}});
        assert_eq!(
            DistributedRunKind::detect(&graph),
            DistributedRunKind::Graph
        );
        assert_eq!(
            DistributedRunKind::detect(&recorded_agent),
            DistributedRunKind::Graph
        );
        assert_eq!(
            DistributedRunKind::detect(&tracelab),
            DistributedRunKind::Graph
        );
        assert_eq!(
            DistributedRunKind::detect(&scheduled),
            DistributedRunKind::Scheduled
        );
    }

    #[test]
    fn labels_and_backstop_track_kind() {
        assert_eq!(DistributedRunKind::Scheduled.workload_label(), "scheduled");
        assert_eq!(DistributedRunKind::Graph.workload_label(), "graph");
        assert!(DistributedRunKind::Scheduled.enforces_multiturn_retain_backstop());
        assert!(!DistributedRunKind::Graph.enforces_multiturn_retain_backstop());
        assert!(DistributedRunKind::Scheduled.slices_session_budget());
        assert!(!DistributedRunKind::Graph.slices_session_budget());
    }
}
