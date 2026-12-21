// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A valid `generated_agent` profile one tree over the run-wide eager bound.
//!
//! The adapter, inspection commands and `graph export-plan` share this fixture
//! so they exercise the same planning refusal, not an earlier validation error.
//! Two turns store four equal segments (user and output per turn); their inputs
//! contain one and three segments, respectively. Both stored tokens and cumulative
//! input therefore total four segments. The segment size is block-aligned and
//! respects both per-tree caps; one segment also fits the declared context window.
//!
//! No prompt token arrays are materialized: the planner stores block labels.
//! The positive accounting control is in `tests/graph_generated_agent/integration/over_bound.rs`.

use aiperf_workloads::graph::generated_agent::{Limits, limits};

/// The turns the fixture declares, with one user and one output segment each.
const TURNS: u64 = 2;

/// Largest block-aligned segment admitted by storage, cumulative input and
/// context-window caps. Two turns' cumulative input is `(1 + 3) * segment`.
fn blocks_per_segment(limits: &Limits) -> u64 {
    let stored = limits.stored_tree_tokens / (2 * TURNS);
    let input = limits.total_input_tokens / (TURNS * TURNS);
    stored.min(input).min(limits.context_window_tokens) / limits.block_size
}

/// Tree count that first crosses the run-wide stored-token bound.
///
/// # Panics
///
/// Panics if the resolved limits cannot admit even one segment. Tests use the
/// shipped limits, without environment overrides.
pub fn over_run_wide_bound_trees() -> u64 {
    let limits = limits().expect("the over-bound fixture needs the shipped limits");
    let per_tree = 2 * TURNS * blocks_per_segment(limits) * limits.block_size;
    assert!(per_tree > 0, "the fixture needs a nonempty tree");
    limits.eager_stored_tokens / per_tree + 1
}

/// A profile whose valid, untruncated plan exceeds the eager stored-token cap.
///
/// # Panics
///
/// See [`over_run_wide_bound_trees`].
pub fn over_run_wide_bound_profile() -> String {
    let limits = limits().expect("the over-bound fixture needs the shipped limits");
    let block_size = limits.block_size;
    let trees = over_run_wide_bound_trees();
    let segment = blocks_per_segment(limits) * block_size;
    format!(
        r#"schema_version = 5
seed = 7
[load]
num_sessions = {trees}
concurrent_sessions = 1
[trajectory]
turns = {{ kind = "fixed", value = {TURNS} }}
think_time_ms = {{ kind = "fixed", value = 0 }}
output_tokens = {{ kind = "fixed", value = {segment} }}
[tokens]
block_size = {block_size}
system_prefix_tokens = {{ kind = "fixed", value = 0 }}
tool_catalog_tokens = {{ kind = "fixed", value = 0 }}
repository_tokens = {{ kind = "fixed", value = 0 }}
session_tokens = {{ kind = "fixed", value = 0 }}
user_tokens = {{ kind = "fixed", value = {segment} }}
tool_result_tokens = {{ kind = "fixed", value = 0 }}
context_window_tokens = {context_window}
[behavior]
tool_probability = 0.0
parallel_tool_probability = 0.0
subagent_probability = 0.0
swarm_probability = 0.0
completion_probability = 0.0
[compaction]
enabled = false
[limits]
max_nodes = 500
max_sessions = 100
max_total_input_tokens = {total_input_tokens}
"#,
        context_window = limits.context_window_tokens,
        total_input_tokens = limits.total_input_tokens,
    )
}
