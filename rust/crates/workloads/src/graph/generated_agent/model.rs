// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The plan model: one planned top-level session tree and its requests.
//!
//! The serialized form of these types is the `trees.jsonl` row schema, which
//! is compared byte-exactly against the oracle. Field names, field order and
//! the shape of every nested object are therefore part of the parity contract.

use serde::{Deserialize, Serialize};

use crate::graph::generated_agent::contracts::TraceRequest;

/// One top-level session tree, with tree-local node ordinals.
#[derive(Debug, Clone, Serialize)]
pub struct PlannedTree {
    /// The tree's index within the run.
    pub index: usize,
    /// Absolute planned start offset for an open-loop arrival; absent for a
    /// closed-loop stream.
    pub top_level_arrival_ms: Option<u64>,
    /// For a stream, the delay after the slot's previous tree before this one
    /// starts.
    pub restart_delay_ms: u64,
    /// The root session's last request, which ends the tree for its stream.
    pub root_final: usize,
    /// The tree's total planned input tokens.
    pub total_input_tokens: u64,
    /// The tree's sessions, root first.
    pub sessions: Vec<GeneratedSession>,
    /// Node 0 is the tree's first request and has no dependencies.
    pub nodes: Vec<GeneratedNode>,
    /// The tree's compaction operations.
    pub compaction_operations: Vec<GeneratedCompactionOperation>,
}

/// One planned session within a tree.
#[derive(Debug, Clone, Serialize)]
pub struct GeneratedSession {
    /// The planned session identity.
    pub session_id: String,
    /// The spawning session, for a subagent.
    pub parent_session_id: Option<String>,
    /// The session's depth below the root.
    pub depth: usize,
    /// The top-level session tree this session belongs to.
    pub top_level_session_index: usize,
    /// The configured top-level stream that owns this session tree.
    pub top_level_stream_slot: usize,
}

/// One planned model request, with its dependencies.
#[derive(Debug, Clone, Serialize)]
pub struct GeneratedNode {
    /// The node's identity within its tree.
    pub node_id: String,
    /// The action that produced this node, for example `text` or `subagent`.
    pub action: String,
    /// The nodes that must finish before this one may start.
    pub dependencies: Vec<usize>,
    /// The delay after every dependency has finished.
    pub delay_after_dependencies_ms: u64,
    /// Scheduled ramp-up timestamp for the first tree in a top-level stream.
    pub initial_arrival_ms: Option<u64>,
    /// The window epoch this node belongs to.
    pub window_epoch: usize,
    /// The tool calls this turn made.
    pub tool_events: Vec<GeneratedToolEvent>,
    /// The sessions this turn spawned.
    pub spawned_session_ids: Vec<String>,
    /// The node's output budget in tokens.
    pub output_budget_tokens: u32,
    /// The compaction attempt, for a compaction node.
    pub compaction_attempt: Option<GeneratedCompactionAttempt>,
    /// True for the last model request of its protocol session.
    pub session_final: bool,
    /// The request this node sends.
    pub request: TraceRequest,
    /// The prompt's segments, in order.
    ///
    /// Each segment is a run of blocks sent as one chat message under one role.
    /// This is not serialized: the `trees.jsonl` row schema is the oracle's and
    /// carries only the flat `request.input_sequence_hashes`. AIPerf's lowering
    /// needs the boundaries and roles to build per-segment chat messages, so
    /// this is planner output that never reaches the parity surface.
    #[serde(skip)]
    pub segments: Vec<PlannedSegment>,
}

/// One planned prompt segment: a run of blocks sharing one chat role.
///
/// Segments are never merged, so two consecutive segments of the same role stay
/// two messages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedSegment {
    /// The chat role this segment is sent as: `system`, `assistant` or `user`.
    ///
    /// The planner never emits `tool`: OpenAI-style frontends reject a `tool`
    /// message without a matching earlier `tool_calls` ID, so tool results are
    /// sent as `user`.
    pub role: String,
    /// The segment's block labels, in order.
    pub blocks: Vec<u64>,
}

/// What a compaction attempt is expected to do.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CompactionExpectedEffect {
    /// The attempt is aborted before it mutates anything.
    NoMutationAborted,
    /// The attempt applies its compaction.
    ApplyOnce,
    /// The attempt is a duplicate and changes nothing.
    DuplicateNoop,
}

/// One physical compaction attempt.
#[derive(Debug, Clone, Serialize)]
pub struct GeneratedCompactionAttempt {
    /// The operation every attempt in the chain shares.
    pub operation_id: String,
    /// The attempt's phase within the chain.
    pub phase: String,
    /// The attempt's index within the chain.
    pub attempt: usize,
    /// What this attempt is expected to do.
    pub expected_effect: CompactionExpectedEffect,
    /// How long after dispatch an aborted attempt is canceled.
    pub abort_after_ms: Option<u64>,
}

/// One logical compaction operation and its attempt chain.
#[derive(Debug, Clone, Serialize)]
pub struct GeneratedCompactionOperation {
    /// The operation's identity, shared by its attempts.
    pub operation_id: String,
    /// The session the operation compacts.
    pub session_id: String,
    /// The operation's phase.
    pub phase: String,
    /// The attempt node indices, in chain order.
    pub attempts: Vec<usize>,
    /// The attempt that applies the compaction.
    pub applied_attempt: usize,
    /// How many attempts are expected to apply.
    pub expected_apply_count: usize,
}

/// One tool call's planned timing and outcome.
#[derive(Debug, Clone, Serialize)]
pub struct GeneratedToolEvent {
    /// The tool class, for example `read` or `shell`.
    pub class: String,
    /// The call's planned latency.
    pub latency_ms: u64,
    /// The result's size in tokens.
    pub result_tokens: u64,
    /// Whether the call failed.
    pub failed: bool,
    /// Whether the call was retried.
    pub retried: bool,
}
