// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The worker-local tool-dispatch contract.
//!
//! [`ToolDispatcher`] here is the agent loop's one dispatch trait. The
//! graph-tools `ToolDispatcher`
//! (`aiperf_workloads::graph::tools::dispatch`) is a separate contract owned
//! by the graph tool nodes and recorded replay; it is not mirrored, wrapped or
//! re-exported here. This trait has no `catalog()` method: the spec's
//! [`ToolCatalog`](aiperf_core::model::agent::spec::ToolCatalog) is the one catalog owner.

use aiperf_core::model::agent::tool::{ToolCall, ToolOutcome};
use async_trait::async_trait;

use crate::agent::api::cancel::CancelLatch;

/// Per-call dispatch context supplied by the agent runner.
///
/// Named apart from graph-tools' `ToolDispatchContext`: this one carries the
/// session's stop latch so a running call can be interrupted without
/// cancelling an in-flight model call.
#[derive(Debug, Clone, Copy)]
pub struct ToolCallContext<'a> {
    /// The session's stop latch: firing it interrupts running tool calls. No
    /// new call starts once it has fired.
    pub stop: &'a CancelLatch,
    /// Per-call timeout; `None` means the dispatcher's own default. The agent
    /// runner always sets `AgentLimits::command_timeout_ns`.
    pub timeout_ns: Option<u64>,
    /// Existing per-trial ToolCallPlanned record sequence, supplied only by
    /// the native producer. Runtime-only provenance, never a wire identifier.
    /// Manual/terminal callers use None; no identity is fabricated for them.
    pub planned_seq: Option<u64>,
    /// How many `Shared` tool calls this session may run concurrently
    /// (`AgentLimits::max_parallel_tool_calls`).
    ///
    /// One — the default — is the reference harness's strictly-sequential
    /// semantics: a dispatcher refuses a new command while any command is live.
    /// Above one, a dispatcher admits up to this many and refuses the next.
    /// The runner supplies it from the resolved spec, which is the only place
    /// that knows the session's authored policy.
    pub max_parallel_tool_calls: aiperf_core::model::agent::limits::ParallelToolCallLimit,
}

/// The agent loop's tool-dispatch contract.
///
/// `dispatch` is infallible at the type level: every failure mode is a
/// [`ToolTermination`](aiperf_core::model::agent::tool::ToolTermination) on the
/// returned [`ToolOutcome`], so the runner folds failures into the trajectory
/// like any other observation.
#[async_trait(?Send)]
pub trait ToolDispatcher {
    /// Whether this dispatcher supports the named tool. The runner checks
    /// every catalog entry at session open and stops with
    /// `HarnessFaultCode::UnsupportedTool` otherwise.
    fn supports(&self, tool: &str) -> bool;

    /// Whether every outcome returns the producer's exact bytes without
    /// upstream truncation, annotation or replacement. The default keeps an
    /// arbitrary dispatcher's output fail-closed unless its exact checked
    /// output is registered in the shared persistence scope. Observation
    /// rendering is a separate cut boundary checked by the runner.
    fn has_producer_exact_output(&self) -> bool {
        false
    }

    /// Execute one call and return its terminal outcome.
    async fn dispatch(&self, call: &ToolCall, cx: &ToolCallContext<'_>) -> ToolOutcome;
}
