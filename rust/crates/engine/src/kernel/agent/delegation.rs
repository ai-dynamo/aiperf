// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The built-in `delegate` tool: child sessions, carved limits and the
//! child-session seam.
//!
//! A delegated child is an in-loop session: the parent's `delegate` call runs
//! the child to its terminal and answers with the child's stop. The child
//! runs the parent's program (same tools, observation and sampling) with the
//! call's `instruction` as its task, under limits carved from the parent's
//! ([`carve`]): it gets the minimum of the delegation policy's request and
//! the parent's remaining budget, and its charges propagate back through the
//! parent's `child_stopped` record. Its cancellation pair is a child of the
//! parent's ([`aiperf_workloads::agent::cancel::SessionCancel::child`]), so cancelling the
//! parent cancels the child with `CancelSource::Parent` and never the reverse.
//!
//! The request-plane half (a DAG-child session with lineage over the
//! trial's runtime) is the [`ChildSessions`] implementer's; this crate has
//! no runtime dependency. Every child writes to the trial's one trajectory
//! sink, so the trial keeps one dense `seq`.

use std::num::{NonZeroU32, NonZeroU64};
use std::rc::Rc;
use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use serde::Serialize;

use aiperf_core::clock::Clock;
use aiperf_core::model::agent::limits::AgentCounters;
use aiperf_core::model::agent::limits::AgentLimits;
use aiperf_core::model::agent::limits::AgentTimeLedger;
use aiperf_core::model::agent::limits::ChildLimits;
use aiperf_core::model::agent::spec::AgentProgram;
use aiperf_core::model::agent::spec::AgentSpec;
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::agent::tool::DenyReason;
use aiperf_core::model::agent::tool::ToolTermination;
use aiperf_core::model::agent::trajectory::AgentHeader;
use aiperf_core::model::agent::trajectory::AgentOutcome;
use aiperf_core::model::agent::trajectory::AgentPath;
use aiperf_core::model::exchange::redact::PersistenceSecrets;
use aiperf_core::model::exchange::wire::ToolCallId;
use aiperf_workloads::agent::api::tool::ToolDispatcher;

use crate::kernel::agent::model::ModelClient;
use crate::kernel::agent::runner::AgentRunner;
use aiperf_results::agent::observe::TrajectoryRecordObserver;
use aiperf_workloads::agent::cancel::SessionCancel;
use aiperf_workloads::agent::state::AgentStateMachine;
use aiperf_workloads::agent::trajectory::TrajectorySink;

/// One granted child session, ready for a [`ChildSessions`] runner.
#[derive(Debug)]
pub struct ChildSession {
    /// The child's program: the parent's, with the delegate call's
    /// `instruction` as the task and the carved limits.
    pub spec: Arc<AgentSpec>,
    /// The child's delegation path (the parent's plus one dense segment).
    pub path: AgentPath,
    /// The parent's `delegate` call this child answers.
    pub parent_call: ToolCallId,
    /// The parent session's request-plane id (the child's
    /// `parent_correlation_id`).
    pub parent_session_id: String,
    /// The child's cancellation pair, a child of the parent's.
    pub cancel: SessionCancel,
    /// Allowance admission captured when granted, before awaited startup records.
    pub allowance: aiperf_workloads::agent::allowance::SessionAllowance,
}

/// Runs delegated child sessions over the trial's request plane.
///
/// The implementer opens the child's request-plane session (DAG-child
/// accounting and lineage), drives it with [`run_child_session`] over the
/// trial's shared sink, passing itself as the child's own
/// [`ChildSessions`] so nested delegation recurses, closes the session and
/// returns the outcome. It returns only after every call the child started
/// has settled.
#[async_trait(?Send)]
pub trait ChildSessions {
    /// Run one child to its terminal outcome.
    async fn run_child(&self, child: ChildSession) -> AgentOutcome;
}

/// Drive one granted child to its terminal outcome over the given model
/// client: open the child's machine at `session_id`, run it, and map the run
/// result. A child's turn zero is never a transient admission (the runner
/// maps its refusals as continuation refusals), so `NotStarted` cannot occur;
/// it is mapped to the unexpected-refusal fault rather than trusted.
///
/// `record_observer` is the trial's record tap (`aiperf_results::agent::observe`), shared
/// with the root session: the child's runner observes its own records
/// (including its mid-trial `Started`) through it.
#[allow(
    clippy::too_many_arguments,
    reason = "Keep injected runtime capabilities separate from the child's grant."
)]
pub async fn run_child_session(
    clock: Rc<dyn Clock>,
    model: &dyn ModelClient,
    tools: Option<&dyn ToolDispatcher>,
    sink: Rc<TrajectorySink>,
    children: &dyn ChildSessions,
    child: ChildSession,
    session_id: String,
    persistence: Option<PersistenceSecrets>,
    record_observer: Option<TrajectoryRecordObserver>,
) -> AgentOutcome {
    let (machine, _started) = AgentStateMachine::open(
        child.spec.clone(),
        AgentHeader {
            session_id,
            path: child.path,
            started_at_ns: clock.now_ns(),
            definition_digest: child.spec.definition_digest.clone(),
            parent_call: Some(child.parent_call),
        },
    );
    // The runner emits the Started record itself; the header record is only
    // folded here. The child shares the trial's persistence scope: it
    // registers its own session's producer identities into it.
    let runner = AgentRunner::new(clock, model, tools, sink, child.cancel)
        .with_allowance(child.allowance)
        .with_children(children)
        .with_persistence_scope(persistence)
        .with_record_observer(record_observer);
    runner.run(machine).await.into_outcome_without_admission()
}

/// The child program: the parent's, with `instruction` as the task and
/// `limits` as the carved limits. The definition digest stays the parent's:
/// the child runs the parent's program definition, and its task text is task
/// input (recorded as the child's first planned call's appended user
/// message), exactly as a preset's task substitution is.
pub fn child_spec(parent: &AgentSpec, instruction: String, limits: AgentLimits) -> AgentSpec {
    let mut spec = parent.clone();
    let AgentProgram::ToolLoop(program) = &mut spec.program;
    program.prompt.task = instruction;
    spec.limits = limits;
    spec
}

/// Extract a `delegate` call's `instruction`: a non-empty JSON string member
/// of the argument object. `None` makes the call an invalid-call observation,
/// the same as a schema-invalid call to any tool.
pub fn delegate_instruction(args: &[u8]) -> Option<String> {
    let value: serde_json::Value = serde_json::from_slice(args).ok()?;
    match value.get("instruction")? {
        serde_json::Value::String(text) if !text.is_empty() => Some(text.clone()),
        _ => None,
    }
}

/// The cumulative grants already reserved for the live siblings of one
/// delegate batch. Children of one batch may all be live at once, so each
/// grant is carved from what the earlier siblings left, never from the same
/// remaining budget twice.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Reserved {
    model_calls: u32,
    tool_calls: u32,
    uncached_input: u64,
    cached_input: u64,
    output: u64,
    total: u64,
}

impl Reserved {
    /// Reserve one granted child's cumulative budgets.
    pub fn add(&mut self, grant: &AgentLimits) {
        self.model_calls = self.model_calls.saturating_add(grant.model_calls.get());
        if let Some(tool_calls) = grant.tool_calls {
            self.tool_calls = self.tool_calls.saturating_add(tool_calls.get());
        }
        let tokens = &grant.tokens;
        self.uncached_input = self
            .uncached_input
            .saturating_add(tokens.uncached_input.unwrap_or(0));
        self.cached_input = self
            .cached_input
            .saturating_add(tokens.cached_input.unwrap_or(0));
        self.output = self.output.saturating_add(tokens.output.unwrap_or(0));
        self.total = self.total.saturating_add(tokens.total.unwrap_or(0));
    }
}

/// Carve one child's limits from its parent's.
///
/// Every field is the minimum of the request and the parent's remaining:
///
/// - cumulative budgets (model calls, tool calls, each token budget) remain
///   `cap − charged − reserved`, where `charged` is the parent's folded
///   counters (its own subtree's charges so far) and `reserved` the live
///   siblings' grants; an unbounded parent budget grants the request;
/// - time budgets (wall, working) remain `cap − elapsed` on the parent's
///   ledger; time is shared by live siblings, never reserved;
/// - per-session caps (`history_bytes`, `max_response_bytes`,
///   `context_tokens`, `max_tool_calls_per_turn`, `command_timeout_ns`,
///   `consecutive_format_errors`) are the minimum of both;
/// - the child's own delegation bounds: `max_depth` is one less than the
///   parent's (and at most the request's), `max_live` and `max_total` the
///   minimum of both.
///
/// A parent with no delegation depth left is [`DenyReason::ChildDepth`]; a
/// bounded budget carved to zero is [`DenyReason::ChildBudget`], because no
/// child can run on an exhausted budget.
///
/// The carve never raises a budget, but it is not a hard reservation: a
/// request that leaves a cumulative budget unbounded is granted the whole
/// remainder, so later siblings of the same batch find that budget
/// exhausted; and token budgets keep their per-call overshoot (a call's
/// tokens are known only once it completes), so each child's in-flight call
/// can carry the parent past a token cap by up to that call's usage.
pub fn carve(
    parent: &AgentLimits,
    charged: &AgentCounters,
    elapsed: &AgentTimeLedger,
    reserved: &Reserved,
    requested: &AgentLimits,
) -> Result<AgentLimits, DenyReason> {
    let Some(child_depth) = parent.children.max_depth.checked_sub(1) else {
        return Err(DenyReason::ChildDepth);
    };
    let budget = |cap: Option<u64>, used: u64, held: u64, request: Option<u64>| match cap {
        None => Ok(request),
        Some(cap) => {
            let remaining = cap.saturating_sub(used).saturating_sub(held);
            let grant = request.map_or(remaining, |request| request.min(remaining));
            if grant == 0 {
                Err(DenyReason::ChildBudget)
            } else {
                Ok(Some(grant))
            }
        }
    };
    let nonzero32 = |value: Option<u64>| match value {
        None => Ok(None),
        Some(value) => NonZeroU32::new(u32::try_from(value).unwrap_or(u32::MAX))
            .map(Some)
            .ok_or(DenyReason::ChildBudget),
    };
    let nonzero64 = |value: Option<u64>| match value {
        None => Ok(None),
        Some(value) => NonZeroU64::new(value)
            .map(Some)
            .ok_or(DenyReason::ChildBudget),
    };
    let model_calls = budget(
        Some(u64::from(parent.model_calls.get())),
        u64::from(charged.model_calls),
        u64::from(reserved.model_calls),
        Some(u64::from(requested.model_calls.get())),
    )?;
    let model_calls = nonzero32(model_calls)?.ok_or(DenyReason::ChildBudget)?;
    let tool_calls = nonzero32(budget(
        parent.tool_calls.map(|cap| u64::from(cap.get())),
        u64::from(charged.tool_calls),
        u64::from(reserved.tool_calls),
        requested.tool_calls.map(|cap| u64::from(cap.get())),
    )?)?;
    let tokens = aiperf_core::model::agent::limits::TokenLimits {
        uncached_input: budget(
            parent.tokens.uncached_input,
            charged.uncached_input_tokens,
            reserved.uncached_input,
            requested.tokens.uncached_input,
        )?,
        cached_input: budget(
            parent.tokens.cached_input,
            charged.cached_input_tokens,
            reserved.cached_input,
            requested.tokens.cached_input,
        )?,
        output: budget(
            parent.tokens.output,
            charged.output_tokens,
            reserved.output,
            requested.tokens.output,
        )?,
        total: budget(
            parent.tokens.total,
            charged.total_tokens(),
            reserved.total,
            requested.tokens.total,
        )?,
    };
    let wall_time_ns = nonzero64(budget(
        parent.wall_time_ns.map(NonZeroU64::get),
        elapsed.wall_time_ns,
        0,
        requested.wall_time_ns.map(NonZeroU64::get),
    )?)?;
    let working_time_ns = nonzero64(budget(
        parent.working_time_ns.map(NonZeroU64::get),
        elapsed.working_time_ns(),
        0,
        requested.working_time_ns.map(NonZeroU64::get),
    )?)?;
    let context_tokens = match (parent.context_tokens, requested.context_tokens) {
        (Some(parent), Some(request)) => Some(parent.min(request)),
        (parent, request) => parent.or(request),
    };
    Ok(AgentLimits {
        model_calls,
        tool_calls,
        max_tool_calls_per_turn: match (
            parent.max_tool_calls_per_turn,
            requested.max_tool_calls_per_turn,
        ) {
            (Some(parent), Some(request)) => Some(parent.min(request)),
            (parent, request) => parent.or(request),
        },
        // A child never gains concurrency its parent lacks: the same
        // never-raise rule as every other limit here.
        max_parallel_tool_calls: parent
            .max_parallel_tool_calls
            .min(requested.max_parallel_tool_calls),
        command_timeout_ns: parent.command_timeout_ns.min(requested.command_timeout_ns),
        tokens,
        context_tokens,
        // A child never gains recovery its parent disabled; with both
        // thresholds authored, the larger one compacts earlier and is the
        // more conservative policy.
        enable_summarize: parent.enable_summarize && requested.enable_summarize,
        proactive_summarization_threshold: match (
            parent.proactive_summarization_threshold,
            requested.proactive_summarization_threshold,
        ) {
            (Some(parent), Some(request)) => Some(parent.max(request)),
            (parent, request) => parent.or(request),
        },
        wall_time_ns,
        working_time_ns,
        history_bytes: match (parent.history_bytes, requested.history_bytes) {
            (Some(parent), Some(request)) => Some(parent.min(request)),
            (parent, request) => parent.or(request),
        },
        max_response_bytes: parent.max_response_bytes.min(requested.max_response_bytes),
        consecutive_format_errors: match (
            parent.consecutive_format_errors,
            requested.consecutive_format_errors,
        ) {
            (Some(parent), Some(request)) => Some(parent.min(request)),
            (parent, request) => parent.or(request),
        },
        children: ChildLimits {
            max_live: parent.children.max_live.min(requested.children.max_live),
            max_total: parent.children.max_total.min(requested.children.max_total),
            max_depth: child_depth.min(requested.children.max_depth),
        },
    })
}

/// The observation a settled child answers its `delegate` call with: its
/// path and its stop, as JSON.
#[derive(Serialize)]
struct ChildObservation<'a> {
    child: &'a AgentPath,
    stop: &'a AgentStopReason,
}

/// The `delegate` call's termination and output for a settled child.
///
/// A submitted child exits 0; a cancelled child (the parent's stop or abort
/// reached it, or its own cancellation latch fired) is `Interrupted`; a child
/// whose sandbox was lost reports `SandboxLost`, which stops the parent with
/// `SandboxLost` once the batch settles; every other stop exits 1, including
/// a child's own limits (its wall deadline stops it `Limit{WallTime}`). Unlike
/// a tool batch, where a lost sandbox interrupts the undispatched sibling
/// calls at once, live sibling children are not interrupted early: they run
/// to their own terminals before the parent stops.
pub fn child_observation(path: &AgentPath, stop: &AgentStopReason) -> (ToolTermination, Bytes) {
    let termination = match stop {
        AgentStopReason::Submitted => ToolTermination::Exited { code: 0 },
        AgentStopReason::Cancelled { .. } => ToolTermination::Interrupted,
        AgentStopReason::SandboxLost => ToolTermination::SandboxLost,
        _ => ToolTermination::Exited { code: 1 },
    };
    // Serializing a path and a stop reason cannot fail; an empty output is
    // the fail-closed fallback rather than a panic on the worker thread.
    let output = serde_json::to_vec(&ChildObservation { child: path, stop }).unwrap_or_default();
    (termination, Bytes::from(output))
}
