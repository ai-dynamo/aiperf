// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The action/result vocabulary between the pure state machine and the async
//! runner.
//!
//! The runner calls `AgentStateMachine::decide` for the next [`AgentAction`],
//! performs it (through its model client and tool dispatcher), then calls
//! `AgentStateMachine::record` with the [`AgentActionResult`] to obtain the
//! trajectory records to submit and apply. Write-ahead intents
//! (`ModelPlanned`, `ToolPlanned`) are recorded before the action is
//! performed.

use smallvec::SmallVec;
use uuid::Uuid;

use aiperf_core::model::agent::limits::AgentCounters;
use aiperf_core::model::agent::limits::AgentLimits;
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::agent::stop::ProviderFailureClass;
use aiperf_core::model::agent::tool::ToolCall;
use aiperf_core::model::agent::tool::ToolTermination;
use aiperf_core::model::agent::trajectory::AgentDefinitionDigest;
use aiperf_core::model::agent::trajectory::AgentPath;
use aiperf_core::model::agent::trajectory::Blob;
use aiperf_core::model::agent::trajectory::CompactionTier;
use aiperf_core::model::agent::trajectory::CompactionTrigger;
use aiperf_core::model::agent::trajectory::FormatErrorKind;
use aiperf_core::model::agent::trajectory::ModelCallIndex;
use aiperf_core::model::agent::trajectory::ToolCallHeader;
use aiperf_core::model::agent::trajectory::TrajectoryRecord;
use aiperf_core::model::agent::trajectory::Usage;
use aiperf_core::model::agent::trajectory::WaitKind;
use aiperf_core::model::exchange::measure::FinishReason;
use aiperf_core::model::exchange::wire::ToolCallId;

/// What the state machine wants next. Producing it is pure.
#[derive(Debug, Clone, PartialEq)]
pub enum AgentAction {
    /// Issue the next model call.
    CallModel(ModelCall),
    /// Run one batch of pending tool calls. Consecutive shared calls are
    /// batched together; an exclusive or unknown call forms its own batch, so
    /// it is a barrier.
    RunTools(ToolBatch),
    /// Start delegated child sessions: one barrier-bounded batch of pending
    /// built-in `delegate` calls, in the model's declared order. A delegate
    /// batch never mixes with other tools, and it holds at most
    /// `children.max_live` calls (one when `max_live` is zero, so the runner
    /// can deny it `ChildLive`), so the children it starts may all be live
    /// at once.
    Delegate(Vec<ChildSpec>),
    /// The session has stopped (a `stopped` record has been folded).
    Finish(AgentStopReason),
}

/// A model call to issue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelCall {
    /// The dense call index.
    pub call: ModelCallIndex,
    /// The call's maximum output tokens (from the spec's sampling). A
    /// re-driven unsettled call keeps the recorded plan's cap rather than
    /// re-reading the spec.
    pub max_output_tokens: Option<u32>,
}

/// One barrier-bounded batch of pending tool calls, in the model's declared
/// order. Results commit in call order, one per call id.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolBatch {
    /// The calls to run in this batch.
    pub calls: Vec<ToolCall>,
}

/// One delegated child session to start: the pending `delegate` call it
/// answers plus the limits the delegation policy requests for it.
///
/// The call's `instruction` argument is interpreted (and validated) by the
/// runner, exactly as every tool call's arguments are; the machine stays free
/// of argument interpretation.
#[derive(Debug, Clone, PartialEq)]
pub struct ChildSpec {
    /// The built-in `delegate` invocation this child answers.
    pub call: ToolCall,
    /// The limits the child requests (the program's
    /// `DelegationSpec::child_limits`); the runner grants the minimum of these
    /// and the parent's remaining limits.
    pub requested_limits: Box<AgentLimits>,
}

/// The outcome of one performed action, with every payload reference already
/// assigned (payloads attached) by the caller.
///
/// The runner records the write-ahead intents (`ModelPlanned`,
/// `ToolPlanned`) before performing the action, and the settlement variants
/// after; each record batch is submitted (the sink assigns its trial-wide
/// `seq`) and applied before the next `record` call, so the machine's
/// per-session `seq` lower bound stays correct.
#[derive(Debug, Clone, PartialEq)]
pub enum AgentActionResult {
    /// Write-ahead intent for one model call.
    ModelPlanned {
        /// The planned call.
        call: ModelCallIndex,
        /// The newly appended history messages since the last call.
        appended: Vec<Blob>,
        /// Complete current host-owned record sidecars on the session's first plan.
        policy_records: Vec<Blob>,
        /// The request `tools` payload, when tools are offered.
        tools: Option<Blob>,
        /// The sampling payload.
        sampling: Blob,
        /// The call's maximum output tokens.
        max_output_tokens: Option<u32>,
    },
    /// The call's first token was observed.
    ModelFirstToken {
        /// The call.
        call: ModelCallIndex,
    },
    /// The call settled successfully.
    ModelCompleted {
        /// The call.
        call: ModelCallIndex,
        /// The assembled assistant message payload.
        message: Blob,
        /// The tool invocations the message declared.
        tool_calls: Vec<ToolCallHeader>,
        /// Why the provider stopped generating.
        finish: FinishReason,
        /// Server-reported usage.
        usage: Usage,
        /// The standard request record this call links to.
        record_uuid: Uuid,
    },
    /// The call failed with a typed provider class.
    ModelFailed {
        /// The call.
        call: ModelCallIndex,
        /// The typed provider-failure class.
        class: ProviderFailureClass,
    },
    /// The call's output was rejected as malformed for the program.
    ModelFormatError {
        /// The call.
        call: ModelCallIndex,
        /// The format-error kind.
        kind: FormatErrorKind,
        /// The usage the provider reported for the rejected call (zero when
        /// the outcome carried none).
        usage: Usage,
        /// The rejected assembled assistant message payload, retained exactly
        /// as a completion's would be — the record plane's default is
        /// losslessness, and the event's kind honestly labels these bytes as
        /// the partial/malformed output. `None` only for a plan-level
        /// rejection (`ModelOutputRejected`), where the endpoint refused the
        /// stream before an assembly existed.
        message: Option<Blob>,
        /// The tool invocations the rejected message declared, raw argument
        /// payloads verbatim; empty when the rejected message declared none
        /// or no assembly exists.
        tool_calls: Vec<ToolCallHeader>,
        /// Why the provider stopped generating, exactly as a completion
        /// records it; `None` for a plan-level rejection (the stream was
        /// refused before a finish frame).
        finish: Option<FinishReason>,
        /// The standard request record this call links to — the join key to
        /// the request plane's raw capture. A plan-level rejection carries it
        /// too: the request was issued, so the linkage exists even though no
        /// assembly does. Every producer supplies it; the persisted event
        /// keeps `Option` solely to decode artifacts.
        record_uuid: Uuid,
    },
    /// The conversation history was compacted by summarization or a host policy
    /// and the session continued. See
    /// [`aiperf_core::model::agent::trajectory::ContextCompactionEvent`]
    /// for the field semantics; when `call` is present the record settles the
    /// issued call the provider rejected for context length.
    ContextCompaction {
        /// The issued call whose provider rejection triggered recovery.
        call: Option<ModelCallIndex>,
        /// What triggered the compaction.
        trigger: CompactionTrigger,
        /// Which recovery tier produced the handoff.
        tier: CompactionTier,
        /// Number of pre-compaction native messages retained verbatim.
        retained: u32,
        /// Messages dropped by the unwind and the replacement together.
        dropped: u32,
        /// The complete post-compaction native request history, in order.
        history: Vec<Blob>,
        /// Complete host-owned compaction record sidecars; empty for oracle tiers.
        policy_records: Vec<Blob>,
        /// Combined server-reported usage of the summarization sub-calls.
        usage: Usage,
    },
    /// Write-ahead intent for one tool call.
    ToolPlanned {
        /// The invocation identity.
        call_id: ToolCallId,
        /// The tool name.
        tool: String,
        /// The argument payload.
        args: Blob,
    },
    /// One tool call terminated.
    ToolCompleted {
        /// The invocation identity.
        call_id: ToolCallId,
        /// How the call terminated.
        termination: ToolTermination,
        /// The output payload.
        output: Blob,
        /// The output size before bounding.
        raw_output_bytes: u64,
        /// Wall duration of the call.
        duration_ns: u64,
    },
    /// A harness-side wait (subtracted from working time).
    Waited {
        /// The wait kind.
        kind: WaitKind,
        /// The wait duration in nanoseconds.
        ns: u64,
    },
    /// A delegated child session started.
    ChildStarted {
        /// The child's path.
        child: AgentPath,
        /// The child's resolved program digest.
        program: AgentDefinitionDigest,
        /// The child's granted limits.
        limits: AgentLimits,
    },
    /// A delegated child session stopped.
    ChildStopped {
        /// The child's path.
        child: AgentPath,
        /// Why the child stopped.
        stop: AgentStopReason,
        /// The child's terminal counters, folded into this session's.
        counters: AgentCounters,
    },
    /// The session is stopping; the recorded ledger and counters are derived
    /// from the folded state by `record`.
    Stopped {
        /// Why the session stopped.
        stop: AgentStopReason,
    },
}

/// The record batch type `record` returns: one record per action result.
pub type RecordBatch = SmallVec<[TrajectoryRecord; 1]>;
