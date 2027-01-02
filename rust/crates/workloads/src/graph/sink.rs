// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! The dispatch seam: an **extensible trait** (generic over the dialect message
//! `M`) the graph executor fires each node through. A `GraphSink<M>` impl owns
//! that dialect's body encoding + reply parsing:
//!
//! * [`EchoSink`] — serverless test double for any dialect.
//!
//! The product's live over-the-wire sinks live in `aiperf-engine`, over the
//! prepared-endpoint `GraphEndpointRuntime` seam.

use anyhow::Result;
use async_trait::async_trait;
use bytes::Bytes;

use crate::graph::execution::TraceCompletionEvidence;
use crate::graph::materialize::{GraphPrompt, MaterializedGraphRequest};
use aiperf_core::model::exchange::wire::WireMessage;
use aiperf_core::model::graph::model::{NoRequestNode, ToolNode};
use aiperf_core::model::metrics::Phase;

/// Stable identity for one placed trace invocation.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TraceInstanceId(String);

impl TraceInstanceId {
    /// Construct an identity from the workload-assigned trace instance id.
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// Borrow the workload-assigned identity.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Lifecycle section within one indivisible trace program.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TraceSubphase {
    /// Trace-local setup warmup, excluded from profiling folds.
    Warmup,
    /// The measured trace program.
    Profiling,
}

impl TraceSubphase {
    /// Whether a node in this section must produce a native inference record.
    pub fn requires_native_request_record(self, is_llm_node: bool) -> bool {
        let _ = self;
        is_llm_node
    }
}

/// Typed provenance carried with every graph request dispatch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphDispatchContext {
    /// Metric phase used for request credits and record partitioning.
    pub phase: Phase,
    /// Trace-local lifecycle section.
    pub trace_subphase: TraceSubphase,
    /// Workload-assigned invocation identity.
    pub trace_instance: TraceInstanceId,
}

/// Terminal classification returned by a graph sink.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphReplyStatus {
    /// The backend completed the request normally.
    Completed,
    /// The backend or endpoint failed the request.
    Failed,
    /// A configured client cancellation ended the request.
    Cancelled,
    /// The enclosing trace phase ended while the request was in flight.
    PhaseCancelled,
    /// The node successfully completed the enclosing trace by contract.
    TraceCompleted,
}

/// One accepted native issue, on the issuing worker's injected Clock timeline.
///
/// The ordinal distinguishes equal-tick issues and node-id reuse across stages.
/// It is local to the policy instance, not a budget count or request UUID.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphNodeIssueObservation {
    /// Injected Clock nanoseconds, before subtracting the run origin. Zero is valid.
    pub clock_ns: i64,
    /// Worker-local occurrence, never reset between traces or stages.
    pub ordinal: u64,
}

/// Per-node dispatch directives produced by injected graph policies.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GraphDispatchOptions {
    /// Post-send cancellation delay in nanoseconds.
    pub cancel_after_ns: Option<i64>,
    /// Actual accepted issue, absent when no issuing policy observed one.
    pub issue: Option<GraphNodeIssueObservation>,
}

/// A captured reply — the value a node writes onto its output channel for its
/// successors to splice. Generic over the dialect message `M`.
#[derive(Debug, Clone, PartialEq)]
pub struct GraphReply<M> {
    /// The assistant message to splice downstream, or `None` on empty/failed.
    pub message: Option<M>,
    /// Pre-serialized assistant message retained for zero-reserialize splices.
    pub wire: Option<Bytes>,
    /// Terminal outcome used by the injected node-failure policy.
    pub status: GraphReplyStatus,
    /// Opaque domain evidence when this reply explicitly completes its trace.
    pub completion_evidence: Option<TraceCompletionEvidence>,
}

impl<M: WireMessage> GraphReply<M> {
    /// Build a reply from assistant text (empty text -> no message).
    #[expect(
        clippy::expect_used,
        reason = "invariant: a wire message built from plain assistant text always serializes"
    )]
    pub fn from_text(text: String) -> Self {
        if text.is_empty() {
            GraphReply {
                message: None,
                wire: None,
                status: GraphReplyStatus::Completed,
                completion_evidence: None,
            }
        } else {
            let message = M::assistant(text);
            let wire = Bytes::from(
                serde_json::to_vec(&message).expect("WireMessage serialization must succeed"),
            );
            GraphReply {
                message: Some(message),
                wire: Some(wire),
                status: GraphReplyStatus::Completed,
                completion_evidence: None,
            }
        }
    }
    /// Build a reply classified as backend/endpoint failure.
    pub fn failed() -> Self {
        GraphReply {
            message: None,
            wire: None,
            status: GraphReplyStatus::Failed,
            completion_evidence: None,
        }
    }

    /// Build a reply classified as client-cancelled.
    pub fn cancelled() -> Self {
        GraphReply {
            message: None,
            wire: None,
            status: GraphReplyStatus::Cancelled,
            completion_evidence: None,
        }
    }

    /// Build a reply that terminates the enclosing trace phase.
    pub fn phase_cancelled() -> Self {
        GraphReply {
            message: None,
            wire: None,
            status: GraphReplyStatus::PhaseCancelled,
            completion_evidence: None,
        }
    }

    /// Build a reply that successfully completes the enclosing trace.
    pub fn trace_completed() -> Self {
        GraphReply {
            message: None,
            wire: None,
            status: GraphReplyStatus::TraceCompleted,
            completion_evidence: None,
        }
    }

    /// Mark this reply as an explicit trace completion with domain evidence.
    pub fn with_trace_completion(mut self, evidence: TraceCompletionEvidence) -> Self {
        self.status = GraphReplyStatus::TraceCompleted;
        self.completion_evidence = Some(evidence);
        self
    }
}

/// One dispatch of a materialized node prompt. `?Send`: the executor is
/// single-threaded per trace (`Rc`/`RefCell`), so sinks need not be `Send`.
#[async_trait(?Send)]
pub trait GraphSink<M: WireMessage> {
    /// Record that `node_id` was scheduled for execution in this trace.
    ///
    /// Called at scheduling, before any firing delay or admission wait, so a
    /// sink can distinguish a node that was reached and then cut off from one
    /// whose spawn/gate point was never reached. This is deliberately separate
    /// from [`Self::publish_request`], which also runs for the static
    /// pre-publication pass over every node. The default is a no-op.
    fn record_scheduled_node(&self, _node_id: &str, _phase: Phase, _subphase: TraceSubphase) {}

    /// Record an input wait that was genuinely blocked. A join whose inputs were
    /// already ready must not be reported as a suspended parent.
    fn record_parent_suspended(&self, _node_id: &str, _phase: Phase, _subphase: TraceSubphase) {}

    /// Record a request-free gate after its joins and firing gates are ready,
    /// before any think-time wait.
    fn record_no_request_ready(
        &self,
        _node_id: &str,
        _node: &NoRequestNode,
        _phase: Phase,
        _subphase: TraceSubphase,
    ) {
    }

    /// Record a request-free gate that actually dispatched and released its
    /// successors. It creates no inference record.
    fn record_no_request_dispatched(
        &self,
        _node_id: &str,
        _node: &NoRequestNode,
        _phase: Phase,
        _subphase: TraceSubphase,
    ) {
    }

    /// Select immutable presentation at readiness, before firing/policy delays.
    /// Message-only custom sinks deliberately keep original bytes. Production
    /// sinks requiring canonical presentation override this and reject a missing
    /// publication at dispatch rather than preparing one on the hot path.
    /// Normalization failures are sealed into the prompt, not raised before a
    /// policy permit that might prevent the dispatch entirely. The flat actor
    /// supplies the trace's dispatch context; native sinks use their bound
    /// phase when a message-only caller supplies none.
    fn publish_request(
        &self,
        _node_id: &str,
        request: MaterializedGraphRequest,
        _context: Option<&GraphDispatchContext>,
    ) -> MaterializedGraphRequest {
        request
    }

    /// Execute one predetermined tool node without creating an inference record.
    async fn dispatch_tool_node(
        &self,
        node_id: &str,
        _node: &ToolNode,
        _context: &GraphDispatchContext,
    ) -> Result<GraphReply<M>> {
        anyhow::bail!("graph sink does not support tool node {node_id:?}")
    }
    /// Dispatch a node's materialized prompt. `on_first_token` must be invoked
    /// the moment the reply's first output token is observed (before the reply
    /// completes), so the executor can gate first-token-anchored successors.
    async fn dispatch(
        &self,
        node_id: &str,
        messages: GraphPrompt,
        max_tokens: Option<usize>,
        on_first_token: &dyn Fn(),
    ) -> Result<GraphReply<M>>;

    /// Dispatch a request whose messages and core fields have already been
    /// materialized. Existing sinks may retain their message-only override
    /// until their endpoint dialect consumes the optional request fields.
    async fn dispatch_request(
        &self,
        node_id: &str,
        request: MaterializedGraphRequest,
        on_first_token: &dyn Fn(),
    ) -> Result<GraphReply<M>> {
        self.dispatch(node_id, request.prompt, request.max_tokens, on_first_token)
            .await
    }

    /// Dispatch one fully materialized request with trace lifecycle provenance.
    ///
    /// The default preserves the existing generic sink contract. Native sinks
    /// override it to retain the typed request fields and metric partition.
    async fn dispatch_request_with_context(
        &self,
        node_id: &str,
        request: MaterializedGraphRequest,
        _context: &GraphDispatchContext,
        options: GraphDispatchOptions,
        on_first_token: &dyn Fn(),
    ) -> Result<GraphReply<M>> {
        let _ = options;
        self.dispatch_request(node_id, request, on_first_token)
            .await
    }

    /// Dispatch with policy-produced directives.
    ///
    /// Existing endpoint implementations remain valid through this default;
    /// sinks with cancellation support override it and consume `options`.
    async fn dispatch_with_options(
        &self,
        node_id: &str,
        messages: GraphPrompt,
        max_tokens: Option<usize>,
        options: GraphDispatchOptions,
        on_first_token: &dyn Fn(),
    ) -> Result<GraphReply<M>> {
        let _ = options;
        self.dispatch(node_id, messages, max_tokens, on_first_token)
            .await
    }
}

/// Serverless test double for any dialect: echoes the last message's wire bytes
/// as lossy UTF-8 text.
pub struct EchoSink;

#[async_trait(?Send)]
impl<M: WireMessage> GraphSink<M> for EchoSink {
    async fn dispatch(
        &self,
        node_id: &str,
        messages: GraphPrompt,
        _max_tokens: Option<usize>,
        on_first_token: &dyn Fn(),
    ) -> Result<GraphReply<M>> {
        // The echo reply is produced instantly, so its first token is now.
        on_first_token();
        let array = messages.message_array()?;
        let messages: Vec<&serde_json::value::RawValue> = serde_json::from_slice(&array)?;
        let last = messages
            .last()
            .map(|message| message.get())
            .unwrap_or_default();
        Ok(GraphReply::from_text(format!("[{node_id}] <= {last}")))
    }
}
