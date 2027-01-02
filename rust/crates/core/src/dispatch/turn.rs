// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The dispatch-ready turn vocabulary: a transport-neutral, scheduler-free
//! request command plus the session/backend abstraction that produces it.
//!
//! These types carry no dataset, tokenizer, or distributed-control-plane
//! dependency — only the `crate::model::exchange` credit/wire vocabulary and
//! `crate::segment_store`'s content-addressed handles. Concrete conversation
//! sourcing (dataset-backed template sampling, materialization) lives above
//! this seam in `aiperf_workloads::multiturn`, which implements [`RuntimeSessionBackend`].

use std::fmt;
use std::rc::Rc;

use crate::model::exchange::credit::TurnAccounting;
use crate::model::exchange::credit::TurnDataPolicy;
use crate::model::exchange::credit::TurnEndpoint;
use crate::model::exchange::credit::TurnResponse;
use crate::model::exchange::endpoint::CurrentTurnBoundary;
use anyhow::Result;
use serde::{Deserialize, Serialize};

/// A validated trace program with its immutable program and content owners.
///
/// Simulator-aware dispatchers resolve ordered deltas only when encoding a
/// backend-specific prompt; ordinary transports never inspect the identities.
#[derive(Clone)]
pub struct StoredTraceHashIds {
    program: crate::segment_store::program::ProgramId,
    programs: std::sync::Arc<crate::segment_store::program::ProgramArena>,
    segments: std::sync::Arc<dyn crate::segment_store::segment::SegmentStore>,
}

/// One handle-bound view of exact authored input token IDs.
///
/// Online materialization uses the same handle to build the vLLM JSON body;
/// Dynamo-offline resolves it directly and bypasses request-body decoding.
#[derive(Clone)]
pub struct StoredRawTokenIds {
    pub(crate) handle: crate::model::exchange::endpoint::Handle,
    pub(crate) segments: std::sync::Arc<dyn crate::segment_store::segment::SegmentStore>,
}

/// A turn awaiting issuance by a timing workload.
#[derive(Clone)]
pub struct TurnToSend {
    /// Execution phase used to build this body or its deferred identity.
    pub credit_phase: crate::model::exchange::credit::CreditPhase,
    /// Stable request id used by measurement observers.
    pub uuid: uuid::Uuid,
    /// Effective wire model when dataset materialization selected or overrode it.
    pub effective_model: Option<String>,
    /// Template identifier.
    pub conversation_id: String,
    /// Runtime session identifier.
    pub x_correlation_id: String,
    /// Correlation identity sent to the backend and metrics association. This
    /// differs from the runtime session id for typed accuracy datasets.
    pub request_correlation_id: String,
    /// Zero-based turn index.
    pub turn_index: usize,
    /// Total turns this runtime session will send.
    pub num_turns: usize,
    /// Resolved session marker, preserved when this turn becomes a routed credit.
    pub cache_bust: Option<crate::model::exchange::cache_bust::CacheBustMarker>,
    /// Concrete accumulated input length used for scheduling and sizing.
    pub input_length: usize,
    /// Measured input token count; absence must survive into metrics.
    pub input_tokens: Option<u64>,
    /// Requested output tokens. Always a concrete sizing hint for buffer/trace
    /// capacity pre-allocation: when composition established no authored
    /// per-turn `max_tokens` (`--osl` never used), this substitutes an
    /// internal default (the dataset's expected OSL, or `1`). See
    /// [`Self::max_output_tokens_authored`] for whether that default applies.
    pub max_output_tokens: usize,
    /// Whether `max_output_tokens` reflects an operator-authored output-length
    /// target rather than the internal buffer-sizing default. Metrics gate
    /// `RequestedOutputSequenceLength`/`OslMismatchDiffPct`/`OslMismatchCount`/
    /// `OslMismatchFullLengthCount`
    /// on this flag to match Python's `RequestedOSLMetric`, which reports
    /// `NoMetricValue` when `--osl` was never authored.
    pub max_output_tokens_authored: bool,
    /// Full OpenAI message history, including captured prior replies.
    pub messages: Vec<crate::model::exchange::wire::OpenAiChatMessage>,
    /// Exact segment-backed request body, when the native dataset seam built it.
    pub request_body: Option<crate::segment_store::body_plan::RequestBody>,
    /// Per-turn HTTP headers.
    pub request_headers: crate::model::exchange::headers::HeaderList,
    /// Per-turn URL query parameters.
    pub request_parameters: crate::model::exchange::query::QueryParams,
    /// Endpoint path selected by the endpoint resolver.
    pub endpoint_path: Option<String>,
    /// Prepared endpoint identity used for execution.
    pub endpoint: TurnEndpoint,
    /// Whether this endpoint returns an SSE stream.
    pub streaming: bool,
    /// Audio duration propagated into ASR metrics.
    pub audio_duration_seconds: Option<f64>,
    /// Exact wire image count from composition, letting dispatch skip a
    /// full-body re-parse for the `num_images` metric. `None` when unknown.
    pub image_count: Option<u32>,
    /// Exact wire choice count from the materialized body plan, when known.
    /// Dispatch must not decode the body again solely to rediscover this fact.
    pub num_choices: Option<u64>,
    /// Absolute trace timestamp for this turn, if any.
    pub timestamp_ms: Option<f64>,
    /// Relative delay for this turn, if any.
    pub delay_ms: Option<f64>,
    /// Source-trace cache identities for a simulator-aware dispatch adapter.
    pub trace_hash_ids: Option<StoredTraceHashIds>,
    /// Exact authored IDs for a token-native backend dispatch adapter.
    pub raw_token_ids: Option<StoredRawTokenIds>,
    /// Content retention/cache/diagnostic policy fixed during materialization.
    pub data_policy: TurnDataPolicy,
    /// Response retention policy the record-collecting dispatch path applies.
    /// Dataset turns set [`crate::model::exchange::transport::ResponseCapture::Auto`],
    /// which keeps the endpoint's existing capture predicate byte-for-byte.
    pub response_capture: crate::model::exchange::transport::ResponseCapture,
    /// Fixed cancellation delay selected at issuance and armed at send-complete.
    pub cancel_after_ns: Option<i64>,
    /// Effective endpoint index, including a continuation's session pin.
    pub url_index: Option<u32>,
    /// Whether this turn's request body was deliberately NOT materialized by the
    /// issuer, leaving the worker that receives the credit to build it from the
    /// resident dataset (`--dispatch centralized`). The body-bearing fields are
    /// placeholders until then; see `aiperf_workloads::multiturn::WorkerMaterializer`.
    pub deferred_body: bool,
    pub session: SampledSession,
    /// Responses API `generate` field: `Some(false)` suppresses inference for
    /// a prewarm turn that only establishes session state.
    pub generate: Option<bool>,
    /// How many trailing items of the endpoint's message array belong to the
    /// current (last authored) turn, plus the merge details a continuation
    /// rewrite must undo. A continuation rewrite keeps exactly that tail.
    pub current_turn_boundary: Option<CurrentTurnBoundary>,
    /// Loader-specific origin label (Weka reconstruction kind, SPEED-Bench
    /// category) carried to `metadata.source_kind` on the exported record.
    /// Deferred-body placeholders carry it from the authored metadata so the
    /// coordinator's issue-time registration attributes the category even
    /// before the worker materializes the body.
    pub source_kind: Option<String>,
    /// Original trace coordinates, never substituted for the session turn index.
    pub replay_source: Option<crate::model::exchange::replay_source::ReplaySource>,
    /// Static DAG nesting level (0 = tree root, parent depth + 1 for branch
    /// children); 0 on every non-DAG turn. Mirrors Python
    /// `TurnToSend.agent_depth`. Carried onto the
    /// [`crate::model::exchange::credit::IssuedCredit`] at issuance and into
    /// `metadata.agent_depth` on the exported record. The agentic replay
    /// workload stamps it onto each sampled session's first turn from the
    /// `TreeSpec` lineage (see `aiperf_workloads::phase_decision::agentic_replay`);
    /// every other loader leaves the root defaults.
    pub agent_depth: u32,
    /// Parent session's runtime correlation id for a DAG branch child; `None`
    /// for roots and non-DAG turns. Mirrors Python
    /// `TurnToSend.parent_correlation_id`.
    pub parent_correlation_id: Option<String>,
    /// Whether the incoming authored branch is SPAWN. Roots and FORK children
    /// are false; placement never infers this from shared-root metadata.
    pub is_spawn: bool,
    /// Lineage root's correlation id; `None` when this turn is itself the
    /// root. Mirrors Python `TurnToSend.root_correlation_id`.
    pub root_correlation_id: Option<String>,
    /// Session-accounting class selecting the issuance-counter arm; see
    /// [`TurnAccounting`] for the stamping rules and the agentic-replay
    /// divergence.
    pub accounting: TurnAccounting,
    /// Pre-rendered cache-bust marker text applied to this session's history,
    /// whitespace edges included (oracle `Credit.cache_bust_marker`). Stamped
    /// by the agentic driver from the tree's retained mint; `None` when
    /// cache-bust is disabled. Exported verbatim as the raw record's top-level
    /// `cache_bust_marker` — including for turns whose dispatch fails before a
    /// payload exists.
    pub cache_bust_marker: Option<String>,
    /// Marker placement as the oracle `CacheBustTarget` snake value (`Credit`
    /// `cache_bust_target`); present exactly when `cache_bust_marker` is.
    pub cache_bust_target: Option<String>,
    /// True when a loop scenario sends this request for load, not for
    /// measurement (oracle `TurnToSend.outside_slice`). Carried into the
    /// record's `metadata.outside_slice`: the record is still exported but
    /// kept out of every aggregate metric. `false` for every other workload.
    pub outside_slice: bool,
    /// The loop lane whose measured slice holds this request (oracle
    /// `TurnToSend.slice_lane`); `None` outside a slice and for every other
    /// workload. Rate metrics divide by the mean span of these lanes.
    pub slice_lane: Option<u32>,
    /// Generation limit this turn was built under in place of the dataset's
    /// (oracle `RecordContext.max_tokens_override`): the
    /// [`TurnBuildOptions::output_token_limit`] the build applied, `None` when
    /// the authored cap stands. A one-token override marks a priming request
    /// whose reply may carry no content at all; see
    /// [`Self::asks_for_one_token`].
    pub output_token_limit_override: Option<std::num::NonZeroU32>,
}

impl fmt::Debug for TurnToSend {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let request_body = self.request_body.as_ref().map(|body| match body {
            crate::segment_store::body_plan::RequestBody::Wire(bytes) => {
                format!("wire({} bytes)", bytes.len())
            }
            crate::segment_store::body_plan::RequestBody::Views(body) => {
                format!("views({} bytes)", bytes::Buf::remaining(body))
            }
            crate::segment_store::body_plan::RequestBody::Plan(_) => "plan".to_owned(),
            crate::segment_store::body_plan::RequestBody::WebSocket(plan) => {
                format!("websocket({} messages)", plan.messages().len())
            }
            crate::segment_store::body_plan::RequestBody::Value(_) => "value".to_owned(),
        });
        formatter
            .debug_struct("TurnToSend")
            .field("credit_phase", &self.credit_phase)
            .field("uuid", &self.uuid)
            .field("turn_index", &self.turn_index)
            .field("input_length", &self.input_length)
            .field("max_output_tokens", &self.max_output_tokens)
            .field("message_count", &self.messages.len())
            .field("request_body", &request_body)
            .field(
                "request_header_names",
                &self.request_headers.keys().collect::<Vec<_>>(),
            )
            .field(
                "request_parameter_names",
                &self.request_parameters.keys().collect::<Vec<_>>(),
            )
            .field(
                "endpoint_path",
                &self.endpoint_path.as_deref().map(|_| "<redacted>"),
            )
            .field("endpoint", &self.endpoint)
            .field("streaming", &self.streaming)
            .finish()
    }
}

impl TurnToSend {
    /// Whether this is the session's final root turn.
    pub fn is_final_turn(&self) -> bool {
        !self.session.backend.is_owner_managed() && self.turn_index + 1 >= self.num_turns
    }

    /// Whether this turn was sent with a one-token generation override, as a
    /// priming request is (oracle `ParsedResponseRecord.asked_for_one_token`).
    /// A reasoning parser may hold that one token back, so a reply with no
    /// content is a valid answer to it rather than an invalid inference result.
    pub fn asks_for_one_token(&self) -> bool {
        self.output_token_limit_override == std::num::NonZeroU32::new(1)
    }

    /// Build an `IssuedCredit` from this fully materialized turn.
    pub fn to_issued_credit(
        &self,
        id: u64,
        issued_ns: i64,
        url_index: Option<u32>,
    ) -> crate::model::exchange::credit::IssuedCredit {
        let mut credit = crate::model::exchange::credit::IssuedCredit::from_fields(
            id,
            issued_ns,
            self.uuid,
            self.conversation_id.clone(),
            self.x_correlation_id.clone(),
            self.request_correlation_id.clone(),
            self.turn_index,
            self.num_turns,
            self.input_length,
            self.input_tokens,
            self.max_output_tokens,
            self.cancel_after_ns,
            url_index,
            self.agent_depth,
            self.parent_correlation_id.clone(),
            self.root_correlation_id.clone(),
            self.accounting,
        );
        credit.cache_bust = self.cache_bust.clone();
        credit.replay_source = self.replay_source.clone();
        credit.cache_bust_marker = self.cache_bust_marker.clone();
        credit.cache_bust_target = self.cache_bust_target.clone();
        credit.outside_slice = self.outside_slice;
        credit.slice_lane = self.slice_lane;
        credit.asks_for_one_token = self.asks_for_one_token();
        credit.is_prewarm = self.generate == Some(false);
        credit
    }
}

/// Metadata and static user content for one turn in a conversation template.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TurnMetadata {
    /// Absolute trace timestamp in milliseconds, when present.
    pub timestamp_ms: Option<f64>,
    /// Relative think time after the previous response, in milliseconds.
    pub delay_ms: Option<f64>,
    /// Source-trace cache identities retained for offline simulator adapters.
    #[serde(default)]
    pub trace_hash_ids: Option<crate::segment_store::program::ProgramId>,
    /// User message placed on the wire for this turn.
    pub prompt_text: String,
    /// Input-token accounting for this static user message.
    pub input_length: usize,
    /// Maximum output tokens requested for this turn.
    pub max_output_tokens: usize,
    /// Loader-specific origin label (SPEED-Bench category), retained on the
    /// scheduling projection so both the materializing and the deferred
    /// issuance paths can stamp it onto the record.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_kind: Option<String>,
    /// Original trace coordinates, never substituted for the session turn index.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replay_source: Option<crate::model::exchange::replay_source::ReplaySource>,
}

impl TurnMetadata {
    /// Build one turn with no trace timing metadata.
    pub fn untimed(
        prompt_text: impl Into<String>,
        input_length: usize,
        max_output_tokens: usize,
    ) -> Self {
        Self {
            timestamp_ms: None,
            delay_ms: None,
            trace_hash_ids: None,
            prompt_text: prompt_text.into(),
            input_length,
            max_output_tokens,
            source_kind: None,
            replay_source: None,
        }
    }
}

/// Reply whose capture accounting has crossed the preparation boundary.
///
/// Only awaiting [`ReplyCapturePreparation`] produces this value, so synchronous
/// continuation APIs cannot accidentally receive an unprepared transport reply.
///
/// ```compile_fail,E0308
/// use aiperf_core::model::exchange::credit::{CreditPhase, TurnResponse};
/// use aiperf_core::dispatch::turn::{SampledSession, TurnBuildOptions, TurnToSend};
/// fn missing_prepare(
///     session: &SampledSession,
///     turn: &TurnToSend,
///     reply: TurnResponse,
///     phase: CreditPhase,
/// ) {
///     session.build_next_turn(turn, reply, TurnBuildOptions { phase, ..Default::default() });
/// }
/// ```
///
/// The same call accepts a prepared reply and an explicitly typed phase:
///
/// ```no_run
/// use aiperf_core::model::exchange::credit::CreditPhase;
/// use aiperf_core::dispatch::turn::{PreparedTurnResponse, SampledSession, TurnBuildOptions, TurnToSend};
/// fn prepared_reply(
///     session: &SampledSession,
///     turn: &TurnToSend,
///     reply: PreparedTurnResponse,
///     phase: CreditPhase,
/// ) {
///     let _ = session.build_next_turn(turn, reply, TurnBuildOptions { phase, ..Default::default() });
/// }
/// ```
#[derive(Debug)]
pub struct PreparedTurnResponse(TurnResponse);

impl PreparedTurnResponse {
    /// Inspect the prepared reply without changing its accounting.
    pub fn response(&self) -> &TurnResponse {
        &self.0
    }

    /// Consume the reply at the synchronous capture boundary.
    pub fn into_response(self) -> TurnResponse {
        self.0
    }
}

/// Owned reply preparation, allocation-free when no count needs awaiting.
pub enum ReplyCapturePreparation {
    /// Accounting is already available, or this reply needs no capture.
    Ready(Option<Result<TurnResponse>>),
    /// Accounting is pending on the tokenize pool.
    Pending(std::pin::Pin<Box<dyn std::future::Future<Output = Result<TurnResponse>>>>),
}

impl ReplyCapturePreparation {
    /// Prepare an already-accounted or non-captured reply without allocating.
    pub fn ready(response: TurnResponse) -> Self {
        Self::Ready(Some(Ok(response)))
    }

    /// Carry a source lookup failure without allocating a future.
    pub fn failed(error: anyhow::Error) -> Self {
        Self::Ready(Some(Err(error)))
    }

    /// Own an asynchronous count without retaining a source/session borrow.
    pub fn pending(
        future: impl std::future::Future<Output = Result<TurnResponse>> + 'static,
    ) -> Self {
        Self::Pending(Box::pin(future))
    }
}

impl std::future::Future for ReplyCapturePreparation {
    type Output = Result<PreparedTurnResponse>;

    #[expect(
        clippy::expect_used,
        reason = "Future contract: polling again after Ready is a caller bug, and the \
                  standard response to it is a panic"
    )]
    fn poll(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        match &mut *self {
            Self::Ready(result) => std::task::Poll::Ready(
                result
                    .take()
                    .expect("reply preparation is polled only until ready")
                    .map(PreparedTurnResponse),
            ),
            Self::Pending(future) => future
                .as_mut()
                .poll(cx)
                .map(|result| result.map(PreparedTurnResponse)),
        }
    }
}

/// Result of offering an immutable scalar to one runtime session backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionValueBinding {
    /// The declared value was installed or was already bound identically.
    Bound,
    /// This conversation has no consumer for this key.
    Unused,
    /// This backend cannot honor session scalar bindings.
    Unsupported,
}

/// Authority for a request's resolved ordinary marker, never a mint instruction.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CacheBustBinding<'a> {
    /// Use the sampled source's retained marker.
    #[default]
    Source,
    /// Use exactly this routed credit's value, including authoritative absence.
    Resolved(Option<&'a crate::model::exchange::cache_bust::CacheBustMarker>),
}

/// Invocation-only request representation and generation bindings.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TurnBuildOptions<'a> {
    /// Active execution phase used to format the request or deferred identity.
    pub phase: crate::model::exchange::credit::CreditPhase,
    /// Bind an existing numeric output slot; `None` keeps the authored cap.
    pub output_token_limit: Option<std::num::NonZeroU32>,
    /// Source-retained or authoritative worker-credit marker for this invocation.
    pub cache_bust: CacheBustBinding<'a>,
    /// Identity already minted by the coordinate-owning scheduler. Dataset
    /// builders must preserve it rather than allocate a second identity.
    pub request_id: Option<uuid::Uuid>,
}

/// Produces [`TurnToSend`]s for one sampled runtime session.
///
/// Implemented by `aiperf_workloads::multiturn`'s dataset-backed conversation sourcing;
/// this trait itself carries no dataset or tokenizer dependency.
pub trait RuntimeSessionBackend: fmt::Debug {
    /// Whether later requests may use the server's live response history.
    /// Dataset backends disable this for verbatim/recorded context modes.
    fn allows_response_chaining(&self) -> bool {
        true
    }

    /// Whether the session owner, rather than a physical final return, closes
    /// transport state. This runtime-only fact is not serialized.
    fn is_owner_managed(&self) -> bool {
        false
    }

    /// Whether conversation-walking state has been built (see
    /// [`SampledSession::has_walking_state`]). Backends with no lazy state
    /// report `true`.
    fn has_walking_state(&self) -> bool {
        true
    }

    /// Install a declared immutable scalar without forcing lazy walking state.
    fn bind_session_value(
        &self,
        _key: crate::segment_store::program::SpliceKey,
        _value: &[u8],
    ) -> Result<SessionValueBinding> {
        Ok(SessionValueBinding::Unsupported)
    }

    /// Every scalar bound through [`Self::bind_session_value`], in key order.
    ///
    /// A controller that routes a built turn to another process as identity
    /// only reads these back so the executing side can rebind them before it
    /// rebuilds the same body. Backends that bind nothing keep the empty default.
    fn bound_session_values(&self) -> Vec<(crate::segment_store::program::SpliceKey, Vec<u8>)> {
        Vec::new()
    }

    fn available_turns(&self) -> usize;

    /// Reformat an unissued current turn for a new active phase without walking,
    /// resampling, capturing a reply, or changing its scheduling identity.
    fn reformat_current_turn(&self, turn: &mut TurnToSend, options: TurnBuildOptions)
    -> Result<()>;

    fn build_first_turn(
        &self,
        owner: &SampledSession,
        max_turns: Option<usize>,
        options: TurnBuildOptions,
    ) -> Result<TurnToSend>;
    fn build_turn_at(
        &self,
        owner: &SampledSession,
        start_index: usize,
        max_turns: Option<usize>,
        options: TurnBuildOptions,
    ) -> Result<TurnToSend>;
    fn next_metadata(&self, turn_index: usize) -> Result<TurnMetadata>;

    /// Prepare counts before synchronous session mutation; the await must not
    /// retain a worker-local session borrow.
    fn prepare_reply_capture(&self, response: TurnResponse) -> ReplyCapturePreparation {
        ReplyCapturePreparation::ready(response)
    }

    fn build_next_turn(
        &self,
        owner: &SampledSession,
        current: &TurnToSend,
        response: PreparedTurnResponse,
        options: TurnBuildOptions,
    ) -> Result<TurnToSend>;

    /// Build turn `index` given the preceding turn's `response`, without
    /// requiring the full `TurnToSend` of the preceding turn. Used by
    /// `ConversationSource::next_turn_by_id` which only has `IssuedCredit`.
    fn build_next_turn_at(
        &self,
        owner: &SampledSession,
        index: usize,
        num_turns: usize,
        response: PreparedTurnResponse,
        options: TurnBuildOptions,
    ) -> Result<TurnToSend>;

    /// Build turn `index`'s scheduling identity WITHOUT materializing its
    /// request body, for a placement that materializes on the worker.
    ///
    /// The body-bearing fields come out as placeholders and `deferred_body` is
    /// set; `input_length`/`max_output_tokens` are filled from authored metadata
    /// so issuer-side accounting is unchanged, and the worker replaces them with
    /// what it actually built. The default materializes as usual, so a backend
    /// with no worker-side materializer keeps working unchanged.
    fn build_deferred_turn_at(
        &self,
        owner: &SampledSession,
        index: usize,
        max_turns: Option<usize>,
        options: TurnBuildOptions,
    ) -> Result<TurnToSend> {
        self.build_turn_at(owner, index, max_turns, options)
    }
}

/// A sampled runtime session for one reusable conversation template.
#[derive(Clone)]
pub struct SampledSession {
    /// Template identifier.
    pub conversation_id: String,
    /// Runtime session identifier used for scheduling and sticky routing.
    pub x_correlation_id: String,
    pub backend: Rc<dyn RuntimeSessionBackend>,
}

impl fmt::Debug for SampledSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SampledSession")
            .field("conversation_id", &self.conversation_id)
            .field("x_correlation_id", &"<redacted>")
            .field("turns", &self.backend.available_turns())
            .finish()
    }
}

impl SampledSession {
    /// Bind a scalar before selecting any request; no body rewriting is implied.
    pub fn bind_session_value(
        &self,
        key: crate::segment_store::program::SpliceKey,
        value: &[u8],
    ) -> Result<SessionValueBinding> {
        self.backend.bind_session_value(key, value)
    }

    /// Whether this session has built its conversation-walking state yet.
    ///
    /// An identity-only credit must not construct state the worker will
    /// build for itself: eager construction costs one thread's throughput.
    pub fn has_walking_state(&self) -> bool {
        self.backend.has_walking_state()
    }

    /// Number of turns available in the sampled template.
    pub fn available_turns(&self) -> usize {
        self.backend.available_turns()
    }

    /// Build the first turn, clamping virtual history to the sampled template.
    pub fn build_first_turn(
        &self,
        max_turns: Option<usize>,
        options: TurnBuildOptions,
    ) -> Result<TurnToSend> {
        self.backend.build_first_turn(self, max_turns, options)
    }

    /// Build turn `index`'s scheduling identity without materializing its
    /// request body, leaving that to the worker the credit is routed to
    /// (see [`RuntimeSessionBackend::build_deferred_turn_at`]).
    pub fn build_deferred_turn(
        &self,
        index: usize,
        max_turns: Option<usize>,
        options: TurnBuildOptions,
    ) -> Result<TurnToSend> {
        self.backend
            .build_deferred_turn_at(self, index, max_turns, options)
    }

    /// Jump-resume the session at `start_index`, reconstructing the recorded
    /// 0..=`start_index` context directly from the dataset, and materialize that turn
    /// with `turn_index == start_index`.
    ///
    /// `build_turn_at(0, max_turns, options)` is identical to
    /// [`build_first_turn`](Self::build_first_turn). Non-zero resume is only faithful
    /// for context modes whose context is self-contained in the recorded conversation
    /// (see `ConversationSession::seek_to`); live-reply-capture modes
    /// fail closed. This is the primitive the accelerated-cache-warmup workload uses
    /// to start a lane at a runtime-determined drained frontier without replaying
    /// every prior turn's dispatch.
    pub fn build_turn_at(
        &self,
        start_index: usize,
        max_turns: Option<usize>,
        options: TurnBuildOptions,
    ) -> Result<TurnToSend> {
        self.backend
            .build_turn_at(self, start_index, max_turns, options)
    }

    pub fn next_metadata(&self, turn_index: usize) -> Result<TurnMetadata> {
        self.backend.next_metadata(turn_index)
    }

    pub fn build_next_turn(
        &self,
        current: &TurnToSend,
        response: PreparedTurnResponse,
        options: TurnBuildOptions,
    ) -> Result<TurnToSend> {
        self.backend
            .build_next_turn(self, current, response, options)
    }
}

#[cfg(test)]
mod debug_redaction_tests {
    use super::*;
    use crate::model::exchange::credit::{PreparedEndpointReference, TurnAccounting};
    use crate::model::exchange::endpoint_models::EndpointKey;
    use crate::model::exchange::headers::HeaderList;
    use crate::model::exchange::wire::OpenAiChatMessage;

    #[derive(Debug)]
    struct DebugBackend;

    impl RuntimeSessionBackend for DebugBackend {
        fn available_turns(&self) -> usize {
            1
        }

        fn reformat_current_turn(
            &self,
            _turn: &mut TurnToSend,
            _options: TurnBuildOptions,
        ) -> Result<()> {
            panic!("Debug formatting does not reformat a turn")
        }

        fn build_first_turn(
            &self,
            _owner: &SampledSession,
            _max_turns: Option<usize>,
            _options: TurnBuildOptions,
        ) -> Result<TurnToSend> {
            panic!("Debug formatting does not build a turn")
        }

        fn build_turn_at(
            &self,
            _owner: &SampledSession,
            _start_index: usize,
            _max_turns: Option<usize>,
            _options: TurnBuildOptions,
        ) -> Result<TurnToSend> {
            panic!("Debug formatting does not build a turn")
        }

        fn next_metadata(&self, _turn_index: usize) -> Result<TurnMetadata> {
            panic!("Debug formatting does not load metadata")
        }

        fn build_next_turn(
            &self,
            _owner: &SampledSession,
            _current: &TurnToSend,
            _response: PreparedTurnResponse,
            _options: TurnBuildOptions,
        ) -> Result<TurnToSend> {
            panic!("Debug formatting does not build a turn")
        }

        fn build_next_turn_at(
            &self,
            _owner: &SampledSession,
            _index: usize,
            _num_turns: usize,
            _response: PreparedTurnResponse,
            _options: TurnBuildOptions,
        ) -> Result<TurnToSend> {
            panic!("Debug formatting does not build a turn")
        }
    }

    fn sampled_session() -> SampledSession {
        SampledSession {
            conversation_id: "conversation".into(),
            x_correlation_id: "sampled-session-secret".into(),
            backend: Rc::new(DebugBackend),
        }
    }

    fn turn_to_send() -> TurnToSend {
        TurnToSend {
            credit_phase: crate::model::exchange::credit::CreditPhase::Profiling,
            uuid: uuid::Uuid::nil(),
            effective_model: Some("model".into()),
            conversation_id: "conversation".into(),
            x_correlation_id: "turn-session-secret".into(),
            request_correlation_id: "request-correlation-secret".into(),
            turn_index: 0,
            num_turns: 1,
            cache_bust: None,
            input_length: 1,
            input_tokens: Some(1),
            max_output_tokens: 1,
            max_output_tokens_authored: true,
            messages: vec![OpenAiChatMessage::user("prompt-secret")],
            request_body: None,
            request_headers: HeaderList::from([("X-Tenant", "header-secret")]),
            request_parameters: crate::model::exchange::query::QueryParams::new(),
            endpoint_path: Some("/endpoint-secret".into()),
            endpoint: TurnEndpoint::Prepared(PreparedEndpointReference {
                key: EndpointKey::from_index(0),
                endpoint_id: "chat".parse().unwrap(),
            }),
            streaming: false,
            audio_duration_seconds: None,
            image_count: None,
            num_choices: None,
            timestamp_ms: None,
            delay_ms: None,
            trace_hash_ids: None,
            raw_token_ids: None,
            data_policy: TurnDataPolicy::ordinary(),
            response_capture: crate::model::exchange::transport::ResponseCapture::Auto,
            cancel_after_ns: None,
            url_index: None,
            deferred_body: false,
            session: sampled_session(),
            generate: None,
            current_turn_boundary: None,
            source_kind: None,
            replay_source: None,
            agent_depth: 0,
            parent_correlation_id: None,
            is_spawn: false,
            root_correlation_id: None,
            accounting: TurnAccounting::Session,
            cache_bust_marker: None,
            cache_bust_target: None,
            outside_slice: false,
            slice_lane: None,
            output_token_limit_override: None,
        }
    }

    #[test]
    fn turn_debug_hides_message_header_session_and_endpoint_values() {
        let debug = format!("{:?}", turn_to_send());
        // A derived or value-rendering Debug implementation exposes every one
        // of these canaries, so each assertion fails if its field regresses.
        for canary in [
            "prompt-secret",
            "header-secret",
            "turn-session-secret",
            "request-correlation-secret",
            "sampled-session-secret",
            "endpoint-secret",
        ] {
            assert!(!debug.contains(canary), "{canary} leaked in {debug}");
        }
        assert!(debug.contains("message_count: 1"), "{debug}");
        assert!(
            debug.contains("request_header_names: [\"X-Tenant\"]"),
            "{debug}"
        );
        assert!(
            debug.contains("endpoint_path: Some(\"<redacted>\")"),
            "{debug}"
        );
    }

    #[test]
    fn sampled_session_debug_hides_runtime_session_id() {
        let debug = format!("{:?}", sampled_session());
        assert!(!debug.contains("sampled-session-secret"), "{debug}");
        assert!(
            debug.contains("x_correlation_id: \"<redacted>\""),
            "{debug}"
        );
        assert!(debug.contains("turns: 1"), "{debug}");
    }
}

impl StoredTraceHashIds {
    /// Validate a trace-only root against the exact owners retained for dispatch.
    pub fn new(
        program: crate::segment_store::program::ProgramId,
        programs: std::sync::Arc<crate::segment_store::program::ProgramArena>,
        segments: std::sync::Arc<dyn crate::segment_store::SegmentStore>,
    ) -> Result<Self> {
        programs.validate_trace_hash_ids(program, segments.as_ref())?;
        Ok(Self {
            program,
            programs,
            segments,
        })
    }

    /// Resolve signed identities in program-prefix order, preserving duplicates.
    pub fn resolve(&self) -> Result<(Vec<i64>, usize)> {
        Ok(self
            .programs
            .resolve_trace_hash_ids(self.program, self.segments.as_ref())?)
    }

    /// Program identity within this pinned arena, not a content handle.
    pub const fn program(&self) -> crate::segment_store::program::ProgramId {
        self.program
    }

    /// Whether a cached prototype names this exact immutable owner pair and root.
    pub fn same_source(&self, other: &Self) -> bool {
        self.program == other.program
            && std::sync::Arc::ptr_eq(&self.programs, &other.programs)
            && std::sync::Arc::ptr_eq(&self.segments, &other.segments)
    }
}

impl fmt::Debug for StoredTraceHashIds {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("StoredTraceHashIds")
            .field("program", &self.program)
            .finish_non_exhaustive()
    }
}

impl StoredRawTokenIds {
    pub fn new(
        handle: crate::model::exchange::endpoint::Handle,
        segments: std::sync::Arc<dyn crate::segment_store::SegmentStore>,
    ) -> Self {
        Self { handle, segments }
    }

    /// Resolve the validated, non-empty raw token sequence.
    pub fn resolve(&self) -> anyhow::Result<&[u32]> {
        match self.segments.required_node(self.handle)?.metadata {
            crate::segment_store::segment::ContentMetadata::TokenIds { token_ids }
                if !token_ids.is_empty() =>
            {
                Ok(token_ids)
            }
            payload => anyhow::bail!(
                "segment {} contains {}, expected non-empty token-ids",
                self.handle,
                payload.kind().kind_name()
            ),
        }
    }

    /// Dense segment handle retained for diagnostics and tests.
    pub const fn handle(&self) -> crate::model::exchange::endpoint::Handle {
        self.handle
    }
}

impl fmt::Debug for StoredRawTokenIds {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("StoredRawTokenIds")
            .field("handle", &self.handle)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod stored_trace_tests {
    use super::StoredTraceHashIds;
    use crate::segment_store::LayeredSegmentBuilder;
    use crate::segment_store::program::{ProgramBuilder, PromptItem};

    fn trace(first: &[i64], second: &[i64]) -> StoredTraceHashIds {
        let mut store = LayeredSegmentBuilder::new();
        let mut programs = ProgramBuilder::new();
        let delta = store.intern_trace_hash_ids(first, 8).unwrap();
        let prefix = programs
            .node(None, &[PromptItem::TraceHashIds(delta)], 0, 0, &store)
            .unwrap();
        let delta = store.intern_trace_hash_ids(second, 8).unwrap();
        let root = programs
            .node(
                Some(prefix),
                &[PromptItem::TraceHashIds(delta)],
                0,
                0,
                &store,
            )
            .unwrap();
        let snapshot = store.freeze_with_programs(&mut programs).unwrap();
        StoredTraceHashIds::new(root, snapshot.programs, snapshot.store).unwrap()
    }

    #[test]
    fn trace_pins_preserve_signed_order_and_duplicate_identities() {
        let trace = trace(&[-1, 7, 7], &[0, -9]);
        assert_eq!(trace.resolve().unwrap(), (vec![-1, 7, 7, 0, -9], 8));
        assert!(trace.same_source(&trace.clone()));
    }

    #[test]
    fn equal_program_ordinals_do_not_alias_different_pinned_arenas() {
        let first = trace(&[1], &[2]);
        let second = trace(&[3], &[4]);
        assert_eq!(first.program(), second.program());
        assert!(!first.same_source(&second));
        assert_eq!(first.resolve().unwrap().0, vec![1, 2]);
        assert_eq!(second.resolve().unwrap().0, vec![3, 4]);
        assert!(
            StoredTraceHashIds::new(
                first.program(),
                first.programs.clone(),
                std::sync::Arc::new(crate::segment_store::LayeredSegmentStore::default()),
            )
            .is_err()
        );
    }
}
