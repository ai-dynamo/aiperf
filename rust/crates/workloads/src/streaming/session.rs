// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Run-scoped session coordination and bounded action-output contracts.

use std::{any::Any, cell::RefCell, rc::Rc};

use async_trait::async_trait;
use serde::Serialize;
use serde_json::value::RawValue;

use aiperf_core::segment_store::LayeredSegmentBuilder;

use super::{
    action::ActionExecutionEvent,
    budget::StreamingResourceBudget,
    failure::StreamingIssueReporterHandle,
    format::{SessionWatermark, StreamingFormatDescriptor},
    identity::{ContentDigest, ImmutableObjectIdentity, SessionCausalFrontier},
    progress::StreamRunIdentity,
    source::SourceSeal,
    unit::{ExecutableDatasetAction, StreamingSessionFragment},
};

pub use super::failure::{SessionCoordinatorError, SessionFailureCode};

mod reliability_view_seal {
    pub trait SessionQuarantineTombstoneView {}
}

mod host;
// This re-export stays `#[cfg(test)]`-gated;
// `session_proof_reexport_is_test_only` (below) pins that gating.
#[allow(unused_imports)]
#[cfg(test)]
pub(crate) use host::CheckedSessionQuarantineTombstoneView;

/// Session closure proofs and bounded causality policies.
pub mod closure;
/// Cross-partition conversation session program.
pub mod conversation;

pub use closure::{
    MissingPredecessorPolicy, ProducerTreeClosureTracker, SessionCausalityLimits,
    SessionClosureDecision, SessionClosureEvidence, SessionClosurePolicy,
    SessionQuarantineClosureProof, WholeProducerTreeClosureReceipt, validate_session_limits,
};
pub use host::tombstones::{SessionQuarantineTombstone, SessionQuarantineTombstoneMap};

/// Append-only cross-chunk agent and graph session program.
pub mod agent_graph;

/// Trie-based windowed lowering session program.
pub mod trie;

/// Borrowed checked view of the session owner's retained quarantine tombstones.
///
/// Implementations are sealed to session-host child modules. An adapter cannot
/// fabricate a detached tombstone map:
///
/// ```compile_fail,E0277
/// # use aiperf_workloads::streaming::{
/// #     progress::StreamRunIdentity,
/// #     identity::ContentDigest,
/// #     session::SessionQuarantineTombstoneView,
/// # };
/// struct Forged;
/// impl SessionQuarantineTombstoneView for Forged {
///     fn run(&self) -> &StreamRunIdentity { unimplemented!() }
///     fn tombstone_root(&self) -> ContentDigest { unimplemented!() }
///     fn revision(&self) -> u64 { 0 }
///     fn canonical_encoded_entries(&self) -> &[u8] { &[] }
/// }
/// ```
///
/// The concrete host proof is not nameable outside the session-host subtree:
///
/// ```compile_fail,E0603
/// # use aiperf_workloads::streaming::session::host::CheckedSessionQuarantineTombstoneView;
/// fn main() {}
/// ```
pub trait SessionQuarantineTombstoneView:
    reliability_view_seal::SessionQuarantineTombstoneView
{
    /// Borrow the logical run owning the retained tombstones.
    fn run(&self) -> &StreamRunIdentity;

    /// Return the content-addressed root of the retained tombstone map.
    fn tombstone_root(&self) -> ContentDigest;

    /// Return the monotonic checked view revision.
    fn revision(&self) -> u64;

    /// Borrow the canonical compact tombstone entries.
    fn canonical_encoded_entries(&self) -> &[u8];
}

/// Immutable registry metadata for one session-program implementation.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct StreamingSessionProgramDescriptor {
    /// Stable registry identifier.
    pub id: &'static str,
    /// Human-readable implementation description.
    pub description: &'static str,
    /// Canonical fragment schemas accepted by this program.
    pub fragment_input_schemas: &'static [&'static str],
    /// Action schemas the program can emit.
    pub action_schemas: &'static [&'static str],
    /// Exact completeness proofs that can close session state.
    pub closure: &'static [SessionClosureCapability],
    /// Session retained-state requirement.
    pub retention: SessionStateRetention,
    /// Session ownership placement supported by the program.
    pub placement: SessionPlacement,
    /// Whether coordination can run under a virtual clock.
    pub supports_virtual_clock: bool,
}

/// Completeness evidence sufficient to close a session.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionClosureCapability {
    /// An explicit terminal record closes the session.
    ExplicitClose,
    /// A monotonic producer sequence proves closure.
    MonotonicSequence,
    /// A hard event-time watermark proves closure.
    HardWatermark,
    /// A finite source seal proves closure.
    FiniteSeal,
    /// A complete source order permits a final sorted pass.
    CompleteSortedRun,
    /// Inactivity closes a session with explicitly lossy semantics.
    LossyInactivity,
}

/// Session-program retained-state requirement.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionStateRetention {
    /// Active session state has a validated memory bound.
    BoundedMemory,
    /// Active session state has validated spill authority.
    BoundedSpill,
    /// The complete input must remain resident.
    ResidentInput,
}

/// Session-program placement behavior.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionPlacement {
    /// All canonical session state remains controller-local.
    ControllerCanonical,
    /// Stable sessions may be routed to fenced worker owners.
    RoutedByStableSession,
}

/// Type-erased, strictly validated session-program configuration.
pub trait ValidatedStreamingSessionProgramConfig: std::fmt::Debug + Send + Sync {
    /// Borrow the concrete startup-only value.
    fn as_any(&self) -> &dyn Any;

    /// Consume the concrete startup-only value.
    fn into_any(self: Box<Self>) -> Box<dyn Any + Send + Sync>;
}

impl<T> ValidatedStreamingSessionProgramConfig for T
where
    T: Any + std::fmt::Debug + Send + Sync,
{
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any + Send + Sync> {
        self
    }
}

/// Host-owned session-program preparation context.
pub struct StreamingSessionPrepareContext {
    /// Semantic digest of the complete validated session program.
    pub program_semantic_digest: ContentDigest,
    /// Logical run owning every prepared coordinator.
    pub run: StreamRunIdentity,
    /// Semantic namespace of the selected stream.
    pub stream_semantic_digest: ContentDigest,
    /// Immutable source authority the selected stream reads.
    ///
    /// Paired with `stream_semantic_digest` this is the exact input domain that
    /// keys retained quarantine tombstones, so it cannot be discovered from a
    /// single fragment's partition.
    pub source_identity: ImmutableObjectIdentity,
    /// Budget charged for live session state.
    pub session_state_budget: StreamingResourceBudget,
    /// Host-owned reliability issue reporting boundary.
    pub issue_reporter: StreamingIssueReporterHandle,
    /// Shared layered segment builder for transcript interning.
    ///
    /// The coordinator borrows mutably to intern transcript entries; the
    /// action submitter publishes both writers before visiting programs. The
    /// pipeline `LocalSet` guarantees they never overlap, and a coordinator
    /// must not hold either writer borrow across a suspension point — the
    /// run's freeze scheduler publishes through them on cadence. See
    /// [`StreamingSessionCoordinator`].
    pub builder: Rc<RefCell<LayeredSegmentBuilder>>,
    /// Shared program writer paired with the content writer.
    pub programs: Rc<RefCell<aiperf_core::segment_store::program::ProgramBuilder>>,
    /// Tokenizer for corpus content synthesis (e.g. recorded-trace block
    /// reconstruction). Coordinators that reconstruct prompt content from
    /// block hashes use this rather than a stub.
    pub tokenizer: std::sync::Arc<dyn aiperf_core::model::exchange::TextTokenizer>,
    /// Dialect-erased handle onto a dialect-bound `TraceExecutor` already
    /// running for this stream, if the run configured genuine graph
    /// dispatch for it.
    ///
    /// `None` for every ordinary streaming run: the host does not
    /// construct a `TraceExecutor`/`GraphSink` for a streaming session, so
    /// coordinators fall back to their flat, ungated `DatasetActionV1`
    /// dispatch through `aiperf_engine::request::streaming_action_binding::ScheduledRequestActionSinkFactory`. A coordinator
    /// that discovers new graph structure (nodes/edges/channels) folds it
    /// through this handle instead of (or in addition to) emitting a flat
    /// action when it is `Some`, so real firing-gate delays are honored.
    pub graph_window_sink: Option<Rc<dyn crate::streaming::graph_dispatch::GraphWindowSink>>,
    /// Per-node metadata cache shared with the sink behind `graph_window_sink`.
    ///
    /// `None` whenever `graph_window_sink` is `None`. When set, the coordinator
    /// must insert each accepted node's `LlmNode` here transactionally with the
    /// window it folds through `extend_window`: the sink reads the node's
    /// authored input-token count and its per-conversation identity from this
    /// cache, and neither is recoverable from the materialized request.
    pub graph_node_metadata: Option<super::graph_dispatch::GraphNodeMetadataCache>,
}

/// Startup session-program validation and preparation contract.
pub trait StreamingSessionProgramFactory: std::fmt::Debug + Send + Sync {
    /// Describe the exact compiled session program.
    fn descriptor(&self) -> &'static StreamingSessionProgramDescriptor;

    /// Strictly decode and validate session-owned configuration.
    fn validate(
        &self,
        authored: &RawValue,
        format: &StreamingFormatDescriptor,
        workload: &aiperf_core::model::exchange::catalog::WorkloadDescriptor,
    ) -> Result<Box<dyn ValidatedStreamingSessionProgramConfig>, SessionCoordinatorError>;

    /// Prepare one run-scoped session coordinator.
    fn prepare(
        &self,
        config: Box<dyn ValidatedStreamingSessionProgramConfig>,
        context: &StreamingSessionPrepareContext,
    ) -> Result<Box<dyn StreamingSessionCoordinator>, SessionCoordinatorError>;
}

/// Sole run-scoped owner of canonical cross-partition session state.
///
/// The pipeline holds its session/sink borrows across these `.await`s, so a
/// coordinator may genuinely suspend inside them. It must not hold the shared
/// store-writer borrows (the segment/program builders from
/// [`StreamingSessionPrepareContext`]) across a suspension point: the
/// pipeline's freeze scheduler publishes through those same cells on cadence
/// while the coordinator is parked. Borrow the writers synchronously to intern
/// or extend, then release before awaiting.
#[async_trait(?Send)]
pub trait StreamingSessionCoordinator {
    /// Record coordinator-owned heap state into the caller's census tracker.
    ///
    /// The caller counts this coordinator's inline layout and shared runtime
    /// owners (including the content/program writers) separately. This hook
    /// is diagnostic-only; it must not price roots or mutate session state.
    /// Custom coordinators without instrumentation remain explicitly unknown.
    fn record_memory(
        &self,
        tracker: &mut aiperf_core::host_probe::memory_footprint::MemoryTracker,
    ) {
        tracker.unknown(std::any::type_name::<Self>());
    }

    /// Minimum reachable layer over this coordinator's retained program
    /// roots, priced incrementally against the live arena; `None` when
    /// nothing is retained. These roots remain live even when no action is
    /// currently in flight, and a retained root missing from the arena is
    /// never a safe layer. `arena` must belong to the same append-only builder
    /// lineage supplied when this coordinator was prepared; dense root IDs
    /// are not identities across unrelated arenas.
    fn retained_program_frontier(
        &mut self,
        _arena: &aiperf_core::segment_store::program::ProgramArena,
    ) -> Result<Option<u32>, crate::streaming::eviction::RetainedFrontierError> {
        Ok(None)
    }

    /// Whether checked retirement must settle before admitting the next unit.
    fn has_pending_retirement(&self) -> bool {
        false
    }

    /// Incorporate one canonical fragment and emit newly causal-ready actions.
    async fn ingest(
        &mut self,
        fragment: StreamingSessionFragment,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError>;

    /// Advance format-proven session completeness.
    async fn advance_watermark(
        &mut self,
        watermark: SessionWatermark,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError>;

    /// Incorporate one execution event into canonical session state.
    async fn observe_execution(
        &mut self,
        event: ActionExecutionEvent,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError>;

    /// Validate source exhaustion and seal session state.
    async fn seal(
        &mut self,
        seal: SourceSeal,
        output: &mut dyn DatasetActionSink,
    ) -> Result<SessionSealReceipt, SessionCoordinatorError>;
}

/// Bounded asynchronous output owned by the host pipeline.
#[async_trait(?Send)]
pub trait DatasetActionSink {
    /// Return the remaining host-owned action-admission capacity, when bounded.
    ///
    /// Session programs that lower a source window into one action per fragment
    /// use this before acquiring retained state for that window's excess suffix.
    fn remaining_action_capacity(&self) -> Option<usize> {
        None
    }

    /// Send one causally ready move-only action.
    async fn send_action(
        &mut self,
        action: ExecutableDatasetAction,
    ) -> Result<(), SessionCoordinatorError>;

    /// Advance the monotonic causal completeness proof.
    async fn advance_causal_frontier(
        &mut self,
        frontier: SessionCausalFrontier,
    ) -> Result<(), SessionCoordinatorError>;
}

/// Receipt returned after the session coordinator accepts a source seal.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SessionSealReceipt {
    /// Digest binding final canonical session state.
    pub digest: ContentDigest,
    /// Final causal frontier.
    pub causal_frontier: SessionCausalFrontier,
}
