// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Safety: the whole streaming plane is `!Send` and current-thread; every
// `RefCell` borrow guard that is live across an `.await` is a checked-borrow
// discipline rather than a lock (see module doc below).  Soundness is
// guaranteed by the `LocalSet` single-threaded executor, not by the type
// system, so we suppress the lint module-wide rather than repeating it on
// every async fn.
#![allow(clippy::await_holding_refcell_ref)]

//! Bounded fused composition of every prepared streaming component.
//!
//! One current-thread future owns source acquisition, decoding, session
//! coordination, action ordering, placement, submission, settlement, and
//! shutdown. A new unit is pulled only when every downstream
//! stage owns the permits that unit will consume, so an unbounded input produces
//! a bounded resident footprint. The permit chain is strictly nested — the
//! terminal-record permit owned inside the action submitter is innermost — which
//! is why a saturated downstream pins every upstream stage instead of merely
//! slowing it:
//!
//! ```text
//! acquisition lease ⊃ session state charge ⊃ placement route reservation
//!                                          ⊃ placement slab entry
//!                                          ⊃ active-execution lease
//!                                          ⊃ terminal-lane permit (innermost)
//! ```
//!
//! The pipeline assigns no [`GlobalSequence`]: the action host numbers an action
//! as part of submitting it, and the pipeline binds that number back onto the
//! prepared placement afterwards. The pipeline mints no reliability facts
//! either; it submits `IssueSequenceUpdate`s and applies the returned
//! `StreamingIssueOutcome`, and only the reliability module's private classifier
//! can answer `FailRun`.
//!
//! Every stage lives behind an [`Rc`]`<`[`RefCell`]`<_>>`. The whole streaming
//! plane is `!Send` and current-thread, so this is a checked borrow discipline
//! rather than a lock.

use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    rc::Rc,
};

use async_trait::async_trait;
use futures::{FutureExt as _, future::LocalBoxFuture, select_biased};
use tracing::{debug, trace};

use crate::kernel::native_measurement::NativeMeasuredRuntime;
use crate::kernel::prepared_run::PreparedRunOutcome;
use aiperf_core::clock::Clock;
use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;
use aiperf_core::host_probe::memory_footprint::MemoryTracker;
use aiperf_core::model::report::report_output::ReportPairRunFacts;
use aiperf_core::model::report::report_output::ReportRunInfo;
use aiperf_core::model::report::report_output::ReportSummary;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_workloads::scheduled_phase::measurement::finish_native_at;
use {
    aiperf_core::model::metrics::AccumulatorSummary, aiperf_core::model::metrics::NativeReport,
    aiperf_core::model::metrics::RunOutcome,
};

use aiperf_workloads::streaming::freeze_scheduler::FreezeScheduler;
use {
    aiperf_workloads::streaming::action::ActionExecutionError,
    aiperf_workloads::streaming::action::ActionExecutionEvent,
    aiperf_workloads::streaming::action::ActionTerminalDisposition,
    aiperf_workloads::streaming::action::StreamingActionHost,
    aiperf_workloads::streaming::failure::StreamFormatError,
    aiperf_workloads::streaming::failure::StreamSourceError,
    aiperf_workloads::streaming::format::DecodeBatchBudget,
    aiperf_workloads::streaming::format::DecodeStep,
    aiperf_workloads::streaming::format::FormatEvent,
    aiperf_workloads::streaming::format::FormatEventSink,
    aiperf_workloads::streaming::format::StreamingDatasetFormat,
    aiperf_workloads::streaming::format::StreamingPartitionDecoder,
    aiperf_workloads::streaming::identity::ContentDigest,
    aiperf_workloads::streaming::identity::GlobalSequence,
    aiperf_workloads::streaming::identity::SessionCausalFrontier,
    aiperf_workloads::streaming::identity::StableSessionKey,
    aiperf_workloads::streaming::observability::ScheduledActionHorizon,
    aiperf_workloads::streaming::observability::StageSpan,
    aiperf_workloads::streaming::observability::StreamProgressHorizons,
    aiperf_workloads::streaming::observability::StreamingPlaneMetrics,
    aiperf_workloads::streaming::observability::StreamingPlaneObserver,
    aiperf_workloads::streaming::observability::StreamingStage,
    aiperf_workloads::streaming::placement::PlacementError,
    aiperf_workloads::streaming::placement::PlacementEvent,
    aiperf_workloads::streaming::placement::PlacementHandle,
    aiperf_workloads::streaming::placement::PlacementHandleId,
    aiperf_workloads::streaming::placement::PreparedStreamingPlacementBinding,
    aiperf_workloads::streaming::placement::StreamingPlacementAdmission,
    aiperf_workloads::streaming::placement::StreamingPlacementControl,
    aiperf_workloads::streaming::placement::StreamingPlacementDriver,
    aiperf_workloads::streaming::placement::StreamingPlacementPolicy,
    aiperf_workloads::streaming::placement::StreamingPlacementSubmitter,
    aiperf_workloads::streaming::progress::StreamRunIdentity,
    aiperf_workloads::streaming::reliability::StreamingIssueDisposition,
    aiperf_workloads::streaming::reliability::StreamingIssueOutcome,
    aiperf_workloads::streaming::reliability::StreamingIssueReporter,
    aiperf_workloads::streaming::reliability::StreamingReliabilityError,
    aiperf_workloads::streaming::session::DatasetActionSink,
    aiperf_workloads::streaming::session::SessionCoordinatorError,
    aiperf_workloads::streaming::session::StreamingSessionCoordinator,
    aiperf_workloads::streaming::source::AcquisitionBudget,
    aiperf_workloads::streaming::source::PartitionAccessKind,
    aiperf_workloads::streaming::source::PartitionAccessRequest,
    aiperf_workloads::streaming::source::SourceEvent,
    aiperf_workloads::streaming::source::StreamingDatasetSource,
    aiperf_workloads::streaming::source::StreamingStopReceiver,
    aiperf_workloads::streaming::unit::ExecutableDatasetAction,
    aiperf_workloads::streaming::unit::StateBudgetFailureCode,
};

/// Shared single-threaded cell for one stateful streaming owner.
///
/// The pipeline drives the stage through this handle. The whole streaming plane
/// is single-threaded, so the checked borrow is an assertion of that discipline
/// rather than a lock.
pub type StageCell<T> = Rc<RefCell<T>>;

/// Phase-owned services injected into one pipeline run.
pub struct StreamingPhaseContext {
    /// Run clock; every pipeline timer routes through it.
    pub clock: Rc<dyn Clock>,
    /// Reliability owner whose bounded submission ring the tick drains.
    pub reporter: Box<dyn StreamingIssueReporter>,
    /// Run-level stop signal driven by phase cancellation.
    pub stop: StreamingStopReceiver,
}

/// Exact reason a pipeline run terminated.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StreamingTerminalReason {
    /// The source sealed and every accepted action reached terminal.
    Sealed,
    /// The phase action limit fenced source admission and the prefix drained.
    ActionLimitReached,
    /// Run-level cancellation fenced admission and the prefix drained.
    Cancelled,
    /// A frozen threshold fenced admission; the truthful prefix drained.
    DrainedAfterReliabilityFence {
        /// Deterministic identity of the fencing issue.
        issue_id: ContentDigest,
    },
    /// The private host classifier verified a terminal invariant.
    FailedInvariant {
        /// Deterministic identity of the invariant issue.
        issue_id: ContentDigest,
    },
}

/// Execution mode recorded on a streaming run's native report.
const STREAMING_REPORT_MODE: &str = "streaming";

/// Measurement a streaming run accumulated at its inference endpoint.
///
/// This is the metric store the run's `CollectorObserver`/`NativeMetricsObserver`
/// tee filled while the `scheduled_request` action binding issued requests. It
/// is frozen once, at the terminal cut, and travels out of the pipeline so the
/// ordinary report/export plane — not a streaming-specific writer — produces the
/// run's `*_aiperf.json` and every other configured artifact.
#[derive(Clone, Debug)]
pub struct StreamingMeasurement {
    /// Workload strategy label recorded on the report.
    pub strategy: String,
    /// Accumulated record, aggregate, and derived metrics.
    pub metrics: AccumulatorSummary,
    /// UTC epoch nanoseconds of the measurement timeline's origin, projected
    /// once through the run's single UTC anchor, so the summary can date its
    /// run-relative `start_time`/`end_time`. `None` without a wall clock.
    pub run_origin_utc_ns: Option<i64>,
}

/// Outcome of one bounded pipeline run.
#[derive(Clone, Debug)]
pub struct StreamingRunOutcome {
    /// Exact terminal reason.
    pub terminal_reason: StreamingTerminalReason,
    /// Bounded stage-boundary observability accumulated over the run.
    pub observability: StreamingPlaneMetrics,
    /// Endpoint measurement frozen at the terminal cut.
    ///
    /// Absent when the run installed no measurement source, which is every
    /// composition whose actions resolve locally instead of reaching an
    /// endpoint. An absent measurement still reports the streaming plane.
    pub measurement: Option<StreamingMeasurement>,
}

impl StreamingRunOutcome {
    /// Return whether the terminal reason cancelled accepted work.
    #[must_use]
    pub const fn was_cancelled(&self) -> bool {
        matches!(
            self.terminal_reason,
            StreamingTerminalReason::Cancelled | StreamingTerminalReason::FailedInvariant { .. }
        )
    }

    /// Build the native-v2 report for this run.
    ///
    /// The accumulated metric store is the report's profiling summary and the
    /// stage-boundary observability is its streaming plane, so the exporter
    /// plane sees exactly the shape it sees for a scheduled run.
    #[must_use]
    pub fn native_report(&self) -> NativeReport {
        let empty = AccumulatorSummary::new();
        let metrics = self
            .measurement
            .as_ref()
            .map_or(&empty, |measurement| &measurement.metrics);
        NativeReport::from_outcome(
            metrics,
            &RunOutcome {
                run: ReportRunInfo {
                    mode: Some(STREAMING_REPORT_MODE.to_owned()),
                    model: None,
                    ..ReportRunInfo::default()
                },
                summary: ReportSummary {
                    was_cancelled: self.was_cancelled(),
                    run_origin_utc_ns: self
                        .measurement
                        .as_ref()
                        .and_then(|measurement| measurement.run_origin_utc_ns),
                    ..ReportSummary::default()
                },
                streaming: Some(self.observability.to_report()),
                ..RunOutcome::default()
            },
        )
    }

    /// Project this outcome into the prepared run outcome the coordinator persists.
    ///
    /// The coordinator's report path is unchanged: it finalizes run metadata,
    /// performs the single native-v2 write, and then drives the exporter plane,
    /// which is what emits `*_aiperf.json` into the artifact directory.
    #[must_use]
    pub fn into_prepared_run_outcome(
        self,
        mut run_metadata: BTreeMap<String, String>,
    ) -> PreparedRunOutcome {
        let native_report = self.native_report();
        if let Some(measurement) = self.measurement {
            run_metadata.insert("strategy".into(), measurement.strategy);
        }
        PreparedRunOutcome {
            native_report,
            resolved_sessions: BTreeMap::new(),
            report_facts: ReportPairRunFacts::new(),
            recorded_replay_complete: None,
            run_metadata,
            report_commit: None,
            deferred_execution_failure: None,
        }
    }
}

/// Bounded pipeline failure.
#[derive(Debug, thiserror::Error)]
pub enum StreamingPipelineError {
    /// Content/program publication or reachability validation failed.
    #[error("streaming content/program store: {0}")]
    Store(#[from] aiperf_core::segment_store::SegmentError),
    /// A retained coordinator root could not be priced safely.
    #[error("streaming retained program frontier: {0}")]
    Frontier(#[from] aiperf_workloads::streaming::eviction::RetainedFrontierError),
    /// More than one phase, or a warmup phase, was composed with a stream.
    ///
    /// A run installs and closes exactly one terminal lane, so two phases would
    /// either share one lane across independent stream generations or need a
    /// second lane the drain loop was never told about. The pipeline supplies
    /// this vocabulary; capability agreement raises it before any component is
    /// prepared.
    #[error("streaming supports exactly one profiling phase")]
    UnsupportedPhaseComposition,
    /// Source acquisition failed and no scoped disposition applied.
    #[error("streaming source: {0}")]
    Source(StreamSourceError),
    /// Decoding failed and no scoped disposition applied.
    #[error("streaming format: {0}")]
    Format(StreamFormatError),
    /// Session coordination failed and no scoped disposition applied.
    #[error("streaming session: {0}")]
    Session(SessionCoordinatorError),
    /// Placement failed and no scoped disposition applied.
    #[error("streaming placement: {0}")]
    Placement(PlacementError),
    /// Action dispatch failed and no scoped disposition applied.
    #[error("streaming action: {0}")]
    Action(ActionExecutionError),
    /// A sealed canonical fragment could not reacquire its fresh lease.
    #[error("restored streaming input: {0}")]
    Restored(String),
    /// The issue ledger refused a queued report at the loop's drain point.
    #[error("streaming reliability: {0:?}")]
    Reliability(StreamingReliabilityError),
}

/// Authored bounds for one pipeline run.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StreamingPipelineLimits {
    /// Strict per-pull decoder bound.
    pub decode_batch: DecodeBatchBudget,
    /// Maximum endpoint actions admitted for the phase; `None` keeps continuous replay.
    pub max_actions: Option<u64>,
    /// Maximum non-terminal actions buffered between drains; terminal envelopes
    /// retain their separate finite session-state budget charges.
    pub max_pending_actions: usize,
    /// Nanoseconds between reliability-drain ticks, on the run clock.
    pub report_drain_interval_ns: i64,
    /// Nanoseconds between segment-store freeze-scheduler ticks, on the run
    /// clock. Only used when a segment builder was installed via
    /// [`StreamingPipeline::with_store_builders`]; independent of the trie's
    /// `window_size` lowering granularity.
    pub freeze_interval_ns: i64,
}

/// Cheaply cloneable pipeline control surface.
#[derive(Clone)]
pub struct StreamingPipelineControl {
    stop: aiperf_workloads::streaming::source::StreamingSourceControl,
    is_admission_fenced: Rc<Cell<bool>>,
}

impl StreamingPipelineControl {
    /// Request an orderly stop and wake every pending stage.
    pub fn stop(&self) {
        self.stop.stop();
    }

    /// Fence new admission without cancelling accepted work.
    pub fn fence_admission(&self) {
        self.is_admission_fenced.set(true);
    }

    /// Return whether admission is currently fenced.
    #[must_use]
    pub fn is_admission_fenced(&self) -> bool {
        self.is_admission_fenced.get()
    }
}

/// Why the pipeline stopped admitting new units.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DrainReason {
    /// The source sealed; drain the accepted prefix.
    Sealed,
    /// The phase action limit was accepted; drain without requiring source seal.
    ActionLimit,
    /// Run-level cancellation; cancel accepted work under phase policy.
    Cancelled,
    /// A frozen reliability threshold fenced admission.
    ReliabilityFence {
        /// Deterministic identity of the fencing issue.
        issue_id: ContentDigest,
    },
    /// The private host classifier verified a terminal invariant.
    FailedInvariant {
        /// Deterministic identity of the invariant issue.
        issue_id: ContentDigest,
    },
}

impl DrainReason {
    /// Return whether accepted in-flight work is cancelled rather than drained.
    #[must_use]
    pub const fn cancels_inflight(self) -> bool {
        matches!(self, Self::Cancelled | Self::FailedInvariant { .. })
    }

    const fn terminal_reason(self) -> StreamingTerminalReason {
        match self {
            Self::Sealed => StreamingTerminalReason::Sealed,
            Self::ActionLimit => StreamingTerminalReason::ActionLimitReached,
            Self::Cancelled => StreamingTerminalReason::Cancelled,
            Self::ReliabilityFence { issue_id } => {
                StreamingTerminalReason::DrainedAfterReliabilityFence { issue_id }
            }
            Self::FailedInvariant { issue_id } => {
                StreamingTerminalReason::FailedInvariant { issue_id }
            }
        }
    }
}

/// Where the fused loop currently is in the reserve-process-settle cycle.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PipelinePhase {
    /// Free to acquire the next unit's permits and pull.
    Pulling,
    /// Admission is fenced; only settle and drain arms remain live.
    Draining(DrainReason),
}

impl PipelinePhase {
    fn after_external_stop(self) -> Self {
        match self {
            Self::Draining(DrainReason::FailedInvariant { .. }) => self,
            _ => Self::Draining(DrainReason::Cancelled),
        }
    }
}

/// Bounded pipeline-owned collection point for session-emitted actions.
///
/// This is not a channel. `send_action` is called synchronously inside one
/// coordinator call, and the fused loop drains it immediately afterward.
/// Non-terminal actions share the decoded-action capacity; retirement terminals
/// retain their own finite state-budget envelopes instead, allowing one seal to
/// retire more sessions than a decode batch holds.
#[derive(Debug)]
struct PipelineActionSink {
    actions: Vec<ExecutableDatasetAction>,
    frontier: Option<SessionCausalFrontier>,
    max_pending: usize,
    pending_non_terminal: usize,
    remaining_actions: Option<u64>,
}

impl PipelineActionSink {
    fn new(max_pending: usize, max_actions: Option<u64>) -> Self {
        Self {
            actions: Vec::with_capacity(max_pending),
            frontier: None,
            max_pending,
            pending_non_terminal: 0,
            remaining_actions: max_actions,
        }
    }

    fn drain(&mut self) -> Vec<ExecutableDatasetAction> {
        self.pending_non_terminal = 0;
        // Hand the accumulated actions to the caller while keeping this sink's
        // pre-sized buffer: `mem::take` would leave a zero-capacity vector that
        // every refill then rebuilds from scratch.
        let mut drained = Vec::with_capacity(self.actions.len());
        drained.append(&mut self.actions);
        drained
    }

    fn is_action_limit_reached(&self) -> bool {
        self.remaining_actions == Some(0)
    }
}

#[async_trait(?Send)]
impl DatasetActionSink for PipelineActionSink {
    fn remaining_action_capacity(&self) -> Option<usize> {
        self.remaining_actions
            .map(|remaining| usize::try_from(remaining).unwrap_or(usize::MAX))
    }

    async fn send_action(
        &mut self,
        action: ExecutableDatasetAction,
    ) -> Result<(), SessionCoordinatorError> {
        let is_endpoint_action = matches!(
            action.payload(),
            aiperf_workloads::streaming::unit::DatasetActionV1::Request(_)
                | aiperf_workloads::streaming::unit::DatasetActionV1::GraphNode(_)
        );
        if is_endpoint_action && self.is_action_limit_reached() {
            return Ok(());
        }
        let is_terminal = matches!(
            action.payload(),
            aiperf_workloads::streaming::unit::DatasetActionV1::SessionTerminal(_)
        );
        if !is_terminal {
            if self.pending_non_terminal >= self.max_pending {
                return Err(SessionCoordinatorError::state_budget(
                    StateBudgetFailureCode::ItemCapacity,
                ));
            }
            self.pending_non_terminal += 1;
        }
        self.actions.push(action);
        if is_endpoint_action && let Some(remaining) = &mut self.remaining_actions {
            *remaining = remaining.saturating_sub(1);
        }
        Ok(())
    }

    async fn advance_causal_frontier(
        &mut self,
        frontier: SessionCausalFrontier,
    ) -> Result<(), SessionCoordinatorError> {
        // Monotonic by contract; the greatest proven prefix wins so a replayed
        // fragment cannot walk the frontier backwards.
        let is_newer = self
            .frontier
            .as_ref()
            .is_none_or(|current| frontier.through_sequence >= current.through_sequence);
        if is_newer {
            self.frontier = Some(frontier);
        }
        Ok(())
    }
}

/// Bounded pipeline-owned collection point for decoder-emitted format events.
#[derive(Default)]
struct PipelineFormatSink {
    events: Vec<FormatEvent>,
}

#[async_trait(?Send)]
impl FormatEventSink for PipelineFormatSink {
    async fn send(&mut self, event: FormatEvent) -> Result<(), StreamFormatError> {
        self.events.push(event);
        Ok(())
    }
}

/// Every prepared component one bounded pipeline composes.
///
/// The five stages the pipeline drives arrive by value and are installed into
/// stage cells.
pub struct PreparedStreamingComponents {
    /// Immutable-source discovery and acquisition owner.
    pub source: Box<dyn StreamingDatasetSource>,
    /// Decode owner.
    pub format: Box<dyn StreamingDatasetFormat>,
    /// Cross-partition session-state owner.
    pub session: Box<dyn StreamingSessionCoordinator>,
    /// Multiplexing action host, which owns sequencing and dispatch.
    pub action: StreamingActionHost,
    /// Prepared placement binding.
    pub placement: PreparedStreamingPlacementBinding,
    /// Immutable-acquisition budget.
    pub acquisition: AcquisitionBudget,
}

/// Bounded owner of one complete streaming run.
pub struct StreamingPipeline {
    run: StreamRunIdentity,
    limits: StreamingPipelineLimits,
    source: Option<StageCell<Box<dyn StreamingDatasetSource>>>,
    format: Option<StageCell<Box<dyn StreamingDatasetFormat>>>,
    restored: RefCell<
        Option<std::vec::IntoIter<aiperf_workloads::streaming::snapshot::PortableStreamingEvent>>,
    >,
    restored_fragments: Option<aiperf_workloads::streaming::budget::StreamingResourceBudget>,
    session: StageCell<Box<dyn StreamingSessionCoordinator>>,
    policy: StageCell<Box<dyn StreamingPlacementPolicy>>,
    placement_driver: StageCell<Box<dyn StreamingPlacementDriver>>,
    admission: RefCell<Box<dyn StreamingPlacementAdmission>>,
    submitter: RefCell<Box<dyn StreamingPlacementSubmitter>>,
    placement_control: Rc<dyn StreamingPlacementControl>,
    action: RefCell<StreamingActionHost>,
    acquisition: AcquisitionBudget,
    sink: RefCell<PipelineActionSink>,
    decoder: RefCell<Option<Box<dyn StreamingPartitionDecoder>>>,
    control: StreamingPipelineControl,
    /// Placements retained until their action reaches terminal.
    placements: RefCell<
        std::collections::BTreeMap<
            aiperf_workloads::streaming::identity::StableActionId,
            PlacementHandle,
        >,
    >,
    /// In-flight action count per placed session, so route capacity is released
    /// at the session's causal terminal rather than at each action's.
    session_inflight: RefCell<std::collections::BTreeMap<StableSessionKey, usize>>,
    accepted: Cell<u64>,
    settled: Cell<u64>,
    source_pulls: Cell<u64>,
    is_source_sealed: Cell<bool>,
    #[cfg(feature = "test-util")]
    drain_observer: Option<Rc<dyn Fn(DrainReason)>>,
    /// Open endpoint intervals, one per admitted action. Bounded by the same
    /// in-flight set as `placements`, and cleared by the action's terminal.
    action_spans: RefCell<
        std::collections::BTreeMap<
            aiperf_workloads::streaming::identity::StableActionId,
            StageSpan,
        >,
    >,
    /// Stage-boundary recorder, installed once the phase context supplies the
    /// run clock. Absent before `run`, which is why every observation goes
    /// through [`StreamingPipeline::observe`] rather than borrowing directly.
    observability: RefCell<Option<StreamingPlaneObserver>>,
    /// Issuer whose observer tee accumulated this run's endpoint measurement.
    ///
    /// Installed by the assembler when the run's action binding reaches an
    /// endpoint. Taken exactly once, at the terminal cut, so the frozen report
    /// cannot be produced twice or observed mid-run.
    measurement_source: RefCell<Option<NativeMeasuredRuntime>>,
    /// Shared segment builder, installed by [`Self::with_store_builders`].
    /// `None` for runs that never construct a [`LayeredSegmentBuilder`] (e.g.
    /// batch-mode recorded lowering, or a non-recorded stream shape).
    segment_builder: Option<Rc<RefCell<LayeredSegmentBuilder>>>,
    program_builder: Option<Rc<RefCell<aiperf_core::segment_store::program::ProgramBuilder>>>,
    /// Freeze scheduler over `segment_builder`, constructed once the run
    /// clock is available in `run_fused`. `None` until then, and stays `None`
    /// for the run's whole duration when `segment_builder` is `None`.
    freeze_scheduler: RefCell<Option<FreezeScheduler>>,
    /// Minimum-reachable-layer aggregate over currently open (not-yet-terminal)
    /// actions, consulted by `LoopStep::FreezeTick` to bound `evict_below`.
    /// Opened in `drain_sink`, as soon as a drained action's content leaf
    /// handle is known — before any `.await` in `admit_action` can yield to
    /// `FreezeTick` — and closed either by `admit_action` on any admission
    /// failure or by `settle_action_event`'s terminal branch.
    open_layer_watermark: RefCell<aiperf_workloads::streaming::eviction::OpenLayerWatermark>,
}

impl MemoryFootprintSource for StreamingPipeline {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        // Called only by a census owner, never by FreezeTick or admission.
        // A suspended stage can hold a mutable borrow: diagnostic sampling
        // labels that owner busy instead of panicking or blocking the run.
        if tracker.enter_local(&self.session) {
            tracker.inline_value("streaming.pipeline.session_cell", self.session.as_ref());
            match self.session.try_borrow() {
                Ok(session) => {
                    tracker.inline_value("streaming.pipeline.session_owner", session.as_ref());
                    session.record_memory(tracker);
                }
                Err(_) => tracker.unknown("streaming.pipeline.session.busy"),
            }
        }
        match self.sink.try_borrow() {
            Ok(sink) => {
                tracker.vector("streaming.pipeline.sink.actions", &sink.actions);
                if !sink.actions.is_empty() {
                    tracker.unknown("streaming.pipeline.sink.action_payloads_and_leases");
                }
            }
            Err(_) => tracker.unknown("streaming.pipeline.sink.busy"),
        }
        match self.placements.try_borrow() {
            Ok(placements) => {
                tracker.btree("streaming.pipeline.placements", &placements);
                if !placements.is_empty() {
                    tracker.unknown("streaming.pipeline.placement_handle_children");
                }
            }
            Err(_) => tracker.unknown("streaming.pipeline.placements.busy"),
        }
        match self.session_inflight.try_borrow() {
            Ok(inflight) => tracker.btree("streaming.pipeline.session_inflight", &inflight),
            Err(_) => tracker.unknown("streaming.pipeline.session_inflight.busy"),
        }
        match self.action_spans.try_borrow() {
            Ok(spans) => {
                tracker.btree("streaming.pipeline.action_spans", &spans);
                if !spans.is_empty() {
                    tracker.unknown("streaming.pipeline.action_span_children");
                }
            }
            Err(_) => tracker.unknown("streaming.pipeline.action_spans.busy"),
        }
        match self.restored.try_borrow() {
            Ok(restored) => {
                if restored.is_some() {
                    tracker.unknown("streaming.pipeline.restored_events_and_capacity");
                }
            }
            Err(_) => tracker.unknown("streaming.pipeline.restored_events.busy"),
        }
        if self.source.is_some() {
            tracker.unknown("streaming.pipeline.source");
        }
        if self.format.is_some() {
            tracker.unknown("streaming.pipeline.format");
        }
        if self.segment_builder.is_some() {
            tracker.unknown("streaming.pipeline.shared_content_writer");
        }
        if self.program_builder.is_some() {
            tracker.unknown("streaming.pipeline.shared_program_writer");
        }
        // These opaque owners have no visitor at this seam. Do not claim
        // their Rc identities: another census root may instrument them.
        for owner in [
            "streaming.pipeline.placement_runtime",
            "streaming.pipeline.action_host",
            "streaming.pipeline.acquisition_and_control",
            "streaming.pipeline.decoder",
            "streaming.pipeline.observability",
            "streaming.pipeline.measurement_source",
            "streaming.pipeline.freeze_scheduler",
            "streaming.pipeline.open_layer_watermark",
        ] {
            tracker.unknown(owner);
        }
    }
}

impl StreamingPipeline {
    /// Install every prepared component and build the control surface.
    ///
    /// # Errors
    ///
    /// Returns a [`StreamingPipelineError`] when a prepared component refuses
    /// installation.
    pub fn prepare(
        run: StreamRunIdentity,
        limits: StreamingPipelineLimits,
        components: PreparedStreamingComponents,
        stop: aiperf_workloads::streaming::source::StreamingSourceControl,
    ) -> Result<(Self, StreamingPipelineControl), StreamingPipelineError> {
        let PreparedStreamingComponents {
            source,
            format,
            session,
            action,
            placement,
            acquisition,
        } = components;

        Self::prepare_parts(
            run,
            limits,
            Some(source),
            Some(format),
            session,
            action,
            placement,
            acquisition,
            stop,
        )
    }

    /// Prepare a source-independent sealed replay with fresh session/action owners.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_restored(
        run: StreamRunIdentity,
        limits: StreamingPipelineLimits,
        session: Box<dyn StreamingSessionCoordinator>,
        action: StreamingActionHost,
        placement: PreparedStreamingPlacementBinding,
        acquisition: AcquisitionBudget,
        stop: aiperf_workloads::streaming::source::StreamingSourceControl,
    ) -> Result<(Self, StreamingPipelineControl), StreamingPipelineError> {
        Self::prepare_parts(
            run,
            limits,
            None,
            None,
            session,
            action,
            placement,
            acquisition,
            stop,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_parts(
        run: StreamRunIdentity,
        limits: StreamingPipelineLimits,
        source: Option<Box<dyn StreamingDatasetSource>>,
        format: Option<Box<dyn StreamingDatasetFormat>>,
        session: Box<dyn StreamingSessionCoordinator>,
        action: StreamingActionHost,
        placement: PreparedStreamingPlacementBinding,
        acquisition: AcquisitionBudget,
        stop: aiperf_workloads::streaming::source::StreamingSourceControl,
    ) -> Result<(Self, StreamingPipelineControl), StreamingPipelineError> {
        let source = source.map(|source| Rc::new(RefCell::new(source)));
        let format = format.map(|format| Rc::new(RefCell::new(format)));
        let session = Rc::new(RefCell::new(session));
        let policy = Rc::new(RefCell::new(placement.policy));
        let placement_driver = Rc::new(RefCell::new(placement.driver));

        let control = StreamingPipelineControl {
            stop,
            is_admission_fenced: Rc::new(Cell::new(false)),
        };
        let pipeline = Self {
            run,
            limits,
            source,
            format,
            restored: RefCell::new(None),
            restored_fragments: None,
            session,
            policy,
            placement_driver,
            admission: RefCell::new(placement.admission),
            submitter: RefCell::new(placement.submitter),
            placement_control: placement.control,
            action: RefCell::new(action),
            acquisition,
            sink: RefCell::new(PipelineActionSink::new(
                limits.max_pending_actions,
                limits.max_actions,
            )),
            decoder: RefCell::new(None),
            control: control.clone(),
            placements: RefCell::new(std::collections::BTreeMap::new()),
            session_inflight: RefCell::new(std::collections::BTreeMap::new()),
            accepted: Cell::new(0),
            settled: Cell::new(0),
            source_pulls: Cell::new(0),
            is_source_sealed: Cell::new(false),
            #[cfg(feature = "test-util")]
            drain_observer: None,
            action_spans: RefCell::new(std::collections::BTreeMap::new()),
            observability: RefCell::new(None),
            measurement_source: RefCell::new(None),
            segment_builder: None,
            program_builder: None,
            freeze_scheduler: RefCell::new(None),
            open_layer_watermark: RefCell::new(
                aiperf_workloads::streaming::eviction::OpenLayerWatermark::default(),
            ),
        };
        Ok((pipeline, control))
    }

    /// Replay sealed canonical decoder events through the ordinary session/action stages.
    /// Source and format are never constructed on this path.
    #[must_use]
    pub fn with_restored_events(
        mut self,
        events: Vec<aiperf_workloads::streaming::snapshot::PortableStreamingEvent>,
        fragments: aiperf_workloads::streaming::budget::StreamingResourceBudget,
    ) -> Self {
        *self.restored.borrow_mut() = Some(events.into_iter());
        self.restored_fragments = Some(fragments);
        self
    }

    /// Install the shared segment builder this run's freeze scheduler ticks
    /// against. The freeze scheduler itself is constructed lazily in
    /// `run_fused`, once the run clock is available.
    #[must_use]
    pub fn with_store_builders(
        mut self,
        builder: Rc<RefCell<LayeredSegmentBuilder>>,
        programs: Rc<RefCell<aiperf_core::segment_store::program::ProgramBuilder>>,
    ) -> Self {
        self.program_builder = Some(programs);
        self.segment_builder = Some(builder);
        self
    }

    /// Install the issuer whose measurement this run reports.
    ///
    /// The pipeline neither creates nor drives the runtime: the action binding
    /// already owns it, and this handle exists only so the accumulated metric
    /// store can be frozen at the terminal cut and travel out in the outcome.
    #[must_use]
    pub fn with_measurement_source(self, measured: NativeMeasuredRuntime) -> Self {
        *self.measurement_source.borrow_mut() = Some(measured);
        self
    }

    #[cfg(feature = "test-util")]
    pub fn with_drain_observer(mut self, observer: Rc<dyn Fn(DrainReason)>) -> Self {
        self.drain_observer = Some(observer);
        self
    }

    /// Freeze the accumulated endpoint measurement exactly once.
    ///
    /// Called after `shutdown` has joined every driver, so every accepted
    /// action has already settled and no observer can still be writing.
    fn take_measurement(&self, end_ns: i64) -> Option<StreamingMeasurement> {
        let measured = self.measurement_source.borrow_mut().take()?;
        let report = finish_native_at(
            &measured.runtime,
            measured.native_metrics.as_ref(),
            end_ns,
            STREAMING_REPORT_MODE,
            None,
        );
        Some(StreamingMeasurement {
            strategy: report.strategy,
            metrics: report.native_metrics,
            run_origin_utc_ns: None,
        })
    }

    /// Borrow the stable logical identity of the run this pipeline drives.
    #[must_use]
    pub const fn run_identity(&self) -> &StreamRunIdentity {
        &self.run
    }

    /// Return whether every accepted action has settled.
    #[must_use]
    pub fn is_quiescent(&self) -> bool {
        self.accepted.get() == self.settled.get()
    }

    fn is_action_limit_reached(&self) -> bool {
        self.sink.borrow().is_action_limit_reached()
    }

    fn decode_batch_budget(&self) -> DecodeBatchBudget {
        let mut budget = self.limits.decode_batch;
        if let Some(remaining) = self.sink.borrow().remaining_action_capacity() {
            // A session may retain fragments before it emits an action, so its
            // pending count is not reflected in the host sink yet. Pulling one
            // fragment at a time under a finite action limit returns control to
            // the coordinator before a decoder batch can straddle the limit.
            budget.max_fragments = budget.max_fragments.min(remaining).min(1);
        }
        budget
    }

    /// Return the observability accumulated so far.
    #[must_use]
    pub fn observability_snapshot(&self) -> StreamingPlaneMetrics {
        self.observability
            .borrow()
            .as_ref()
            .map(StreamingPlaneObserver::snapshot)
            .unwrap_or_default()
    }

    /// Apply one recorder mutation, if the recorder is installed.
    ///
    /// The borrow is held only for the duration of `record`, which is
    /// synchronous and allocation-free, so no stage boundary can observe a
    /// pipeline borrow taken by observability.
    fn observe(&self, record: impl FnOnce(&mut StreamingPlaneObserver)) {
        if let Some(observer) = self.observability.borrow_mut().as_mut() {
            record(observer);
        }
    }

    /// Open a stage interval at the run clock's current reading.
    fn open_span(&self, stage: StreamingStage) -> Option<StageSpan> {
        self.observability
            .borrow()
            .as_ref()
            .map(|observer| observer.open_span(stage))
    }

    /// Close a stage interval opened by [`Self::open_span`].
    fn close_span(&self, span: Option<StageSpan>) {
        if let Some(span) = span {
            self.observe(|observer| observer.close_span(span));
        }
    }

    /// Refresh every budget-backed permit high-water mark.
    ///
    /// Called at the reliability-drain tick and at the terminal cut, never per unit:
    /// the budget maintains its own peaks, so sampling more often would cost
    /// atomics on the admission path without observing anything new.
    fn refresh_queue_high_water(&self, sink: &PipelineActionSink) {
        let memory = self.acquisition.memory_budget();
        let disk = self.acquisition.disk_budget();
        let memory_limits = memory.limits();
        let disk_limits = disk.limits();
        let memory_snapshot = memory.snapshot();
        let disk_snapshot = disk.snapshot();
        let pending = sink.pending_non_terminal;
        let max_pending = self.limits.max_pending_actions;
        self.observe(|observer| {
            observer.observe_queue(
                StreamingStage::Acquire,
                memory_snapshot,
                memory_limits.max_items,
                memory_limits.max_bytes,
            );
            observer.observe_queue(
                StreamingStage::Source,
                disk_snapshot,
                disk_limits.max_items,
                disk_limits.max_bytes,
            );
            observer.observe_queue(
                StreamingStage::Session,
                aiperf_workloads::streaming::budget::BudgetSnapshot {
                    used_items: pending,
                    used_bytes: 0,
                    high_water_items: pending,
                    high_water_bytes: 0,
                },
                max_pending,
                0,
            );
        });
    }

    /// Install the horizons and fence state the run can truthfully claim.
    ///
    /// The boundary samples the action sink, which a suspended admission cycle
    /// holds mutably across the coordinator's `.await`. Sampling is diagnostic,
    /// so a busy sink skips this tick's refresh instead of panicking; the next
    /// drain tick — or the terminal cut, which runs after the in-flight
    /// admission future is dropped — republishes it.
    fn refresh_observability_boundary(&self) {
        let Ok(sink) = self.sink.try_borrow() else {
            trace!(
                component = "streaming.pipeline",
                "observability boundary refresh deferred: action sink is mid-admission"
            );
            return;
        };
        let cut = self.current_cut(&sink);
        let scheduled = ScheduledActionHorizon::new(GlobalSequence::new(self.accepted.get()));
        let mut issues = aiperf_workloads::streaming::reliability::StreamingIssueSummary::empty();
        issues.is_admission_fenced = self.control.is_admission_fenced();
        self.refresh_queue_high_water(&sink);
        self.observe(|observer| {
            observer.refresh_boundary(issues.clone(), StreamProgressHorizons { cut, scheduled });
        });
    }

    /// Evict the layers the latest freeze made reclaimable, bounded by every
    /// reachability root.
    ///
    /// Returns `Ok(false)` without evicting when the session or the action sink
    /// is currently borrowed: an admission cycle suspended inside the
    /// coordinator's `ingest`/`advance_watermark`/`seal` holds both mutable
    /// borrows across its `.await`, so an unconditional borrow here would
    /// panic. Deferring is safe — the freeze above already published on
    /// cadence, eviction is amortized housekeeping with no correctness
    /// deadline, and no eviction frontier is ever computed without the live
    /// session's retained-root contribution. A suspended admission only delays
    /// reclaiming already-safe layers until a later tick whose borrows are
    /// free.
    fn evict_frozen_layers(&self) -> Result<bool, StreamingPipelineError> {
        let builder = self
            .segment_builder
            .as_ref()
            .ok_or_else(|| StreamingPipelineError::Restored("missing content writer".into()))?;
        let programs = self
            .program_builder
            .as_ref()
            .ok_or_else(|| StreamingPipelineError::Restored("missing program writer".into()))?;
        let Ok(mut session) = self.session.try_borrow_mut() else {
            trace!(
                component = "streaming.pipeline",
                "freeze eviction deferred: session is mid-admission"
            );
            return Ok(false);
        };
        let Ok(sink) = self.sink.try_borrow() else {
            trace!(
                component = "streaming.pipeline",
                "freeze eviction deferred: action sink is mid-admission"
            );
            return Ok(false);
        };
        let mut programs = programs.borrow_mut();
        let published_frontier = builder.borrow().write_layer().min(programs.write_layer());
        // The coordinator caches immutable reachability metadata against this
        // run's single program-builder lineage.
        let retained_min = session.retained_program_frontier(programs.arena())?;
        // Only the capacity-bounded sink queue is walked per tick. Its roots
        // move synchronously to the open-action watermark at drain, before any
        // admission await.
        let roots = sink
            .actions
            .iter()
            .filter_map(|action| action.payload().content_program());
        let mut frontier = program_eviction_frontier(
            programs.arena(),
            published_frontier,
            self.open_layer_watermark.borrow().watermark(),
            roots,
        )?;
        if let Some(layer) = retained_min {
            frontier = frontier.min(layer);
        }
        builder
            .borrow_mut()
            .evict_with_programs(&mut programs, frontier)?;
        Ok(true)
    }

    /// Run the complete bounded pipeline to a terminal outcome.
    ///
    /// # Errors
    ///
    /// Returns the first unscoped stage failure.
    pub async fn run(
        self,
        phase: StreamingPhaseContext,
    ) -> Result<StreamingRunOutcome, StreamingPipelineError> {
        self.run_fused(phase).await
    }

    async fn run_fused(
        self,
        phase: StreamingPhaseContext,
    ) -> Result<StreamingRunOutcome, StreamingPipelineError> {
        let StreamingPhaseContext {
            clock,
            mut reporter,
            mut stop,
        } = phase;

        *self.observability.borrow_mut() = Some(StreamingPlaneObserver::new(clock.clone()));
        let this = &self;
        let mut state = if this.is_action_limit_reached() {
            PipelinePhase::Draining(DrainReason::ActionLimit)
        } else {
            PipelinePhase::Pulling
        };
        let mut next_drain_ns = clock
            .now_ns()
            .saturating_add(this.limits.report_drain_interval_ns);
        // The freeze scheduler is constructed here rather than at `prepare()`
        // time because the paired writers are only available once `run_fused`
        // starts — mirroring how `observability` is installed above.
        let has_freeze_scheduler = this.segment_builder.is_some();
        if let Some(builder) = this.segment_builder.clone() {
            *this.freeze_scheduler.borrow_mut() = Some(FreezeScheduler::new(
                builder,
                this.program_builder.clone().ok_or_else(|| {
                    StreamingPipelineError::Restored("content writer has no program owner".into())
                })?,
                this.limits.freeze_interval_ns,
            ));
        }
        let mut next_freeze_ns = clock
            .now_ns()
            .saturating_add(this.limits.freeze_interval_ns);
        // Set when a freeze tick defers its eviction pass because the session
        // or sink is mid-admission. Retried at the next admission boundary,
        // when those borrows are provably free — without the retry,
        // back-to-back suspending admissions would defer every tick and
        // reclamation would starve.
        let mut needs_eviction = false;
        // Exactly one owned in-flight admission cycle. Retaining it here rather
        // than rebuilding it every iteration is what makes "no source pull while
        // a downstream reservation is pending" a property of the loop instead of
        // a convention: a settle event resolving first must not cancel the
        // submission that settle is meant to unblock.
        let mut inflight: Option<
            LocalBoxFuture<'_, Result<Option<DrainReason>, StreamingPipelineError>>,
        > = None;

        let mut has_cancelled_physical_work = false;
        let mut has_observed_stop = false;
        loop {
            // A phase stop still cancels accepted work after a finite seal or
            // action limit. Consume the latch once, before testing quiescence,
            // without replacing an already classified invariant failure.
            if !has_observed_stop && stop.is_stopped() {
                has_observed_stop = true;
                state = state.after_external_stop();
            }
            if let PipelinePhase::Draining(reason) = state
                && reason.cancels_inflight()
                && !has_cancelled_physical_work
            {
                // Cancellation must precede quiescence: a parked HTTP future
                // cannot produce the receipt that would otherwise unlock shutdown.
                drop(inflight.take());
                if let Some(issuer) = this.measurement_source.borrow().as_ref() {
                    use aiperf_workloads::timing::scheduler::LocalTaskScheduler;
                    issuer.runtime.scheduler().cancel_all();
                }
                has_cancelled_physical_work = true;
            }
            if let PipelinePhase::Draining(reason) = state
                && this.is_quiescent()
            {
                // Load-bearing drop, not a dead store: a retained admission
                // cycle may be parked inside the action host's `submit` and so
                // still holds that borrow, which `shutdown` needs to join the
                // drivers. The unit it was building was never accepted, so
                // nothing settles for it.
                drop(inflight.take());
                this.shutdown(reason).await?;
                // The measurement is frozen after shutdown joined every driver,
                // so no observer can still be writing, and before the terminal
                // cut so the reported horizons and the reported metrics describe
                // the same prefix.
                let measurement = this.take_measurement(clock.now_ns());
                reporter
                    .drain_reports()
                    .map_err(StreamingPipelineError::Reliability)?;
                this.refresh_observability_boundary();
                return Ok(StreamingRunOutcome {
                    terminal_reason: reason.terminal_reason(),
                    observability: this.observability_snapshot(),
                    measurement,
                });
            }

            let is_admitting = matches!(state, PipelinePhase::Pulling)
                && !this.control.is_admission_fenced()
                && !this.is_source_sealed.get();
            if !is_admitting {
                // A fenced or sealed pipeline pulls nothing, so a parked
                // admission cycle is dropped rather than retained: the unit it
                // was building was never accepted and nothing settles for it.
                inflight = None;
            } else if inflight.is_none() && !this.session.borrow().has_pending_retirement() {
                // A checked frontier retires the old generation before another
                // source/decode cycle can insert its replacement at ordinal zero.
                inflight = Some(this.admit_next_unit().boxed_local());
            }
            // Check readiness on EVERY poll: admission can acquire a stage after
            // this select first parks, before an event wakes it again.
            let can_settle = || {
                this.session.try_borrow_mut().is_ok()
                    && this.sink.try_borrow_mut().is_ok()
                    && this.submitter.try_borrow_mut().is_ok()
                    && this.policy.try_borrow_mut().is_ok()
            };

            let step = select_biased! {
                // 1. Settlement first: it is the only arm that returns capacity.
                //    Preferring it over admission is what keeps a saturated
                //    pipeline from livelocking on a submit only a settle can
                //    unblock.
                event = next_placement_event(&this.placement_driver).fuse() => {
                    LoopStep::Placement(event)
                }
                // 2. Action events, republished as the single `PlacementEvent::Action`
                //    route back into session state.
                event = next_action_event(&this.action, can_settle).fuse() => {
                    LoopStep::Action(event)
                }
                // 3. Phase cancellation remains live during ordinary drains.
                _ = async {
                    if !has_observed_stop {
                        let _ = stop.stopped().await;
                    } else {
                        std::future::pending::<()>().await;
                    }
                }.fuse() => LoopStep::Stopped,
                // 4. Reliability-drain tick, on the run clock.
                _ = clock_tick(&clock, next_drain_ns).fuse() => LoopStep::DrainReports,
                // 4b. Segment-store freeze-scheduler tick, on the run clock.
                //     Independent cadence from the drain tick above and from
                //     the trie's window_size — parks forever when this run
                //     never installed a segment builder. Ordered behind
                //     Placement/Action so a settle already in hand is always
                //     applied before a tick observes the resulting watermark;
                //     sustained Placement/Action traffic could in principle
                //     delay a tick indefinitely, but freezing and eviction are
                //     both amortized housekeeping with no correctness
                //     deadline, so a late tick only defers reclaiming already-
                //     safe layers rather than causing unbounded growth.
                _ = freeze_tick(&clock, has_freeze_scheduler, next_freeze_ns).fuse() => {
                    LoopStep::FreezeTick
                }
                // 5. Admission LAST, and only while nothing downstream is pending.
                //    While an admission cycle is in flight this arm owns the task,
                //    so there is deliberately no concurrent source pull.
                admitted = poll_inflight(&mut inflight).fuse() => {
                    LoopStep::Admitted(admitted)
                }
            };

            match step {
                LoopStep::Placement(event) => {
                    let event = event.map_err(StreamingPipelineError::Placement)?;
                    this.settle_placement_event(event).await?;
                }
                LoopStep::Action(event) => {
                    let event = event.map_err(StreamingPipelineError::Action)?;
                    // The action host's events reach session state only by being
                    // republished here as `PlacementEvent::Action`; the pipeline
                    // holds no second path into `observe_execution`.
                    this.settle_placement_event(PlacementEvent::Action(event))
                        .await?;
                }
                LoopStep::Stopped => {
                    has_observed_stop = true;
                    state = state.after_external_stop();
                }
                LoopStep::DrainReports => {
                    // Adapters only enqueue; the reporter is the sole classifier,
                    // and every other drain in it is incidental to some unrelated
                    // operation. Draining here makes report retention a property
                    // of the loop's schedule rather than of any other cadence.
                    reporter
                        .drain_reports()
                        .map_err(StreamingPipelineError::Reliability)?;
                    this.refresh_observability_boundary();
                    next_drain_ns = clock
                        .now_ns()
                        .saturating_add(this.limits.report_drain_interval_ns);
                }
                LoopStep::FreezeTick => {
                    if let Some(scheduler) = this.freeze_scheduler.borrow().as_ref() {
                        scheduler.tick()?;
                        needs_eviction = !this.evict_frozen_layers()?;
                    }
                    next_freeze_ns = clock
                        .now_ns()
                        .saturating_add(this.limits.freeze_interval_ns);
                }
                LoopStep::Admitted(result) => {
                    inflight = None;
                    // Take the admission outcome first: a failed admission must
                    // report its own error. Retrying eviction on a coordinator
                    // whose admission just failed could replace that root cause
                    // with an eviction-side error.
                    let reason = result?;
                    // The completed admission released its session and sink
                    // borrows, so this is the earliest point a deferred
                    // eviction pass can safely run.
                    if needs_eviction {
                        needs_eviction = !this.evict_frozen_layers()?;
                    }
                    if let Some(reason) = reason {
                        state = PipelinePhase::Draining(reason);
                        #[cfg(feature = "test-util")]
                        if let Some(observer) = &this.drain_observer {
                            observer(reason);
                        }
                    }
                }
            }
        }
    }

    /// Reserve every downstream permit, pull one unit, and admit its actions.
    ///
    /// Returns the drain reason when the source sealed. While this future is
    /// pending on any downstream reservation, the fused loop has no other arm
    /// that can pull from the source, which is why
    #[expect(
        clippy::expect_used,
        reason = "invariant: a live pipeline owns its source and format until it drains"
    )]
    async fn admit_next_unit(&self) -> Result<Option<DrainReason>, StreamingPipelineError> {
        if self.restored_fragments.is_some() {
            return self.admit_restored_event().await;
        }
        if self.decoder.borrow().is_some() {
            return self.decode_and_admit().await;
        }

        let span = self.open_span(StreamingStage::Source);
        let event = {
            let source = self.source.as_ref().expect("live pipeline has a source");
            source.borrow_mut().next_event().await
        };
        self.close_span(span);
        self.source_pulls.set(self.source_pulls.get() + 1);
        let event = match event {
            Ok(event) => event,
            Err(error) if error.is_stopped() => return Ok(Some(DrainReason::Cancelled)),
            Err(error) => return Err(StreamingPipelineError::Source(error)),
        };

        match event {
            SourceEvent::Partition(partition) => {
                let required_access = {
                    let format = self
                        .format
                        .as_ref()
                        .expect("live pipeline has a format")
                        .borrow();
                    format.descriptor().required_access
                };
                let request = match required_access {
                    PartitionAccessKind::SeekableLocal => PartitionAccessRequest::SeekableLocal,
                    PartitionAccessKind::Sequential => {
                        PartitionAccessRequest::Sequential { resume_offset: 0 }
                    }
                    PartitionAccessKind::RangeReadable => PartitionAccessRequest::RangeReadable,
                };
                let span = self.open_span(StreamingStage::Acquire);
                let acquired = partition
                    .content()
                    .acquire(request, &self.acquisition)
                    .await
                    .map_err(StreamingPipelineError::Source)?;
                self.close_span(span);
                let decoder = {
                    let mut format = self
                        .format
                        .as_ref()
                        .expect("live pipeline has a format")
                        .borrow_mut();
                    format
                        .begin_partition(acquired, None)
                        .await
                        .map_err(StreamingPipelineError::Format)?
                };
                *self.decoder.borrow_mut() = Some(decoder);
                Ok(None)
            }
            SourceEvent::Frontier(frontier) => {
                let mut events = PipelineFormatSink::default();
                {
                    let mut format = self
                        .format
                        .as_ref()
                        .expect("live pipeline has a format")
                        .borrow_mut();
                    format
                        .advance_source_frontier(frontier, &mut events)
                        .await
                        .map_err(StreamingPipelineError::Format)?;
                }
                self.apply_format_events(events.events).await?;
                if self.is_action_limit_reached() {
                    Ok(Some(DrainReason::ActionLimit))
                } else {
                    Ok(None)
                }
            }
            SourceEvent::Seal(seal) => {
                let mut events = PipelineFormatSink::default();
                {
                    let mut format = self
                        .format
                        .as_ref()
                        .expect("live pipeline has a format")
                        .borrow_mut();
                    format
                        .seal(seal.clone(), &mut events)
                        .await
                        .map_err(StreamingPipelineError::Format)?;
                }
                self.apply_format_events(events.events).await?;
                {
                    let mut session = self.session.borrow_mut();
                    let mut sink = self.sink.borrow_mut();
                    session
                        .seal(seal, &mut *sink)
                        .await
                        .map_err(StreamingPipelineError::Session)?;
                }
                self.drain_sink().await?;
                self.is_source_sealed.set(true);
                Ok(Some(DrainReason::Sealed))
            }
        }
    }

    #[expect(
        clippy::expect_used,
        reason = "invariant: a restored pipeline owns its fragment budget until it drains"
    )]
    async fn admit_restored_event(&self) -> Result<Option<DrainReason>, StreamingPipelineError> {
        use aiperf_workloads::streaming::snapshot::PortableStreamingEvent;
        let event = self
            .restored
            .borrow_mut()
            .as_mut()
            .and_then(Iterator::next)
            .ok_or_else(|| {
                StreamingPipelineError::Restored(
                    "sealed snapshot exhausted without a terminal event".into(),
                )
            })?;
        self.source_pulls.set(self.source_pulls.get() + 1);
        match event {
            PortableStreamingEvent::Fragment(fragment) => {
                let budget = self
                    .restored_fragments
                    .as_ref()
                    .expect("restored budget installed");
                let fragment = (*fragment)
                    .restore(budget)
                    .await
                    .map_err(|error| StreamingPipelineError::Restored(error.to_string()))?;
                {
                    let mut session = self.session.borrow_mut();
                    let mut sink = self.sink.borrow_mut();
                    session
                        .ingest(fragment, &mut *sink)
                        .await
                        .map_err(StreamingPipelineError::Session)?;
                }
                self.drain_sink().await?;
                Ok(self
                    .is_action_limit_reached()
                    .then_some(DrainReason::ActionLimit))
            }
            PortableStreamingEvent::SessionFrontier { through, digest } => {
                let watermark =
                    aiperf_workloads::streaming::format::SessionWatermark { through, digest };
                {
                    let mut session = self.session.borrow_mut();
                    let mut sink = self.sink.borrow_mut();
                    session
                        .advance_watermark(watermark, &mut *sink)
                        .await
                        .map_err(StreamingPipelineError::Session)?;
                }
                self.drain_sink().await?;
                Ok(self
                    .is_action_limit_reached()
                    .then_some(DrainReason::ActionLimit))
            }
            PortableStreamingEvent::Seal {
                final_position,
                digest,
            } => {
                let seal = aiperf_workloads::streaming::source::SourceSeal {
                    final_position,
                    digest,
                };
                {
                    let mut session = self.session.borrow_mut();
                    let mut sink = self.sink.borrow_mut();
                    session
                        .seal(seal, &mut *sink)
                        .await
                        .map_err(StreamingPipelineError::Session)?;
                }
                self.drain_sink().await?;
                self.is_source_sealed.set(true);
                Ok(Some(DrainReason::Sealed))
            }
        }
    }

    async fn decode_and_admit(&self) -> Result<Option<DrainReason>, StreamingPipelineError> {
        if self.is_action_limit_reached() {
            return Ok(Some(DrainReason::ActionLimit));
        }
        let span = self.open_span(StreamingStage::Decode);
        let decode_batch = self.decode_batch_budget();
        let step = {
            let mut decoder = self.decoder.borrow_mut();
            let Some(decoder) = decoder.as_mut() else {
                return Ok(None);
            };
            decoder.next_batch(decode_batch).await
        };
        self.close_span(span);
        match step.map_err(StreamingPipelineError::Format)? {
            DecodeStep::Batch(batch) => {
                for fragment in batch.fragments {
                    let span = self.open_span(StreamingStage::Session);
                    {
                        let mut session = self.session.borrow_mut();
                        let mut sink = self.sink.borrow_mut();
                        session
                            .ingest(fragment, &mut *sink)
                            .await
                            .map_err(StreamingPipelineError::Session)?;
                    }
                    self.close_span(span);
                    self.drain_sink().await?;
                    if self.is_action_limit_reached() {
                        return Ok(Some(DrainReason::ActionLimit));
                    }
                }
                Ok(None)
            }
            DecodeStep::End(_) => {
                *self.decoder.borrow_mut() = None;
                Ok(None)
            }
        }
    }

    async fn wait_for_retirement(&self) {
        // The fused loop keeps polling settlement, stop, and report ticks while
        // this cycle retains its remaining bounded batch, without stage borrows.
        std::future::poll_fn(|_| {
            if self.session.borrow().has_pending_retirement() {
                std::task::Poll::Pending
            } else {
                std::task::Poll::Ready(())
            }
        })
        .await;
    }

    async fn apply_format_events(
        &self,
        events: Vec<FormatEvent>,
    ) -> Result<(), StreamingPipelineError> {
        for event in events {
            self.wait_for_retirement().await;
            {
                let mut session = self.session.borrow_mut();
                let mut sink = self.sink.borrow_mut();
                match event {
                    FormatEvent::Fragment(fragment) => session
                        .ingest(fragment, &mut *sink)
                        .await
                        .map_err(StreamingPipelineError::Session)?,
                    FormatEvent::SessionFrontier(watermark) => session
                        .advance_watermark(watermark, &mut *sink)
                        .await
                        .map_err(StreamingPipelineError::Session)?,
                }
            }
            self.drain_sink().await?;
        }
        Ok(())
    }

    async fn drain_sink(&self) -> Result<(), StreamingPipelineError> {
        let actions = self.sink.borrow_mut().drain();
        // Open every drained action's eviction-watermark entry here, before any
        // of them reaches an `.await` that can yield to the fused loop's
        // `FreezeTick` arm. A content leaf handle is already a real, interned
        // segment reference by the time an action reaches this sink — draining
        // is synchronous, so this is the earliest point in the pipeline that
        // can protect the whole batch, including a sibling still sitting in
        // this `Vec` while an earlier one awaits its own admission below.
        if let Some(programs) = self.program_builder.as_ref() {
            let mut watermark = self.open_layer_watermark.borrow_mut();
            for action in &actions {
                if let Some(leaf) = action.payload().content_program() {
                    let min_reachable_layer =
                        programs.borrow().arena().min_reachable_layer(leaf)?;
                    watermark.open(action.action_id(), min_reachable_layer);
                }
            }
        }
        let mut actions = actions.into_iter();
        while let Some(action) = actions.next() {
            if let Err(error) = self.admit_action(action).await {
                // `admit_action` already closed its own entry on failure. Close
                // every sibling this batch opened but never reached `admit_action`
                // for, since the early return below drops the rest of `actions`
                // unvisited.
                let mut watermark = self.open_layer_watermark.borrow_mut();
                for remaining in actions {
                    watermark.close(remaining.action_id());
                }
                return Err(error);
            }
        }
        Ok(())
    }

    /// This action's eviction-watermark entry, if any, was already opened by
    /// [`Self::drain_sink`] before this function was ever called — the
    /// caller's job here is only to close it on any early exit that leaves
    /// the action genuinely unadmitted, which [`Self::admit_action_inner`]
    /// does uniformly for its route/reservation/placement/submit failures.
    async fn admit_action(
        &self,
        action: ExecutableDatasetAction,
    ) -> Result<(), StreamingPipelineError> {
        let action_id = action.action_id();
        let result = self.admit_action_inner(action).await;
        if result.is_err() {
            // Every early exit below — a route-admission refusal, a failed
            // reservation, a refused placement decision, or a refused submit —
            // equally releases this action's claim on the segment layers its
            // content leaf handle references, exactly like a terminal
            // disposition does in `settle_action_event`. `close` is a safe
            // no-op when this action was never opened (no content leaf handle,
            // or no segment builder installed for this run).
            self.open_layer_watermark.borrow_mut().close(action_id);
        }
        result
    }

    /// Route, place, and submit exactly one causally ready action.
    ///
    /// `reserve_route` is polled on the separately owned admission object, so a
    /// terminal event arriving while the reservation is pending can still call
    /// `observe_session_terminal` on the policy and release route capacity. Once
    /// the reservation resolves, `install_route_reservation` and `place` run
    /// with no intervening `.await`, so the route map and the proven capacity
    /// cannot diverge.
    ///
    /// Every error returned here means the action never became genuinely
    /// admitted, so [`Self::admit_action`] closing its watermark entry
    /// unconditionally on `Err` is correct. Once `action_host.submit` below
    /// has returned `Ok`, the action *is* admitted — a subsequent
    /// `bind_sequence` failure is handled inline rather than propagated,
    /// specifically so it cannot trigger that same close.
    async fn admit_action_inner(
        &self,
        action: ExecutableDatasetAction,
    ) -> Result<(), StreamingPipelineError> {
        // Reservation 4: the placement route charge, when the policy declares one.
        let charge = {
            let policy = self.policy.borrow();
            policy
                .route_admission(&action)
                .map_err(StreamingPipelineError::Placement)?
        };
        let span = self.open_span(StreamingStage::Placement);
        let reservation = match charge {
            Some(charge) => Some(
                self.admission
                    .borrow_mut()
                    .reserve_route(charge)
                    .await
                    .map_err(StreamingPipelineError::Placement)?,
            ),
            None => None,
        };
        self.close_span(span);

        // Synchronous block: no `.await` between installing the proven capacity
        // and deciding the route it pays for.
        let decision = {
            let mut policy = self.policy.borrow_mut();
            if let Some(reservation) = reservation {
                policy
                    .install_route_reservation(reservation)
                    .map_err(StreamingPipelineError::Placement)?;
            }
            policy
                .place(&action)
                .map_err(StreamingPipelineError::Placement)?
        };

        // Reservation 5: the bounded placement slab entry.
        let handle = {
            let mut submitter = self.submitter.borrow_mut();
            submitter
                .prepare(decision, &action)
                .await
                .map_err(StreamingPipelineError::Placement)?
        };
        let action_id = action.action_id();
        self.placements.borrow_mut().insert(action_id, handle);
        *self
            .session_inflight
            .borrow_mut()
            .entry(handle.session)
            .or_insert(0) += 1;

        // Reservations 6 and 7: the active-execution lease and, transitively
        // inside the binding's own `submit`, the terminal-record permit. The
        // host assigns the dense global sequence here; the pipeline does not.
        let span = self.open_span(StreamingStage::Action);
        let sequence = {
            let mut action_host = self.action.borrow_mut();
            action_host.submit(action).await
        };
        self.close_span(span);
        let sequence = match sequence {
            Ok(sequence) => sequence,
            Err(error) => {
                // A refused submission consumes no sequence, so the prepared
                // placement must not outlive it.
                self.release_placement(action_id).await?;
                return Err(StreamingPipelineError::Action(error));
            }
        };
        // The action is genuinely admitted from here on: `submit` above
        // already succeeded and consumed `sequence`. `bind_sequence` only
        // records that sequence on the placement submitter's own prepared
        // entry for its internal bookkeeping; a failure here (an unknown
        // handle, or a double bind) does not mean this action failed to
        // admit, so it must not propagate through the `?` early-return
        // `admit_action` relies on to close a not-yet-admitted action's
        // watermark entry — this action's entry stays open and will close
        // normally through `settle_action_event` when it reaches terminal.
        if let Err(error) = self.bind_sequence(action_id, handle.id, sequence) {
            tracing::error!(
                error = %error,
                action_id = ?action_id,
                "failed to bind global sequence onto an already-submitted placement"
            );
        }
        self.accepted.set(self.accepted.get() + 1);
        Ok(())
    }

    fn bind_sequence(
        &self,
        action_id: aiperf_workloads::streaming::identity::StableActionId,
        handle: PlacementHandleId,
        sequence: GlobalSequence,
    ) -> Result<(), StreamingPipelineError> {
        self.submitter
            .borrow_mut()
            .bind_sequence(handle, sequence)
            .map_err(StreamingPipelineError::Placement)?;
        if let Some(entry) = self.placements.borrow_mut().get_mut(&action_id) {
            entry.global_sequence = Some(sequence);
        }
        Ok(())
    }

    async fn release_placement(
        &self,
        action_id: aiperf_workloads::streaming::identity::StableActionId,
    ) -> Result<(), StreamingPipelineError> {
        let handle = self.placements.borrow_mut().remove(&action_id);
        if let Some(handle) = handle {
            self.submitter
                .borrow_mut()
                .release(handle.id)
                .await
                .map_err(StreamingPipelineError::Placement)?;
        }
        Ok(())
    }

    /// Decrement one session's in-flight count and report whether it reached zero.
    fn is_session_causally_terminal(&self, session: StableSessionKey) -> bool {
        let mut inflight = self.session_inflight.borrow_mut();
        let Some(count) = inflight.get_mut(&session) else {
            return false;
        };
        *count = count.saturating_sub(1);
        if *count == 0 {
            inflight.remove(&session);
            return true;
        }
        false
    }

    /// Apply one settle event.
    ///
    /// `PlacementEvent::Action` is the only variant that reaches session state.
    async fn settle_placement_event(
        &self,
        event: PlacementEvent,
    ) -> Result<(), StreamingPipelineError> {
        match event {
            PlacementEvent::Prepared(_) => Ok(()),
            PlacementEvent::Released(receipt) => {
                self.submitter
                    .borrow_mut()
                    .release(receipt.handle)
                    .await
                    .map_err(StreamingPipelineError::Placement)?;
                Ok(())
            }
            PlacementEvent::Failed(receipt) => {
                debug!(
                    code = ?receipt.code,
                    handle = ?receipt.handle,
                    component = "streaming.pipeline",
                    "placement reported a scoped failure"
                );
                Ok(())
            }
            PlacementEvent::Action(event) => self.settle_action_event(event).await,
        }
    }

    async fn settle_action_event(
        &self,
        event: ActionExecutionEvent,
    ) -> Result<(), StreamingPipelineError> {
        let terminal = match &event {
            ActionExecutionEvent::Terminal(receipt) => {
                Some((receipt.event.action_id, receipt.disposition))
            }
            _ => None,
        };

        // Endpoint time is admission receipt to terminal receipt. Both are stage
        // boundaries the loop already visits; nothing here runs inside a token
        // callback, and the first-token event is deliberately not observed.
        if let ActionExecutionEvent::Admitted(receipt) = &event
            && let Some(span) = self.open_span(StreamingStage::Terminal)
        {
            self.action_spans
                .borrow_mut()
                .insert(receipt.event.action_id, span);
        }

        {
            let mut session = self.session.borrow_mut();
            let mut sink = self.sink.borrow_mut();
            session
                .observe_execution(event, &mut *sink)
                .await
                .map_err(StreamingPipelineError::Session)?;
        }

        if let Some((action_id, disposition)) = terminal {
            let span = self.action_spans.borrow_mut().remove(&action_id);
            self.close_span(span);
            // Close the eviction-watermark entry as soon as the action is
            // provably terminal, regardless of disposition: a failed, dropped,
            // completed, or cancelled action equally releases its claim on the
            // segment layers it referenced.
            self.open_layer_watermark.borrow_mut().close(action_id);
            match disposition {
                ActionTerminalDisposition::Failed => {
                    self.observe(StreamingPlaneObserver::observe_failed_terminal_action);
                }
                ActionTerminalDisposition::Dropped => {
                    self.observe(|observer| {
                        observer.observe_drop(
                            aiperf_workloads::streaming::observability::StreamingDropReason::Overload,
                        );
                    });
                }
                ActionTerminalDisposition::Completed | ActionTerminalDisposition::Cancelled => {}
            }
            let handle = self.placements.borrow().get(&action_id).copied();
            if let Some(handle) = handle {
                // A route serves a session, not an action, so it is fenced only
                // once every action placed on it has reached terminal. Releasing
                // per action would fence the epoch out from under the session's
                // own siblings.
                let frontier = self.sink.borrow().frontier.clone();
                if self.is_session_causally_terminal(handle.session)
                    && let Some(frontier) = frontier
                {
                    // Route capacity returns here, which is what wakes a pending
                    // reservation in the next reserve phase.
                    self.policy
                        .borrow_mut()
                        .observe_session_terminal(handle.session, handle.ownership_epoch, &frontier)
                        .map_err(StreamingPipelineError::Placement)?;
                }
                self.release_placement(action_id).await?;
            }
            self.settled.set(self.settled.get() + 1);
            debug!(
                ?disposition,
                settled = self.settled.get(),
                component = "streaming.pipeline",
                "action reached terminal"
            );
            // Drop the finalized entry to release its budget leases (admission
            // lease + terminal receipt lease) back to the state budget. Without
            // this the finalized BTreeMap accumulates entries indefinitely and
            // exhausts the item semaphore after decoded_fragments actions.
            let _ = self.action.borrow_mut().take_finalized(action_id);
        }

        // Actions the fold emitted in response are admitted under the same
        // permit chain as authored ones.
        self.drain_sink().await
    }

    /// Fence admission, cancel or drain accepted work, and join every owner.
    async fn shutdown(&self, reason: DrainReason) -> Result<(), StreamingPipelineError> {
        self.control.fence_admission();
        self.placement_control.stop_preparing();
        self.placement_control.cancel_pending();

        if reason.cancels_inflight() {
            self.placement_control
                .cancel_inflight()
                .await
                .map_err(StreamingPipelineError::Placement)?;
        }

        {
            let mut action = self.action.borrow_mut();
            action
                .cancel_and_join()
                .await
                .map_err(StreamingPipelineError::Action)?;
        }
        self.placement_driver
            .borrow_mut()
            .drain()
            .await
            .map_err(StreamingPipelineError::Placement)?;
        // End-of-run flush: the tick above is a cadence, not a guarantee. A
        // seal or shutdown can land mid-interval with a partial current pool
        // still unfrozen, so fire one final, unconditional freeze here before
        // returning.
        if let Some(scheduler) = self.freeze_scheduler.borrow().as_ref() {
            scheduler.flush()?;
        }
        Ok(())
    }

    fn current_cut(
        &self,
        sink: &PipelineActionSink,
    ) -> aiperf_workloads::streaming::progress::StreamProgressCut {
        use aiperf_workloads::streaming::unit::SourcePosition;
        use {
            aiperf_workloads::streaming::progress::AcquisitionHorizon,
            aiperf_workloads::streaming::progress::AdmissionHorizon,
            aiperf_workloads::streaming::progress::DecodeHorizon,
            aiperf_workloads::streaming::progress::DiscoveryHorizon,
            aiperf_workloads::streaming::progress::EventTimeWatermark,
            aiperf_workloads::streaming::progress::OrderedActionHorizon,
            aiperf_workloads::streaming::progress::StreamProgressCut,
            aiperf_workloads::streaming::progress::TerminalActionHorizon,
        };

        let frontier = sink
            .frontier
            .clone()
            .unwrap_or_else(|| SessionCausalFrontier {
                through_sequence: GlobalSequence::new(0),
                event_time: None,
                digest: ContentDigest::from_bytes([0; 32]),
            });
        let position = SourcePosition::new(self.source_pulls.get());
        StreamProgressCut {
            discovered: DiscoveryHorizon::new(position),
            acquired: AcquisitionHorizon::new(position),
            decoded: DecodeHorizon::new(position),
            ordered: OrderedActionHorizon::new(GlobalSequence::new(self.accepted.get())),
            admitted: AdmissionHorizon::new(GlobalSequence::new(self.accepted.get())),
            terminal: TerminalActionHorizon::new(GlobalSequence::new(self.settled.get())),
            event_watermark: EventTimeWatermark::Unknown,
            causal_frontier: frontier,
            handled_issues: aiperf_workloads::streaming::reliability::HandledIssueCut::empty(),
        }
    }

    /// Apply one host-selected disposition to the pipeline's own state.
    ///
    /// The pipeline selects nothing. `Retry`, `Backpressure`, `Quarantine`,
    /// `Hole`, `Continue`, `TerminalActionReceipt`, and `ExportIncomplete` all
    /// keep the run alive; only `FailRun` — which only the reliability module's
    /// private classifier can produce — reaches failed-run shutdown.
    ///
    /// A `StreamingIssueOutcome` has private fields and is constructed only
    /// inside `reliability.rs`, so a caller outside that module cannot hand the
    /// pipeline a forged `Continue`.
    pub fn apply_disposition(
        &self,
        outcome: StreamingIssueOutcome,
        state: PipelinePhase,
    ) -> PipelinePhase {
        if outcome.needs_admission_fence() {
            self.control.fence_admission();
        }
        match outcome.disposition() {
            StreamingIssueDisposition::FailRun => {
                PipelinePhase::Draining(DrainReason::FailedInvariant {
                    issue_id: outcome.issue_id(),
                })
            }
            StreamingIssueDisposition::Retry
            | StreamingIssueDisposition::Backpressure
            | StreamingIssueDisposition::Quarantine
            | StreamingIssueDisposition::Hole
            | StreamingIssueDisposition::Continue
            | StreamingIssueDisposition::TerminalActionReceipt
            | StreamingIssueDisposition::ExportIncomplete => {
                if outcome.needs_admission_fence() {
                    PipelinePhase::Draining(DrainReason::ReliabilityFence {
                        issue_id: outcome.issue_id(),
                    })
                } else {
                    state
                }
            }
        }
    }
}

/// Compute the paired frontier; a missing retained root is never a safe layer.
fn program_eviction_frontier(
    programs: &aiperf_core::segment_store::program::ProgramArena,
    published_frontier: u32,
    open_action_layer: Option<u32>,
    roots: impl IntoIterator<Item = aiperf_core::segment_store::program::ProgramId>,
) -> aiperf_core::segment_store::error::SegmentResult<u32> {
    let mut frontier =
        open_action_layer.map_or(published_frontier, |layer| published_frontier.min(layer));
    for root in roots {
        frontier = frontier.min(programs.min_reachable_layer(root)?);
    }
    Ok(frontier)
}

/// One resolved arm of the fused loop.
enum LoopStep {
    Placement(Result<PlacementEvent, PlacementError>),
    Action(Result<ActionExecutionEvent, ActionExecutionError>),
    Stopped,
    DrainReports,
    FreezeTick,
    Admitted(Result<Option<DrainReason>, StreamingPipelineError>),
}

/// Poll the retained admission cycle, or park when there is none.
///
/// The boxed future stays in `slot`, so the wrapper this returns can be dropped
/// by `select_biased!` without cancelling the admission cycle it polls.
async fn poll_inflight<T>(slot: &mut Option<LocalBoxFuture<'_, T>>) -> T {
    match slot.as_mut() {
        Some(inflight) => inflight.await,
        None => std::future::pending().await,
    }
}

/// Await the next placement event without holding a borrow across the loop body.
async fn next_placement_event(
    cell: &StageCell<Box<dyn StreamingPlacementDriver>>,
) -> Result<PlacementEvent, PlacementError> {
    let mut driver = cell.borrow_mut();
    driver.next_event().await
}

/// Await the next action event, or park when the host borrow belongs elsewhere.
///
/// Every binding already promises cancel-safe `next_event`. A single poll
/// releases its host borrow on Pending, so a parked source pull and event
/// delivery can coexist. The scheduled driver retains a worker-local waker
/// outside this borrowing future, registering before its queue check. Receipt
/// delivery therefore wakes drains and retirement fences even though this
/// future is dropped after every Pending poll; it needs no report-clock tick.
async fn next_action_event(
    cell: &RefCell<StreamingActionHost>,
    can_settle: impl Fn() -> bool,
) -> Result<ActionExecutionEvent, ActionExecutionError> {
    std::future::poll_fn(|cx| {
        if !can_settle() {
            return std::task::Poll::Pending;
        }
        let Ok(mut host) = cell.try_borrow_mut() else {
            return std::task::Poll::Pending;
        };
        // Pin the host future in place: this arm is reconstructed and polled
        // once per fused-loop iteration, so a `Box::pin` here would allocate on
        // every poll.
        let mut next = std::pin::pin!(host.next_event());
        std::future::Future::poll(next.as_mut(), cx)
    })
    .await
}

/// Sleep on the run clock until the next tick deadline.
async fn clock_tick(clock: &Rc<dyn Clock>, deadline_ns: i64) {
    let remaining = deadline_ns.saturating_sub(clock.now_ns());
    Rc::clone(clock).sleep(remaining).await;
}

/// Sleep until the next freeze-scheduler deadline, or park forever when this
/// run installed no segment builder. A static enable flag keeps one future type
/// regardless of whether a freeze scheduler is present.
async fn freeze_tick(clock: &Rc<dyn Clock>, enabled: bool, deadline_ns: i64) {
    if !enabled {
        return std::future::pending().await;
    }
    clock_tick(clock, deadline_ns).await;
}

#[cfg(test)]
mod live_event_tests {
    use super::*;
    use aiperf_workloads::streaming::action::StreamingActionSinkFactory;

    #[test]
    fn external_stop_cancels_natural_drains_without_masking_invariants() {
        for phase in [
            PipelinePhase::Pulling,
            PipelinePhase::Draining(DrainReason::Sealed),
            PipelinePhase::Draining(DrainReason::ActionLimit),
            PipelinePhase::Draining(DrainReason::ReliabilityFence {
                issue_id: ContentDigest::from_bytes([1; 32]),
            }),
            PipelinePhase::Draining(DrainReason::Cancelled),
        ] {
            assert_eq!(
                phase.after_external_stop(),
                PipelinePhase::Draining(DrainReason::Cancelled)
            );
        }
        let failed = PipelinePhase::Draining(DrainReason::FailedInvariant {
            issue_id: ContentDigest::from_bytes([2; 32]),
        });
        assert_eq!(failed.after_external_stop(), failed);
    }

    use {
        aiperf_workloads::streaming::identity::ContentDigest,
        aiperf_workloads::streaming::identity::ImmutableObjectIdentity,
        aiperf_workloads::streaming::identity::LogicalReplayRunId,
        aiperf_workloads::streaming::identity::StableActionId,
        aiperf_workloads::streaming::identity::StableOrderKey,
    };
    use {
        aiperf_workloads::streaming::unit::ActionContentLeaseSet,
        aiperf_workloads::streaming::unit::DatasetActionV1,
        aiperf_workloads::streaming::unit::SessionFragmentLease,
        aiperf_workloads::streaming::unit::SessionTerminalAction,
        aiperf_workloads::streaming::unit::SourcePosition,
        aiperf_workloads::streaming::unit::UnitProvenance,
    };

    #[tokio::test]
    async fn endpoint_limit_keeps_lifecycle_terminals_and_pending_capacity_explicit() {
        let budget = aiperf_workloads::streaming::budget::StreamingResourceBudget::new(
            aiperf_workloads::streaming::budget::BudgetLimits {
                max_items: 8,
                max_bytes: 4096,
            },
        )
        .unwrap();
        let make = |id: u8, terminal: bool| {
            ExecutableDatasetAction::new(
                StableActionId::from_bytes([id; 32]),
                StableSessionKey::from_bytes([id; 32]),
                Default::default(),
                None,
                StableOrderKey::from_bytes([id; 32]),
                SourcePosition::new(0),
                UnitProvenance {
                    source_partition: ImmutableObjectIdentity::from_bytes([1; 32]),
                    source_position: SourcePosition::new(0),
                    format_semantic_digest: ContentDigest::from_bytes([2; 32]),
                },
                if terminal {
                    DatasetActionV1::SessionTerminal(SessionTerminalAction {
                        reason: "done".into(),
                    })
                } else {
                    DatasetActionV1::Request(
                        aiperf_workloads::streaming::unit::SessionRequestAction {
                            request: aiperf_core::segment_store::program::ProgramId::EMPTY,
                            request_token_limits: None,
                        },
                    )
                },
                ActionContentLeaseSet::from_retained(
                    SessionFragmentLease::try_from(budget.try_acquire(1, 128).unwrap())
                        .unwrap()
                        .into_retained(),
                ),
            )
            .unwrap()
        };
        let mut sink = PipelineActionSink::new(2, Some(2));
        sink.send_action(make(1, false)).await.unwrap();
        sink.send_action(make(2, true)).await.unwrap();
        assert_eq!(sink.remaining_action_capacity(), Some(1));
        sink.send_action(make(3, false)).await.unwrap();
        assert!(sink.is_action_limit_reached());
        sink.send_action(make(4, true)).await.unwrap();
        assert_eq!(sink.actions.len(), 4);
        sink.send_action(make(5, false)).await.unwrap();
        assert_eq!(
            sink.actions.len(),
            4,
            "only excess endpoint demand is discarded"
        );
        sink.send_action(make(6, true)).await.unwrap();
        assert_eq!(sink.pending_non_terminal, 2);
        assert_eq!(sink.actions.len(), 5);
        assert_eq!(budget.snapshot().used_items, 5);
        drop(sink.drain());
        sink.send_action(make(7, true)).await.unwrap();
        assert_eq!(sink.remaining_action_capacity(), Some(0));
        assert_eq!(
            sink.actions.len(),
            1,
            "settlement terminals survive the action-limit drain"
        );
        drop(sink);
        let mut sink = PipelineActionSink::new(2, None);
        for id in 1..=3 {
            sink.send_action(make(id, true)).await.unwrap();
        }
        sink.send_action(make(4, false)).await.unwrap();
        sink.send_action(make(5, true)).await.unwrap();
        sink.send_action(make(6, false)).await.unwrap();
        assert!(sink.send_action(make(7, false)).await.is_err());
        sink.send_action(make(8, true)).await.unwrap();
        assert_eq!(sink.actions.len(), 7);
        assert_eq!(sink.pending_non_terminal, 2);
        assert_eq!(budget.snapshot().used_items, 7);
        drop(sink.drain());
        assert_eq!(sink.pending_non_terminal, 0);
        sink.send_action(make(9, false)).await.unwrap();
        sink.send_action(make(10, false)).await.unwrap();
        assert!(sink.send_action(make(11, false)).await.is_err());
        drop(sink);
        assert_eq!(
            (budget.snapshot().used_items, budget.snapshot().used_bytes),
            (0, 0)
        );
    }

    #[tokio::test]
    async fn conversation_seal_retirement_burst_exceeds_decode_capacity_with_charged_envelopes() {
        use {
            aiperf_workloads::streaming::action::ActionEventIdentity,
            aiperf_workloads::streaming::action::ActionTerminalReceipt,
            aiperf_workloads::streaming::budget::BudgetLimits,
            aiperf_workloads::streaming::budget::StreamingResourceBudget,
            aiperf_workloads::streaming::identity::ActionAttemptId,
            aiperf_workloads::streaming::identity::SessionOwnershipEpoch,
            aiperf_workloads::streaming::identity::StableRecordId,
            aiperf_workloads::streaming::reliability::BudgetOwnedStreamingIssueReporter,
            aiperf_workloads::streaming::reliability::PreparedStreamingIssuePolicy,
            aiperf_workloads::streaming::session::StreamingSessionPrepareContext,
            aiperf_workloads::streaming::session::conversation::ConversationProgramConfig,
            aiperf_workloads::streaming::session::conversation::StreamingConversationCoordinator,
            aiperf_workloads::streaming::source::SourceSeal,
            aiperf_workloads::streaming::unit::ConversationTurnFragment,
            aiperf_workloads::streaming::unit::SessionMutationV1,
            aiperf_workloads::streaming::unit::StreamingSessionFragment,
        };
        const SESSIONS: usize = 8;
        const DECODE_CAPACITY: usize = 6;
        let budget = |max_items| {
            StreamingResourceBudget::new(BudgetLimits {
                max_items,
                max_bytes: 1 << 20,
            })
            .unwrap()
        };
        let state = budget(3 * DECODE_CAPACITY);
        let fragments = budget(DECODE_CAPACITY);
        let run = StreamRunIdentity::new(LogicalReplayRunId::from_bytes([2; 32]));
        let builder = Rc::new(RefCell::new(LayeredSegmentBuilder::new()));
        let programs = Rc::new(RefCell::new(
            aiperf_core::segment_store::program::ProgramBuilder::default(),
        ));
        let reporter = BudgetOwnedStreamingIssueReporter::new(
            run,
            PreparedStreamingIssuePolicy::new([]).unwrap(),
            budget(8),
        )
        .unwrap();
        let context = StreamingSessionPrepareContext {
            program_semantic_digest: ContentDigest::from_bytes([1; 32]),
            run,
            stream_semantic_digest: ContentDigest::from_bytes([4; 32]),
            source_identity: ImmutableObjectIdentity::from_bytes([3; 32]),
            session_state_budget: state.clone(),
            issue_reporter: reporter.handle(),
            builder: builder.clone(),
            programs: programs.clone(),
            tokenizer: std::sync::Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
            graph_window_sink: None,
            graph_node_metadata: None,
        };
        let mut coordinator = StreamingConversationCoordinator::new(
            ConversationProgramConfig::default(),
            &context,
            builder,
            programs,
        );
        let mut sink = PipelineActionSink::new(DECODE_CAPACITY, None);
        for ordinal in 0..SESSIONS {
            let id = u8::try_from(ordinal + 1).unwrap();
            coordinator
                .ingest(
                    StreamingSessionFragment {
                        record_id: StableRecordId::from_bytes([id; 32]),
                        session_key: StableSessionKey::from_bytes([id; 32]),
                        source_position: SourcePosition::new(ordinal as u64),
                        source_partition: context.source_identity,
                        event_time: None,
                        stable_tie_break: StableOrderKey::from_bytes([id; 32]),
                        predecessors: Default::default(),
                        mutation: SessionMutationV1::ConversationTurn(ConversationTurnFragment {
                            role: "user".into(),
                            content: b"hi".to_vec(),
                            turn_ordinal: 0,
                            request_token_limits: None,
                        }),
                        provenance: UnitProvenance {
                            source_partition: context.source_identity,
                            source_position: SourcePosition::new(ordinal as u64),
                            format_semantic_digest: ContentDigest::from_bytes([11; 32]),
                        },
                        lease: SessionFragmentLease::try_from(fragments.try_acquire(1, 2).unwrap())
                            .unwrap(),
                    },
                    &mut sink,
                )
                .await
                .unwrap();
            let actions = sink.drain();
            assert_eq!(actions.len(), 1);
            coordinator
                .observe_execution(
                    ActionExecutionEvent::Terminal(ActionTerminalReceipt {
                        event: ActionEventIdentity {
                            action_id: actions[0].action_id(),
                            attempt_id: ActionAttemptId::from_bytes([0x33; 32]),
                            ownership_epoch: SessionOwnershipEpoch::new(0),
                            event_ordinal: 0,
                        },
                        disposition: ActionTerminalDisposition::Completed,
                    }),
                    &mut sink,
                )
                .await
                .unwrap();
            drop(actions);
            assert!(sink.actions.is_empty());
        }
        assert_eq!(coordinator.active_session_count(), SESSIONS);
        coordinator
            .seal(
                SourceSeal {
                    final_position: Some(SourcePosition::new((SESSIONS - 1) as u64)),
                    digest: ContentDigest::from_bytes([12; 32]),
                },
                &mut sink,
            )
            .await
            .unwrap();
        assert_eq!(sink.actions.len(), SESSIONS);
        assert!(
            sink.actions
                .iter()
                .all(|action| matches!(action.payload(), DatasetActionV1::SessionTerminal(_)))
        );
        assert_eq!(sink.pending_non_terminal, 0);
        assert_eq!(coordinator.active_session_count(), 0);
        assert_eq!(state.snapshot().used_items, SESSIONS);
        assert!(state.snapshot().used_bytes > 0);
        assert!(state.snapshot().high_water_items <= 3 * DECODE_CAPACITY);
        drop(sink.drain());
        for budget in [&state, &fragments] {
            assert_eq!(
                (budget.snapshot().used_items, budget.snapshot().used_bytes),
                (0, 0)
            );
        }
    }

    use aiperf_workloads::streaming::action::StreamingActionBindingSet;
    use aiperf_workloads::streaming::action::StreamingActionSinkPrepareContext;
    use aiperf_workloads::streaming::action::canonical_action_schema;

    use aiperf_workloads::streaming::unit::DatasetActionKind;

    #[tokio::test]
    async fn pending_event_poll_releases_host_borrow_and_never_loses_or_double_applies_event() {
        let endpoints = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
        let schema = canonical_action_schema(DatasetActionKind::SessionTerminal);
        let factory =
            aiperf_workloads::streaming::action::session_state::SessionStateActionSinkFactory;
        let config = factory
            .validate_binding(
                &serde_json::value::RawValue::from_string("{}".into()).unwrap(),
                &schema,
                &aiperf_core::model::exchange::catalog::ONLINE_HTTP_TRANSPORT_DESCRIPTOR,
                endpoints
                    .resolve_factory(&aiperf_core::registry::EndpointId::new("chat").unwrap())
                    .unwrap()
                    .descriptor(),
            )
            .unwrap();
        let prepared = factory
            .prepare(
                config,
                &StreamingActionSinkPrepareContext {
                    binding_semantic_digest: ContentDigest::from_bytes([1; 32]),
                },
            )
            .unwrap();
        let mut bindings = StreamingActionBindingSet::new();
        bindings.insert(prepared).unwrap();
        let budget = aiperf_workloads::streaming::budget::StreamingResourceBudget::new(
            aiperf_workloads::streaming::budget::BudgetLimits {
                max_items: 4,
                max_bytes: 4096,
            },
        )
        .unwrap();
        let run = StreamRunIdentity::new(LogicalReplayRunId::from_bytes([2; 32]));
        let (host, _) = StreamingActionHost::new(
            run,
            &[schema].into_iter().collect(),
            bindings,
            budget.clone(),
        )
        .unwrap();
        let cell = RefCell::new(host);
        assert!(next_action_event(&cell, || true).now_or_never().is_none());
        let host_borrow = cell.borrow_mut();
        assert!(next_action_event(&cell, || true).now_or_never().is_none());
        drop(host_borrow);
        let id = StableActionId::from_bytes([3; 32]);
        let position = SourcePosition::new(0);
        let make_action = || {
            ExecutableDatasetAction::new(
                id,
                StableSessionKey::from_bytes([4; 32]),
                Default::default(),
                None,
                StableOrderKey::from_bytes([5; 32]),
                position,
                UnitProvenance {
                    source_partition: ImmutableObjectIdentity::from_bytes([6; 32]),
                    source_position: position,
                    format_semantic_digest: ContentDigest::from_bytes([7; 32]),
                },
                DatasetActionV1::SessionTerminal(SessionTerminalAction {
                    reason: "done".into(),
                }),
                ActionContentLeaseSet::from_retained(
                    SessionFragmentLease::try_from(budget.try_acquire(1, 128).unwrap())
                        .unwrap()
                        .into_retained(),
                ),
            )
            .unwrap()
        };
        let is_ready = Cell::new(true);
        let mut pending = Box::pin(next_action_event(&cell, || is_ready.get()));
        assert!(pending.as_mut().now_or_never().is_none());
        cell.borrow_mut().submit(make_action()).await.unwrap();
        is_ready.set(false);
        assert!(pending.as_mut().now_or_never().is_none());
        is_ready.set(true);
        assert!(matches!(
            pending.await.unwrap(),
            ActionExecutionEvent::Admitted(_)
        ));
        assert!(matches!(
            next_action_event(&cell, || true).await.unwrap(),
            ActionExecutionEvent::Terminal(_)
        ));
        assert_eq!(cell.borrow().terminal_membership(id), 1);
        assert_eq!(cell.borrow().active().len(), 0);
        assert!(cell.borrow_mut().submit(make_action()).await.is_err());
        // Rejection preceded the binding: it queued no second admitted/terminal pair.
        assert!(next_action_event(&cell, || true).now_or_never().is_none());
        assert_eq!(cell.borrow().terminal_membership(id), 1);
        drop(cell.borrow_mut().take_finalized(id));
        assert_eq!(budget.snapshot().used_items, 0);
    }
}

#[cfg(test)]
mod program_eviction_tests {
    use crate::request::streaming_pipeline::program_eviction_frontier;
    use {
        aiperf_core::segment_store::LayeredSegmentBuilder,
        aiperf_core::segment_store::program::ProgramBuilder,
        aiperf_core::segment_store::program::PromptItem,
    };

    #[test]
    fn canonical_prefix_survives_between_actions_and_missing_roots_fail_closed() {
        let mut content = LayeredSegmentBuilder::new();
        let mut programs = ProgramBuilder::default();
        let first = content.intern_raw(b"canonical-prefix").unwrap();
        let root = programs
            .node(None, &[PromptItem::Transcript(first)], 0, 0, &content)
            .unwrap();
        content.freeze_with_programs(&mut programs).unwrap();
        let second = content.intern_raw(b"queued-suffix").unwrap();
        let child = programs
            .node(
                Some(root),
                &[PromptItem::Transcript(second)],
                0,
                0,
                &content,
            )
            .unwrap();
        content.freeze_with_programs(&mut programs).unwrap();
        let frontier = content.write_layer().min(programs.write_layer());
        assert_eq!(
            program_eviction_frontier(programs.arena(), frontier, None, [root]).unwrap(),
            first.layer()
        );
        assert_eq!(
            program_eviction_frontier(programs.arena(), frontier, Some(child.layer()), [child])
                .unwrap(),
            first.layer()
        );
        assert_eq!(
            program_eviction_frontier(programs.arena(), frontier, None, []).unwrap(),
            frontier
        );
        content
            .evict_with_programs(&mut programs, frontier)
            .unwrap();
        assert!(program_eviction_frontier(programs.arena(), frontier, None, [child]).is_err());
    }
}

#[cfg(test)]
mod memory_census_tests {
    use super::*;

    use {
        aiperf_workloads::streaming::action::StreamingActionBindingSet,
        aiperf_workloads::streaming::budget::BudgetLimits,
        aiperf_workloads::streaming::budget::StreamingResourceBudget,
        aiperf_workloads::streaming::eviction::RetainedProgramFrontier,
        aiperf_workloads::streaming::format::DecodeBatchBudget,
        aiperf_workloads::streaming::format::SessionWatermark,
        aiperf_workloads::streaming::identity::LogicalReplayRunId,
        aiperf_workloads::streaming::placement::local_placement_binding,
        aiperf_workloads::streaming::session::SessionSealReceipt,
        aiperf_workloads::streaming::source::SourceSeal,
        aiperf_workloads::streaming::source::streaming_stop_channel,
    };

    struct CustomCoordinator;

    #[async_trait(?Send)]
    impl StreamingSessionCoordinator for CustomCoordinator {
        async fn ingest(
            &mut self,
            _: aiperf_workloads::streaming::unit::StreamingSessionFragment,
            _: &mut dyn DatasetActionSink,
        ) -> Result<(), SessionCoordinatorError> {
            panic!("census-only fixture")
        }
        async fn advance_watermark(
            &mut self,
            _: SessionWatermark,
            _: &mut dyn DatasetActionSink,
        ) -> Result<(), SessionCoordinatorError> {
            panic!("census-only fixture")
        }
        async fn observe_execution(
            &mut self,
            _: ActionExecutionEvent,
            _: &mut dyn DatasetActionSink,
        ) -> Result<(), SessionCoordinatorError> {
            panic!("census-only fixture")
        }
        async fn seal(
            &mut self,
            _: SourceSeal,
            _: &mut dyn DatasetActionSink,
        ) -> Result<SessionSealReceipt, SessionCoordinatorError> {
            panic!("census-only fixture")
        }
    }

    struct InstrumentedCoordinator {
        frontier: RetainedProgramFrontier,
        visits: Rc<Cell<usize>>,
    }

    #[async_trait(?Send)]
    impl StreamingSessionCoordinator for InstrumentedCoordinator {
        fn record_memory(&self, tracker: &mut MemoryTracker) {
            self.visits.set(self.visits.get() + 1);
            self.frontier.record_memory(tracker);
        }
        async fn ingest(
            &mut self,
            fragment: aiperf_workloads::streaming::unit::StreamingSessionFragment,
            sink: &mut dyn DatasetActionSink,
        ) -> Result<(), SessionCoordinatorError> {
            CustomCoordinator.ingest(fragment, sink).await
        }
        async fn advance_watermark(
            &mut self,
            watermark: SessionWatermark,
            sink: &mut dyn DatasetActionSink,
        ) -> Result<(), SessionCoordinatorError> {
            CustomCoordinator.advance_watermark(watermark, sink).await
        }
        async fn observe_execution(
            &mut self,
            event: ActionExecutionEvent,
            sink: &mut dyn DatasetActionSink,
        ) -> Result<(), SessionCoordinatorError> {
            CustomCoordinator.observe_execution(event, sink).await
        }
        async fn seal(
            &mut self,
            seal: SourceSeal,
            sink: &mut dyn DatasetActionSink,
        ) -> Result<SessionSealReceipt, SessionCoordinatorError> {
            CustomCoordinator.seal(seal, sink).await
        }
    }

    fn pipeline(session: Box<dyn StreamingSessionCoordinator>) -> StreamingPipeline {
        let budget = || {
            StreamingResourceBudget::new(BudgetLimits {
                max_items: 8,
                max_bytes: 4096,
            })
            .unwrap()
        };
        let run = StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0x91; 32]));
        let (action, _) = StreamingActionHost::new(
            run,
            &Default::default(),
            StreamingActionBindingSet::new(),
            budget(),
        )
        .unwrap();
        let (stop, _) = streaming_stop_channel();
        StreamingPipeline::prepare_restored(
            run,
            StreamingPipelineLimits {
                decode_batch: DecodeBatchBudget {
                    max_fragments: 1,
                    max_bytes: 1024,
                },
                max_actions: None,
                max_pending_actions: 8,
                report_drain_interval_ns: 1_000_000,
                freeze_interval_ns: 1_000_000,
            },
            session,
            action,
            local_placement_binding(8, budget()),
            AcquisitionBudget::new(budget(), budget()),
            stop,
        )
        .unwrap()
        .0
    }

    #[test]
    fn census_composes_frontier_on_caller_tracker_and_deduplicates_shared_coordinator() {
        let visits = Rc::new(Cell::new(0));
        let pipeline = pipeline(Box::new(InstrumentedCoordinator {
            frontier: RetainedProgramFrontier::default(),
            visits: visits.clone(),
        }));
        let mut tracker = MemoryTracker::default();
        tracker.inline_value("test.pipeline_owner", &pipeline);
        pipeline.record_memory(&mut tracker);
        let alias = Rc::clone(&pipeline.session);
        assert!(
            !tracker.enter_local(&alias),
            "another owner on this tracker cannot traverse the same coordinator again"
        );
        let report = tracker.finish();
        assert_eq!(visits.get(), 1);
        let rows: Vec<_> = report
            .components
            .iter()
            .filter(|row| row.name.starts_with("streaming.retained_program_frontier."))
            .collect();
        assert_eq!(
            rows.len(),
            3,
            "all frontier allocations are visible on the caller tracker"
        );
        assert_eq!(
            report
                .components
                .iter()
                .find(|row| row.name == "streaming.pipeline.session_owner")
                .expect("concrete coordinator layout is counted once")
                .elements,
            1
        );
        assert!(
            !report
                .untracked_owners
                .iter()
                .any(|name| name.contains("InstrumentedCoordinator"))
        );
    }

    #[test]
    fn census_marks_custom_coordinators_unknown_and_busy_cells_without_panicking() {
        let pipeline = pipeline(Box::new(CustomCoordinator));
        let report = pipeline.memory_footprint();
        assert!(
            report
                .untracked_owners
                .iter()
                .any(|name| name.contains("CustomCoordinator"))
        );
        let held = pipeline.session.borrow_mut();
        let report = pipeline.memory_footprint();
        assert!(
            report
                .untracked_owners
                .iter()
                .any(|name| name == "streaming.pipeline.session.busy")
        );
        assert!(
            !report
                .components
                .iter()
                .any(|row| row.name == "streaming.pipeline.session_owner")
        );
        drop(held);
    }
}

#[cfg(test)]
mod freeze_suspension_tests {
    //! A custom coordinator that genuinely suspends inside
    //! `advance_watermark` parks the pipeline's one in-flight admission cycle,
    //! which holds the session and sink mutable borrows across the `.await`.
    //! A freeze deadline landing mid-suspension must not panic on a second
    //! `session`/`sink` borrow, must keep publishing frozen layers on cadence,
    //! and must let ingestion resume to a sealed terminal outcome.

    use super::*;

    use aiperf_core::clock::{SimClock, drive_sim_body, timeout};
    use aiperf_core::segment_store::program::{ProgramBuilder, PromptItem};
    use aiperf_workloads::streaming::{
        action::StreamingActionBindingSet,
        budget::{BudgetLimits, StreamingResourceBudget},
        format::SessionWatermark,
        identity::LogicalReplayRunId,
        placement::local_placement_binding,
        reliability::{
            BudgetOwnedStreamingIssueReporter, PreparedStreamingIssuePolicy, StreamingIssueClass,
            StreamingIssueComponentId, StreamingIssueDisposition, StreamingIssueScopeKind,
            StreamingIssueThresholdRule, submission_queue_charge_bytes,
        },
        session::SessionSealReceipt,
        snapshot::PortableStreamingEvent,
        source::{SourceSeal, streaming_stop_channel},
        unit::EventTimeUtc,
    };

    /// Freeze cadence and the suspension length that straddles it. The
    /// reliability-drain interval also fires inside the suspension, so the
    /// drain tick's observability sampling is exercised against the same held
    /// borrows.
    const FREEZE_NS: i64 = 1_000_000;
    const DRAIN_NS: i64 = FREEZE_NS / 2;
    const SUSPEND_NS: i64 = 5 * FREEZE_NS;

    /// Coordinator whose watermark admissions intern fresh content and then
    /// genuinely suspend on the run clock for several freeze intervals.
    ///
    /// The intern happens synchronously before the suspension: a coordinator
    /// must never hold the shared store-writer borrows across its own await,
    /// because the freeze scheduler publishes through them on cadence.
    struct SuspendingCoordinator {
        clock: Rc<SimClock>,
        calls: Rc<RefCell<Vec<&'static str>>>,
        retained_calls: Rc<Cell<usize>>,
        retained_at_resume: Rc<RefCell<Vec<usize>>>,
        retained_layer: Option<u32>,
        resume_layers: Rc<RefCell<Vec<u32>>>,
        resume_times: Rc<RefCell<Vec<i64>>>,
        builder: Rc<RefCell<LayeredSegmentBuilder>>,
    }

    #[async_trait(?Send)]
    impl StreamingSessionCoordinator for SuspendingCoordinator {
        fn retained_program_frontier(
            &mut self,
            _arena: &aiperf_core::segment_store::program::ProgramArena,
        ) -> Result<Option<u32>, aiperf_workloads::streaming::eviction::RetainedFrontierError>
        {
            self.retained_calls.set(self.retained_calls.get() + 1);
            Ok(self.retained_layer)
        }

        async fn ingest(
            &mut self,
            _: aiperf_workloads::streaming::unit::StreamingSessionFragment,
            _: &mut dyn DatasetActionSink,
        ) -> Result<(), SessionCoordinatorError> {
            panic!("this run restores only watermarks and a seal")
        }

        async fn advance_watermark(
            &mut self,
            _: SessionWatermark,
            _: &mut dyn DatasetActionSink,
        ) -> Result<(), SessionCoordinatorError> {
            let payload = format!("transcript-{}", self.calls.borrow().len());
            let _handle = self.builder.borrow_mut().intern_raw(payload).unwrap();
            self.calls.borrow_mut().push("advance_watermark:enter");
            self.clock.clone().sleep(SUSPEND_NS).await;
            self.calls.borrow_mut().push("advance_watermark:resume");
            self.resume_layers
                .borrow_mut()
                .push(self.builder.borrow().write_layer());
            self.resume_times.borrow_mut().push(self.clock.now_ns());
            self.retained_at_resume
                .borrow_mut()
                .push(self.retained_calls.get());
            Ok(())
        }

        async fn observe_execution(
            &mut self,
            _: ActionExecutionEvent,
            _: &mut dyn DatasetActionSink,
        ) -> Result<(), SessionCoordinatorError> {
            panic!("this run emits no actions")
        }

        async fn seal(
            &mut self,
            _: SourceSeal,
            _: &mut dyn DatasetActionSink,
        ) -> Result<SessionSealReceipt, SessionCoordinatorError> {
            self.calls.borrow_mut().push("seal");
            Ok(SessionSealReceipt {
                digest: ContentDigest::from_bytes([0x5e; 32]),
                causal_frontier: SessionCausalFrontier {
                    through_sequence: GlobalSequence::new(0),
                    event_time: None,
                    digest: ContentDigest::from_bytes([0; 32]),
                },
            })
        }
    }

    fn budget() -> StreamingResourceBudget {
        StreamingResourceBudget::new(BudgetLimits {
            max_items: 8,
            max_bytes: 4096,
        })
        .unwrap()
    }

    /// Bind one real session-state sink so the action host is never asked to
    /// reconcile an empty binding set.
    ///
    /// `StreamingActionHost::next_event` fails closed with `MissingBinding` when
    /// it has no binding at all, so a run-loop test cannot use an empty set.
    /// This run emits no actions: the bound driver simply parks while the
    /// restored watermarks and the seal are admitted.
    fn action_host(run: StreamRunIdentity) -> StreamingActionHost {
        use aiperf_workloads::streaming::action::StreamingActionSinkFactory as _;
        use aiperf_workloads::streaming::action::StreamingActionSinkPrepareContext;
        use aiperf_workloads::streaming::action::canonical_action_schema;
        use aiperf_workloads::streaming::action::session_state::SessionStateActionSinkFactory;
        use aiperf_workloads::streaming::unit::DatasetActionKind;

        let endpoints = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
        let schema = canonical_action_schema(DatasetActionKind::SessionTerminal);
        let factory = SessionStateActionSinkFactory;
        let config = factory
            .validate_binding(
                &serde_json::value::RawValue::from_string("{}".into()).unwrap(),
                &schema,
                &aiperf_core::model::exchange::catalog::ONLINE_HTTP_TRANSPORT_DESCRIPTOR,
                endpoints
                    .resolve_factory(&aiperf_core::registry::EndpointId::new("chat").unwrap())
                    .unwrap()
                    .descriptor(),
            )
            .unwrap();
        let prepared = factory
            .prepare(
                config,
                &StreamingActionSinkPrepareContext {
                    binding_semantic_digest: ContentDigest::from_bytes([1; 32]),
                },
            )
            .unwrap();
        let mut bindings = StreamingActionBindingSet::new();
        bindings.insert(prepared).unwrap();
        StreamingActionHost::new(run, &[schema].into_iter().collect(), bindings, budget())
            .unwrap()
            .0
    }

    fn reporter() -> BudgetOwnedStreamingIssueReporter {
        let reporter_budget = StreamingResourceBudget::new(BudgetLimits {
            max_items: 64,
            max_bytes: submission_queue_charge_bytes() + 64 * 1024,
        })
        .unwrap();
        let policy = PreparedStreamingIssuePolicy::new([StreamingIssueThresholdRule::new(
            StreamingIssueComponentId::new("record_default").unwrap(),
            StreamingIssueScopeKind::Record,
            StreamingIssueClass::Permanent,
            None,
            0,
            StreamingIssueDisposition::Quarantine,
            None,
        )
        .unwrap()])
        .unwrap();
        BudgetOwnedStreamingIssueReporter::new(
            StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0x93; 32])),
            policy,
            reporter_budget,
        )
        .unwrap()
    }

    #[test]
    fn freeze_tick_during_suspended_admission_defers_eviction_and_ingestion_resumes() {
        let sim = Rc::new(SimClock::new());
        let builder = Rc::new(RefCell::new(LayeredSegmentBuilder::new()));
        let programs = Rc::new(RefCell::new(ProgramBuilder::default()));
        // Seed one content segment and a program root the coordinator retains
        // for the whole run, so eviction has a retained frontier it must never
        // cross.
        let seed = builder.borrow_mut().intern_raw(b"seed transcript").unwrap();
        let retained_layer = seed.layer();
        let root = programs
            .borrow_mut()
            .node(
                None,
                &[PromptItem::Transcript(seed)],
                0,
                0,
                &*builder.borrow(),
            )
            .unwrap();

        let calls = Rc::new(RefCell::new(Vec::new()));
        let retained_calls = Rc::new(Cell::new(0));
        let retained_at_resume = Rc::new(RefCell::new(Vec::new()));
        let resume_layers = Rc::new(RefCell::new(Vec::new()));
        let resume_times = Rc::new(RefCell::new(Vec::new()));
        let coordinator = SuspendingCoordinator {
            clock: sim.clone(),
            calls: calls.clone(),
            retained_calls: retained_calls.clone(),
            retained_at_resume: retained_at_resume.clone(),
            retained_layer: Some(retained_layer),
            resume_layers: resume_layers.clone(),
            resume_times: resume_times.clone(),
            builder: builder.clone(),
        };

        let run = StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0x93; 32]));
        let action = action_host(run);
        let (stop_control, stop) = streaming_stop_channel();
        let frontier = || PortableStreamingEvent::SessionFrontier {
            through: EventTimeUtc::new(1_700_000_000_000_000_000).unwrap(),
            digest: ContentDigest::from_bytes([0xf0; 32]),
        };
        let pipeline = StreamingPipeline::prepare_restored(
            run,
            StreamingPipelineLimits {
                decode_batch: DecodeBatchBudget {
                    max_fragments: 1,
                    max_bytes: 1024,
                },
                max_actions: None,
                max_pending_actions: 8,
                report_drain_interval_ns: DRAIN_NS,
                freeze_interval_ns: FREEZE_NS,
            },
            Box::new(coordinator),
            action,
            local_placement_binding(8, budget()),
            AcquisitionBudget::new(budget(), budget()),
            stop_control,
        )
        .unwrap()
        .0
        .with_store_builders(builder.clone(), programs.clone())
        .with_restored_events(
            vec![
                frontier(),
                frontier(),
                PortableStreamingEvent::Seal {
                    final_position: None,
                    digest: ContentDigest::from_bytes([0x5e; 32]),
                },
            ],
            budget(),
        );

        let clock: Rc<dyn Clock> = sim.clone();
        let outcome = drive_sim_body(sim.clone(), async move {
            timeout(
                &clock,
                100 * SUSPEND_NS,
                pipeline.run(StreamingPhaseContext {
                    clock: clock.clone(),
                    reporter: Box::new(reporter()),
                    stop,
                }),
            )
            .await
        })
        .expect("the run must finish within its clock budget")
        .expect("freeze ticks during a suspended admission must not fail the run");
        assert_eq!(outcome.terminal_reason, StreamingTerminalReason::Sealed);
        assert_eq!(
            *calls.borrow(),
            [
                "advance_watermark:enter",
                "advance_watermark:resume",
                "advance_watermark:enter",
                "advance_watermark:resume",
                "seal"
            ],
            "ingestion resumed after each suspension and the run sealed in order"
        );
        assert_eq!(
            *resume_times.borrow(),
            [SUSPEND_NS, 2 * SUSPEND_NS],
            "each admission genuinely spanned five freeze intervals"
        );
        assert_eq!(
            *resume_layers.borrow(),
            [1, 2],
            "a freeze tick published each suspension's freshly interned content \
             before that admission resumed"
        );
        assert_eq!(
            *retained_at_resume.borrow(),
            [0, 1],
            "no eviction ran during either suspension: the counter only advances \
             at the borrow-free admission boundary between them"
        );
        assert_eq!(
            retained_calls.get(),
            2,
            "each deferred eviction retried at the admission boundary with the \
             live session's retained roots"
        );
        assert!(
            programs.borrow().arena().node(root).is_ok(),
            "the retained program root survived every tick"
        );
        assert!(
            outcome.observability.checkpoint_horizons.is_some(),
            "the terminal boundary refresh ran after the deferred drain ticks"
        );
    }

    /// Coordinator that suspends inside its first admission and then fails it,
    /// while also refusing every retained-frontier consultation.
    struct FailingCoordinator {
        clock: Rc<SimClock>,
        calls: Rc<RefCell<Vec<&'static str>>>,
        retained_calls: Rc<Cell<usize>>,
    }

    #[async_trait(?Send)]
    impl StreamingSessionCoordinator for FailingCoordinator {
        fn retained_program_frontier(
            &mut self,
            _arena: &aiperf_core::segment_store::program::ProgramArena,
        ) -> Result<Option<u32>, aiperf_workloads::streaming::eviction::RetainedFrontierError>
        {
            self.retained_calls.set(self.retained_calls.get() + 1);
            Err(aiperf_workloads::streaming::eviction::RetainedFrontierError::MultiplicityOverflow)
        }

        async fn ingest(
            &mut self,
            _: aiperf_workloads::streaming::unit::StreamingSessionFragment,
            _: &mut dyn DatasetActionSink,
        ) -> Result<(), SessionCoordinatorError> {
            panic!("this run restores only a watermark")
        }

        async fn advance_watermark(
            &mut self,
            _: SessionWatermark,
            _: &mut dyn DatasetActionSink,
        ) -> Result<(), SessionCoordinatorError> {
            self.calls.borrow_mut().push("advance_watermark:enter");
            self.clock.clone().sleep(SUSPEND_NS).await;
            self.calls.borrow_mut().push("advance_watermark:resume");
            Err(SessionCoordinatorError::session(
                aiperf_workloads::streaming::session::SessionFailureCode::MissingPredecessor,
            ))
        }

        async fn observe_execution(
            &mut self,
            _: ActionExecutionEvent,
            _: &mut dyn DatasetActionSink,
        ) -> Result<(), SessionCoordinatorError> {
            panic!("this run emits no actions")
        }

        async fn seal(
            &mut self,
            _: SourceSeal,
            _: &mut dyn DatasetActionSink,
        ) -> Result<SessionSealReceipt, SessionCoordinatorError> {
            panic!("the failing admission never reaches the seal")
        }
    }

    /// A failed admission must surface its own error even when a freeze tick
    /// has already queued an eviction retry: consulting the failed
    /// coordinator's retained roots first would replace the session failure
    /// with an eviction-side one.
    #[test]
    fn admission_failure_reports_the_session_error_before_a_deferred_eviction() {
        let sim = Rc::new(SimClock::new());
        let builder = Rc::new(RefCell::new(LayeredSegmentBuilder::new()));
        let programs = Rc::new(RefCell::new(ProgramBuilder::default()));
        let calls = Rc::new(RefCell::new(Vec::new()));
        let retained_calls = Rc::new(Cell::new(0));
        let coordinator = FailingCoordinator {
            clock: sim.clone(),
            calls: calls.clone(),
            retained_calls: retained_calls.clone(),
        };

        let run = StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0x95; 32]));
        let action = action_host(run);
        let (stop_control, stop) = streaming_stop_channel();
        let pipeline = StreamingPipeline::prepare_restored(
            run,
            StreamingPipelineLimits {
                decode_batch: DecodeBatchBudget {
                    max_fragments: 1,
                    max_bytes: 1024,
                },
                max_actions: None,
                max_pending_actions: 8,
                report_drain_interval_ns: DRAIN_NS,
                freeze_interval_ns: FREEZE_NS,
            },
            Box::new(coordinator),
            action,
            local_placement_binding(8, budget()),
            AcquisitionBudget::new(budget(), budget()),
            stop_control,
        )
        .unwrap()
        .0
        .with_store_builders(builder.clone(), programs.clone())
        .with_restored_events(
            vec![PortableStreamingEvent::SessionFrontier {
                through: EventTimeUtc::new(1_700_000_000_000_000_000).unwrap(),
                digest: ContentDigest::from_bytes([0xf1; 32]),
            }],
            budget(),
        );

        let clock: Rc<dyn Clock> = sim.clone();
        let error = drive_sim_body(sim.clone(), async move {
            timeout(
                &clock,
                100 * SUSPEND_NS,
                pipeline.run(StreamingPhaseContext {
                    clock: clock.clone(),
                    reporter: Box::new(reporter()),
                    stop,
                }),
            )
            .await
        })
        .expect("the run must finish within its clock budget")
        .expect_err("the failed admission must fail the run");
        assert!(
            matches!(
                &error,
                StreamingPipelineError::Session(SessionCoordinatorError::Session(
                    aiperf_workloads::streaming::session::SessionFailureCode::MissingPredecessor
                ))
            ),
            "the admission failure must surface, not an eviction-side error: {error:?}"
        );
        assert_eq!(
            retained_calls.get(),
            0,
            "no deferred eviction may consult a coordinator whose admission just failed"
        );
        assert_eq!(
            *calls.borrow(),
            ["advance_watermark:enter", "advance_watermark:resume"],
            "the admission suspended, resumed, and then failed"
        );
    }

    impl SuspendingCoordinator {
        /// The suspending methods are never called on this construction.
        fn for_eviction(
            retained_calls: Rc<Cell<usize>>,
            retained_layer: Option<u32>,
            builder: Rc<RefCell<LayeredSegmentBuilder>>,
        ) -> Self {
            Self {
                clock: Rc::new(SimClock::new()),
                calls: Rc::new(RefCell::new(Vec::new())),
                retained_calls,
                retained_layer,
                retained_at_resume: Rc::new(RefCell::new(Vec::new())),
                resume_layers: Rc::new(RefCell::new(Vec::new())),
                resume_times: Rc::new(RefCell::new(Vec::new())),
                builder,
            }
        }
    }

    fn restored_pipeline(
        session: Box<dyn StreamingSessionCoordinator>,
        builder: &Rc<RefCell<LayeredSegmentBuilder>>,
        programs: &Rc<RefCell<ProgramBuilder>>,
    ) -> StreamingPipeline {
        let run = StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0x94; 32]));
        let action = action_host(run);
        let (stop, _) = streaming_stop_channel();
        StreamingPipeline::prepare_restored(
            run,
            StreamingPipelineLimits {
                decode_batch: DecodeBatchBudget {
                    max_fragments: 1,
                    max_bytes: 1024,
                },
                max_actions: None,
                max_pending_actions: 8,
                report_drain_interval_ns: 1_000_000,
                freeze_interval_ns: FREEZE_NS,
            },
            session,
            action,
            local_placement_binding(8, budget()),
            AcquisitionBudget::new(budget(), budget()),
            stop,
        )
        .unwrap()
        .0
        .with_store_builders(builder.clone(), programs.clone())
    }

    #[test]
    fn evict_frozen_layers_defers_while_session_or_sink_is_borrowed() {
        let builder = Rc::new(RefCell::new(LayeredSegmentBuilder::new()));
        let programs = Rc::new(RefCell::new(ProgramBuilder::default()));
        let seed = builder.borrow_mut().intern_raw(b"seed").unwrap();
        let root = programs
            .borrow_mut()
            .node(
                None,
                &[PromptItem::Transcript(seed)],
                0,
                0,
                &*builder.borrow(),
            )
            .unwrap();
        builder
            .borrow_mut()
            .freeze_with_programs(&mut programs.borrow_mut())
            .unwrap();
        let retained_calls = Rc::new(Cell::new(0));
        let pipeline = restored_pipeline(
            Box::new(SuspendingCoordinator::for_eviction(
                retained_calls.clone(),
                Some(seed.layer()),
                builder.clone(),
            )),
            &builder,
            &programs,
        );
        // A suspended admission holds these borrows across the coordinator's
        // await; eviction defers rather than panicking or computing a frontier
        // without the session's retained roots.
        let held = pipeline.session.borrow_mut();
        assert!(matches!(pipeline.evict_frozen_layers(), Ok(false)));
        drop(held);
        let held = pipeline.sink.borrow_mut();
        assert!(matches!(pipeline.evict_frozen_layers(), Ok(false)));
        drop(held);
        assert_eq!(retained_calls.get(), 0);
        assert!(programs.borrow().arena().node(root).is_ok());
    }

    #[test]
    fn evict_frozen_layers_honors_the_retained_frontier_when_borrows_are_free() {
        let builder = Rc::new(RefCell::new(LayeredSegmentBuilder::new()));
        let programs = Rc::new(RefCell::new(ProgramBuilder::default()));
        let first = builder.borrow_mut().intern_raw(b"first").unwrap();
        let old_root = programs
            .borrow_mut()
            .node(
                None,
                &[PromptItem::Transcript(first)],
                0,
                0,
                &*builder.borrow(),
            )
            .unwrap();
        builder
            .borrow_mut()
            .freeze_with_programs(&mut programs.borrow_mut())
            .unwrap();
        let second = builder.borrow_mut().intern_raw(b"second").unwrap();
        let retained_root = programs
            .borrow_mut()
            .node(
                None,
                &[PromptItem::Transcript(second)],
                0,
                0,
                &*builder.borrow(),
            )
            .unwrap();
        builder
            .borrow_mut()
            .freeze_with_programs(&mut programs.borrow_mut())
            .unwrap();
        let retained_calls = Rc::new(Cell::new(0));
        let pipeline = restored_pipeline(
            Box::new(SuspendingCoordinator::for_eviction(
                retained_calls.clone(),
                Some(second.layer()),
                builder.clone(),
            )),
            &builder,
            &programs,
        );
        assert!(matches!(pipeline.evict_frozen_layers(), Ok(true)));
        assert_eq!(retained_calls.get(), 1);
        // frontier = min(published = 2, retained = 1) = 1: the older layer is
        // reclaimed while the retained root's layer survives — eviction ran,
        // and it ran only with the session's contribution.
        assert!(programs.borrow().arena().node(old_root).is_err());
        assert!(programs.borrow().arena().node(retained_root).is_ok());
    }
}
