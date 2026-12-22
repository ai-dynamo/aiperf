// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole-trace execution and placement boundaries.
//!
//! The coordinator submits one complete [`GraphTraceProgram`] through
//! [`TracePlacement`]. A backend may execute locally, place traces
//! on thread-per-core workers, or serialize commands to remote workers. Node
//! turns never cross this boundary: one selected worker owns every firing gate,
//! branch, join, channel version, and dynamic reply splice for the trace.

#[cfg(test)]
mod catalog_tests;
mod memory;

use std::cell::{Cell, RefCell};
use std::rc::{Rc, Weak};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use aiperf_core::clock::Clock;
use aiperf_core::host_probe::memory_footprint::MemoryFootprint;
use aiperf_core::host_probe::memory_footprint::MemoryTracker;
use async_trait::async_trait;

use crate::graph::context::TraceContext;
use crate::graph::errors::TraceError;
use crate::graph::executor::{ExecutorFlags, TraceExecutor};
use crate::graph::materialize::PromptMaterializer;
use crate::graph::policy::{
    NodeDispatchPolicy, NodeFailurePolicy, NoopNodeDispatchPolicy, ResilientNodeFailurePolicy,
};
use crate::graph::sink::{GraphSink, TraceSubphase};
use aiperf_core::clock::driver::Handle;
use aiperf_core::model::exchange::wire::WireMessage;
use aiperf_core::model::graph::model::GraphTraceProgram;
use aiperf_core::model::metrics::Phase;

/// Opaque evidence attached by the node owner to an explicit trace completion.
///
/// Graph execution carries this registered identity without interpreting it.
/// Domain owners define and recognize their own evidence values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TraceCompletionEvidence(&'static str);

impl TraceCompletionEvidence {
    /// Register a stable domain-owned evidence identity.
    pub const fn registered(identity: &'static str) -> Self {
        Self(identity)
    }
}

/// Why a graph trace completed successfully.
///
/// This is deliberately graph-generic: node implementations decide whether a
/// reply completes the trace, while placement and composition layers only carry
/// the resulting control outcome.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TraceCompletion {
    /// The authored graph reached its ordinary terminal frontier.
    #[default]
    Exhausted,
    /// A node explicitly completed the trace without scheduling successors.
    CompletedByNode {
        /// Optional domain-owned fact explaining the explicit completion.
        evidence: Option<TraceCompletionEvidence>,
    },
}

impl TraceCompletion {
    /// Construct an explicit node completion without domain evidence.
    pub const fn completed_by_node() -> Self {
        Self::CompletedByNode { evidence: None }
    }

    /// Construct an explicit node completion with domain-owned evidence.
    pub const fn completed_by_node_with(evidence: TraceCompletionEvidence) -> Self {
        Self::CompletedByNode {
            evidence: Some(evidence),
        }
    }

    /// Return the opaque domain evidence attached to this completion.
    pub const fn evidence(self) -> Option<TraceCompletionEvidence> {
        match self {
            Self::Exhausted => None,
            Self::CompletedByNode { evidence } => evidence,
        }
    }

    /// Whether a node explicitly completed the trace.
    pub const fn is_completed_by_node(self) -> bool {
        matches!(self, Self::CompletedByNode { .. })
    }
}

/// Trace-local cancellation authority carried through queued placement and execution.
///
/// The owner creates one handle before submitting its trace. Cancellation is
/// latched even when the worker has not started, and never names another trace.
#[derive(Clone, Debug, Default)]
pub struct TraceCancellation {
    state: Arc<TraceCancellationState>,
}

#[derive(Debug, Default)]
struct TraceCancellationState {
    cancelled: AtomicBool,
    changed: tokio::sync::Notify,
}

impl TraceCancellation {
    /// Latch cancellation and wake the owning execution, if it has started.
    pub fn cancel(&self) {
        self.state.cancelled.store(true, Ordering::Release);
        self.state.changed.notify_waiters();
    }

    /// Whether this exact trace's authority has been cancelled.
    pub fn is_cancelled(&self) -> bool {
        self.state.cancelled.load(Ordering::Acquire)
    }

    /// Wait without losing a cancellation between checking and subscribing.
    pub async fn cancelled(&self) {
        loop {
            let changed = self.state.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            if self.is_cancelled() {
                return;
            }
            changed.await;
        }
    }
}

/// Independent original execution, report acceptance, and resource retirement facts.
/// A reporting failure does not imply uncertain retirement or revise execution.
/// Each owning placement must explicitly establish its retirement acknowledgement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceFinalization {
    /// Original operation classification and finalized completion payload.
    pub execution: Result<TraceCompletion, TraceError>,
    /// Required reporting and evidence acceptance, independently of execution.
    pub reporting: Result<(), TraceError>,
    /// Original task and resource cleanup acknowledgement, not report success.
    pub retirement: Result<(), TraceError>,
}

impl TraceFinalization {
    /// Explicitly finish a backend whose execution already retired its resources
    /// and produced no deferred reports. This is not a default trait behavior.
    pub fn reportless(execution: Result<TraceCompletion, TraceError>) -> Self {
        Self {
            execution,
            reporting: Ok(()),
            retirement: Ok(()),
        }
    }

    /// Preserve the known execution when no owner acknowledged finalization.
    pub fn unacknowledged(
        execution: Result<TraceCompletion, TraceError>,
        error: TraceError,
    ) -> Self {
        Self {
            execution,
            reporting: Err(error.clone()),
            retirement: Err(error),
        }
    }

    /// Inspect independent finalization failures without consuming execution.
    pub fn finalization_error(&self) -> Option<TraceError> {
        TraceError::finalization_failures(
            self.reporting
                .as_ref()
                .err()
                .cloned()
                .into_iter()
                .chain(self.retirement.as_ref().err().cloned()),
        )
    }
}

/// Object-safe backend for one complete root trace.
///
/// Remote implementations can serialize [`GraphTraceProgram`] and return the
/// terminal result without changing workload scheduling. Dense segment handles
/// name an immutable catalog that the backend must provision before execution.
#[async_trait(?Send)]
pub trait TracePlacement {
    /// Execute one complete trace on one placement target.
    async fn execute_trace(
        &self,
        program: GraphTraceProgram,
        cancellation: Option<TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError>;

    /// Finish this trace's reporting, required evidence and cleanup after its
    /// execution admission has been released. The same trace task retains the
    /// placement until this returns; the finalized payload remains authoritative.
    /// Preserve original execution, required reporting and resource retirement as
    /// independent facts. Reportless placements explicitly establish that their
    /// execution already retired its resources; no success is defaulted.
    async fn finish_trace_reports(
        &self,
        trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> crate::graph::execution::TraceFinalization;

    /// Gracefully cancel every trace currently executing through this backend.
    ///
    /// Implementations latch cancellation before returning, arrange for active
    /// [`execute_trace`](Self::execute_trace) futures to reach their normal
    /// terminal cleanup and return [`TraceError::Cancelled`], and reject future
    /// traces. The hook must be idempotent. Placement queues are drained by the
    /// placement implementation rather than by worker-local backends.
    fn cancel_inflight(&self) -> Result<(), TraceError> {
        Err(TraceError::Other(
            "graph execution backend does not expose graceful cancellation".into(),
        ))
    }

    /// Latch truncation on every trace currently executing through this backend.
    ///
    /// Called at the sending cutoff (`finish_sending`): an in-flight trace that
    /// is still waiting out an edge/firing delay must stop issuing and end its
    /// trace `Ok` with the downstream subtree truncated, rather than idling
    /// through the grace period. Unlike [`cancel_inflight`](Self::cancel_inflight)
    /// this is not a cancellation: admitted requests still drain and the trace
    /// reports normally. The hook must be idempotent and must not reject future
    /// traces.
    ///
    /// The default is a no-op because a placement that cannot reach its live
    /// traces (a remote/queued placement) has no local context to latch; the
    /// phase's own stop policy still refuses new admissions there.
    fn truncate_inflight(&self) -> Result<(), TraceError> {
        Ok(())
    }

    /// Update the placement-wide node-prefill limit.
    ///
    /// The default fails closed because silently accepting an actuator update
    /// would make graph ramps and adaptive control inert. Placements that own
    /// worker-local admission pools receive deterministic shards of the global
    /// limit. A worker-local zero is valid and disables new prefill admission
    /// on that shard; the public placement boundary still rejects a global zero.
    fn set_prefill_limit(&self, _limit: usize) -> Result<(), TraceError> {
        Err(TraceError::Other(
            "graph execution placement does not expose prefill control".into(),
        ))
    }

    /// Record this backend's worker-scope retained structures into one census
    /// traversal running on the backend's own thread.
    ///
    /// The default labels the backend as uninstrumented rather than reporting
    /// a false zero. Instrumented backends label shared, root-owned structures
    /// (the segment store, lowered plans) as root-owned instead of walking
    /// them again here.
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        tracker.unknown("graph.placement.uninstrumented_backend");
    }

    /// Census worker-local retained state, one entry per worker.
    ///
    /// The default walks `self` inline on the caller's reactor, covering
    /// single-reactor placements (including virtual-clock simulation) and
    /// worker-local backends. Pool placements override this to fan the census
    /// out to their worker threads under a clock-bounded ack; a worker that
    /// cannot answer within the budget is reported unavailable, never
    /// silently dropped and never allowed to fail the run.
    async fn memory_census(
        &self,
        _clock: Rc<dyn Clock>,
        _budget_ns: i64,
    ) -> Vec<WorkerMemoryCensusEntry> {
        let mut tracker = MemoryTracker::default();
        tracker.inline_value("root", self);
        self.record_memory(&mut tracker);
        vec![WorkerMemoryCensusEntry {
            worker_id: "worker_0".to_owned(),
            result: Ok(tracker.finish()),
        }]
    }
}

/// One worker's worker-scope retained-structure census result.
///
/// The footprint was produced by a [`MemoryTracker`] that never left the
/// worker's own thread: cross-reactor deduplication state is never merged, so
/// entries from different workers are independent scopes and must not be
/// summed (shared, root-owned structures are labelled, not double-counted).
#[derive(Debug)]
pub struct WorkerMemoryCensusEntry {
    /// Stable worker identity (`worker_{index}`, matching the protocol-v2
    /// `WorkerStatusEntryV2::worker_id` convention).
    pub worker_id: String,
    /// The finished worker-scope footprint, or a bounded reason the worker
    /// could not answer (unavailable, or the census clock budget elapsed).
    pub result: Result<MemoryFootprint, String>,
}

/// Local implementation backed by the canonical [`TraceExecutor`].
pub struct LocalGraphTraceExecutionBackend<M: WireMessage> {
    clock: Rc<dyn Clock>,
    materializer: Rc<dyn PromptMaterializer>,
    catalog: Option<aiperf_core::segment_store::catalog::SegmentCatalog>,
    sink: Rc<dyn GraphSink<M>>,
    node_policy: Rc<dyn NodeDispatchPolicy>,
    node_failure: Rc<dyn NodeFailurePolicy>,
    flags: ExecutorFlags,
    phase_replay_timers: Option<Rc<crate::timing::replay_idle::PhaseReplayTimers>>,
    dag_think_rng_root: aiperf_core::rng::RngRoot,
    cancelled: Cell<bool>,
    /// Sticky sending-cutoff latch. Unlike [`Self::cancelled`] it is not a
    /// cancellation: every context created after the cutoff observes it and
    /// stops issuing without rejecting the trace. A one-shot sweep of
    /// [`Self::active`] would miss a trace already queued or spawned but not
    /// yet polled, and every fresh context a trace builds after its warmup.
    truncated: Cell<bool>,
    /// Whether any context of this trace was actually truncated. Recorded for
    /// the branch tally so a trace that ended normally is never reported as a
    /// stop-condition cutoff.
    saw_truncation: Cell<bool>,
    active: RefCell<Vec<Weak<TraceContext>>>,
    // Forces the general executor when enabled.
    force_full: bool,
    flat_aborts: RefCell<Vec<Weak<crate::graph::flat::FlatAbort>>>,
    /// Test probe: set true when the general executor arm runs.
    #[cfg(test)]
    executor_built: Cell<bool>,
}

impl<M: WireMessage> LocalGraphTraceExecutionBackend<M> {
    /// Construct with no-op node admission and resilient node failures.
    pub fn new(
        clock: Rc<dyn Clock>,
        materializer: Rc<dyn PromptMaterializer>,
        sink: Rc<dyn GraphSink<M>>,
    ) -> Self {
        Self {
            clock,
            materializer,
            catalog: None,
            sink,
            node_policy: Rc::new(NoopNodeDispatchPolicy),
            node_failure: Rc::new(ResilientNodeFailurePolicy),
            flags: ExecutorFlags::default(),
            phase_replay_timers: None,
            dag_think_rng_root: aiperf_core::rng::RngRoot::new(None),
            cancelled: Cell::new(false),
            truncated: Cell::new(false),
            saw_truncation: Cell::new(false),
            active: RefCell::new(Vec::new()),
            force_full: false,
            flat_aborts: RefCell::new(Vec::new()),
            #[cfg(test)]
            executor_built: Cell::new(false),
        }
    }

    /// Bind the original run root for deterministic orchestrator think time.
    pub fn with_dag_think_rng_root(mut self, root: aiperf_core::rng::RngRoot) -> Self {
        self.dag_think_rng_root = root;
        self
    }

    /// Force the general executor for every plan.
    #[cfg(test)]
    pub(crate) fn with_force_full(mut self, force_full: bool) -> Self {
        self.force_full = force_full;
        self
    }

    /// Bind a growable source catalog whose published layers belong to traces.
    pub fn with_catalog(
        mut self,
        catalog: aiperf_core::segment_store::catalog::SegmentCatalog,
    ) -> Self {
        self.catalog = Some(catalog);
        self
    }

    /// Pin only the published layers needed by this execution incarnation.
    /// A source can retire its layer while the trace is still draining; the
    /// materializer's snapshot keeps that content readable until the trace drops.
    fn trace_materializer(&self) -> Result<Rc<dyn PromptMaterializer>, TraceError> {
        let Some(catalog) = &self.catalog else {
            return Ok(self.materializer.clone());
        };
        let (_, snapshot) = catalog.published_snapshot().map_err(|error| {
            TraceError::Other(format!("snapshotting graph source catalog: {error}"))
        })?;
        Ok(Rc::new(
            crate::graph::materialize::SegmentItemsMaterializer::new(snapshot),
        ))
    }

    /// Inject node prefill/cancellation policy.
    pub fn with_node_policy(mut self, policy: Rc<dyn NodeDispatchPolicy>) -> Self {
        self.node_policy = policy;
        self
    }

    /// Inject node failure handling.
    pub fn with_node_failure(mut self, policy: Rc<dyn NodeFailurePolicy>) -> Self {
        self.node_failure = policy;
        self
    }

    /// Inject edge-timing flags.
    pub fn with_executor_flags(mut self, flags: ExecutorFlags) -> Self {
        self.flags = flags;
        self
    }

    /// Share this worker's pending replay timers across every trace in a phase.
    pub fn with_phase_replay_timers(
        mut self,
        timers: Rc<crate::timing::replay_idle::PhaseReplayTimers>,
    ) -> Self {
        self.phase_replay_timers = Some(timers);
        self
    }

    /// Whether a stop condition truncated any part of this trace.
    ///
    /// True when a context of this trace was actually truncated — by the
    /// sending-cutoff latch or by a request-budget refusal inside the
    /// executor. A trace that ended normally, aborted, or was cancelled
    /// reports false, so the branch tally never attributes an abort to a
    /// cutoff.
    pub fn was_truncated(&self) -> bool {
        self.saw_truncation.get()
    }

    /// Execute a static trace in one explicit lifecycle partition.
    pub async fn execute_static_trace(
        &self,
        plan: aiperf_core::model::graph::model::GraphTracePlan,
        phase: Phase,
        trace_subphase: TraceSubphase,
        cancellation: Option<TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        if self.cancelled.get()
            || cancellation
                .as_ref()
                .is_some_and(TraceCancellation::is_cancelled)
        {
            return Err(local_cancellation(&plan.trace.id));
        }
        if self.truncated.get() {
            self.saw_truncation.set(true);
            return Ok(TraceCompletion::Exhausted);
        }

        let materializer = self.trace_materializer()?;

        // Retain the flat path only for ordinary profiling. Trace-local warmup
        // always takes the canonical executor path and consequently preserves
        // its record partition.
        if trace_subphase == TraceSubphase::Profiling
            && !self.force_full
            && self.flags.trace_idle_gap_cap_ms.is_none()
            && self.phase_replay_timers.is_none()
            && !crate::graph::flat::flatgraph_disabled()
            && crate::graph::flat::is_flat_graph(&plan.graph)
        {
            let trace_id = plan.trace.id.clone();
            tracing::debug!(trace_id = %trace_id, "graph flat fast path");
            let abort = crate::graph::flat::FlatAbort::new();
            self.flat_aborts.borrow_mut().push(Rc::downgrade(&abort));
            let actor = crate::graph::flat::FlatGraphActor::new(
                self.sink.clone(),
                materializer.clone(),
                self.node_policy.clone(),
                self.node_failure.clone(),
            );
            let execution = actor.run(plan, phase, &abort);
            tokio::pin!(execution);
            let result = if let Some(cancellation) = cancellation {
                tokio::select! {
                    biased;
                    () = cancellation.cancelled() => {
                        abort.trip();
                        execution.await
                    }
                    result = &mut execution => result,
                }
            } else {
                execution.await
            };
            self.flat_aborts
                .borrow_mut()
                .retain(|weak| !weak.ptr_eq(&Rc::downgrade(&abort)));
            return match result {
                Ok(_) if abort.is_tripped() => Err(local_cancellation(&trace_id)),
                other => other,
            };
        }

        #[cfg(test)]
        self.executor_built.set(true);
        let handle = Handle::new(self.clock.clone());
        let executor = TraceExecutor::new_with_policies_and_dispatch_context(
            Rc::new(plan.graph),
            materializer.clone(),
            self.sink.clone(),
            self.node_policy.clone(),
            self.node_failure.clone(),
            handle.clone(),
            // The whole static graph is present, so a trace whose live nodes
            // are all parked on events nothing can produce is a true stall.
            ExecutorFlags {
                detect_stall: true,
                ..self.flags
            },
            phase,
            trace_subphase,
        )?;
        executor.set_dag_think_rng_root(self.dag_think_rng_root);
        if let Some(timers) = &self.phase_replay_timers {
            executor.set_phase_replay_timers(timers.clone());
        }
        let context = executor.build_context(plan.trace)?;
        // A cutoff latched before this trace was polled already returned
        // `Exhausted` above, before the executor or its context existed, and no
        // `.await` separates that check from here, so the latch cannot land in
        // between. Admission is the only remaining gate on this path; the
        // per-stage contexts `execute_static_trace_result` builds still consult
        // the sticky flag themselves.
        executor.refuse_unrunnable_static_graph()?;
        self.active.borrow_mut().push(Rc::downgrade(&context));
        executor.schedule_entries(&context);
        let idle = handle.wait_idle();
        tokio::pin!(idle);
        if let Some(cancellation) = cancellation {
            tokio::select! {
                biased;
                () = cancellation.cancelled() => {
                    context.set_abort(local_cancellation(&context.trace.id));
                    idle.await;
                }
                () = &mut idle => {}
            }
        } else {
            idle.await;
        }
        self.active
            .borrow_mut()
            .retain(|active| active.as_ptr() != Rc::as_ptr(&context));
        if context.is_truncated() {
            self.saw_truncation.set(true);
        }
        context
            .abort
            .borrow()
            .clone()
            .map_or_else(|| Ok(context.completion.get()), Err)
    }

    /// Execute one static trace and retain its reduced channel snapshot.
    ///
    /// A staged trace driver needs immutable channel facts for its next bounded
    /// decision. This deliberately uses the canonical executor rather than the
    /// flat fast path, which produces no channel snapshot.
    pub async fn execute_static_trace_result(
        &self,
        plan: aiperf_core::model::graph::model::GraphTracePlan,
        phase: Phase,
        trace_subphase: TraceSubphase,
        cancellation: Option<TraceCancellation>,
    ) -> Result<crate::graph::executor::TraceResult, TraceError> {
        if self.cancelled.get()
            || cancellation
                .as_ref()
                .is_some_and(TraceCancellation::is_cancelled)
        {
            return Err(local_cancellation(&plan.trace.id));
        }
        let materializer = self.trace_materializer()?;
        // Result-observing execution reads every channel's reduced value; a
        // plan carrying compiler-proven unread outputs would report elided
        // payloads as never-written. Reject the contradiction up front.
        if plan.graph.state.values().any(|spec| spec.unused_output) {
            return Err(TraceError::Other(
                "execute_static_trace_result cannot observe a trace declaring \
                 unused_output channels"
                    .into(),
            ));
        }
        let handle = Handle::new(self.clock.clone());
        let executor = TraceExecutor::new_with_policies_and_dispatch_context(
            Rc::new(plan.graph),
            materializer.clone(),
            self.sink.clone(),
            self.node_policy.clone(),
            self.node_failure.clone(),
            handle.clone(),
            // The whole static graph is present, so a trace whose live nodes
            // are all parked on events nothing can produce is a true stall.
            ExecutorFlags {
                detect_stall: true,
                ..self.flags
            },
            phase,
            trace_subphase,
        )?;
        executor.set_dag_think_rng_root(self.dag_think_rng_root);
        if let Some(timers) = &self.phase_replay_timers {
            executor.set_phase_replay_timers(timers.clone());
        }
        let context = executor.build_context(plan.trace)?;
        // Staged drivers build a fresh context per stage; a cutoff latched
        // before this stage must truncate it exactly as it truncates the first.
        if self.truncated.get() {
            context.set_truncated();
        } else {
            executor.refuse_unrunnable_static_graph()?;
        }
        self.active.borrow_mut().push(Rc::downgrade(&context));
        executor.schedule_entries(&context);
        let idle = handle.wait_idle();
        tokio::pin!(idle);
        if let Some(cancellation) = cancellation {
            tokio::select! {
                biased;
                () = cancellation.cancelled() => {
                    context.set_abort(local_cancellation(&context.trace.id));
                    idle.await;
                }
                () = &mut idle => {}
            }
        } else {
            idle.await;
        }
        self.active
            .borrow_mut()
            .retain(|active| active.as_ptr() != Rc::as_ptr(&context));
        if context.is_truncated() {
            self.saw_truncation.set(true);
        }
        context
            .abort
            .borrow()
            .clone()
            .map_or_else(|| TraceExecutor::<M>::result(&context), Err)
    }
}

#[async_trait(?Send)]
impl<M: WireMessage + 'static> TracePlacement for LocalGraphTraceExecutionBackend<M> {
    async fn execute_trace(
        &self,
        program: GraphTraceProgram,
        cancellation: Option<TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        if !program.is_static_graph_program() {
            return Err(TraceError::UnsupportedDriver(program.driver.kind));
        }
        if let Some((node_id, _)) = program.profiling.graph.nodes.iter().find(|(_, node)| {
            matches!(
                node,
                aiperf_core::model::graph::model::ExecutableGraphNode::Tool(_)
            )
        }) {
            return Err(TraceError::UnsupportedNode {
                node_id: node_id.clone(),
                kind: "tool",
            });
        }
        self.execute_static_trace(
            program.profiling,
            Phase::Profiling,
            TraceSubphase::Profiling,
            cancellation,
        )
        .await
    }

    async fn finish_trace_reports(
        &self,
        _trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> crate::graph::execution::TraceFinalization {
        // This executor owns graph node tasks only. Transport reporting and
        // required evidence belong to its enclosing native placement.
        crate::graph::execution::TraceFinalization::reportless(execution)
    }

    fn cancel_inflight(&self) -> Result<(), TraceError> {
        self.cancelled.set(true);
        let active = self
            .active
            .borrow()
            .iter()
            .filter_map(Weak::upgrade)
            .collect::<Vec<_>>();
        for context in active {
            context.set_abort(local_cancellation(&context.trace.id));
        }
        for abort in self.flat_aborts.borrow().iter().filter_map(Weak::upgrade) {
            abort.trip();
        }
        Ok(())
    }

    fn truncate_inflight(&self) -> Result<(), TraceError> {
        // Latch the trace-local truncation signal the executor already races in
        // every pre-dispatch wait (firing delay, first-token gate, parked
        // continuations). A trace that has not yet dispatched a node wakes and
        // truncates its downstream subtree instead of holding the phase open
        // through the grace period.
        //
        // The latch is sticky as well as swept: a trace already queued or
        // spawned but not yet polled returns `Exhausted` before it builds a
        // context, and every fresh per-stage context a staged trace builds
        // after this sweep checks the flag when it is created. Mirroring
        // `cancelled` here is what makes the cutoff reach traces that did not
        // exist when this sweep ran.
        self.truncated.set(true);
        let active = self
            .active
            .borrow()
            .iter()
            .filter_map(Weak::upgrade)
            .collect::<Vec<_>>();
        for context in active {
            context.set_truncated();
        }
        Ok(())
    }
}

fn local_cancellation(trace_id: &str) -> TraceError {
    TraceError::Cancelled(format!(
        "graph trace {trace_id:?} was cancelled by its execution backend"
    ))
}

/// Refuse placement when declared entries exist but no node can ever fire.
///
/// This is not the whole graph validator: any fireable node admits the plan.
/// Completion still requires every scheduled wait to finish or an explicit
/// [`TraceContext::complete_by_node`] reply. Warmup context overflow and tool
/// `CompleteTrace` can produce that reply; an ordinary profiling LLM sink
/// cannot. A channel cycle plus an independent ordinary profiling node is
/// therefore still admitted and can hang indefinitely. Admission is not proof
/// of eventual completion. The stricter inspection/CLI validator can reject
/// the same partial-block graph.
///
/// The placement backend calls this after building its executor/context and
/// before scheduling, reusing that executor's scheduler and producer counts.
/// Sticky cutoff skips admission. Immediate store errors retain their typed
/// channel diagnostics rather than becoming generic readiness failures.
/// No-input graphs skip analysis; per-trace analysis cost remains unmeasured.
///
/// Direct public executor constructors, streaming replay and offline simulation
/// do not call this placement-only gate. Partial streaming windows need their
/// own admission semantics, not a complete-graph refusal.
pub(crate) fn refuse_unrunnable_graph(
    graph: &aiperf_core::model::graph::model::GraphRecord,
    scheduler: &crate::graph::scheduler::Scheduler,
    producers: &std::collections::BTreeMap<String, i64>,
) -> Result<(), TraceError> {
    if graph.nodes.is_empty() {
        return Ok(());
    }
    // Nothing can park on a channel when no node reads one.
    if graph
        .nodes
        .values()
        .all(|node| node.input_requirements().is_empty())
    {
        return Ok(());
    }
    for (node_id, node) in graph.nodes.iter() {
        for requirement in node.input_requirements() {
            requirement.count.validate().map_err(|error| {
                TraceError::Other(format!(
                    "node {node_id:?} channel {:?} has invalid count: {error}",
                    requirement.channel
                ))
            })?;
        }
    }
    // Preserve the store's typed unknown-channel / orphaned diagnostic when
    // an entry can immediately fail rather than park. Its abort wakes peers.
    for node_id in scheduler.entry_nodes() {
        if let Some(node) = graph.nodes.get(node_id) {
            for requirement in node.input_requirements() {
                let writers = producers.get(&requirement.channel).copied().unwrap_or(0);
                let target = requirement.count.as_int().unwrap_or(writers);
                if !graph.state.contains_key(&requirement.channel) || target > writers {
                    return Ok(());
                }
                // Inputs are awaited in order. A positive satisfiable target
                // parks before later inputs, so their failure is not immediate.
                if target > 0 {
                    break;
                }
            }
        }
    }
    let declared_entry_nodes = scheduler
        .entry_nodes()
        .filter(|node_id| graph.nodes.contains_key(*node_id))
        .count();
    if declared_entry_nodes == 0 {
        // Undeclared entries retain the executor's edge-target refusal; with
        // no entries at all the executor simply goes idle.
        return Ok(());
    }
    let analysis = crate::graph::static_readiness::analyze_static_readiness(graph, scheduler)
        .map_err(|error| TraceError::Other(format!("invalid graph channel count: {error}")))?;
    if !analysis.waves.is_empty() {
        // At least one node can fire, so the trace may complete normally or
        // through an explicit early completion; it is not provably stuck.
        return Ok(());
    }
    Err(TraceError::Other(format!(
        "graph cannot make static readiness progress: no node can ever fire; \
         blocked nodes: {}",
        analysis
            .blocked_node_ids
            .iter()
            .map(|node_id| {
                let channels = graph
                    .nodes
                    .get(node_id)
                    .map(|node| {
                        node.input_requirements()
                            .iter()
                            .map(|input| format!("{:?} (count {})", input.channel, input.count))
                            .collect::<Vec<_>>()
                            .join(", ")
                    })
                    .unwrap_or_default();
                format!("{node_id:?} waiting on [{channels}]")
            })
            .collect::<Vec<_>>()
            .join(", ")
    )))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::adaptive::SlotPool;

    use super::*;
    use crate::graph::policy::PrefillSlotNodePolicy;
    use crate::graph::sink::{EchoSink, GraphReply, GraphReplyStatus, GraphSink};
    use aiperf_core::model::exchange::wire::OpenAiChatMessage;
    use aiperf_core::model::graph::model::{
        ChannelRequirement, ChannelSpec, ChannelType, Count, ExecutableGraphNode, GraphRecord,
        GraphTracePlan, GraphTraceProgram, LlmNode, ReducerName, START_NODE_ID, StaticEdge,
        ToolNode, TraceRecord,
    };

    #[test]
    fn finalization_keeps_execution_and_typed_report_retirement_failures_independent() {
        let original = Err(TraceError::Cancelled("original operation".into()));
        for report_fails in [false, true] {
            for retirement_fails in [false, true] {
                let completion = TraceFinalization {
                    execution: original.clone(),
                    reporting: if report_fails {
                        Err(TraceError::ProviderFailure)
                    } else {
                        Ok(())
                    },
                    retirement: if retirement_fails {
                        Err(TraceError::UnsupportedDriver("unjoined owner".into()))
                    } else {
                        Ok(())
                    },
                };
                let error = completion.finalization_error();
                assert_eq!(completion.execution, original);
                match (report_fails, retirement_fails, error) {
                    (false, false, None) => {}
                    (true, false, Some(TraceError::ProviderFailure)) => {}
                    (false, true, Some(TraceError::UnsupportedDriver(_))) => {}
                    (true, true, Some(TraceError::Finalization { primary, secondary })) => {
                        assert_eq!(*primary, TraceError::ProviderFailure);
                        assert_eq!(
                            secondary,
                            [TraceError::UnsupportedDriver("unjoined owner".into())]
                        );
                    }
                    state => panic!("lost independent typed finalization facts: {state:?}"),
                }
            }
        }
    }

    struct EmptyMaterializer;

    impl PromptMaterializer for EmptyMaterializer {
        fn build(
            &self,
            _graph: &GraphRecord,
            _node: &LlmNode,
            _inputs: crate::graph::channel_store::ChannelSnapshot,
        ) -> Result<crate::graph::materialize::GraphPrompt, crate::dataset::DatasetError> {
            Ok(crate::graph::materialize::GraphPrompt::empty())
        }
    }

    fn blocked_plan(id: &str) -> GraphTraceProgram {
        let mut graph = GraphRecord::default();
        Arc::make_mut(&mut graph.state).insert(
            "output".into(),
            ChannelSpec {
                channel_type: ChannelType::Messages,
                reducer: ReducerName::AddMessages,
                unused_output: false,
            },
        );
        Arc::make_mut(&mut graph.nodes).insert(
            "blocked".into(),
            ExecutableGraphNode::Llm(LlmNode {
                output: "output".into(),
                streaming: true,
                inputs: Vec::new(),
                min_start_delay_us: None,
                max_tokens: Some(1),
                program: Default::default(),
                request: None,
                recorded_assistant_response: None,
                current_turn_messages: None,
                metadata: BTreeMap::new(),
            }),
        );
        graph.edges.push(StaticEdge {
            source: START_NODE_ID.into(),
            target: "blocked".into(),
            delay_after_predecessor_us: None,
            min_start_delay_us: None,
            delay_after_predecessor_start_us: None,
            delay_after_predecessor_first_token_us: None,
        });
        GraphTraceProgram::static_graph(GraphTracePlan {
            graph,
            trace: TraceRecord {
                id: id.into(),
                graph_ref: None,
                initial_state: BTreeMap::new(),
            },
            arrival_offset_ns: None,
        })
    }

    fn delayed_plan(id: &str) -> GraphTraceProgram {
        let mut plan = blocked_plan(id);
        Arc::make_mut(&mut plan.profiling.graph.nodes)
            .get_mut("blocked")
            .expect("blocked_plan declares its node")
            .as_llm_mut()
            .expect("blocked_plan's node is an LLM node")
            .min_start_delay_us = Some(1_000_000.0);
        plan
    }

    struct FirstTokenParkingSink {
        calls: Rc<RefCell<Vec<String>>>,
        parent_first_token: Rc<tokio::sync::Notify>,
        parent_release: Rc<tokio::sync::Notify>,
    }

    struct NoTokenFailureSink {
        calls: Rc<RefCell<Vec<String>>>,
    }

    /// Counts dispatches without producing a reply; used to prove a gated node
    /// never reached the wire.
    #[derive(Default)]
    struct CallCountingSink {
        calls: RefCell<usize>,
    }

    #[async_trait(?Send)]
    impl GraphSink<OpenAiChatMessage> for CallCountingSink {
        async fn dispatch(
            &self,
            _node_id: &str,
            _messages: crate::graph::materialize::GraphPrompt,
            _max_tokens: Option<usize>,
            _on_first_token: &dyn Fn(),
        ) -> anyhow::Result<GraphReply<OpenAiChatMessage>> {
            *self.calls.borrow_mut() += 1;
            Ok(GraphReply::from_text("reply".into()))
        }
    }

    struct DispatchTimeSink {
        clock: Rc<dyn Clock>,
        calls: Rc<RefCell<Vec<(String, i64)>>>,
    }

    #[async_trait(?Send)]
    impl GraphSink<OpenAiChatMessage> for DispatchTimeSink {
        async fn dispatch(
            &self,
            node_id: &str,
            _messages: crate::graph::materialize::GraphPrompt,
            _max_tokens: Option<usize>,
            on_first_token: &dyn Fn(),
        ) -> anyhow::Result<GraphReply<OpenAiChatMessage>> {
            self.calls
                .borrow_mut()
                .push((node_id.to_owned(), self.clock.now_ns()));
            on_first_token();
            Ok(GraphReply::from_text("reply".into()))
        }
    }

    struct CancellingToolSuccessorSink {
        tool_calls: Rc<RefCell<usize>>,
        context: Rc<RefCell<Option<Rc<crate::graph::context::TraceContext>>>>,
    }

    struct ParkingToolSink {
        entered: Rc<tokio::sync::Notify>,
        release: Rc<tokio::sync::Notify>,
    }

    struct TerminalToolSink {
        calls: Rc<RefCell<Vec<String>>>,
    }

    #[async_trait(?Send)]
    impl GraphSink<OpenAiChatMessage> for NoTokenFailureSink {
        async fn dispatch(
            &self,
            node_id: &str,
            _messages: crate::graph::materialize::GraphPrompt,
            _max_tokens: Option<usize>,
            _on_first_token: &dyn Fn(),
        ) -> anyhow::Result<GraphReply<OpenAiChatMessage>> {
            self.calls.borrow_mut().push(node_id.to_owned());
            if node_id == "parent" {
                Ok(GraphReply::failed())
            } else {
                Ok(GraphReply::from_text(node_id.to_owned()))
            }
        }
    }

    #[async_trait(?Send)]
    impl GraphSink<OpenAiChatMessage> for FirstTokenParkingSink {
        async fn dispatch(
            &self,
            node_id: &str,
            _messages: crate::graph::materialize::GraphPrompt,
            _max_tokens: Option<usize>,
            on_first_token: &dyn Fn(),
        ) -> anyhow::Result<GraphReply<OpenAiChatMessage>> {
            self.calls.borrow_mut().push(node_id.to_owned());
            on_first_token();
            if node_id == "parent" {
                on_first_token();
                self.parent_first_token.notify_one();
                self.parent_release.notified().await;
            }
            Ok(GraphReply::from_text(node_id.to_owned()))
        }
    }

    #[async_trait(?Send)]
    impl GraphSink<OpenAiChatMessage> for CancellingToolSuccessorSink {
        async fn dispatch_tool_node(
            &self,
            _node_id: &str,
            _node: &ToolNode,
            _context: &crate::graph::sink::GraphDispatchContext,
        ) -> anyhow::Result<GraphReply<OpenAiChatMessage>> {
            *self.tool_calls.borrow_mut() += 1;
            Ok(GraphReply::from_text("tool".into()))
        }

        async fn dispatch(
            &self,
            _node_id: &str,
            _messages: crate::graph::materialize::GraphPrompt,
            _max_tokens: Option<usize>,
            _on_first_token: &dyn Fn(),
        ) -> anyhow::Result<GraphReply<OpenAiChatMessage>> {
            self.context
                .borrow()
                .as_ref()
                .expect("test context is installed before execution")
                .set_abort(TraceError::Cancelled("test cancellation".into()));
            Ok(GraphReply::from_text("parent".into()))
        }
    }

    #[async_trait(?Send)]
    impl GraphSink<OpenAiChatMessage> for ParkingToolSink {
        async fn dispatch_tool_node(
            &self,
            _node_id: &str,
            _node: &ToolNode,
            _context: &crate::graph::sink::GraphDispatchContext,
        ) -> anyhow::Result<GraphReply<OpenAiChatMessage>> {
            self.entered.notify_one();
            self.release.notified().await;
            Ok(GraphReply::from_text("tool".into()))
        }

        async fn dispatch(
            &self,
            _node_id: &str,
            _messages: crate::graph::materialize::GraphPrompt,
            _max_tokens: Option<usize>,
            _on_first_token: &dyn Fn(),
        ) -> anyhow::Result<GraphReply<OpenAiChatMessage>> {
            panic!("the test graph contains only a tool node")
        }
    }

    #[async_trait(?Send)]
    impl GraphSink<OpenAiChatMessage> for TerminalToolSink {
        async fn dispatch_tool_node(
            &self,
            node_id: &str,
            _node: &ToolNode,
            _context: &crate::graph::sink::GraphDispatchContext,
        ) -> anyhow::Result<GraphReply<OpenAiChatMessage>> {
            self.calls.borrow_mut().push(node_id.to_owned());
            let mut reply = GraphReply::from_text("submitted".into());
            reply.status = GraphReplyStatus::TraceCompleted;
            Ok(reply)
        }

        async fn dispatch(
            &self,
            _node_id: &str,
            _messages: crate::graph::materialize::GraphPrompt,
            _max_tokens: Option<usize>,
            _on_first_token: &dyn Fn(),
        ) -> anyhow::Result<GraphReply<OpenAiChatMessage>> {
            panic!("the test graph contains only tool nodes")
        }
    }

    #[test]
    fn terminal_tool_reply_completes_without_scheduling_successors() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(tokio::task::LocalSet::new().run_until(async {
            let mut graph = GraphRecord::default();
            for node_id in ["first", "second"] {
                Arc::make_mut(&mut graph.state).insert(
                    format!("{node_id}_output"),
                    ChannelSpec {
                        channel_type: ChannelType::Messages,
                        reducer: ReducerName::AddMessages,
                        unused_output: false,
                    },
                );
                Arc::make_mut(&mut graph.nodes).insert(
                    node_id.into(),
                    ExecutableGraphNode::Tool(ToolNode {
                        output: format!("{node_id}_output"),
                        commands: vec![node_id.into()],
                        tool_call_ids: vec![format!("call-{node_id}")],
                        dispositions: Vec::new(),
                        execution_semantics: Default::default(),
                        timeout_ns: None,
                    }),
                );
            }
            graph.edges = vec![
                StaticEdge {
                    source: START_NODE_ID.into(),
                    target: "first".into(),
                    delay_after_predecessor_us: None,
                    min_start_delay_us: None,
                    delay_after_predecessor_start_us: None,
                    delay_after_predecessor_first_token_us: None,
                },
                StaticEdge {
                    source: "first".into(),
                    target: "second".into(),
                    delay_after_predecessor_us: None,
                    min_start_delay_us: None,
                    delay_after_predecessor_start_us: None,
                    delay_after_predecessor_first_token_us: None,
                },
            ];
            let calls = Rc::new(RefCell::new(Vec::new()));
            let sink: Rc<dyn GraphSink<OpenAiChatMessage>> = Rc::new(TerminalToolSink {
                calls: calls.clone(),
            });
            let handle = aiperf_core::clock::driver::Handle::new(Rc::new(
                aiperf_core::clock::SimClock::new(),
            ));
            let executor = crate::graph::executor::TraceExecutor::new(
                Rc::new(graph),
                Rc::new(EmptyMaterializer),
                sink,
                handle.clone(),
                Default::default(),
            )
            .unwrap();
            let context = executor
                .build_context(TraceRecord {
                    id: "terminal-tool".into(),
                    graph_ref: None,
                    initial_state: BTreeMap::new(),
                })
                .unwrap();

            executor.schedule_entries(&context);
            handle.wait_idle().await;

            assert!(context.abort.borrow().is_none());
            assert_eq!(calls.borrow().as_slice(), ["first"]);
            assert_eq!(
                crate::graph::executor::TraceExecutor::<OpenAiChatMessage>::result(&context)
                    .unwrap()
                    .completion,
                TraceCompletion::completed_by_node()
            );
        }));
    }

    #[test]
    fn first_token_successor_dispatches_once_before_parent_terminal_release() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(tokio::task::LocalSet::new().run_until(async {
            let mut graph = GraphRecord::default();
            for node_id in ["parent", "child"] {
                Arc::make_mut(&mut graph.state).insert(
                    format!("{node_id}_output"),
                    ChannelSpec {
                        channel_type: ChannelType::Messages,
                        reducer: ReducerName::AddMessages,
                        unused_output: false,
                    },
                );
                Arc::make_mut(&mut graph.nodes).insert(
                    node_id.to_owned(),
                    ExecutableGraphNode::Llm(LlmNode {
                        output: format!("{node_id}_output"),
                        streaming: true,
                        inputs: Vec::new(),
                        min_start_delay_us: None,
                        max_tokens: Some(1),
                        program: Default::default(),
                        request: None,
                        recorded_assistant_response: None,
                        current_turn_messages: None,
                        metadata: BTreeMap::new(),
                    }),
                );
            }
            graph.edges = vec![
                StaticEdge {
                    source: START_NODE_ID.into(),
                    target: "parent".into(),
                    delay_after_predecessor_us: None,
                    min_start_delay_us: None,
                    delay_after_predecessor_start_us: None,
                    delay_after_predecessor_first_token_us: None,
                },
                StaticEdge {
                    source: "parent".into(),
                    target: "child".into(),
                    delay_after_predecessor_us: None,
                    min_start_delay_us: None,
                    delay_after_predecessor_start_us: None,
                    delay_after_predecessor_first_token_us: Some(0.0),
                },
            ];
            let calls = Rc::new(RefCell::new(Vec::new()));
            let parent_first_token = Rc::new(tokio::sync::Notify::new());
            let parent_release = Rc::new(tokio::sync::Notify::new());
            let sink: Rc<dyn GraphSink<OpenAiChatMessage>> = Rc::new(FirstTokenParkingSink {
                calls: calls.clone(),
                parent_first_token: parent_first_token.clone(),
                parent_release: parent_release.clone(),
            });
            let backend = Rc::new(
                LocalGraphTraceExecutionBackend::new(
                    Rc::new(aiperf_core::clock::SimClock::new()),
                    Rc::new(EmptyMaterializer),
                    sink,
                )
                .with_force_full(true),
            );
            let executing = backend.clone();
            let task = tokio::task::spawn_local(async move {
                executing
                    .execute_static_trace(
                        GraphTracePlan {
                            graph,
                            trace: TraceRecord {
                                id: "first-token".into(),
                                graph_ref: None,
                                initial_state: BTreeMap::new(),
                            },
                            arrival_offset_ns: None,
                        },
                        Phase::Profiling,
                        TraceSubphase::Profiling,
                        None,
                    )
                    .await
            });
            parent_first_token.notified().await;
            tokio::task::yield_now().await;
            assert_eq!(calls.borrow().as_slice(), ["parent", "child"]);
            parent_release.notify_one();
            task.await.unwrap().unwrap();
        }));
    }

    #[test]
    fn first_token_successor_falls_back_to_resilient_parent_terminal() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(tokio::task::LocalSet::new().run_until(async {
            let mut graph = GraphRecord::default();
            for node_id in ["parent", "child"] {
                Arc::make_mut(&mut graph.state).insert(
                    format!("{node_id}_output"),
                    ChannelSpec {
                        channel_type: ChannelType::Messages,
                        reducer: ReducerName::AddMessages,
                        unused_output: false,
                    },
                );
                Arc::make_mut(&mut graph.nodes).insert(
                    node_id.to_owned(),
                    ExecutableGraphNode::Llm(LlmNode {
                        output: format!("{node_id}_output"),
                        streaming: true,
                        inputs: Vec::new(),
                        min_start_delay_us: None,
                        max_tokens: Some(1),
                        program: Default::default(),
                        request: None,
                        recorded_assistant_response: None,
                        current_turn_messages: None,
                        metadata: BTreeMap::new(),
                    }),
                );
            }
            graph.edges = vec![
                StaticEdge {
                    source: START_NODE_ID.into(),
                    target: "parent".into(),
                    delay_after_predecessor_us: None,
                    min_start_delay_us: None,
                    delay_after_predecessor_start_us: None,
                    delay_after_predecessor_first_token_us: None,
                },
                StaticEdge {
                    source: "parent".into(),
                    target: "child".into(),
                    delay_after_predecessor_us: None,
                    min_start_delay_us: None,
                    delay_after_predecessor_start_us: None,
                    delay_after_predecessor_first_token_us: Some(0.0),
                },
            ];
            let calls = Rc::new(RefCell::new(Vec::new()));
            let sink: Rc<dyn GraphSink<OpenAiChatMessage>> = Rc::new(NoTokenFailureSink {
                calls: calls.clone(),
            });
            LocalGraphTraceExecutionBackend::new(
                Rc::new(aiperf_core::clock::SimClock::new()),
                Rc::new(EmptyMaterializer),
                sink,
            )
            .with_force_full(true)
            .execute_static_trace(
                GraphTracePlan {
                    graph,
                    trace: TraceRecord {
                        id: "first-token-terminal".into(),
                        graph_ref: None,
                        initial_state: BTreeMap::new(),
                    },
                    arrival_offset_ns: None,
                },
                Phase::Profiling,
                TraceSubphase::Profiling,
                None,
            )
            .await
            .expect("resilient failure must drain successors");
            assert_eq!(calls.borrow().as_slice(), ["parent", "child"]);
        }));
    }

    #[test]
    fn abort_interrupts_graph_firing_gate() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(tokio::task::LocalSet::new().run_until(async {
            let mut graph = GraphRecord::default();
            for node_id in ["parent", "child"] {
                Arc::make_mut(&mut graph.state).insert(
                    format!("{node_id}_output"),
                    ChannelSpec {
                        channel_type: ChannelType::Messages,
                        reducer: ReducerName::AddMessages,
                        unused_output: false,
                    },
                );
                Arc::make_mut(&mut graph.nodes).insert(
                    node_id.to_owned(),
                    ExecutableGraphNode::Llm(LlmNode {
                        output: format!("{node_id}_output"),
                        streaming: true,
                        inputs: Vec::new(),
                        min_start_delay_us: None,
                        max_tokens: Some(1),
                        program: Default::default(),
                        request: None,
                        recorded_assistant_response: None,
                        current_turn_messages: None,
                        metadata: BTreeMap::new(),
                    }),
                );
            }
            graph.edges = vec![
                StaticEdge {
                    source: START_NODE_ID.into(),
                    target: "parent".into(),
                    delay_after_predecessor_us: None,
                    min_start_delay_us: None,
                    delay_after_predecessor_start_us: None,
                    delay_after_predecessor_first_token_us: None,
                },
                StaticEdge {
                    source: "parent".into(),
                    target: "child".into(),
                    delay_after_predecessor_us: None,
                    min_start_delay_us: None,
                    delay_after_predecessor_start_us: None,
                    delay_after_predecessor_first_token_us: Some(1_000_000.0),
                },
            ];
            let clock = Rc::new(aiperf_core::clock::SimClock::new());
            let calls = Rc::new(RefCell::new(Vec::new()));
            let parent_first_token = Rc::new(tokio::sync::Notify::new());
            let sink: Rc<dyn GraphSink<OpenAiChatMessage>> = Rc::new(FirstTokenParkingSink {
                calls: calls.clone(),
                parent_first_token: parent_first_token.clone(),
                parent_release: Rc::new(tokio::sync::Notify::new()),
            });
            let backend = Rc::new(
                LocalGraphTraceExecutionBackend::new(
                    clock.clone(),
                    Rc::new(EmptyMaterializer),
                    sink,
                )
                .with_force_full(true),
            );
            let executing = backend.clone();
            let task = tokio::task::spawn_local(async move {
                executing
                    .execute_static_trace(
                        GraphTracePlan {
                            graph,
                            trace: TraceRecord {
                                id: "abort-firing-gate".into(),
                                graph_ref: None,
                                initial_state: BTreeMap::new(),
                            },
                            arrival_offset_ns: None,
                        },
                        Phase::Profiling,
                        TraceSubphase::Profiling,
                        None,
                    )
                    .await
            });
            parent_first_token.notified().await;
            for _ in 0..8 {
                if clock.scheduled_count() == 1 {
                    break;
                }
                tokio::task::yield_now().await;
            }
            assert_eq!(calls.borrow().as_slice(), ["parent"]);
            assert_eq!(clock.scheduled_count(), 1);
            assert_eq!(clock.next_event_time(), Some(1_000_000_000));

            backend.cancel_inflight().unwrap();
            tokio::task::yield_now().await;

            assert!(task.is_finished(), "abort must interrupt the firing delay");
            let error = task.await.unwrap().unwrap_err();
            assert!(matches!(error, TraceError::Cancelled(_)));
            assert_eq!(calls.borrow().as_slice(), ["parent"]);
            assert!(clock.now_ns() < 1_000_000_000);
        }));
    }

    #[test]
    fn cancellation_does_not_dispatch_a_scheduled_tool_successor() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(tokio::task::LocalSet::new().run_until(async {
            let mut graph = GraphRecord::default();
            Arc::make_mut(&mut graph.state).insert(
                "parent_output".into(),
                ChannelSpec {
                    channel_type: ChannelType::Messages,
                    reducer: ReducerName::AddMessages,
                    unused_output: false,
                },
            );
            Arc::make_mut(&mut graph.state).insert(
                "tool_output".into(),
                ChannelSpec {
                    channel_type: ChannelType::Messages,
                    reducer: ReducerName::AddMessages,
                    unused_output: false,
                },
            );
            Arc::make_mut(&mut graph.nodes).insert(
                "parent".into(),
                ExecutableGraphNode::Llm(LlmNode {
                    output: "parent_output".into(),
                    streaming: true,
                    inputs: Vec::new(),
                    min_start_delay_us: None,
                    max_tokens: Some(1),
                    program: Default::default(),
                    request: None,
                    recorded_assistant_response: None,
                    current_turn_messages: None,
                    metadata: BTreeMap::new(),
                }),
            );
            Arc::make_mut(&mut graph.nodes).insert(
                "tool".into(),
                ExecutableGraphNode::Tool(ToolNode {
                    output: "tool_output".into(),
                    commands: vec!["pwd".into()],
                    tool_call_ids: Vec::new(),
                    dispositions: Vec::new(),
                    execution_semantics: Default::default(),
                    timeout_ns: None,
                }),
            );
            graph.edges = vec![
                StaticEdge {
                    source: START_NODE_ID.into(),
                    target: "parent".into(),
                    delay_after_predecessor_us: None,
                    min_start_delay_us: None,
                    delay_after_predecessor_start_us: None,
                    delay_after_predecessor_first_token_us: None,
                },
                StaticEdge {
                    source: "parent".into(),
                    target: "tool".into(),
                    delay_after_predecessor_us: None,
                    min_start_delay_us: None,
                    delay_after_predecessor_start_us: None,
                    delay_after_predecessor_first_token_us: None,
                },
            ];
            let tool_calls = Rc::new(RefCell::new(0));
            let context = Rc::new(RefCell::new(None));
            let sink: Rc<dyn GraphSink<OpenAiChatMessage>> = Rc::new(CancellingToolSuccessorSink {
                tool_calls: tool_calls.clone(),
                context: context.clone(),
            });
            let handle = aiperf_core::clock::driver::Handle::new(Rc::new(
                aiperf_core::clock::SimClock::new(),
            ));
            let executor = crate::graph::executor::TraceExecutor::new(
                Rc::new(graph),
                Rc::new(EmptyMaterializer),
                sink,
                handle.clone(),
                Default::default(),
            )
            .unwrap();
            let trace = TraceRecord {
                id: "cancel-tool-successor".into(),
                graph_ref: None,
                initial_state: BTreeMap::new(),
            };
            let trace_context = executor.build_context(trace).unwrap();
            *context.borrow_mut() = Some(trace_context.clone());
            executor.schedule_entries(&trace_context);
            handle.wait_idle().await;

            assert!(matches!(
                trace_context.abort.borrow().as_ref(),
                Some(TraceError::Cancelled(_))
            ));
            assert_eq!(*tool_calls.borrow(), 0);
        }));
    }

    #[test]
    fn cancellation_interrupts_an_inflight_tool_dispatch() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(tokio::task::LocalSet::new().run_until(async {
            let mut graph = GraphRecord::default();
            Arc::make_mut(&mut graph.state).insert(
                "tool_output".into(),
                ChannelSpec {
                    channel_type: ChannelType::Messages,
                    reducer: ReducerName::AddMessages,
                    unused_output: false,
                },
            );
            Arc::make_mut(&mut graph.nodes).insert(
                "tool".into(),
                ExecutableGraphNode::Tool(ToolNode {
                    output: "tool_output".into(),
                    commands: vec!["pwd".into()],
                    tool_call_ids: Vec::new(),
                    dispositions: Vec::new(),
                    execution_semantics: Default::default(),
                    timeout_ns: None,
                }),
            );
            graph.edges.push(StaticEdge {
                source: START_NODE_ID.into(),
                target: "tool".into(),
                delay_after_predecessor_us: None,
                min_start_delay_us: None,
                delay_after_predecessor_start_us: None,
                delay_after_predecessor_first_token_us: None,
            });
            let entered = Rc::new(tokio::sync::Notify::new());
            let release = Rc::new(tokio::sync::Notify::new());
            let sink: Rc<dyn GraphSink<OpenAiChatMessage>> = Rc::new(ParkingToolSink {
                entered: entered.clone(),
                release: release.clone(),
            });
            let handle = aiperf_core::clock::driver::Handle::new(Rc::new(
                aiperf_core::clock::SimClock::new(),
            ));
            let executor = crate::graph::executor::TraceExecutor::new(
                Rc::new(graph),
                Rc::new(EmptyMaterializer),
                sink,
                handle.clone(),
                Default::default(),
            )
            .unwrap();
            let context = executor
                .build_context(TraceRecord {
                    id: "cancel-inflight-tool".into(),
                    graph_ref: None,
                    initial_state: BTreeMap::new(),
                })
                .unwrap();
            executor.schedule_entries(&context);
            entered.notified().await;
            context.set_abort(TraceError::Cancelled("test cancellation".into()));
            let idle = tokio::task::spawn_local({
                let handle = handle.clone();
                async move { handle.wait_idle().await }
            });
            tokio::task::yield_now().await;
            assert!(
                idle.is_finished(),
                "abort must drop the parked tool dispatch"
            );
            idle.await.unwrap();
            release.notify_one();
        }));
    }

    #[test]
    fn result_backend_rejects_unused_outputs_before_dispatch() {
        struct CountingSink(Rc<RefCell<usize>>);
        #[async_trait(?Send)]
        impl GraphSink<OpenAiChatMessage> for CountingSink {
            async fn dispatch(
                &self,
                _: &str,
                _: crate::graph::materialize::GraphPrompt,
                _: Option<usize>,
                _: &dyn Fn(),
            ) -> anyhow::Result<GraphReply<OpenAiChatMessage>> {
                *self.0.borrow_mut() += 1;
                Ok(GraphReply::from_text("nonempty reply".into()))
            }
        }
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(tokio::task::LocalSet::new().run_until(async {
            for unused_output in [true, false] {
                let calls = Rc::new(RefCell::new(0));
                let backend = LocalGraphTraceExecutionBackend::new(
                    Rc::new(aiperf_core::clock::SimClock::new()),
                    Rc::new(EmptyMaterializer),
                    Rc::new(CountingSink(calls.clone())),
                );
                let mut plan = blocked_plan("result-retention").profiling;
                let spec = Arc::make_mut(&mut plan.graph.state)
                    .get_mut("output")
                    .unwrap();
                spec.reducer = ReducerName::Overwrite;
                spec.unused_output = unused_output;
                let pool = aiperf_core::segment_store::LayeredSegmentBuilder::new();
                let mut programs = aiperf_core::segment_store::program::ProgramBuilder::new();
                let program = programs.node(None, &[], 0, 0, &pool).unwrap();
                Arc::make_mut(&mut plan.graph.nodes)
                    .get_mut("blocked")
                    .unwrap()
                    .as_llm_mut()
                    .unwrap()
                    .program = program;
                plan.graph.programs = programs.finish();
                let result = backend
                    .execute_static_trace_result(
                        plan,
                        Phase::Profiling,
                        TraceSubphase::Profiling,
                        None,
                    )
                    .await;
                if unused_output {
                    assert!(
                        result
                            .unwrap_err()
                            .to_string()
                            .contains("execute_static_trace_result")
                    );
                    assert_eq!(*calls.borrow(), 0);
                } else {
                    assert!(result.is_ok());
                    assert_eq!(*calls.borrow(), 1);
                }
                assert!(backend.active.borrow().is_empty());
            }
        }));
    }

    #[test]
    fn local_backend_truncation_latches_and_drains_active_context() {
        // Red control for the graph-arm sending cutoff: a trace
        // parked before dispatch must wake when truncation is latched, end its
        // trace `Ok` (not `Cancelled`), and never dispatch the gated node.
        // Without the latch this trace would idle until the phase's grace
        // period aborts it.
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(tokio::task::LocalSet::new().run_until(async {
            let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
            let sink = Rc::new(CallCountingSink::default());
            let sink_trait: Rc<dyn GraphSink<OpenAiChatMessage>> = sink.clone();
            let backend = Rc::new(
                LocalGraphTraceExecutionBackend::new(clock, Rc::new(EmptyMaterializer), sink_trait)
                    .with_node_policy(Rc::new(PrefillSlotNodePolicy::new(Rc::new(SlotPool::new(
                        0,
                    )))))
                    .with_force_full(true),
            );
            let executing = backend.clone();
            let task = tokio::task::spawn_local(async move {
                executing.execute_trace(blocked_plan("cutoff"), None).await
            });
            tokio::task::yield_now().await;

            backend.truncate_inflight().unwrap();
            let completion = task.await.unwrap().unwrap();
            assert_eq!(completion, TraceCompletion::Exhausted);
            assert_eq!(*sink.calls.borrow(), 0, "the gated node must not dispatch");
            assert!(backend.active.borrow().is_empty());
        }));
    }

    /// Build a two-node channel dependency cycle: `a` needs `b`'s output and
    /// `b` needs `a`'s. It is not an edge cycle, so it passes the bundle and
    /// native-plan validators.
    fn channel_cycle_graph() -> GraphRecord {
        let mut graph = GraphRecord::default();
        for channel in ["ca", "cb"] {
            Arc::make_mut(&mut graph.state).insert(
                channel.into(),
                ChannelSpec {
                    channel_type: ChannelType::Messages,
                    reducer: ReducerName::AddMessages,
                    unused_output: false,
                },
            );
        }
        for (id, output, input) in [("a", "ca", "cb"), ("b", "cb", "ca")] {
            Arc::make_mut(&mut graph.nodes).insert(
                id.into(),
                ExecutableGraphNode::Llm(LlmNode {
                    output: output.into(),
                    streaming: true,
                    inputs: vec![ChannelRequirement {
                        channel: input.into(),
                        count: Count::N(1),
                    }],
                    min_start_delay_us: None,
                    max_tokens: Some(1),
                    program: Default::default(),
                    request: None,
                    recorded_assistant_response: None,
                    current_turn_messages: None,
                    metadata: BTreeMap::new(),
                }),
            );
            for (source, target) in [(START_NODE_ID, id), (id, "END")] {
                graph.edges.push(StaticEdge {
                    source: source.into(),
                    target: target.into(),
                    delay_after_predecessor_us: None,
                    min_start_delay_us: None,
                    delay_after_predecessor_start_us: None,
                    delay_after_predecessor_first_token_us: None,
                });
            }
        }
        graph
    }

    /// Add a START-reachable node that reads no channel, so the static
    /// readiness analysis admits it in its first wave.
    fn add_no_input_node(graph: &mut GraphRecord, id: &str, output: &str) {
        Arc::make_mut(&mut graph.state).insert(
            output.into(),
            ChannelSpec {
                channel_type: ChannelType::Messages,
                reducer: ReducerName::AddMessages,
                unused_output: false,
            },
        );
        Arc::make_mut(&mut graph.nodes).insert(
            id.into(),
            ExecutableGraphNode::Llm(LlmNode {
                output: output.into(),
                streaming: true,
                inputs: Vec::new(),
                min_start_delay_us: None,
                max_tokens: Some(1),
                program: Default::default(),
                request: None,
                recorded_assistant_response: None,
                current_turn_messages: None,
                metadata: BTreeMap::new(),
            }),
        );
        for (source, target) in [(START_NODE_ID, id), (id, "END")] {
            graph.edges.push(StaticEdge {
                source: source.into(),
                target: target.into(),
                delay_after_predecessor_us: None,
                min_start_delay_us: None,
                delay_after_predecessor_start_us: None,
                delay_after_predecessor_first_token_us: None,
            });
        }
    }

    fn static_plan(id: &str, graph: GraphRecord) -> GraphTracePlan {
        GraphTracePlan {
            graph,
            trace: TraceRecord {
                id: id.into(),
                graph_ref: None,
                initial_state: BTreeMap::new(),
            },
            arrival_offset_ns: Some(0),
        }
    }

    /// Sink that completes the whole trace for one designated node and returns
    /// an ordinary reply for every other node.
    struct CompletingSink {
        completing_node: &'static str,
        calls: Rc<RefCell<Vec<String>>>,
    }

    #[async_trait(?Send)]
    impl GraphSink<OpenAiChatMessage> for CompletingSink {
        async fn dispatch(
            &self,
            node_id: &str,
            _messages: crate::graph::materialize::GraphPrompt,
            _max_tokens: Option<usize>,
            _on_first_token: &dyn Fn(),
        ) -> anyhow::Result<GraphReply<OpenAiChatMessage>> {
            self.calls.borrow_mut().push(node_id.to_string());
            Ok(if node_id == self.completing_node {
                GraphReply::trace_completed()
            } else {
                GraphReply::from_text("reply".into())
            })
        }
    }

    #[test]
    fn independent_completing_node_lets_a_channel_cycle_finish() {
        // A blocked node does not prove the trace cannot complete. The executor
        // supports an explicit early completion: a node whose sink returns
        // `GraphReply::trace_completed()` latches `TraceContext::complete_by_node`,
        // and every blocked channel wait races that latch and exits successfully
        // (`executor.rs`). This graph is the two-node channel cycle plus an
        // independent START-reachable node that explicitly completes the trace.
        // Use warmup, where the native LLM sink can emit that reply on context
        // overflow. This synthetic sink tests latch semantics, not the claim
        // that an ordinary profiling LLM reply completes a blocked trace.
        let mut graph = channel_cycle_graph();
        add_no_input_node(&mut graph, "finisher", "cf");

        // The cycle is still statically blocked; only the independent node is
        // admitted. The guard must key on "no node can fire", not on "a node is
        // blocked".
        let scheduler = crate::graph::scheduler::Scheduler::new(&graph).expect("scheduler");
        let analysis = crate::graph::static_readiness::analyze_static_readiness(&graph, &scheduler)
            .expect("valid channel counts");
        assert_eq!(
            analysis.blocked_node_ids,
            vec!["a".to_string(), "b".to_string()]
        );
        assert!(
            !analysis.waves.is_empty(),
            "the independent node must be admitted"
        );

        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let clock_trait: Rc<dyn Clock> = clock.clone();
        let calls = Rc::new(RefCell::new(Vec::new()));
        let sink: Rc<dyn GraphSink<OpenAiChatMessage>> = Rc::new(CompletingSink {
            completing_node: "finisher",
            calls: calls.clone(),
        });
        let backend =
            LocalGraphTraceExecutionBackend::new(clock_trait, Rc::new(EmptyMaterializer), sink)
                .with_force_full(true);
        let completion = aiperf_core::clock::drive_sim_body(clock, async {
            backend
                .execute_static_trace(
                    static_plan("cycle-plus-completion", graph),
                    Phase::Warmup,
                    TraceSubphase::Warmup,
                    None,
                )
                .await
        })
        .expect("a graph with a START-reachable completion must execute");
        assert_eq!(
            completion,
            TraceCompletion::CompletedByNode { evidence: None }
        );
        assert_eq!(*calls.borrow(), vec!["finisher".to_string()]);
    }

    /// Declare an LLM node and its output channel with no edges attached.
    fn declare_llm_node(graph: &mut GraphRecord, id: &str, output: &str, inputs: &[&str]) {
        Arc::make_mut(&mut graph.state).insert(
            output.into(),
            ChannelSpec {
                channel_type: ChannelType::Messages,
                reducer: ReducerName::AddMessages,
                unused_output: false,
            },
        );
        Arc::make_mut(&mut graph.nodes).insert(
            id.into(),
            ExecutableGraphNode::Llm(LlmNode {
                output: output.into(),
                streaming: true,
                inputs: inputs
                    .iter()
                    .map(|channel| ChannelRequirement {
                        channel: (*channel).into(),
                        count: Count::N(1),
                    })
                    .collect(),
                min_start_delay_us: None,
                max_tokens: Some(1),
                program: Default::default(),
                request: None,
                recorded_assistant_response: None,
                current_turn_messages: None,
                metadata: BTreeMap::new(),
            }),
        );
    }

    fn plain_edge(source: &str, target: &str) -> StaticEdge {
        StaticEdge {
            source: source.into(),
            target: target.into(),
            delay_after_predecessor_us: None,
            min_start_delay_us: None,
            delay_after_predecessor_start_us: None,
            delay_after_predecessor_first_token_us: None,
        }
    }

    /// Run `graph` through the static-trace placement on the virtual clock.
    fn execute_static_on_sim_clock(
        id: &str,
        graph: GraphRecord,
    ) -> (Result<TraceCompletion, TraceError>, usize) {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let clock_trait: Rc<dyn Clock> = clock.clone();
        let sink = Rc::new(CallCountingSink::default());
        let dyn_sink: Rc<dyn GraphSink<OpenAiChatMessage>> = sink.clone();
        let backend =
            LocalGraphTraceExecutionBackend::new(clock_trait, Rc::new(EmptyMaterializer), dyn_sink)
                .with_force_full(true);
        let id = id.to_owned();
        let result = aiperf_core::clock::drive_sim_body(clock, async move {
            backend
                .execute_static_trace(
                    static_plan(&id, graph),
                    Phase::Profiling,
                    TraceSubphase::Profiling,
                    None,
                )
                .await
        });
        let calls = *sink.calls.borrow();
        (result, calls)
    }

    /// One branch completes (`ok`, `a`) while `c` parks on `b`'s completion
    /// (its dispatch source `a` did dispatch) and `b` parks on `c`'s output; `d`
    /// hangs off `c` and is never scheduled.
    fn barrier_cycle_beside_a_runnable_branch() -> GraphRecord {
        let mut graph = GraphRecord::default();
        declare_llm_node(&mut graph, "ok", "ook", &[]);
        declare_llm_node(&mut graph, "a", "oa", &[]);
        declare_llm_node(&mut graph, "b", "ob", &["oc"]);
        declare_llm_node(&mut graph, "c", "oc", &[]);
        declare_llm_node(&mut graph, "d", "od", &[]);
        for root in ["ok", "a", "b"] {
            graph.edges.push(plain_edge(START_NODE_ID, root));
        }
        let mut dispatch = plain_edge("a", "c");
        dispatch.delay_after_predecessor_start_us = Some(5.0);
        graph.edges.push(dispatch);
        graph.edges.push(plain_edge("b", "c"));
        graph.edges.push(plain_edge("c", "d"));
        graph
    }

    #[test]
    fn a_barrier_cycle_beside_a_runnable_branch_fails_by_name_when_the_runnable_part_drains() {
        // The static placement guard admits this graph (`ok` and `a` can fire),
        // so the deadlock is only observable at run time. Once the runnable
        // branch has drained, the trace must terminate with a typed error naming
        // every parked node, what each is waiting for, and the nodes that were
        // never scheduled; it must not hang or silently drop them.
        let (result, dispatched) =
            execute_static_on_sim_clock("barrier-cycle", barrier_cycle_beside_a_runnable_branch());
        let Err(error) = result else {
            panic!("a stalled trace must fail by name, got {result:?}");
        };
        assert_eq!(error.kind(), "stalled", "{error}");
        let text = error.to_string();
        assert!(text.contains("\"b\""), "{text}");
        assert!(text.contains("\"c\""), "{text}");
        assert!(
            text.contains("completion of \"b\""),
            "the parked barrier target names its unreached source: {text}"
        );
        assert!(
            text.contains("channel \"oc\""),
            "the parked reader names the channel it never receives: {text}"
        );
        assert!(
            text.contains("never scheduled: \"d\""),
            "the downstream node is named as unreached: {text}"
        );
        for completed in ["\"ok\"", "\"a\""] {
            assert!(
                !text.contains(&format!("node {completed}")),
                "a completed node must not be listed as parked: {text}"
            );
        }
        // The runnable branch's work is retained as already-issued requests.
        assert_eq!(dispatched, 2, "`ok` and `a` dispatched before the stall");
    }

    #[test]
    fn an_independent_non_completing_node_does_not_hide_a_channel_cycle() {
        // The residual-deadlock case: placement admits the cycle because an
        // independent node can fire, but that node's ordinary reply does not
        // complete the trace. It now fails by name instead of waiting forever.
        let mut graph = channel_cycle_graph();
        add_no_input_node(&mut graph, "finisher", "cf");
        let (result, dispatched) = execute_static_on_sim_clock("cycle-no-completion", graph);
        let Err(error) = result else {
            panic!("an unreleased channel cycle must fail by name, got {result:?}");
        };
        assert_eq!(error.kind(), "stalled", "{error}");
        let text = error.to_string();
        assert!(text.contains("\"a\"") && text.contains("\"b\""), "{text}");
        assert!(text.contains("channel \"cb\""), "{text}");
        assert!(text.contains("channel \"ca\""), "{text}");
        assert_eq!(dispatched, 1, "only `finisher` dispatched");
    }

    #[test]
    fn a_reader_parked_beside_a_gated_producer_is_not_a_stall() {
        // `y` parks on `x`'s output while `x` sleeps on its own firing gate: a
        // timer is armed, so the trace is making progress and must complete.
        let mut graph = GraphRecord::default();
        declare_llm_node(&mut graph, "x", "ox", &[]);
        declare_llm_node(&mut graph, "y", "oy", &["ox"]);
        let mut gated_root = plain_edge(START_NODE_ID, "x");
        gated_root.min_start_delay_us = Some(1_000_000.0);
        graph.edges.push(gated_root);
        graph.edges.push(plain_edge(START_NODE_ID, "y"));
        let (result, dispatched) = execute_static_on_sim_clock("gated-producer", graph);
        result.expect("a reader waiting on a producer that is merely delayed must complete");
        assert_eq!(dispatched, 2);
    }

    /// Sink whose dispatch for one node takes `ns` of simulated time.
    struct SlowNodeSink {
        clock: Rc<dyn Clock>,
        slow_node: &'static str,
        ns: i64,
    }

    #[async_trait(?Send)]
    impl GraphSink<OpenAiChatMessage> for SlowNodeSink {
        async fn dispatch(
            &self,
            node_id: &str,
            _messages: crate::graph::materialize::GraphPrompt,
            _max_tokens: Option<usize>,
            on_first_token: &dyn Fn(),
        ) -> anyhow::Result<GraphReply<OpenAiChatMessage>> {
            on_first_token();
            if node_id == self.slow_node {
                self.clock.clone().sleep(self.ns).await;
            }
            Ok(GraphReply::from_text("reply".into()))
        }
    }

    /// Records what a cutoff reports to the policy's truncation record.
    #[derive(Default)]
    struct StalledRecordingPolicy {
        stalled: RefCell<Vec<(String, Vec<crate::graph::errors::StalledNode>)>>,
    }

    struct RecordingPermit;
    impl crate::graph::policy::NodeDispatchPermit for RecordingPermit {}

    #[async_trait(?Send)]
    impl crate::graph::policy::NodeDispatchPolicy for StalledRecordingPolicy {
        async fn admit(
            &self,
            _info: &crate::graph::policy::NodeDispatchInfo,
        ) -> Result<
            Box<dyn crate::graph::policy::NodeDispatchPermit>,
            crate::graph::policy::GraphPolicyError,
        > {
            Ok(Box::new(RecordingPermit))
        }

        fn note_stalled_at_cutoff(
            &self,
            trace_id: &str,
            stalled: &[crate::graph::errors::StalledNode],
        ) {
            self.stalled
                .borrow_mut()
                .push((trace_id.to_owned(), stalled.to_vec()));
        }
    }

    /// Result, the policy's stalled-at-cutoff records, and whether the backend
    /// saw the truncation.
    type CutoffRun = (
        Result<TraceCompletion, TraceError>,
        Vec<(String, Vec<crate::graph::errors::StalledNode>)>,
        bool,
    );

    /// Run `graph` on the virtual clock with a sending cutoff (`truncate_inflight`)
    /// latched at 1 s while `slow` is still in flight.
    fn execute_with_cutoff(id: &str, graph: GraphRecord) -> CutoffRun {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let clock_trait: Rc<dyn Clock> = clock.clone();
        let sink: Rc<dyn GraphSink<OpenAiChatMessage>> = Rc::new(SlowNodeSink {
            clock: clock_trait.clone(),
            slow_node: "slow",
            ns: 10_000_000_000,
        });
        let policy = Rc::new(StalledRecordingPolicy::default());
        let backend = LocalGraphTraceExecutionBackend::new(
            clock_trait.clone(),
            Rc::new(EmptyMaterializer),
            sink,
        )
        .with_force_full(true)
        .with_node_policy(policy.clone());
        let id = id.to_owned();
        let result = aiperf_core::clock::drive_sim_body(clock, async {
            let run = backend.execute_static_trace(
                static_plan(&id, graph),
                Phase::Profiling,
                TraceSubphase::Profiling,
                None,
            );
            let cutoff = async {
                clock_trait.clone().sleep(1_000_000_000).await;
                backend.truncate_inflight().expect("latch the cutoff");
            };
            let (result, ()) = tokio::join!(run, cutoff);
            result
        });
        let recorded = policy.stalled.borrow().clone();
        (result, recorded, backend.was_truncated())
    }

    /// A channel cycle beside independent slow work: under a sending cutoff the
    /// trace still ends as a success (a valid cutoff never becomes a failure) and
    /// the truncation record names the cycle; the same graph without a cutoff
    /// fails with `stalled` once the slow work drains.
    #[test]
    fn a_cutoff_beside_a_residual_cycle_succeeds_and_names_the_stalled_nodes() {
        let build = || {
            let mut graph = channel_cycle_graph();
            add_no_input_node(&mut graph, "slow", "cs");
            graph
        };
        let (result, recorded, truncated) = execute_with_cutoff("cutoff-cycle", build());
        result.expect("a valid cutoff stays a success");
        assert!(truncated);
        assert_eq!(recorded.len(), 1, "one record for the trace: {recorded:?}");
        let (trace_id, stalled) = &recorded[0];
        assert_eq!(trace_id, "cutoff-cycle");
        let named: Vec<&str> = stalled.iter().map(|node| node.node.as_str()).collect();
        assert_eq!(named, ["a", "b"], "{stalled:?}");

        // Same graph, no cutoff: the slow node drains, then the stall fails the trace.
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let clock_trait: Rc<dyn Clock> = clock.clone();
        let sink: Rc<dyn GraphSink<OpenAiChatMessage>> = Rc::new(SlowNodeSink {
            clock: clock_trait.clone(),
            slow_node: "slow",
            ns: 10_000_000_000,
        });
        let backend =
            LocalGraphTraceExecutionBackend::new(clock_trait, Rc::new(EmptyMaterializer), sink)
                .with_force_full(true);
        let result = aiperf_core::clock::drive_sim_body(clock, async {
            backend
                .execute_static_trace(
                    static_plan("no-cutoff", build()),
                    Phase::Profiling,
                    TraceSubphase::Profiling,
                    None,
                )
                .await
        });
        let Err(error) = result else {
            panic!("without a cutoff the residual cycle must fail the trace");
        };
        assert_eq!(error.kind(), "stalled", "{error}");
    }

    /// A cutoff with nothing stalled stays a success and records no list.
    #[test]
    fn a_cutoff_with_nothing_stalled_records_no_list() {
        let mut graph = GraphRecord::default();
        declare_llm_node(&mut graph, "slow", "os", &[]);
        declare_llm_node(&mut graph, "reader", "or", &["os"]);
        graph.edges.push(plain_edge(START_NODE_ID, "slow"));
        graph.edges.push(plain_edge(START_NODE_ID, "reader"));
        let (result, recorded, truncated) = execute_with_cutoff("cutoff-clean", graph);
        result.expect("a valid cutoff stays a success");
        assert!(truncated);
        assert!(recorded.is_empty(), "nothing was stalled: {recorded:?}");
    }

    /// A fixed-schedule join parked on its absolute recorded target is
    /// released at the sending cutoff, not waited out. `resume` is recorded at
    /// t=20s; the cutoff latches at t=4s. The trace must end there and no
    /// request may dispatch for the gated join. Without the release the trace
    /// sleeps out the recorded instant and the phase window is consumed by the
    /// hold. This is the deterministic companion of the CLI cutoff test: the
    /// virtual clock proves the release without measuring process startup.
    #[test]
    fn fixed_schedule_join_hold_is_released_at_the_sending_cutoff() {
        let mut graph = GraphRecord::default();
        for (node_id, output, inputs, recorded_us) in [
            ("parent", "parent_output", Vec::new(), 0_u64),
            (
                "resume",
                "resume_output",
                vec!["parent_output"],
                20_000_000_u64,
            ),
        ] {
            Arc::make_mut(&mut graph.state).insert(
                output.into(),
                ChannelSpec {
                    channel_type: ChannelType::Messages,
                    reducer: ReducerName::AddMessages,
                    unused_output: false,
                },
            );
            let mut metadata = BTreeMap::new();
            metadata.insert(
                "arrival_offset_us".to_owned(),
                serde_json::json!(recorded_us),
            );
            Arc::make_mut(&mut graph.nodes).insert(
                node_id.into(),
                ExecutableGraphNode::Llm(LlmNode {
                    output: output.into(),
                    streaming: true,
                    inputs: inputs
                        .iter()
                        .map(|channel| ChannelRequirement {
                            channel: (*channel).into(),
                            count: Count::N(1),
                        })
                        .collect(),
                    min_start_delay_us: (node_id == "parent").then_some(0.0),
                    max_tokens: Some(1),
                    program: Default::default(),
                    request: None,
                    recorded_assistant_response: None,
                    current_turn_messages: None,
                    metadata,
                }),
            );
        }
        graph.edges.push(plain_edge(START_NODE_ID, "parent"));
        graph.edges.push(plain_edge("parent", "resume"));

        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let clock_trait: Rc<dyn Clock> = clock.clone();
        let calls = Rc::new(RefCell::new(Vec::new()));
        let sink: Rc<dyn GraphSink<OpenAiChatMessage>> = Rc::new(DispatchTimeSink {
            clock: clock_trait.clone(),
            calls: calls.clone(),
        });
        let backend = LocalGraphTraceExecutionBackend::new(
            clock_trait.clone(),
            Rc::new(EmptyMaterializer),
            sink,
        )
        .with_force_full(true)
        .with_executor_flags(crate::graph::executor::ExecutorFlags {
            absolute_start_offsets: true,
            recorded_schedule: crate::graph::executor::RecordedSchedule::TraceOrigin,
            ..Default::default()
        });
        let ended_at_ns = aiperf_core::clock::drive_sim_body(clock, async {
            let run = backend.execute_static_trace(
                static_plan("fixed-schedule-cutoff", graph),
                Phase::Profiling,
                TraceSubphase::Profiling,
                None,
            );
            let cutoff = async {
                clock_trait.clone().sleep(4_000_000_000).await;
                backend
                    .truncate_inflight()
                    .expect("latch the sending cutoff");
            };
            let (result, ()) = tokio::join!(run, cutoff);
            result.expect("a sending cutoff is not a trace failure");
            clock_trait.now_ns()
        });
        assert!(
            ended_at_ns <= 5_000_000_000,
            "the t=20s fixed-schedule join hold must be released at the 4s cutoff; \
             the trace ended at {ended_at_ns}ns"
        );
        assert!(
            calls
                .borrow()
                .iter()
                .all(|(node, _)| node.as_str() != "resume"),
            "the gated t=20s join must not dispatch after the cutoff: {:?}",
            calls.borrow()
        );
        assert!(backend.was_truncated());
    }

    #[test]
    fn channel_dependency_cycle_is_refused_before_execution() {
        // A channel-level dependency cycle is not an edge cycle, so it passes
        // both `validate_lowered_bundle` and `validate_native_graph_trace_plan`.
        // Both the model layer's `node-never-fireable` finding and the engine
        // readiness analysis report it. The engine layer skips scheduler
        // readiness when the model finding exists (`validate.rs`), so this test
        // exercises the readiness analysis the placement guard runs
        // directly, not the model finding. Without the guard on the placement
        // entry point, both nodes would park on
        // `VersionedChannelStore::await_count` and `drive_sim_body` would panic
        // with "deadlock: no simulated clock event"; on the wall clock the same
        // plan would hang without bound.
        let graph = channel_cycle_graph();
        assert!(
            aiperf_core::model::graph::validate::validate_detailed(&graph)
                .iter()
                .any(|issue| issue.code == "node-never-fireable"),
            "the model layer must report this cycle"
        );
        // Every declared node is blocked and both are entry nodes, so nothing
        // can ever fire: the trace cannot complete.
        let scheduler = crate::graph::scheduler::Scheduler::new(&graph).expect("scheduler");
        let analysis = crate::graph::static_readiness::analyze_static_readiness(&graph, &scheduler)
            .expect("valid channel counts");
        assert!(analysis.waves.is_empty());
        assert_eq!(
            analysis.blocked_node_ids,
            vec!["a".to_string(), "b".to_string()]
        );

        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let clock_trait: Rc<dyn Clock> = clock.clone();
        let sink: Rc<dyn GraphSink<OpenAiChatMessage>> = Rc::new(CallCountingSink::default());
        let backend =
            LocalGraphTraceExecutionBackend::new(clock_trait, Rc::new(EmptyMaterializer), sink)
                .with_force_full(true);
        let result = aiperf_core::clock::drive_sim_body(clock, async {
            backend
                .execute_static_trace(
                    static_plan("channel-cycle", graph),
                    Phase::Profiling,
                    TraceSubphase::Profiling,
                    None,
                )
                .await
        });
        let Err(error) = result else {
            panic!("a channel dependency cycle must be refused, got {result:?}");
        };
        assert!(
            error.to_string().contains("no node can ever fire"),
            "the refusal must name the blocked nodes, got {error}"
        );
        assert!(error.to_string().contains("\"a\""), "got {error}");
        assert!(error.to_string().contains("\"b\""), "got {error}");
        assert!(error.to_string().contains("\"ca\""), "got {error}");
        assert!(error.to_string().contains("\"cb\""), "got {error}");
    }

    #[test]
    fn result_observing_execution_refuses_a_channel_dependency_cycle() {
        // `execute_static_trace_result` has its own placement guard. Without it
        // the cycle reaches the canonical executor and parks both nodes on
        // `await_count`, so `drive_sim_body` panics with "deadlock: no simulated
        // clock event". This covers the second entry point independently of
        // `execute_static_trace`.
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let clock_trait: Rc<dyn Clock> = clock.clone();
        let sink: Rc<dyn GraphSink<OpenAiChatMessage>> = Rc::new(CallCountingSink::default());
        let backend =
            LocalGraphTraceExecutionBackend::new(clock_trait, Rc::new(EmptyMaterializer), sink);
        let result = aiperf_core::clock::drive_sim_body(clock, async {
            backend
                .execute_static_trace_result(
                    static_plan("channel-cycle-result", channel_cycle_graph()),
                    Phase::Profiling,
                    TraceSubphase::Profiling,
                    None,
                )
                .await
        });
        let Err(error) = result else {
            panic!("a channel dependency cycle must be refused by the result path");
        };
        assert!(
            error.to_string().contains("no node can ever fire"),
            "the refusal must name the blocked nodes, got {error}"
        );
    }

    fn execute_readiness_fixture(graph: GraphRecord) -> Result<TraceCompletion, TraceError> {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let backend = LocalGraphTraceExecutionBackend::new(
            clock.clone(),
            Rc::new(EmptyMaterializer),
            Rc::new(CallCountingSink::default()),
        )
        .with_force_full(true);
        aiperf_core::clock::drive_sim_body(clock, async {
            backend
                .execute_static_trace(
                    static_plan("readiness-diagnostic", graph),
                    Phase::Profiling,
                    TraceSubphase::Profiling,
                    None,
                )
                .await
        })
    }

    #[test]
    fn readiness_preserves_typed_unknown_and_orphaned_channel_errors() {
        for unknown in [true, false] {
            let mut graph = channel_cycle_graph();
            let ExecutableGraphNode::Llm(node) =
                Arc::make_mut(&mut graph.nodes).get_mut("a").unwrap()
            else {
                panic!("LLM fixture");
            };
            let channel = node.inputs[0].channel.clone();
            if unknown {
                node.inputs[0].channel = "missing".to_owned();
            } else {
                node.inputs[0].count = Count::N(2);
            }
            let error = execute_readiness_fixture(graph).unwrap_err();
            if unknown {
                assert!(
                    matches!(
                        error,
                        TraceError::Store(crate::graph::channel_store::StoreError::UnknownChannel(ref name))
                            if name == "missing"
                    ),
                    "{error}"
                );
            } else {
                assert!(
                    matches!(
                        error,
                        TraceError::Store(crate::graph::channel_store::StoreError::Orphaned {
                            channel: ref name, ref reason,
                        }) if name == &channel && reason == "insufficient_producers_remaining"
                    ),
                    "{error}"
                );
            }
        }
    }

    #[test]
    fn unreachable_later_input_error_cannot_disable_cycle_admission() {
        let mut graph = channel_cycle_graph();
        let ExecutableGraphNode::Llm(node) = Arc::make_mut(&mut graph.nodes).get_mut("a").unwrap()
        else {
            panic!("LLM fixture");
        };
        node.inputs.push(ChannelRequirement {
            channel: "missing-after-blocked-input".to_owned(),
            count: Count::N(1),
        });
        let error = execute_readiness_fixture(graph).unwrap_err();
        assert!(
            error.to_string().contains("no node can ever fire"),
            "{error}"
        );
    }

    #[test]
    fn invalid_count_cannot_disable_cycle_admission() {
        let mut graph = channel_cycle_graph();
        let ExecutableGraphNode::Llm(node) = Arc::make_mut(&mut graph.nodes).get_mut("a").unwrap()
        else {
            panic!("LLM fixture");
        };
        node.inputs.push(ChannelRequirement {
            channel: "ca".to_owned(),
            count: Count::N(-1),
        });
        let error = execute_readiness_fixture(graph).unwrap_err();
        let message = error.to_string();
        assert!(message.contains("invalid count"), "{message}");
        assert!(message.contains("\"a\""), "{message}");
        assert!(message.contains("\"ca\""), "{message}");
    }

    #[test]
    fn cutoff_precedes_readiness_refusal_on_both_placement_paths() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let sink = Rc::new(CallCountingSink::default());
        let backend = LocalGraphTraceExecutionBackend::new(
            clock.clone(),
            Rc::new(EmptyMaterializer),
            sink.clone(),
        );
        backend.truncate_inflight().unwrap();
        aiperf_core::clock::drive_sim_body(clock, async {
            let completion = backend
                .execute_static_trace(
                    static_plan("cutoff-cycle", channel_cycle_graph()),
                    Phase::Profiling,
                    TraceSubphase::Profiling,
                    None,
                )
                .await
                .unwrap();
            assert_eq!(completion, TraceCompletion::Exhausted);
            let result = backend
                .execute_static_trace_result(
                    static_plan("cutoff-cycle-result", channel_cycle_graph()),
                    Phase::Profiling,
                    TraceSubphase::Profiling,
                    None,
                )
                .await
                .unwrap();
            assert_eq!(result.completion, TraceCompletion::Exhausted);
        });
        assert_eq!(*sink.calls.borrow(), 0);
        assert!(backend.was_truncated());
    }

    #[test]
    fn truncation_latch_is_sticky_for_a_context_created_after_the_cutoff() {
        // Red control for the sticky cutoff latch: a staged trace admitted
        // before the sending cutoff but not yet polled builds its per-stage
        // context after the sweep of `active` ran. Without the sticky flag the
        // node waits out its recorded delay and dispatches; with it the trace
        // ends without issuing. `drive_sim_body` advances the virtual clock, so
        // a trace without the latch reaches the wire instead of hanging.
        //
        // `execute_static_trace_result` is the placement path that actually
        // builds a context after the cutoff: `execute_static_trace` returns
        // `Exhausted` before the executor exists, so driving that path here
        // would prove the early return rather than the latch this test names.
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let sink = Rc::new(CallCountingSink::default());
        let sink_trait: Rc<dyn GraphSink<OpenAiChatMessage>> = sink.clone();
        let backend = LocalGraphTraceExecutionBackend::new(
            clock.clone(),
            Rc::new(EmptyMaterializer),
            sink_trait,
        );
        // Latch before any context exists: the sweep of `active` is empty, so
        // only the sticky flag can reach the context built below.
        backend.truncate_inflight().unwrap();
        let result = aiperf_core::clock::drive_sim_body(clock, async {
            backend
                .execute_static_trace_result(
                    delayed_plan("post-cutoff").profiling,
                    Phase::Profiling,
                    TraceSubphase::Profiling,
                    None,
                )
                .await
        })
        .unwrap();
        assert_eq!(result.completion, TraceCompletion::Exhausted);
        assert_eq!(
            *sink.calls.borrow(),
            0,
            "a context created after the cutoff must not dispatch"
        );
        assert!(backend.active.borrow().is_empty());
    }

    #[test]
    fn local_backend_latches_cancellation_and_drains_active_context() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(tokio::task::LocalSet::new().run_until(async {
            let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
            let sink: Rc<dyn GraphSink<OpenAiChatMessage>> = Rc::new(EchoSink);
            let backend = Rc::new(
                LocalGraphTraceExecutionBackend::new(clock, Rc::new(EmptyMaterializer), sink)
                    .with_node_policy(Rc::new(PrefillSlotNodePolicy::new(Rc::new(SlotPool::new(
                        0,
                    )))))
                    // Pin to the general executor so this test keeps exercising the
                    // active-context drain path its name describes.
                    .with_force_full(true),
            );
            let executing = backend.clone();
            let task = tokio::task::spawn_local(async move {
                executing.execute_trace(blocked_plan("active"), None).await
            });
            tokio::task::yield_now().await;

            backend.cancel_inflight().unwrap();
            let error = task.await.unwrap().unwrap_err();
            assert!(matches!(error, TraceError::Cancelled(_)));

            let error = backend
                .execute_trace(blocked_plan("after-cancel"), None)
                .await
                .unwrap_err();
            assert!(matches!(error, TraceError::Cancelled(_)));
        }));
    }

    #[test]
    fn named_cancellation_is_latched_and_isolated_through_flat_and_full_cleanup() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(tokio::task::LocalSet::new().run_until(async {
            for force_full in [false, true] {
                let slots = Rc::new(SlotPool::new(0));
                let backend = Rc::new(
                    LocalGraphTraceExecutionBackend::<OpenAiChatMessage>::new(
                        Rc::new(aiperf_core::clock::SimClock::new()),
                        Rc::new(EmptyMaterializer),
                        Rc::new(EchoSink),
                    )
                    .with_node_policy(Rc::new(PrefillSlotNodePolicy::new(slots.clone())))
                    .with_force_full(force_full),
                );
                let cancelled = TraceCancellation::default();
                let retained = TraceCancellation::default();
                let first = tokio::task::spawn_local({
                    let backend = backend.clone();
                    let cancellation = cancelled.clone();
                    async move {
                        backend
                            .execute_trace(blocked_plan("named"), Some(cancellation))
                            .await
                    }
                });
                let second = tokio::task::spawn_local({
                    let backend = backend.clone();
                    let cancellation = retained.clone();
                    async move {
                        backend
                            .execute_trace(blocked_plan("other"), Some(cancellation))
                            .await
                    }
                });
                tokio::task::yield_now().await;
                cancelled.cancel();
                assert!(matches!(
                    first.await.unwrap(),
                    Err(TraceError::Cancelled(_))
                ));
                assert!(
                    !second.is_finished(),
                    "named cancellation must not abort another trace"
                );
                assert!(!retained.is_cancelled());
                assert!(!backend.cancelled.get());
                slots.set_limit(1);
                assert!(second.await.unwrap().is_ok());
                assert!(backend.active.borrow().is_empty());
                assert!(backend.flat_aborts.borrow().is_empty());

                // Cancellation may arrive before Execute is ever polled.
                let already_cancelled = TraceCancellation::default();
                already_cancelled.cancel();
                assert!(matches!(
                    backend
                        .execute_trace(blocked_plan("queued"), Some(already_cancelled))
                        .await,
                    Err(TraceError::Cancelled(_))
                ));
                assert!(
                    backend
                        .execute_trace(blocked_plan("after-named"), None)
                        .await
                        .is_ok()
                );
            }
        }));
    }

    #[test]
    fn local_backend_refuses_tool_nodes_before_flat_or_inference_dispatch() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(tokio::task::LocalSet::new().run_until(async {
            let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
            let sink: Rc<dyn GraphSink<OpenAiChatMessage>> = Rc::new(EchoSink);
            let backend =
                LocalGraphTraceExecutionBackend::new(clock, Rc::new(EmptyMaterializer), sink);
            let mut graph = GraphRecord::default();
            Arc::make_mut(&mut graph.nodes).insert(
                "tool".into(),
                ExecutableGraphNode::Tool(ToolNode {
                    output: "observation".into(),
                    commands: vec!["pwd".into()],
                    tool_call_ids: Vec::new(),
                    dispositions: Vec::new(),
                    execution_semantics: Default::default(),
                    timeout_ns: None,
                }),
            );
            let error = backend
                .execute_trace(
                    GraphTraceProgram::static_graph(GraphTracePlan {
                        graph,
                        trace: TraceRecord {
                            id: "tool-trace".into(),
                            graph_ref: None,
                            initial_state: BTreeMap::new(),
                        },
                        arrival_offset_ns: None,
                    }),
                    None,
                )
                .await
                .unwrap_err();
            assert!(matches!(
                error,
                TraceError::UnsupportedNode { ref node_id, kind: "tool" } if node_id == "tool"
            ));
        }));
    }

    #[test]
    fn flat_arm_selected_for_single_node_and_force_full_uses_executor() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(tokio::task::LocalSet::new().run_until(async {
            let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
            let sink: Rc<dyn GraphSink<OpenAiChatMessage>> = Rc::new(EchoSink);

            // Default policy admits immediately; a 1-node no-input plan completes
            // through the flat arm without building a TraceExecutor.
            let flat = Rc::new(LocalGraphTraceExecutionBackend::new(
                clock.clone(),
                Rc::new(EmptyMaterializer),
                sink.clone(),
            ));
            flat.execute_trace(blocked_plan("flat"), None)
                .await
                .unwrap();
            assert!(
                !flat.executor_built.get(),
                "single-node plan takes the flat arm"
            );

            let full = Rc::new(
                LocalGraphTraceExecutionBackend::new(clock, Rc::new(EmptyMaterializer), sink)
                    .with_force_full(true),
            );
            full.execute_trace(blocked_plan("full"), None)
                .await
                .unwrap();
            assert!(
                full.executor_built.get(),
                "force_full routes to the executor"
            );
        }));
    }

    fn observe_min_start_dispatch(
        delay_on_node: bool,
        delay_us: f64,
        force_full: bool,
    ) -> (bool, Vec<(String, i64)>) {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let clock_trait: Rc<dyn Clock> = clock.clone();
        let calls = Rc::new(RefCell::new(Vec::new()));
        let sink: Rc<dyn GraphSink<OpenAiChatMessage>> = Rc::new(DispatchTimeSink {
            clock: clock_trait.clone(),
            calls: calls.clone(),
        });
        let backend =
            LocalGraphTraceExecutionBackend::new(clock_trait, Rc::new(EmptyMaterializer), sink)
                .with_force_full(force_full);
        let mut plan = blocked_plan("min-start").profiling;
        if delay_on_node {
            Arc::make_mut(&mut plan.graph.nodes)
                .get_mut("blocked")
                .expect("blocked_plan declares its node")
                .as_llm_mut()
                .expect("blocked_plan's node is an LLM node")
                .min_start_delay_us = Some(delay_us);
        } else {
            plan.graph
                .edges
                .iter_mut()
                .find(|edge| edge.source == START_NODE_ID)
                .expect("blocked_plan declares its START edge")
                .min_start_delay_us = Some(delay_us);
        }
        aiperf_core::clock::drive_sim_body(clock, async {
            backend
                .execute_static_trace(plan, Phase::Profiling, TraceSubphase::Profiling, None)
                .await
                .unwrap();
        });
        let calls = std::mem::take(&mut *calls.borrow_mut());
        (backend.executor_built.get(), calls)
    }

    #[test]
    fn default_and_forced_general_paths_preserve_positive_min_start_delays() {
        for (delay_name, delay_on_node) in [("node", true), ("START edge", false)] {
            let (default_used_general, default_calls) =
                observe_min_start_dispatch(delay_on_node, 250_000.0, false);
            let (forced_used_general, forced_calls) =
                observe_min_start_dispatch(delay_on_node, 250_000.0, true);
            assert!(
                default_used_general,
                "{delay_name} positive delay must route the default arm through the firing gate"
            );
            assert!(forced_used_general);
            assert_eq!(
                default_calls,
                vec![("blocked".to_owned(), 250_000_000)],
                "{delay_name} positive delay must dispatch at 250 ms on the default arm"
            );
            assert_eq!(
                default_calls, forced_calls,
                "{delay_name} positive delay must have identical default and forced-general timing"
            );
        }
    }

    #[test]
    fn zero_min_start_delays_preserve_flat_dispatch_and_general_timing() {
        for (delay_name, delay_on_node) in [("node", true), ("START edge", false)] {
            let (default_used_general, default_calls) =
                observe_min_start_dispatch(delay_on_node, 0.0, false);
            let (forced_used_general, forced_calls) =
                observe_min_start_dispatch(delay_on_node, 0.0, true);
            assert!(
                !default_used_general,
                "{delay_name} zero delay must preserve the flat fast path"
            );
            assert!(forced_used_general);
            assert_eq!(
                default_calls,
                vec![("blocked".to_owned(), 0)],
                "{delay_name} zero delay must dispatch immediately on the flat arm"
            );
            assert_eq!(
                default_calls, forced_calls,
                "{delay_name} zero delay must have identical flat and forced-general timing"
            );
        }
    }

    #[test]
    fn known_current_turn_scope_uses_general_executor_and_preserves_carrier() {
        use crate::graph::materialize::{
            CurrentTurnMessages, MaterializedGraphRequest, SegmentItemsMaterializer,
        };
        use crate::graph::sink::{GraphDispatchContext, GraphDispatchOptions};
        use aiperf_core::segment_store::LayeredSegmentBuilder;
        use aiperf_core::segment_store::program::{ProgramBuilder, PromptItem};
        use aiperf_core::segment_store::segment::SegmentStore;
        use bytes::Bytes;

        struct CurrentScopeSink(Rc<RefCell<Vec<CurrentTurnMessages>>>);

        #[async_trait(?Send)]
        impl GraphSink<OpenAiChatMessage> for CurrentScopeSink {
            async fn dispatch(
                &self,
                _: &str,
                _: crate::graph::materialize::GraphPrompt,
                _: Option<usize>,
                _: &dyn Fn(),
            ) -> anyhow::Result<GraphReply<OpenAiChatMessage>> {
                anyhow::bail!("current scope requires typed request dispatch")
            }

            async fn dispatch_request_with_context(
                &self,
                _: &str,
                request: MaterializedGraphRequest,
                _: &GraphDispatchContext,
                _: GraphDispatchOptions,
                _: &dyn Fn(),
            ) -> anyhow::Result<GraphReply<OpenAiChatMessage>> {
                let current = request
                    .current_turn_messages
                    .ok_or_else(|| anyhow::anyhow!("typed dispatch lost known current scope"))?;
                self.0.borrow_mut().push(current);
                Ok(GraphReply::from_text("ok".into()))
            }
        }

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(tokio::task::LocalSet::new().run_until(async {
            let expected =
                Bytes::from_static(br#"{ "role" : "user", "content" : "held current" }"#);
            let mut store = LayeredSegmentBuilder::new();
            let source = store
                .intern_raw(Bytes::from(
                    [b"[".as_slice(), expected.as_ref(), b"]"].concat(),
                ))
                .unwrap();
            let handles =
                aiperf_core::model::graph::segment::compile_message_array(&mut store, source)
                    .unwrap();
            let mut programs = ProgramBuilder::new();
            let program = programs
                .node(
                    None,
                    &[PromptItem::Seg(store.view(handles[0]).unwrap())],
                    0,
                    0,
                    &store,
                )
                .unwrap();
            let programs = programs.finish();
            let store = Arc::new(store.freeze().unwrap());
            for current in [Vec::new(), handles] {
                let mut plan = blocked_plan("known-current").profiling;
                plan.graph.programs = programs.clone();
                let node = Arc::make_mut(&mut plan.graph.nodes)
                    .get_mut("blocked")
                    .unwrap()
                    .as_llm_mut()
                    .unwrap();
                node.program = program;
                node.current_turn_messages = Some(current.clone());
                aiperf_core::model::graph::validate::validate_current_turn_messages(
                    node,
                    &plan.graph.programs,
                    store.as_ref(),
                )
                .unwrap();
                assert!(!crate::graph::flat::is_flat_graph(&plan.graph));
                let received = Rc::new(RefCell::new(Vec::new()));
                let backend = LocalGraphTraceExecutionBackend::new(
                    Rc::new(aiperf_core::clock::SimClock::new()),
                    Rc::new(SegmentItemsMaterializer::new(store.clone())),
                    Rc::new(CurrentScopeSink(received.clone())),
                );
                backend
                    .execute_static_trace(plan, Phase::Profiling, TraceSubphase::Profiling, None)
                    .await
                    .unwrap();
                assert!(backend.executor_built.get());
                let received = received.borrow();
                assert_eq!(received.len(), 1);
                if current.is_empty() {
                    assert!(received[0].wires().is_empty());
                } else {
                    assert_eq!(received[0].wires(), std::slice::from_ref(&expected));
                }
            }
        }));
    }

    #[test]
    fn flat_arm_latches_cancellation() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(tokio::task::LocalSet::new().run_until(async {
            let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
            let sink: Rc<dyn GraphSink<OpenAiChatMessage>> = Rc::new(EchoSink);
            // 0 prefill slots block admission; the only exit is the flat abort latch.
            let backend = Rc::new(
                LocalGraphTraceExecutionBackend::new(clock, Rc::new(EmptyMaterializer), sink)
                    .with_node_policy(Rc::new(PrefillSlotNodePolicy::new(Rc::new(SlotPool::new(
                        0,
                    ))))),
            );
            let executing = backend.clone();
            let task = tokio::task::spawn_local(async move {
                executing
                    .execute_trace(blocked_plan("flat-cancel"), None)
                    .await
            });
            tokio::task::yield_now().await;
            backend.cancel_inflight().unwrap();
            let error = task.await.unwrap().unwrap_err();
            assert!(
                matches!(error, TraceError::Cancelled(_)),
                "flat arm reports Cancelled like the executor arm"
            );
            assert!(
                !backend.executor_built.get(),
                "cancellation stayed on the flat arm"
            );
        }));
    }
}
