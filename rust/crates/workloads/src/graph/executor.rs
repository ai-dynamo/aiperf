// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Async-dataflow per-trace executor, wired to the extensible [`GraphSink`] +
//! [`PromptMaterializer`] traits.
//!
//! A node fires when its input channels are ready; its prompt is materialized
//! from the segment store + upstream channel content, dispatched through the
//! sink (HTTP → Dynamo/mocker), and the reply is written back onto its output
//! channel so successors splice it. The firing gate honors every edge-delay kind
//! (completion, start-anchored, first-token, min-start) plus the node-level
//! min-start delay and the compress/ignore overrides.

use aiperf_core::model::graph::input::{
    ARRIVAL_OFFSET_US_METADATA, RECORDED_START_WALL_US_METADATA,
};
use aiperf_core::segment_store::program::ProgramArena;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::rc::Rc;
use std::sync::Arc;

use bytes::Bytes;
use serde_json::Value;

use crate::graph::channel_store::VersionedChannelStore;
use crate::graph::channels::producers_per_channel;
use crate::graph::context::{NodeExecutionResult, ParkGuard, ParkedOn, TraceContext};
use crate::graph::errors::TraceError;
use crate::graph::execution::TraceCompletion;
use crate::graph::materialize::PromptMaterializer;
use crate::graph::policy::{
    GraphPolicyError, NodeDispatchInfo, NodeDispatchPolicy, NodeFailure, NodeFailureDisposition,
    NodeFailureKind, NodeFailurePolicy, NoopNodeDispatchPolicy, ResilientNodeFailurePolicy,
};
use crate::graph::reducers::ChanVal;
use crate::graph::scheduler::Scheduler;
use crate::graph::sink::{
    GraphDispatchContext, GraphDispatchOptions, GraphReply, GraphReplyStatus, GraphSink,
    TraceInstanceId, TraceSubphase,
};
use crate::graph::static_readiness::{
    ReadinessFacts, Unmet, channel_requirement_met, unmet_in_edge_events, unmet_requirements,
};
use aiperf_core::clock::driver::Handle;
use aiperf_core::model::exchange::wire::WireMessage;
use aiperf_core::model::graph::model::{
    ChannelRequirement, ChannelSpec, ChannelType, ExecutableGraphNode, GraphRecord, LlmNode,
    NoRequestNode, PLANNED_ABORT_AFTER_MS_METADATA_KEY, START_NODE_ID, StaticEdge, ThinkTimeSpec,
    TraceRecord,
};
use aiperf_core::model::metrics::Phase;
use aiperf_core::rng::{PythonRandomGenerator, RandomGenerator, RngRoot};

/// Sample one orchestrator think time through the oracle's externally fixed
/// `dag_think:{instance}:{round}` SHA-256/NumPy stream.
fn sample_dag_think_time_ms(
    root: RngRoot,
    instance_key: &str,
    round_index: usize,
    spec: ThinkTimeSpec,
) -> f64 {
    let median_ms = spec.median_ms;
    let Some(sigma) = spec.sigma.filter(|_| median_ms > 0.0) else {
        return median_ms;
    };
    let stream_id = format!(
        "{}:{instance_key}:{round_index}",
        aiperf_core::rng::namespace::DAG_THINK
    );
    let mut stream = root.derive_generator::<PythonRandomGenerator>(&stream_id);
    let mut draw = median_ms * stream.normal(0.0, sigma).min(700.0).exp();
    if !draw.is_finite() {
        draw = median_ms;
    }
    if let Some(min_ms) = spec.min_ms {
        draw = draw.max(min_ms);
    }
    if let Some(max_ms) = spec.max_ms {
        draw = draw.min(max_ms);
    }
    draw
}

/// Python uses the deterministic sampling ordinal when one exists, otherwise
/// the complete correlation id.
fn dag_think_instance_key(trace_id: &str) -> &str {
    trace_id
        .rsplit_once("::instance-")
        .filter(|(_, ordinal)| {
            !ordinal.is_empty() && ordinal.bytes().all(|byte| byte.is_ascii_digit())
        })
        .map_or(trace_id, |(_, ordinal)| ordinal)
}

/// The planned client-abort deadline of one node, in nanoseconds, when the
/// node carries
/// [`PLANNED_ABORT_AFTER_MS_METADATA_KEY`](aiperf_core::model::graph::model::PLANNED_ABORT_AFTER_MS_METADATA_KEY).
fn planned_abort_deadline_ns(node: &LlmNode) -> Option<i64> {
    let ms = node
        .metadata
        .get(PLANNED_ABORT_AFTER_MS_METADATA_KEY)?
        .as_u64()?;
    i64::try_from(ms)
        .ok()
        .map(|ms| ms.saturating_mul(1_000_000))
}

/// Whether `node`'s planned client abort is the deadline `options` dispatches
/// under, so a `Cancelled` reply is the expected plan outcome rather than a
/// failure.
///
/// The dispatch keeps the earlier of the planned deadline and any competing
/// deadline (a phase request-cancellation policy or a stop condition). A
/// cancellation under a competing deadline belongs to that other source and is
/// a failure. `false` for a node with no planned abort.
pub fn planned_abort_won(node: &LlmNode, options: &GraphDispatchOptions) -> bool {
    planned_abort_deadline_ns(node)
        .is_some_and(|deadline_ns| options.cancel_after_ns == Some(deadline_ns))
}

/// The post-run channel snapshot for one trace.
#[derive(Debug, Clone)]
pub struct TraceResult {
    pub trace_id: String,
    pub channels: BTreeMap<String, ChanVal>,
    pub completion: TraceCompletion,
}

/// Which recorded fixed-schedule timeline drives a trace, and where its
/// per-node [`ARRIVAL_OFFSET_US_METADATA`] floors are anchored.
///
/// One phase computes this once and hands the same value to its workload
/// ([`crate::graph::workload::GraphWorkload::with_recorded_schedule`]) and to
/// its executors ([`ExecutorFlags::recorded_schedule`]), so the projection the
/// workload stamps and the floor the executor reads cannot disagree.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RecordedSchedule {
    /// No recorded fixed schedule: every edge keeps its authored timing.
    #[default]
    Off,
    /// Offsets are relative to the trace's own origin (`weka_trace`,
    /// `tracelab`): with [`ExecutorFlags::absolute_start_offsets`] the floor is
    /// the executor's anchor, captured on its first `build_context`, plus the
    /// offset; otherwise the node's firable instant plus the offset.
    TraceOrigin,
    /// Offsets are relative to the phase's schedule zero (a timestamped
    /// `dag_jsonl`): the workload projects each one onto the phase clock as
    /// [`RECORDED_START_WALL_US_METADATA`] before the trace waits for arrival or
    /// admission, and the executor floors the node at that instant. A timed
    /// node reaching the executor without the projection is refused.
    PhaseOrigin,
}

impl RecordedSchedule {
    /// Whether a recorded fixed schedule drives the trace: a recorded
    /// end-to-start gap is then a dependency, not a stopwatch.
    #[must_use]
    pub fn is_fixed_schedule(self) -> bool {
        self != Self::Off
    }
}

/// Edge-timing overrides for a [`TraceExecutor`]. Defaults are all `false` (the
/// live/replay path honors every edge delay against the loop clock).
#[derive(Debug, Clone, Copy, Default)]
pub struct ExecutorFlags {
    /// Collapse all edge delays to zero (fire successors as soon as ready).
    pub compress_edge_delays: bool,
    /// Ignore edge delays entirely (same firing effect as `compress`).
    pub ignore_edge_delays: bool,
    /// Anchor node `min_start` offsets (and [`RecordedSchedule::TraceOrigin`]
    /// floors) to an absolute wall origin captured on the first
    /// `build_context`, rather than to each node's firable instant.
    pub absolute_start_offsets: bool,
    /// The recorded fixed schedule driving this trace, if any: every node's
    /// recorded start is a floor, and a recorded end-to-start gap on an edge is
    /// a dependency, not a stopwatch. A join therefore releases at
    /// `max(children done, absolute recorded target)`.
    pub recorded_schedule: RecordedSchedule,
    /// Runtime whole-tree idle cap; active only in profiling, never warmup.
    pub trace_idle_gap_cap_ms: Option<f64>,
    /// Fail the trace with [`TraceError::Stalled`] when every live node is
    /// parked on an input channel or in-edge event that no other node can still
    /// produce. Only valid for a trace whose whole graph is present: a streaming
    /// window can still add the node or edge that releases a parked node, so the
    /// streaming dispatcher leaves this off.
    pub detect_stall: bool,
}

/// What a node needs to re-evaluate its firing gate just before it commits to a
/// dispatch: when its fire path started (the origin of a `START` edge's
/// `min_start_delay_us`), when it became firable (the origin of every other
/// edge's `min_start_delay_us`) and the adjacency epoch its first in-edge scan
/// was valid for.
#[derive(Clone, Copy, Debug, Default)]
struct DispatchGate {
    scheduled_wall_us: f64,
    firable_wall_us: f64,
    epoch: u64,
}

// Test-only tally of the single requirement checks the cutoff fixpoint makes, so a
// regression to quadratic scan work (a woken reader rescanned in full, or one node
// joining LIVE per full sweep along a long chain) is observable without timing. Thread-local so parallel tests do not interfere.
// Plain comments rather than `///`: the workspace denies `unused_doc_comments` on
// macro invocations.
#[cfg(test)]
thread_local! {
    static FIXPOINT_CHECKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// What this trace's context says has happened: the facts the shared readiness
/// predicate reads for the executor's waits, its stall check and its cutoff
/// criterion.
struct RuntimeFacts<'a> {
    ctx: &'a TraceContext,
}

impl ReadinessFacts for RuntimeFacts<'_> {
    fn channel_writes(&self, channel: &str) -> usize {
        self.ctx.store.arrival_count(channel)
    }

    fn has_dispatched(&self, node_id: &str) -> bool {
        self.ctx
            .node_dispatch_wall_us
            .borrow()
            .contains_key(node_id)
            || self.has_completed(node_id)
    }

    fn has_first_token(&self, node_id: &str) -> bool {
        self.ctx
            .node_first_token_wall_us
            .borrow()
            .contains_key(node_id)
            || self.has_completed(node_id)
    }

    fn has_completed(&self, node_id: &str) -> bool {
        self.ctx.node_finish_wall_us.borrow().contains_key(node_id)
            || self.ctx.completed_node_ids.borrow().contains(node_id)
    }
}

/// The nodes assumed to complete in the cutoff criterion's hypothetical, and the
/// writes they would add to each channel.
#[derive(Default)]
struct LiveSet {
    ids: BTreeSet<String>,
    writes: BTreeMap<String, usize>,
}

impl LiveSet {
    /// Assume `id` can complete; its output gains one write unless it already
    /// completed (its write has arrived).
    fn add(&mut self, id: &str, output: &str, runtime: &RuntimeFacts<'_>) {
        if self.ids.insert(id.to_string()) && !runtime.has_completed(id) {
            *self.writes.entry(output.to_string()).or_default() += 1;
        }
    }
}

/// Runtime facts plus the assumption that every node in `live` completes.
struct AssumedFacts<'a> {
    runtime: &'a RuntimeFacts<'a>,
    live: &'a LiveSet,
}

impl ReadinessFacts for AssumedFacts<'_> {
    fn channel_writes(&self, channel: &str) -> usize {
        self.runtime.channel_writes(channel) + self.live.writes.get(channel).copied().unwrap_or(0)
    }

    fn has_dispatched(&self, node_id: &str) -> bool {
        self.live.ids.contains(node_id) || self.runtime.has_dispatched(node_id)
    }

    fn has_first_token(&self, node_id: &str) -> bool {
        self.live.ids.contains(node_id) || self.runtime.has_first_token(node_id)
    }

    fn has_completed(&self, node_id: &str) -> bool {
        self.live.ids.contains(node_id) || self.runtime.has_completed(node_id)
    }
}

/// Live-node accounting for one scheduled node future, retired on drop.
///
/// Dropping runs on normal return, on a panic unwinding through the future and
/// when the task is cancelled. A dropped node cannot produce another event, so the
/// nodes still parked may now be a stall; and a panic is surfaced as a named
/// trace failure instead of leaving the parked readers to wait for a producer
/// that is gone (the runtime would otherwise swallow the task's panic).
struct LiveNode<M: WireMessage> {
    executor: Rc<TraceExecutor<M>>,
    ctx: Rc<TraceContext>,
    node_id: String,
}

impl<M: WireMessage> Drop for LiveNode<M> {
    fn drop(&mut self) {
        // Runs while a panic unwinds, so nothing here may itself panic (a second
        // panic would abort the process): the abort and the stall check only
        // take short-lived `RefCell` borrows, and the frames that could still
        // hold one of those borrows are inner to this guard and already dropped.
        if std::thread::panicking() {
            self.ctx.set_abort(TraceError::Other(format!(
                "graph node {:?} panicked; the trace cannot make further progress",
                self.node_id
            )));
        }
        self.ctx.node_returned(&self.node_id);
        self.executor.check_stall(&self.ctx);
    }
}

/// Async-dataflow trace executor for a single resolved graph, generic over the
/// dialect message `M`.
pub struct TraceExecutor<M: WireMessage> {
    graph: RefCell<Rc<GraphRecord>>,
    /// `Rc`-shared handle to each node. `fire` clones the `Rc` (a pointer bump)
    /// instead of deep-cloning the whole `LlmNode` (its `items`/`inputs`
    /// vectors and channel strings) on every firing. Behind a `RefCell` so a
    /// long-lived executor can admit new nodes from a later streaming window
    /// through [`Self::extend_window`] without needing `&mut self` (the
    /// executor is shared as `Rc<Self>` and driven from spawned tasks).
    node_index: RefCell<BTreeMap<String, Rc<ExecutableGraphNode>>>,
    /// Behind a `RefCell` for the same reason: [`Scheduler::extend`] takes
    /// `&mut Scheduler`, and only this executor ever holds a handle to it.
    scheduler: RefCell<Scheduler>,
    /// Channel specs and declared-producer counts. Behind a `RefCell` so a
    /// later window's new channels can be folded in alongside the matching
    /// per-trace [`VersionedChannelStore::add_channels`] call.
    channel_specs: RefCell<BTreeMap<String, ChannelSpec>>,
    producers: RefCell<BTreeMap<String, i64>>,
    materializer: Rc<dyn PromptMaterializer>,
    sink: Rc<dyn GraphSink<M>>,
    node_policy: Rc<dyn NodeDispatchPolicy>,
    failure_policy: Rc<dyn NodeFailurePolicy>,
    handle: Handle,
    compress_edge_delays: bool,
    ignore_edge_delays: bool,
    absolute_start_offsets: bool,
    recorded_schedule: RecordedSchedule,
    detect_stall: bool,
    dispatch_phase: Phase,
    trace_subphase: TraceSubphase,
    /// Original run root for the oracle's order-independent think-time streams.
    dag_think_rng_root: Cell<RngRoot>,
    anchor_wall_us: Cell<Option<f64>>,
    root_idle: RefCell<Option<Rc<RootIdleWatchdog>>>,
}

/// One tree's actual request activity and pending replay deadlines. Waiters drive
/// the watchdog directly so control timers cannot prolong trace drain.
struct RootIdleWatchdog {
    cap_ns: Option<i64>,
    phase_timers: RefCell<Option<Rc<crate::timing::replay_idle::PhaseReplayTimers>>>,
    in_flight: Cell<usize>,
    idle_since_ns: Cell<Option<i64>>,
    expired: Cell<bool>,
    next_id: Cell<u64>,
    pending: RefCell<BTreeMap<u64, Rc<Cell<i64>>>>,
    changed: tokio::sync::Notify,
}

impl RootIdleWatchdog {
    fn new(cap_ms: Option<f64>) -> Rc<Self> {
        Rc::new(Self {
            cap_ns: cap_ms.map(|cap| (cap * 1_000_000.0) as i64),
            phase_timers: RefCell::new(None),
            in_flight: Cell::new(0),
            idle_since_ns: Cell::new(None),
            expired: Cell::new(false),
            next_id: Cell::new(0),
            pending: RefCell::new(BTreeMap::new()),
            changed: tokio::sync::Notify::new(),
        })
    }

    fn begin(self: &Rc<Self>, handle: &Handle) -> RootRequestActivity {
        self.in_flight.set(self.in_flight.get() + 1);
        self.idle_since_ns.set(None);
        self.expired.set(false);
        self.changed.notify_waiters();
        RootRequestActivity {
            group: self.clone(),
            handle: handle.clone(),
        }
    }

    fn fire_if_due(&self, now_ns: i64) {
        let Some(cap_ns) = self.cap_ns else {
            return;
        };
        if self.in_flight.get() != 0 || self.expired.get() {
            return;
        }
        let since = self.idle_since_ns.get().unwrap_or(now_ns);
        self.idle_since_ns.set(Some(since));
        if now_ns < since.saturating_add(cap_ns) {
            return;
        }
        self.expired.set(true);
        let mut pending = self.pending.borrow_mut();
        let shift = pending
            .values()
            .map(|target| target.get())
            .min()
            .unwrap_or(now_ns)
            .saturating_sub(now_ns)
            .max(0);
        for target in pending.values_mut() {
            target.set(target.get().saturating_sub(shift).max(now_ns));
        }
        drop(pending);
        self.changed.notify_waiters();
    }

    async fn wait(self: &Rc<Self>, handle: &Handle, target_ns: i64) {
        let id = self.next_id.get();
        self.next_id.set(id.wrapping_add(1));
        let timers = self.phase_timers.borrow().clone();
        let phase_registration = timers
            .as_ref()
            .map(|timers| timers.register(target_ns, handle.now_ns()));
        let target = phase_registration
            .as_ref()
            .map(|entry| entry.target.clone())
            .unwrap_or_else(|| Rc::new(Cell::new(target_ns)));
        if self.expired.get() {
            target.set(handle.now_ns());
        }
        self.pending.borrow_mut().insert(id, target.clone());
        if let Some(timers) = &timers {
            timers.publish();
        }
        let _registration = RootPendingWait {
            group: self.clone(),
            id,
        };
        loop {
            let changed = self.changed.notified();
            let phase_changed = match &timers {
                Some(timers) => timers.phase().notification(),
                None => self.changed.notified(),
            };
            tokio::pin!(changed, phase_changed);
            changed.as_mut().enable();
            phase_changed.as_mut().enable();
            let now = handle.now_ns();
            if let Some(timers) = &timers {
                timers.phase().fire_if_due(now);
                timers.synchronize(now);
            }
            self.fire_if_due(now);
            if let Some(timers) = &timers {
                timers.publish();
            }
            if target.get() <= now {
                return;
            }
            let mut wake = target.get();
            if self.in_flight.get() == 0
                && !self.expired.get()
                && let Some(cap_ns) = self.cap_ns
            {
                wake = wake.min(
                    self.idle_since_ns
                        .get()
                        .unwrap_or(now)
                        .saturating_add(cap_ns),
                );
            }
            if let Some(deadline) = timers
                .as_ref()
                .and_then(|timers| timers.phase().deadline_ns())
            {
                wake = wake.min(deadline);
            }
            let sleep = handle.sleep_until(wake);
            tokio::pin!(sleep);
            tokio::select! {
                () = &mut sleep => {},
                () = &mut changed => {},
                () = &mut phase_changed => {},
            }
        }
    }
}

struct RootPendingWait {
    group: Rc<RootIdleWatchdog>,
    id: u64,
}

impl Drop for RootPendingWait {
    fn drop(&mut self) {
        self.group.pending.borrow_mut().remove(&self.id);
    }
}

struct RootRequestActivity {
    group: Rc<RootIdleWatchdog>,
    handle: Handle,
}

impl Drop for RootRequestActivity {
    fn drop(&mut self) {
        let remaining = self.group.in_flight.get().saturating_sub(1);
        self.group.in_flight.set(remaining);
        if remaining == 0 {
            self.group.idle_since_ns.set(Some(self.handle.now_ns()));
        }
        self.group.changed.notify_waiters();
    }
}

impl<M: WireMessage> TraceExecutor<M> {
    pub fn new(
        graph: Rc<GraphRecord>,
        materializer: Rc<dyn PromptMaterializer>,
        sink: Rc<dyn GraphSink<M>>,
        handle: Handle,
        flags: ExecutorFlags,
    ) -> Result<Rc<Self>, TraceError> {
        Self::new_with_policies(
            graph,
            materializer,
            sink,
            Rc::new(NoopNodeDispatchPolicy),
            Rc::new(ResilientNodeFailurePolicy),
            handle,
            flags,
        )
    }

    /// Construct with injected node admission/timing and failure semantics.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_policies(
        graph: Rc<GraphRecord>,
        materializer: Rc<dyn PromptMaterializer>,
        sink: Rc<dyn GraphSink<M>>,
        node_policy: Rc<dyn NodeDispatchPolicy>,
        failure_policy: Rc<dyn NodeFailurePolicy>,
        handle: Handle,
        flags: ExecutorFlags,
    ) -> Result<Rc<Self>, TraceError> {
        Self::new_with_policies_and_dispatch_context(
            graph,
            materializer,
            sink,
            node_policy,
            failure_policy,
            handle,
            flags,
            Phase::Profiling,
            TraceSubphase::Profiling,
        )
    }

    /// Construct with explicit request metric partition and trace subphase.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_policies_and_dispatch_context(
        graph: Rc<GraphRecord>,
        materializer: Rc<dyn PromptMaterializer>,
        sink: Rc<dyn GraphSink<M>>,
        node_policy: Rc<dyn NodeDispatchPolicy>,
        failure_policy: Rc<dyn NodeFailurePolicy>,
        handle: Handle,
        flags: ExecutorFlags,
        dispatch_phase: Phase,
        trace_subphase: TraceSubphase,
    ) -> Result<Rc<Self>, TraceError> {
        aiperf_core::model::graph::validate::validate_output_retention(&graph)
            .map_err(|error| TraceError::Other(error.to_string()))?;
        refuse_unprojected_recorded_starts(&graph.nodes, flags.recorded_schedule)?;
        let scheduler = Scheduler::new(&graph).map_err(|e| TraceError::Other(e.to_string()))?;
        materializer.prepare_graph(&graph);
        let producers = producers_per_channel(&graph);
        let channel_specs = Arc::unwrap_or_clone(graph.state.clone());
        let node_index = graph
            .nodes
            .iter()
            .map(|(id, node)| (id.clone(), Rc::new(node.clone())))
            .collect();
        Ok(Rc::new(TraceExecutor {
            graph: RefCell::new(graph),
            node_index: RefCell::new(node_index),
            scheduler: RefCell::new(scheduler),
            channel_specs: RefCell::new(channel_specs),
            producers: RefCell::new(producers),
            materializer,
            sink,
            node_policy,
            failure_policy,
            handle,
            compress_edge_delays: flags.compress_edge_delays,
            ignore_edge_delays: flags.ignore_edge_delays,
            absolute_start_offsets: flags.absolute_start_offsets,
            recorded_schedule: flags.recorded_schedule,
            detect_stall: flags.detect_stall,
            dispatch_phase,
            trace_subphase,
            dag_think_rng_root: Cell::new(RngRoot::new(None)),
            anchor_wall_us: Cell::new(None),
            root_idle: RefCell::new(
                flags
                    .trace_idle_gap_cap_ms
                    .filter(|cap| cap.is_finite() && *cap >= 0.0)
                    .filter(|_| {
                        dispatch_phase == Phase::Profiling
                            && trace_subphase == TraceSubphase::Profiling
                    })
                    .map(|cap| RootIdleWatchdog::new(Some(cap))),
            ),
        }))
    }

    /// Check placement-only readiness using the scheduler and producer counts
    /// already built by the constructor. Streaming constructors do not call it.
    pub(crate) fn refuse_unrunnable_static_graph(&self) -> Result<(), TraceError> {
        crate::graph::execution::refuse_unrunnable_graph(
            &self.graph.borrow(),
            &self.scheduler.borrow(),
            &self.producers.borrow(),
        )
    }

    /// Bind the original run root without replacing seedless roots with zero.
    pub fn set_dag_think_rng_root(&self, root: RngRoot) {
        self.dag_think_rng_root.set(root);
    }

    /// Bind this executor's waits to the phase's worker-local replay timer registry.
    pub fn set_phase_replay_timers(
        &self,
        timers: Rc<crate::timing::replay_idle::PhaseReplayTimers>,
    ) {
        let mut root = self.root_idle.borrow_mut();
        let group = root.get_or_insert_with(|| RootIdleWatchdog::new(None));
        *group.phase_timers.borrow_mut() = Some(timers);
    }

    pub fn build_context(
        self: &Rc<Self>,
        trace: TraceRecord,
    ) -> Result<Rc<TraceContext>, TraceError> {
        if self.absolute_start_offsets && self.anchor_wall_us.get().is_none() {
            self.anchor_wall_us.set(Some(self.loop_wall_us()));
        }
        let store = Rc::new(VersionedChannelStore::new(
            &trace.initial_state,
            &self.channel_specs.borrow(),
            &self.producers.borrow(),
        )?);
        let context = TraceContext::new(trace, store);
        if self.detect_stall {
            // The cutoff criterion needs the parked set as it stands when
            // truncation latches, before any waiter is woken.
            let executor = self.clone();
            context.set_truncation_observer(Rc::new(move |ctx: &TraceContext| {
                executor.record_stalled_at_cutoff(ctx);
            }));
        }
        Ok(context)
    }

    pub fn schedule_entries(self: &Rc<Self>, ctx: &Rc<TraceContext>) {
        let scheduler = self.scheduler.borrow();
        for entry_id in scheduler.entry_nodes() {
            self.clone().schedule(entry_id, ctx);
        }
    }

    /// Fold a later streaming window's nodes/edges/channels into this
    /// already-running executor and its trace context.
    ///
    /// Safe to call after some of `ctx`'s nodes have already fired:
    /// [`Scheduler`]'s firing gates read the timestamps recorded on
    /// `ctx` (`node_finish_wall_us` / `node_dispatch_wall_us` /
    /// `node_first_token_wall_us`), never wall-clock "now", so a successor's
    /// gate computed from an edge that arrives after its predecessor already
    /// completed is exactly as correct as one computed in the predecessor's
    /// own window. This method performs the "catch-up" scheduling a
    /// lazily-arriving edge needs: without it, a new edge from an
    /// already-completed predecessor would never schedule its (possibly also
    /// new) target, because `Self::schedule_terminal_successors` only runs
    /// once, at the moment the predecessor actually finished.
    ///
    /// A node id that reappears across windows is rejected: a trace program
    /// must never emit the same node twice. A START edge anchored on a dispatch
    /// or first-token event is rejected by [`Scheduler::extend`] and surfaces
    /// here unchanged. Anchored fan-in across windows — mixed anchor kinds, or
    /// several dispatch-anchored in-edges on one target — is admitted: a target
    /// that has not released parks on every in-edge event, re-reading its
    /// adjacency each round, so a late edge still gates it. An edge into a
    /// target that already dispatched or completed is rejected by name,
    /// because its firing decision is already made.
    ///
    /// Retention admission checks cover new nodes and their referenced prior
    /// channels. An already admitted node referring to a channel first declared
    /// by this window is not rescanned: any marked-value access fails closed at
    /// capture time. Recorded lowering never emits such payload consumers.
    #[allow(clippy::too_many_arguments)]
    pub fn extend_window(
        self: &Rc<Self>,
        ctx: &Rc<TraceContext>,
        new_nodes: BTreeMap<String, ExecutableGraphNode>,
        new_edges: Vec<StaticEdge>,
        new_channel_specs: BTreeMap<String, ChannelSpec>,
        new_producers: BTreeMap<String, i64>,
        programs: Arc<ProgramArena>,
        program_channels: Arc<Vec<String>>,
    ) -> Result<(), TraceError> {
        // Deliberately fail closed: the workload projects phase-relative floors
        // only for the plan it admits (`plan.profiling`/`plan.warmup`), never
        // for a later window. No production path reaches this with
        // `PhaseOrigin` — the streaming window dispatcher builds its executors
        // with `ExecutorFlags::default()` (`Off`), and a `dag_jsonl` fixed
        // schedule refuses concurrent lowering windows at admission — so a
        // staged node arriving here unprojected is a wiring defect, and the
        // trace fails rather than replaying that node without its floor.
        refuse_unprojected_recorded_starts(&new_nodes, self.recorded_schedule)?;
        {
            let node_index = self.node_index.borrow();
            if let Some(dup) = new_nodes.keys().find(|id| node_index.contains_key(*id)) {
                return Err(TraceError::Other(format!(
                    "streaming window redeclared node {dup:?}, already admitted by an earlier window"
                )));
            }
        }

        let prompt_graph = Rc::new(GraphRecord {
            programs,
            program_channels,
            ..GraphRecord::default()
        });
        // Validate this window's declarations and referenced prior channels,
        // without cloning the growing trace-wide catalog on every admission.
        let mut referenced_specs = new_channel_specs.clone();
        {
            let previous_specs = self.channel_specs.borrow();
            for (channel, spec) in &new_channel_specs {
                if previous_specs
                    .get(channel)
                    .is_some_and(|previous| previous != spec)
                {
                    return Err(TraceError::Other(format!(
                        "streaming window changes channel declaration {channel:?}"
                    )));
                }
            }
            for node in new_nodes.values().filter_map(ExecutableGraphNode::as_llm) {
                for channel in node
                    .splice_channels(&prompt_graph)
                    .map_err(|error| TraceError::Other(error.to_string()))?
                {
                    if let Some(spec) = previous_specs.get(channel) {
                        referenced_specs
                            .entry(channel.to_owned())
                            .or_insert_with(|| spec.clone());
                    }
                }
            }
        }
        let retention_graph = GraphRecord {
            state: referenced_specs.into(),
            nodes: Arc::new(new_nodes),
            programs: prompt_graph.programs.clone(),
            program_channels: prompt_graph.program_channels.clone(),
            ..GraphRecord::default()
        };
        aiperf_core::model::graph::validate::validate_output_retention(&retention_graph)
            .map_err(|error| TraceError::Other(error.to_string()))?;
        let new_nodes = Arc::unwrap_or_clone(retention_graph.nodes);
        {
            let previous = self.graph.borrow();
            let preserves = prompt_graph
                .program_channels
                .starts_with(&previous.program_channels)
                && previous.programs.ids().all(|id| {
                    match (
                        previous.programs.node(id),
                        prompt_graph.programs.node(id),
                        previous.programs.own_items(id),
                        prompt_graph.programs.own_items(id),
                    ) {
                        (Ok(old), Ok(new), Ok(old_items), Ok(new_items)) => {
                            old.prefix == new.prefix
                                && old.counts == new.counts
                                && old_items == new_items
                        }
                        _ => false,
                    }
                });
            if !preserves {
                return Err(TraceError::Other(
                    "streaming window changes prior prompt identities".into(),
                ));
            }
        }
        // A late in-edge can still gate a target that has not committed to a
        // dispatch: the barrier re-reads adjacency while the target is parked,
        // and the target re-scans before committing if an extension arrived
        // during its gate sleep or admission wait (`settle_dispatch_gate`). Once
        // the target has dispatched (or completed), its firing decision is
        // already made, so the edge could only be accepted with no effect;
        // refuse it by name instead.
        for edge in &new_edges {
            if ctx
                .node_dispatch_wall_us
                .borrow()
                .contains_key(&edge.target)
                || ctx.completed_node_ids.borrow().contains(&edge.target)
            {
                return Err(TraceError::Other(format!(
                    "streaming window edge {:?} -> {:?} targets a node that already released; a late in-edge cannot gate a dispatched or completed node",
                    edge.source, edge.target
                )));
            }
        }
        // Validate and fold new adjacency BEFORE mutating the node index, so a
        // rejected window leaves the executor's state exactly as it was.
        self.scheduler
            .borrow_mut()
            .extend(&new_edges)
            .map_err(|e| TraceError::Other(e.to_string()))?;
        if !new_edges.is_empty() {
            // Nodes that scanned their in-edges before this point and have not
            // yet committed to a dispatch re-scan before they do.
            ctx.bump_adjacency_epoch();
        }

        let admission_nodes = Arc::new(new_nodes.clone());
        self.node_index
            .borrow_mut()
            .extend(new_nodes.into_iter().map(|(id, node)| (id, Rc::new(node))));

        // Fold new channels into the executor's own maps (no-op for a name
        // already known, matching the store's idempotent semantics below) and
        // admit them into this trace's store.
        {
            let mut specs = self.channel_specs.borrow_mut();
            for (name, spec) in &new_channel_specs {
                specs.entry(name.clone()).or_insert_with(|| spec.clone());
            }
        }
        {
            let mut producers = self.producers.borrow_mut();
            for (name, count) in &new_producers {
                producers.entry(name.clone()).or_insert(*count);
            }
        }
        ctx.store.add_channels(&new_channel_specs, &new_producers)?;
        // Admission sees only this window's roots; drop the temporary node
        // copies instead of retaining a second executable-node inventory.
        self.materializer.prepare_graph(&GraphRecord {
            nodes: admission_nodes,
            programs: prompt_graph.programs.clone(),
            program_channels: prompt_graph.program_channels.clone(),
            ..GraphRecord::default()
        });
        *self.graph.borrow_mut() = prompt_graph;

        // Catch-up: for each new edge whose source event has already landed,
        // schedule the target. `schedule` dedups via `ctx.scheduled_node_ids`,
        // so re-scheduling a known target is a safe no-op; this never re-fires
        // a source (only `fire` inserts into `completed_node_ids`).
        //
        // The event is the edge's own anchor, not "the source completed": a
        // dispatch-anchored edge from a source that already dispatched must
        // schedule its target even though the source is still running, and a
        // first-token edge from a source that already produced its first token
        // must do the same. Reading the source's terminal state alone would
        // drop both, leaving an accepted edge with no effect.
        for edge in &new_edges {
            let event_landed = if edge.delay_after_predecessor_start_us.is_some() {
                ctx.node_dispatch_wall_us
                    .borrow()
                    .contains_key(&edge.source)
            } else if edge.delay_after_predecessor_first_token_us.is_some() {
                ctx.node_first_token_wall_us
                    .borrow()
                    .contains_key(&edge.source)
                    || ctx.completed_node_ids.borrow().contains(&edge.source)
            } else {
                ctx.completed_node_ids.borrow().contains(&edge.source)
            };
            if event_landed {
                self.clone().schedule(&edge.target, ctx);
            }
        }

        // Schedule any entry node this window introduced that hasn't already
        // been scheduled (cheap: `entry_nodes` is a small `Vec`).
        let entries: Vec<String> = self
            .scheduler
            .borrow()
            .entry_nodes()
            .map(String::from)
            .collect();
        for entry_id in &entries {
            if !ctx.scheduled_node_ids.borrow().contains(entry_id) {
                self.clone().schedule(entry_id, ctx);
            }
        }

        Ok(())
    }

    pub fn result(ctx: &Rc<TraceContext>) -> Result<TraceResult, TraceError> {
        // A trace carrying compiler-proven unread outputs must not produce an
        // observable channel snapshot (staged drivers and snapshot tooling
        // observe every channel): elided payloads would surface as
        // never-written, so reject the contradictory pairing instead.
        if ctx.store.has_unused_output_channels() {
            return Err(TraceError::Other(
                "trace declares unused_output channels; observable channel snapshots \
                 are unsupported for elided outputs"
                    .into(),
            ));
        }
        Ok(TraceResult {
            trace_id: ctx.trace.id.clone(),
            channels: ctx.store.snapshot()?,
            completion: ctx.completion.get(),
        })
    }

    fn loop_wall_us(&self) -> f64 {
        self.handle.now_ns() as f64 / 1_000.0
    }

    fn schedule(self: Rc<Self>, node_id: &str, ctx: &Rc<TraceContext>) {
        {
            let scheduled = ctx.scheduled_node_ids.borrow();
            if scheduled.contains(node_id) {
                if !ctx.is_inactive() && ctx.completed_node_ids.borrow().contains(node_id) {
                    ctx.set_abort(TraceError::Other(format!(
                        "cycle detected: node {node_id:?} re-scheduled after completing"
                    )));
                }
                return;
            }
        }
        // A stopped trace cannot recreate a branch from a late parent return.
        // Record readiness only for a node that remains dispatchable; children
        // activated before the cutoff retain their truncation accounting.
        if ctx.is_inactive() {
            return;
        }
        if self.node_policy.truncate_if_budget_spent(&ctx.trace_id) {
            ctx.set_truncated();
            return;
        }
        self.sink
            .record_scheduled_node(node_id, self.dispatch_phase, self.trace_subphase);
        ctx.scheduled_node_ids
            .borrow_mut()
            .insert(node_id.to_string());
        let node_id = node_id.to_string();
        let ctx = ctx.clone();
        let this = self.clone();
        // Counted here, synchronously with the scheduling, so a node spawned but
        // not yet polled (including a root that is still ahead of its start)
        // is already pending work when another node evaluates a stall. The guard
        // is built BEFORE the spawn and moved into the future, so it retires the
        // accounting on every exit: normal return, a panic in a sink,
        // materializer, policy or callback, a cancelled task, and a future
        // dropped before its first poll. A phantom live node would keep
        // `parked == live` false for good and suppress detection. Both are only
        // needed when stall detection is on (streaming pays nothing).
        let live = self.detect_stall.then(|| {
            ctx.node_started(&node_id);
            LiveNode {
                executor: this.clone(),
                ctx: ctx.clone(),
                node_id: node_id.clone(),
            }
        });
        self.handle.spawn(async move {
            let _live = live;
            {
                let fire = this.clone().fire(node_id.clone(), ctx.clone());
                tokio::pin!(fire);
                // Keep the fire future alive after the scheduling stop: an
                // admitted request owns its terminal record and must drain, not
                // be dropped. The latch wakes only pre-dispatch waits; successor
                // scheduling checks the same cap synchronously above.
                tokio::select! {
                    biased;
                    () = &mut fire => {}
                    () = this.node_policy.await_request_budget_spent(),
                        if !crate::graph::policy::is_timing_warmup_trace(&ctx.trace_id) => {
                        if !ctx.is_inactive()
                            && !ctx.node_dispatch_wall_us.borrow().contains_key(&node_id)
                            && this.node_policy.truncate_if_budget_spent(&ctx.trace_id)
                        {
                            ctx.set_truncated();
                        }
                        fire.await;
                    }
                }
            }
        });
    }

    /// Fail the trace by name when the runnable part has drained.
    ///
    /// A trace is stalled exactly when (1) every live node future is parked in a
    /// pure wait (declared inputs or in-edge events) and (2) none of those waits
    /// can already be satisfied. Nothing else can produce an event: a node that
    /// is sleeping on a firing gate, waiting for admission, or awaiting a
    /// dispatched request (completion or first token outstanding) is live but not
    /// parked, and a root that has not started yet is live from the moment it is
    /// scheduled. This is evaluated synchronously, with no await and no timing
    /// assumption, at every park and every node return, so it is exact on a
    /// virtual or a real clock. A waiter whose condition is already met (it was
    /// woken but has not been polled yet) is "satisfiable" by the same predicate
    /// the wait itself uses, so it is never mistaken for a stalled one.
    fn check_stall(&self, ctx: &Rc<TraceContext>) {
        if !self.detect_stall || ctx.is_inactive() {
            return;
        }
        if ctx.parked_len() == 0 || ctx.parked_len() != ctx.live_nodes() {
            return;
        }
        let parked = ctx.parked_snapshot();
        // Decide first, without building any display text: the trace is stalled
        // only if every waiter is genuinely blocked.
        let mut blocked = Vec::with_capacity(parked.len());
        for (node_id, on) in &parked {
            match self.unmet_for(node_id, *on, ctx) {
                Some(unmet) => blocked.push((node_id, unmet)),
                // This waiter can already proceed (or fail with its typed
                // store error); the trace is not stalled.
                None => return,
            }
        }
        let stalled = blocked
            .into_iter()
            .map(|(node_id, unmet)| crate::graph::errors::StalledNode {
                node: node_id.clone(),
                awaiting: self.describe_unmet(&unmet, ctx),
            })
            .collect();
        let never_scheduled = {
            let scheduled = ctx.scheduled_node_ids.borrow();
            self.node_index
                .borrow()
                .keys()
                .filter(|node_id| !scheduled.contains(node_id.as_str()))
                .cloned()
                .collect()
        };
        ctx.set_abort(TraceError::Stalled {
            trace_id: ctx.trace_id.to_string(),
            parked: stalled,
            never_scheduled,
        });
    }

    /// What a parked node still has to see, or `None` when its wait can already
    /// end (satisfied now, or about to fail with its typed store error, so the
    /// waiter is woken to proceed or to fail and is not part of a stall). What it
    /// needs is the shared readiness predicate (`unmet_requirements`) over this
    /// trace's facts: every unmet input channel and every unmet in-edge event, not
    /// only the one it is parked on (input preparation precedes the event
    /// barrier, but the node waits for both).
    fn unmet_for(&self, node_id: &str, on: ParkedOn, ctx: &TraceContext) -> Option<Vec<Unmet>> {
        let node = self.node_index.borrow().get(node_id).cloned()?;
        if on == ParkedOn::Inputs
            && let Some(llm) = node.as_llm()
            && !matches!(
                ctx.store
                    .input_wait(llm.inputs.iter().map(|r| (r.channel.as_str(), &r.count))),
                crate::graph::channel_store::InputWait::Blocked(_)
            )
        {
            return None;
        }
        let writers = self.channel_writer_counts();
        let unmet = {
            let scheduler = self.scheduler.borrow();
            unmet_requirements(node_id, &node, &writers, &scheduler, &RuntimeFacts { ctx })
        };
        (!unmet.is_empty()).then_some(unmet)
    }

    /// Everything `node_id` still has to see, by the shared readiness predicate
    /// over this trace's facts, as display strings (empty when it is ready).
    fn unmet_descriptions(&self, node_id: &str, ctx: &TraceContext) -> Vec<String> {
        let Some(node) = self.node_index.borrow().get(node_id).cloned() else {
            return Vec::new();
        };
        let writers = self.channel_writer_counts();
        let unmet = {
            let scheduler = self.scheduler.borrow();
            unmet_requirements(node_id, &node, &writers, &scheduler, &RuntimeFacts { ctx })
        };
        self.describe_unmet(&unmet, ctx)
    }

    /// Display strings for unmet requirements.
    fn describe_unmet(&self, unmet: &[Unmet], ctx: &TraceContext) -> Vec<String> {
        let completed = ctx.completed_node_ids.borrow();
        unmet
            .iter()
            .map(|requirement| match requirement {
                Unmet::Channel(channel) => {
                    let writers = self
                        .node_index
                        .borrow()
                        .iter()
                        .filter(|(id, writer)| {
                            writer.output() == channel && !completed.contains(id.as_str())
                        })
                        .map(|(id, _)| format!("{id:?}"))
                        .collect::<Vec<_>>();
                    format!("channel {channel:?} (written by {})", writers.join(", "))
                }
                Unmet::Dispatch(source) => format!("dispatch of {source:?}"),
                Unmet::FirstToken(source) => format!("first token of {source:?}"),
                Unmet::Completion(source) => format!("completion of {source:?}"),
            })
            .collect()
    }

    /// Writers per output channel (the declared producer counts, which
    /// `Count::All` resolves against).
    fn channel_writer_counts(&self) -> BTreeMap<String, usize> {
        let mut writers = BTreeMap::new();
        for node in self.node_index.borrow().values() {
            *writers.entry(node.output().to_string()).or_default() += 1;
        }
        writers
    }

    /// The parked nodes a cutoff left deadlocked, evaluated at the instant
    /// truncation latches (before any waiter has been woken).
    ///
    /// LIVE is the least fixpoint of "a node can complete iff its readiness
    /// predicate is satisfiable from nodes that can complete", with every node the
    /// cutoff abandoned (in flight, gate-sleeping, waiting for admission) assumed
    /// to complete: the trace is evaluated as if the cutoff had never happened.
    /// A node that has not started joins LIVE when one of its in-edges can fire
    /// and its readiness is satisfiable; a parked node joins when its readiness is.
    /// A parked node outside LIVE is stalled at the cutoff.
    ///
    /// The readiness predicate is the one the executor's waits and the static
    /// analysis use (`unmet_requirements`): requirements are ANDs, so one
    /// unsatisfiable requirement dooms a node however much cut-off work it also
    /// waits on. The list is exact for static placement. It is not evaluated for
    /// streaming or window-extended traces, where stall detection is off because
    /// a later window can still release a parked node.
    fn stalled_at_cutoff(&self, ctx: &TraceContext) -> Vec<crate::graph::errors::StalledNode> {
        let parked = ctx.parked_snapshot();
        if parked.is_empty() {
            return Vec::new();
        }
        let parked_ids: BTreeSet<String> = parked.iter().map(|(id, _)| id.clone()).collect();
        let nodes = self.node_index.borrow();
        let scheduler = self.scheduler.borrow();
        let writers = self.channel_writer_counts();
        let runtime = RuntimeFacts { ctx };
        let mut live = LiveSet::default();
        // Abandoned work: every live node that is not parked, assumed to complete.
        for id in ctx.live_node_ids() {
            if !parked_ids.contains(&id)
                && let Some(node) = nodes.get(&id)
            {
                live.add(&id, node.output(), &runtime);
            }
        }
        // A waiter that the store will end with a typed error is woken, not stuck.
        for (id, on) in &parked {
            if *on == ParkedOn::Inputs
                && let Some(node) = nodes.get(id)
                && let Some(llm) = node.as_llm()
                && matches!(
                    ctx.store
                        .input_wait(llm.inputs.iter().map(|r| (r.channel.as_str(), &r.count))),
                    crate::graph::channel_store::InputWait::WillFail
                )
            {
                live.add(id, node.output(), &runtime);
            }
        }
        let scheduled = ctx.scheduled_node_ids.borrow().clone();
        // Kahn-style counting over the least fixpoint. A candidate's readiness is a
        // conjunction of independent requirements: each declared input channel (met
        // by writes), each in-edge event (met when its source joins LIVE) and, for a
        // node that has not started, being schedulable (any in-edge can fire). Each
        // is checked once up front against the abandoned-work facts; a candidate
        // keeps a count of its unmet requirements and joins when the count reaches
        // zero and it is schedulable. A join touches only what it can satisfy: the
        // events waiting on it, the unscheduled nodes it can schedule, and the unmet
        // requirements on its output channel, each rechecked once. A node is never
        // rescanned, however many of its requirements arrive. Joining is monotone,
        // so the order changes the work done, never the fixpoint reached.
        let order = crate::graph::static_readiness::normalized_node_order(&self.graph.borrow());
        let candidates: Vec<&str> = order
            .iter()
            .map(String::as_str)
            .filter(|id| {
                nodes.contains_key(*id)
                    && (parked_ids.contains(*id) || !scheduled.contains(*id))
                    && !live.ids.contains(*id)
            })
            .collect();
        #[cfg(test)]
        let checks_before = crate::graph::static_readiness::requirement_checks();
        let mut unmet = vec![0usize; candidates.len()];
        let mut schedulable = vec![true; candidates.len()];
        let mut event_waiters: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        let mut schedule_waiters: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        let mut channel_waiters: BTreeMap<&str, Vec<(usize, &ChannelRequirement)>> =
            BTreeMap::new();
        {
            let facts = AssumedFacts {
                runtime: &runtime,
                live: &live,
            };
            for (index, id) in candidates.iter().enumerate() {
                let Some(node) = nodes.get(*id) else {
                    continue;
                };
                if !parked_ids.contains(*id) {
                    let edges = scheduler.incoming_static_edges(id);
                    schedulable[index] = edges.iter().any(|edge| {
                        crate::graph::static_readiness::note_requirement_check();
                        edge.source == START_NODE_ID
                            || if edge.delay_after_predecessor_first_token_us.is_some() {
                                facts.has_first_token(&edge.source)
                            } else if edge.delay_after_predecessor_start_us.is_some() {
                                facts.has_dispatched(&edge.source)
                            } else {
                                facts.has_completed(&edge.source)
                            }
                    });
                    if !schedulable[index] {
                        for edge in edges {
                            schedule_waiters
                                .entry(edge.source.as_str())
                                .or_default()
                                .push(index);
                        }
                    }
                }
                for requirement in node.input_requirements() {
                    if !channel_requirement_met(requirement, &writers, &facts) {
                        unmet[index] += 1;
                        channel_waiters
                            .entry(requirement.channel.as_str())
                            .or_default()
                            .push((index, requirement));
                    }
                }
                for event in unmet_in_edge_events(id, node, &scheduler, &facts) {
                    if let Unmet::Dispatch(source)
                    | Unmet::FirstToken(source)
                    | Unmet::Completion(source) = event
                    {
                        unmet[index] += 1;
                        event_waiters.entry(source).or_default().push(index);
                    }
                }
            }
        }
        let mut enqueued = vec![false; candidates.len()];
        let mut queue: VecDeque<usize> = VecDeque::new();
        // Queue `index` the first time it is both fully met and schedulable.
        macro_rules! enqueue_if_ready {
            ($index:expr) => {
                let index = $index;
                if !enqueued[index] && unmet[index] == 0 && schedulable[index] {
                    enqueued[index] = true;
                    queue.push_back(index);
                }
            };
        }
        for index in 0..candidates.len() {
            enqueue_if_ready!(index);
        }
        while let Some(index) = queue.pop_front() {
            let id = candidates[index];
            let Some(node) = nodes.get(id) else {
                continue;
            };
            live.add(id, node.output(), &runtime);
            for waiter in event_waiters.remove(id).into_iter().flatten() {
                unmet[waiter] -= 1;
                enqueue_if_ready!(waiter);
            }
            for waiter in schedule_waiters.remove(id).into_iter().flatten() {
                schedulable[waiter] = true;
                enqueue_if_ready!(waiter);
            }
            if let Some(waiting) = channel_waiters.get_mut(node.output()) {
                let facts = AssumedFacts {
                    runtime: &runtime,
                    live: &live,
                };
                let mut still_unmet = Vec::new();
                for (waiter, requirement) in waiting.drain(..) {
                    if channel_requirement_met(requirement, &writers, &facts) {
                        unmet[waiter] -= 1;
                        enqueue_if_ready!(waiter);
                    } else {
                        still_unmet.push((waiter, requirement));
                    }
                }
                *waiting = still_unmet;
            }
        }
        #[cfg(test)]
        FIXPOINT_CHECKS.with(|checks| {
            checks.set(crate::graph::static_readiness::requirement_checks() - checks_before)
        });
        // Named by the fixpoint's verdict, not by whether the node's wait is
        // pending right now: an input waiter whose last input just landed but
        // that has not been polled yet is still deadlocked if an in-edge event
        // can never happen, and `awaiting` is whatever remains unmet.
        parked
            .iter()
            .filter(|(id, _)| !live.ids.contains(id))
            .map(|(id, _)| crate::graph::errors::StalledNode {
                node: id.clone(),
                awaiting: self.unmet_descriptions(id, ctx),
            })
            .collect()
    }

    /// Record, name and log the nodes a cutoff left stalled. Runs from the
    /// context's truncation latch; a valid cutoff stays a success, so this only
    /// reports.
    fn record_stalled_at_cutoff(&self, ctx: &TraceContext) {
        if !self.detect_stall {
            return;
        }
        let stalled = self.stalled_at_cutoff(ctx);
        if stalled.is_empty() {
            return;
        }
        tracing::warn!(
            trace_id = %ctx.trace_id,
            stalled_nodes = %stalled
                .iter()
                .map(|node| format!("{:?} waiting on {}", node.node, node.awaiting.join(", ")))
                .collect::<Vec<_>>()
                .join("; "),
            "trace truncated with nodes that were already deadlocked and could never have run, with or without the cutoff"
        );
        self.node_policy
            .note_stalled_at_cutoff(&ctx.trace_id, &stalled);
        ctx.record_stalled_at_cutoff(stalled);
    }

    async fn fire(self: Rc<Self>, node_id: String, ctx: Rc<TraceContext>) {
        if ctx.is_inactive() {
            return;
        }
        // An edge (or START) can target an id that isn't a declared node; treat
        // that as a clean trace error rather than panicking on a missing key.
        // Cloning the `Rc` here is a pointer bump; the owned handle lives across
        // the `run_node` await without borrowing `self` (which would make this a
        // self-referential future).
        let Some(node) = self.node_index.borrow().get(&node_id).cloned() else {
            ctx.set_abort(TraceError::Other(format!(
                "edge targets undeclared node {node_id:?}"
            )));
            return;
        };
        let (outcome, output) = match node.as_ref() {
            ExecutableGraphNode::Llm(node) => (
                self.clone().run_node(&node_id, node, &ctx).await,
                &node.output,
            ),
            ExecutableGraphNode::Tool(node) => (
                self.clone().run_tool_node(&node_id, node, &ctx).await,
                &node.output,
            ),
            ExecutableGraphNode::NoRequest(node) => (
                self.clone().run_no_request_node(&node_id, node, &ctx).await,
                &node.output,
            ),
        };
        let (result, err) = match outcome {
            Ok(result) => (result, None),
            Err(e) => (None, Some(e)),
        };
        // A sibling's successful whole-trace completion cancels this node; it
        // is neither a completed producer nor a failed one. In particular, do
        // not close its output as failed after the terminal result has won.
        if result.is_none() && ctx.completion.get().is_completed_by_node() {
            return;
        }
        let success = result.is_some();
        self.finalize_node(&node_id, output, &ctx, success);
        if let Some(e) = err {
            ctx.set_abort(e);
            return;
        }
        match result {
            Some(NodeExecutionResult::Continue) => {
                self.schedule_terminal_successors(&node_id, &ctx);
            }
            Some(NodeExecutionResult::CompleteTrace { evidence }) => {
                ctx.complete_by_node(evidence);
            }
            None => {}
        }
    }

    async fn run_no_request_node(
        self: Rc<Self>,
        node_id: &str,
        node: &NoRequestNode,
        ctx: &Rc<TraceContext>,
    ) -> Result<Option<NodeExecutionResult>, TraceError> {
        let mut gate = DispatchGate::default();
        if self
            .prepare_node_inputs(node_id, &node.inputs, ctx, [], &mut gate, |_| Ok(()))
            .await?
            .is_none()
            || !self.settle_dispatch_gate(node_id, ctx, &gate).await
            || ctx.is_inactive()
        {
            return Ok(None);
        }
        self.sink
            .record_no_request_ready(node_id, node, self.dispatch_phase, self.trace_subphase);
        if let (Some(spec), Some(round_index)) = (node.control.think_time, node.control.round_index)
        {
            let delay_ms = sample_dag_think_time_ms(
                self.dag_think_rng_root.get(),
                dag_think_instance_key(&ctx.trace_id),
                round_index,
                spec,
            );
            if delay_ms > 0.0 {
                let delay_ns = (delay_ms * 1_000_000.0).min(i64::MAX as f64) as i64;
                let sleep = self.handle.sleep_ns(delay_ns);
                tokio::pin!(sleep);
                let finished = tokio::select! {
                    biased;
                    () = ctx.await_completion() => false,
                    () = &mut sleep => true,
                    () = ctx.await_abort() => false,
                    () = ctx.await_truncation() => false,
                };
                if !finished {
                    return Ok(None);
                }
            }
        }
        if ctx.is_inactive() {
            return Ok(None);
        }
        self.mark_dispatch_start(node_id, ctx);
        self.sink.record_no_request_dispatched(
            node_id,
            node,
            self.dispatch_phase,
            self.trace_subphase,
        );
        self.publish_write(
            node_id,
            &node.output,
            ChanVal::Val(Value::String(String::new())),
            ctx,
        )?;
        Ok(Some(NodeExecutionResult::Continue))
    }

    async fn run_tool_node(
        self: Rc<Self>,
        node_id: &str,
        node: &aiperf_core::model::graph::model::ToolNode,
        ctx: &Rc<TraceContext>,
    ) -> Result<Option<NodeExecutionResult>, TraceError> {
        if ctx.is_inactive() {
            return Ok(None);
        }
        // A tool node is a dispatch event like an LLM node: it must honour the
        // in-edge event barrier when it carries a dispatch-anchored in-edge,
        // and it must record its own dispatch so dispatch-anchored successors
        // release from it. Tool nodes without such an in-edge keep the
        // established behavior (fire when scheduled). The in-edge set is read
        // again until no window extension arrived during the barrier or gate, so
        // an edge admitted while the tool sleeps still gates it.
        // A tool node has no input requirements, so it is firable when scheduled.
        let now_wall_us = self.loop_wall_us();
        let gate = DispatchGate {
            scheduled_wall_us: now_wall_us,
            firable_wall_us: now_wall_us,
            epoch: ctx.adjacency_epoch(),
        };
        let mut seen = gate.epoch;
        loop {
            let needs_event_barrier = self
                .scheduler
                .borrow()
                .incoming_static_edges(node_id)
                .iter()
                .any(|edge| edge.delay_after_predecessor_start_us.is_some());
            if needs_event_barrier && !self.apply_firing_delay(node_id, ctx, &gate).await {
                return Ok(None);
            }
            if ctx.is_inactive() {
                return Ok(None);
            }
            let current = ctx.adjacency_epoch();
            if current == seen {
                break;
            }
            seen = current;
        }
        self.mark_dispatch_start(node_id, ctx);
        let dispatch_context = GraphDispatchContext {
            phase: self.dispatch_phase,
            trace_subphase: self.trace_subphase,
            trace_instance: TraceInstanceId::new(ctx.trace_id.to_string()),
        };
        let dispatch = self
            .sink
            .dispatch_tool_node(node_id, node, &dispatch_context);
        tokio::pin!(dispatch);
        let reply = tokio::select! {
            biased;
            () = ctx.await_completion() => return Ok(None),
            result = &mut dispatch => result,
            () = ctx.await_abort() => return Ok(None),
        };
        // Post-dispatch: a tool reply that already ran keeps its completion and
        // error semantics. Truncation stops new scheduling; it must not discard
        // work the backend performed, so this gate stays `is_stopped()`.
        if ctx.is_stopped() {
            return Ok(None);
        }
        let reply = reply.map_err(|error| {
            // Sinks surface typed trace errors (for example trial-local
            // tool-environment failures) through the erased boundary; restore
            // the type when present, stringify everything else.
            error
                .downcast::<TraceError>()
                .unwrap_or_else(|error| TraceError::Other(error.to_string()))
        })?;
        let completes_trace = reply.status == GraphReplyStatus::TraceCompleted;
        let completion_evidence = reply.completion_evidence;
        let value = self.reply_value_for_output(&node.output, reply);
        self.publish_write(node_id, &node.output, value, ctx)?;
        Ok(Some(if completes_trace {
            NodeExecutionResult::CompleteTrace {
                evidence: completion_evidence,
            }
        } else {
            NodeExecutionResult::Continue
        }))
    }

    async fn run_node(
        self: Rc<Self>,
        node_id: &str,
        node: &LlmNode,
        ctx: &Rc<TraceContext>,
    ) -> Result<Option<NodeExecutionResult>, TraceError> {
        if ctx.is_inactive() {
            return Ok(None);
        }
        let graph = self.graph.borrow().clone();
        let splice_channels = node
            .splice_channels(&graph)
            .map_err(|error| TraceError::Other(error.to_string()))?;
        let mut publication = None;
        let mut gate = DispatchGate::default();
        let request = match self
            .prepare_node_inputs(
                node_id,
                &node.inputs,
                ctx,
                splice_channels,
                &mut gate,
                |inputs| {
                    // Pin program, channel names and captured values at the same
                    // ready boundary, before a later window or stage can replace them.
                    let graph = self.graph.borrow().clone();
                    let prompt = self
                        .materializer
                        .publish_snapshot(&graph, node, inputs)
                        .map_err(|error| TraceError::Other(error.to_string()))?;
                    publication = Some(ctx.retain_prompt(node_id, &prompt));
                    let request = self
                        .materializer
                        .materialize_request(node, prompt)
                        .map_err(|error| TraceError::Other(error.to_string()))?;
                    let context = GraphDispatchContext {
                        phase: self.dispatch_phase,
                        trace_subphase: self.trace_subphase,
                        trace_instance: TraceInstanceId::new(ctx.trace_id.to_string()),
                    };
                    let request = self.sink.publish_request(node_id, request, Some(&context));
                    if let Some(lease) = &publication {
                        lease.replace(&request.prompt);
                    }
                    Ok(request)
                },
            )
            .await
        {
            Ok(Some(request)) => request,
            Ok(None) => return Ok(None),
            Err(error) => return Err(error),
        };
        if ctx.is_inactive() {
            return Ok(None);
        }

        let info = NodeDispatchInfo {
            trace_id: ctx.trace_id.clone(),
            node_id: node_id.to_string(),
            max_tokens: node.max_tokens,
            // Anything that is not a bare trace-root turn: a predecessor edge
            // that is not the synthetic START, or a declared channel input.
            // A node whose inputs are satisfied entirely from `initial_state`
            // has no real predecessor yet still counts here, which only widens
            // which stop conditions exempt it.
            is_dag_child: !node.inputs.is_empty()
                || self
                    .scheduler
                    .borrow()
                    .incoming_static_edges(node_id)
                    .iter()
                    .any(|edge| edge.source != START_NODE_ID),
        };
        let admission = self.node_policy.admit(&info);
        tokio::pin!(admission);
        let permit = match tokio::select! {
            biased;
            () = ctx.await_completion() => None,
            permit = &mut admission => Some(permit),
            () = ctx.await_abort() => None,
            () = ctx.await_truncation() => None,
        } {
            // Completion, abort or truncation made the trace inactive: nothing
            // dispatches after it, so an extension admitted meanwhile has no
            // dispatch to apply to.
            None => return Ok(None),
            Some(Ok(permit)) => permit,
            // A stop condition refusing a child is not a failure: the run's
            // budget ran out, so the chain truncates here and the trace
            // completes with fewer nodes. Returning without marking dispatch
            // start or publishing a failure keeps this out of the failure
            // policy, which under the graph default would abort the trace.
            Some(Err(GraphPolicyError::StoppedByCondition)) => {
                // The budget ran out or a stop condition fired, so the chain
                // truncates here and the trace completes with fewer nodes. Latch
                // the truncation: successors are never scheduled, and without
                // the latch any node parked on one of their channels, or on a
                // never-dispatched source's first token, would wait forever.
                // In-flight siblings are unaffected — they finish and record.
                ctx.set_truncated();
                return Ok(None);
            }
            Some(Err(error)) => {
                // A refused admission is still a dispatch decision: it records a
                // dispatch and, under the resilient failure policy, publishes a
                // value that releases this node's successors. An in-edge admitted
                // while admission waited is therefore applied first, exactly as
                // on the success arm; otherwise it would be accepted and ignored.
                if !self.settle_dispatch_gate(node_id, ctx, &gate).await {
                    return Ok(None);
                }
                self.mark_dispatch_start(node_id, ctx);
                let failure = NodeFailure {
                    trace_id: ctx.trace_id.clone(),
                    node_id: node_id.to_string(),
                    kind: NodeFailureKind::Admission,
                    message: error.to_string(),
                };
                let value = self.value_after_failure(node, &failure, false)?;
                self.publish_write(node_id, &node.output, value, ctx)?;
                return Ok(Some(NodeExecutionResult::Continue));
            }
        };
        // The permit is held while any extension that arrived since the gate was
        // read is applied; the dispatch is committed only once none is pending.
        if !self.settle_dispatch_gate(node_id, ctx, &gate).await {
            return Ok(None);
        }
        self.mark_dispatch_start(node_id, ctx);
        // A planned-abort node carries its own client-side cancellation
        // deadline. Merge it into the dispatch options, keeping the earlier of
        // the two so a stop-condition cancellation still wins.
        let planned_abort_ns = planned_abort_deadline_ns(node);
        let mut options = permit.options();
        if let Some(deadline_ns) = planned_abort_ns {
            options.cancel_after_ns = Some(match options.cancel_after_ns {
                Some(existing) => existing.min(deadline_ns),
                None => deadline_ns,
            });
        }
        // The planned abort is the cause of a cancellation only when its own
        // deadline is the one that fired. A competing deadline can come from a
        // phase request-cancellation policy or from a stop condition, and the
        // merge above keeps the earlier of the two, so a cancellation that
        // arrives under that deadline belongs to the other source and must be
        // reported as the failure it is rather than excused as an expected plan
        // outcome. `generated_agent` refuses the policy outright
        // (`validate_generated_agent`), so this is defence in depth.
        let planned_abort_won = planned_abort_won(node, &options);
        let first_token_seen = Cell::new(false);
        // Signal both the firing gate and injected prefill policy on the exact
        // same first-token edge from the one sink dispatch.
        let on_first_token = || {
            if !ctx.is_stopped() && !first_token_seen.replace(true) {
                permit.on_first_token();
                ctx.set_first_token(node_id, self.loop_wall_us());
                self.schedule_first_token_successors(node_id, ctx);
            }
        };
        // When a backend routes a terminal in the same turn as cancellation,
        // consume it before observing the abort so the request observer is
        // finalized. The abort check immediately below still prevents
        // successor scheduling past the phase boundary.
        let dispatch_context = GraphDispatchContext {
            phase: self.dispatch_phase,
            trace_subphase: self.trace_subphase,
            trace_instance: TraceInstanceId::new(ctx.trace_id.to_string()),
        };
        let activity = self
            .root_idle
            .borrow()
            .as_ref()
            .map(|group| group.begin(&self.handle));
        let dispatch = self.sink.dispatch_request_with_context(
            node_id,
            request,
            &dispatch_context,
            options,
            &on_first_token,
        );
        tokio::pin!(dispatch);
        let reply = tokio::select! {
            biased;
            () = ctx.await_completion() => return Ok(None),
            result = &mut dispatch => result,
            () = ctx.await_abort() => return Ok(None),
        };
        drop(activity);
        if ctx.is_stopped() {
            return Ok(None);
        }
        let value = match reply {
            Ok(reply) if reply.status == GraphReplyStatus::Completed => {
                permit.on_terminal(GraphReplyStatus::Completed);
                self.reply_value(node, reply)?
            }
            Ok(reply) if reply.status == GraphReplyStatus::PhaseCancelled => {
                permit.on_terminal(GraphReplyStatus::Cancelled);
                return Ok(None);
            }
            Ok(reply) if reply.status == GraphReplyStatus::TraceCompleted => {
                permit.on_terminal(GraphReplyStatus::Completed);
                return Ok(Some(NodeExecutionResult::CompleteTrace {
                    evidence: reply.completion_evidence,
                }));
            }
            // A planned abort is an expected outcome, not a failure: the client
            // canceled its own request `abort_after_ms` after dispatch. Complete
            // the node directly with a plan-completion value so successors
            // release, and never construct a `NodeFailure`, so the cancellation
            // never enters the node-failure policy and is never counted as an
            // error.
            Ok(reply) if reply.status == GraphReplyStatus::Cancelled && planned_abort_won => {
                permit.on_terminal(GraphReplyStatus::Cancelled);
                self.empty_value(node)
            }
            Ok(reply) => {
                permit.on_terminal(reply.status);
                #[expect(
                    clippy::unreachable,
                    reason = "invariant: the arms above return for phase-cancelled, trace-completed and completed replies"
                )]
                let (kind, message) = match reply.status {
                    GraphReplyStatus::Failed => (
                        NodeFailureKind::FailedReply,
                        "backend returned a failed reply",
                    ),
                    GraphReplyStatus::Cancelled => (
                        NodeFailureKind::CancelledReply,
                        "backend returned a cancelled reply",
                    ),
                    GraphReplyStatus::PhaseCancelled
                    | GraphReplyStatus::TraceCompleted
                    | GraphReplyStatus::Completed => {
                        unreachable!("guarded above")
                    }
                };
                self.value_after_failure(
                    node,
                    &NodeFailure {
                        trace_id: ctx.trace_id.clone(),
                        node_id: node_id.to_string(),
                        kind,
                        message: message.to_string(),
                    },
                    false,
                )?
            }
            Err(error) => {
                permit.on_terminal(GraphReplyStatus::Failed);
                let provider_failure = matches!(
                    error.downcast_ref::<TraceError>(),
                    Some(TraceError::ProviderFailure)
                );
                self.value_after_failure(
                    node,
                    &NodeFailure {
                        trace_id: ctx.trace_id.clone(),
                        node_id: node_id.to_string(),
                        kind: NodeFailureKind::Sink,
                        message: error.to_string(),
                    },
                    provider_failure,
                )?
            }
        };
        self.publish_write(node_id, &node.output, value, ctx)?;
        Ok(Some(NodeExecutionResult::Continue))
    }

    fn value_after_failure(
        &self,
        node: &LlmNode,
        failure: &NodeFailure,
        provider_failure: bool,
    ) -> Result<ChanVal, TraceError> {
        match self.failure_policy.on_failure(failure) {
            NodeFailureDisposition::ContinueWithEmpty => Ok(self.empty_value(node)),
            NodeFailureDisposition::AbortTrace => {
                let message = format!(
                    "graph node {:?} failed ({:?}): {}",
                    failure.node_id, failure.kind, failure.message
                );
                if provider_failure {
                    Err(TraceError::ProviderFailure)
                } else if failure.kind == NodeFailureKind::CancelledReply {
                    Err(TraceError::Cancelled(message))
                } else {
                    Err(TraceError::Other(message))
                }
            }
        }
    }

    /// The value written to a node's output channel for a reply. A messages-typed
    /// channel gets a one-element `[message]` list (empty on no content); a
    /// value-typed channel gets the serialized message (or `null`).
    fn reply_value(&self, node: &LlmNode, reply: GraphReply<M>) -> Result<ChanVal, TraceError> {
        // A channel the compiler proved unread never materializes a channel
        // value at all: skip the payload clone/parse and let the store commit
        // only readiness accounting for it.
        if self.channel_has_unused_output(&node.output) {
            return Ok(ChanVal::Unset);
        }
        let Some(wire) = self
            .materializer
            .recorded_assistant_response(node)
            .map_err(|error| TraceError::Other(error.to_string()))?
        else {
            return Ok(self.reply_value_for_output(&node.output, reply));
        };
        if !self.channel_is_messages(&node.output) {
            return Err(TraceError::Other(format!(
                "graph node {:?} selects a recorded assistant response for non-messages output {:?}",
                node.output, node.output
            )));
        }
        let response: Value = serde_json::from_slice(&wire).map_err(|error| {
            TraceError::Other(format!(
                "graph node {:?} recorded assistant response is invalid JSON: {error}",
                node.output
            ))
        })?;
        if response.get("role").and_then(Value::as_str) != Some("assistant") {
            return Err(TraceError::Other(format!(
                "graph node {:?} recorded response must be an assistant message",
                node.output
            )));
        }
        Ok(ChanVal::encoded_messages(vec![(response, wire)]))
    }

    fn reply_value_for_output(&self, output: &str, reply: GraphReply<M>) -> ChanVal {
        if self.channel_has_unused_output(output) {
            return ChanVal::Unset;
        }
        let messages = self.channel_is_messages(output);
        match reply.message {
            Some(m) => {
                let mv = serde_json::to_value(m).unwrap_or(Value::Null);
                if messages {
                    let wire = reply.wire.unwrap_or_else(|| {
                        // `Value`'s `Display` is its compact JSON serialization.
                        Bytes::from(mv.to_string())
                    });
                    ChanVal::encoded_messages(vec![(mv, wire)])
                } else {
                    ChanVal::Val(mv)
                }
            }
            None => self.empty_value_for_output(output),
        }
    }

    fn empty_value(&self, node: &LlmNode) -> ChanVal {
        self.empty_value_for_output(&node.output)
    }

    fn empty_value_for_output(&self, output: &str) -> ChanVal {
        if self.channel_is_messages(output) {
            ChanVal::encoded_messages(Vec::new())
        } else {
            ChanVal::Val(Value::Null)
        }
    }

    fn channel_is_messages(&self, channel: &str) -> bool {
        self.channel_specs
            .borrow()
            .get(channel)
            .map(|s| s.channel_type == ChannelType::Messages)
            .unwrap_or(false)
    }

    /// Whether the channel carries the compiler-proven `unused_output` marker
    /// (no prompt, reducer, or result consumer ever reads its payload).
    fn channel_has_unused_output(&self, channel: &str) -> bool {
        self.channel_specs
            .borrow()
            .get(channel)
            .is_some_and(|s| s.unused_output)
    }

    fn publish_write(
        &self,
        node_id: &str,
        channel: &str,
        value: ChanVal,
        ctx: &Rc<TraceContext>,
    ) -> Result<(), TraceError> {
        ctx.store.write_channel_value(&[channel], &value, node_id)?;
        Ok(())
    }

    fn mark_dispatch_start(self: &Rc<Self>, node_id: &str, ctx: &Rc<TraceContext>) {
        ctx.node_dispatch_wall_us
            .borrow_mut()
            .insert(node_id.to_string(), self.loop_wall_us());
        // Record before signaling: a target parked on this dispatch re-checks
        // the map on wake.
        ctx.notify_node_event();
        if ctx.is_inactive() {
            return;
        }
        let successors: Vec<String> = self
            .scheduler
            .borrow()
            .start_anchored_successors(node_id)
            .map(String::from)
            .collect();
        for successor in &successors {
            self.clone().schedule(successor, ctx);
        }
    }

    fn schedule_first_token_successors(self: &Rc<Self>, node_id: &str, ctx: &Rc<TraceContext>) {
        if ctx.is_inactive() {
            return;
        }
        let successors: Vec<String> = self
            .scheduler
            .borrow()
            .first_token_anchored_successors(node_id)
            .map(String::from)
            .collect();
        for successor in &successors {
            self.clone().schedule(successor, ctx);
        }
    }

    fn finalize_node(&self, node_id: &str, output: &str, ctx: &Rc<TraceContext>, success: bool) {
        ctx.node_finish_wall_us
            .borrow_mut()
            .insert(node_id.to_string(), self.loop_wall_us());
        // Mark completed BEFORE notifying so a successor gated on this node's
        // first token sees the resolved state on wake (it finished without one).
        ctx.completed_node_ids
            .borrow_mut()
            .insert(node_id.to_string());
        ctx.notify_node_event();
        let _ = ctx.store.mark_producer_done(output, success);
    }

    fn schedule_terminal_successors(self: &Rc<Self>, node_id: &str, ctx: &Rc<TraceContext>) {
        let successors: Vec<String> = self
            .scheduler
            .borrow()
            .successors_after(node_id)
            .map(String::from)
            .collect();
        // `schedule` owns the stop guard: dispatchable successors retain their
        // spawn/gate accounting, while a late parent cannot recreate children
        // after the cutoff.
        for succ_id in &successors {
            self.clone().schedule(succ_id, ctx);
        }
        if !ctx.node_first_token_wall_us.borrow().contains_key(node_id) {
            self.schedule_first_token_successors(node_id, ctx);
        }
    }

    async fn prepare_node_inputs<'a, T>(
        self: &Rc<Self>,
        node_id: &str,
        requirements: &[ChannelRequirement],
        ctx: &Rc<TraceContext>,
        splice_channels: impl IntoIterator<Item = &'a str>,
        gate: &mut DispatchGate,
        publish: impl FnOnce(crate::graph::channel_store::ChannelSnapshot) -> Result<T, TraceError>,
    ) -> Result<Option<T>, TraceError> {
        // Read at the spawned task's first poll: nothing on the fire path
        // awaits before here, so under a virtual clock this is the instant the
        // node's in-edges released it. On a busy real-clock runtime it can
        // trail that instant by the spawn's queueing delay, never past the
        // firable instant read below.
        let node_scheduled_wall_us = self.loop_wall_us();
        let inputs = ctx
            .store
            .await_inputs(requirements.iter().map(|r| (r.channel.as_str(), &r.count)));
        tokio::pin!(inputs);
        let _capture = {
            // A node with declared inputs may park here on a channel only
            // another node can write; the stall check needs to know. Only a
            // wait that is actually blocked parks: when every input is already
            // satisfied (or the wait will fail with its typed store error) the
            // wait below completes without suspending, so no registration, and
            // no allocation, is spent on the common case.
            let blocked = !requirements.is_empty()
                && matches!(
                    ctx.store
                        .input_wait(requirements.iter().map(|r| (r.channel.as_str(), &r.count))),
                    crate::graph::channel_store::InputWait::Blocked(_)
                );
            if blocked {
                self.sink.record_parent_suspended(
                    node_id,
                    self.dispatch_phase,
                    self.trace_subphase,
                );
            }
            let _park = (self.detect_stall && blocked).then(|| ctx.park(node_id, ParkedOn::Inputs));
            if _park.is_some() {
                self.check_stall(ctx);
            }
            tokio::select! {
                biased;
                () = ctx.await_completion() => return Ok(None),
                // A truncated producer can close an unwritten channel. Its ready
                // orphan error must not turn an expected stop into an abort that
                // cancels admitted siblings.
                () = ctx.await_truncation() => return Ok(None),
                capture = &mut inputs => capture.map_err(TraceError::Store)?,
                () = ctx.await_abort() => return Ok(None),
            }
        };
        if ctx.is_inactive() {
            return Ok(None);
        }
        // Publish the exact ready snapshot before firing delay admits later
        // writes. Keep preparation errors until the existing post-delay boundary.
        let node_firable_wall_us = self.loop_wall_us();
        // Read before the first in-edge scan below: an extension that lands
        // after this point is re-scanned by `settle_dispatch_gate`.
        *gate = DispatchGate {
            scheduled_wall_us: node_scheduled_wall_us,
            firable_wall_us: node_firable_wall_us,
            epoch: ctx.adjacency_epoch(),
        };
        let captured = ctx
            .store
            .capture_selected(splice_channels)
            .map_err(TraceError::Store)
            .and_then(publish);
        if !self.apply_firing_delay(node_id, ctx, gate).await {
            return Ok(None);
        }
        captured.map(Some)
    }

    /// Re-run the in-edge barrier and firing gate while window extensions keep
    /// arriving, returning false when the trace stopped.
    ///
    /// The gate is read from the in-edge adjacency at one instant and slept on
    /// for a while; an extension can land during that sleep, or during the
    /// admission wait that follows it. `gate.epoch` is the adjacency epoch the
    /// node read before its first scan, so a differing epoch here means an edge
    /// the scan did not cover. The loop ends only when the epoch is unchanged,
    /// and the caller commits the dispatch with no `.await` after that check:
    /// `extend_window` is synchronous, so an extension either lands before this
    /// check (and is applied) or after the dispatch is recorded (and is refused
    /// by name as an edge into a released target) — never accepted and ignored.
    async fn settle_dispatch_gate(
        &self,
        node_id: &str,
        ctx: &Rc<TraceContext>,
        gate: &DispatchGate,
    ) -> bool {
        let mut seen = gate.epoch;
        loop {
            let current = ctx.adjacency_epoch();
            if current == seen {
                return true;
            }
            seen = current;
            if !self.apply_firing_delay(node_id, ctx, gate).await {
                return false;
            }
        }
    }

    async fn apply_firing_delay(
        &self,
        node_id: &str,
        ctx: &Rc<TraceContext>,
        gate: &DispatchGate,
    ) -> bool {
        // The in-edge events are AND dependencies, not delays: a target with a
        // dispatch-anchored in-edge must observe every event before it fires,
        // even when delays are ignored or compressed. Only the delay below is
        // optional.
        if !self.await_in_edge_events(node_id, ctx).await {
            return false;
        }
        if self.ignore_edge_delays || self.compress_edge_delays {
            return true;
        }
        let gate_us = self.compute_firing_gate_us(node_id, ctx, gate);
        if gate_us <= 0.0 {
            return true;
        }
        let wait_us = gate_us - self.loop_wall_us();
        if wait_us <= 0.0 {
            return true;
        }
        let root_idle = self.root_idle.borrow().clone();
        let delay: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>> =
            if let Some(group) = &root_idle {
                Box::pin(
                    group.wait(
                        &self.handle,
                        self.handle
                            .now_ns()
                            .saturating_add((wait_us * 1_000.0) as i64),
                    ),
                )
            } else {
                self.handle.sleep_ns((wait_us * 1_000.0) as i64)
            };
        tokio::pin!(delay);
        tokio::select! {
            biased;
            () = ctx.await_completion() => false,
            () = &mut delay => true,
            () = ctx.await_abort() => false,
            () = ctx.await_truncation() => false,
        }
    }

    /// Await every in-edge event this node's gate depends on, re-reading the
    /// adjacency after each round so an edge admitted by `extend_window` while
    /// the node is parked still gates it. Returns false when the trace stopped.
    ///
    /// What the node must still see is the shared readiness rule
    /// (`unmet_in_edge_events`), evaluated over this trace's facts: a target
    /// carrying a dispatch-anchored in-edge can be scheduled by a
    /// differently-anchored sibling before a completion-anchored predecessor
    /// finished. `compute_firing_gate_us` can only read a deadline whose event
    /// exists, so that edge would drop out of the maximum; and when the
    /// predecessor later completed it would re-schedule an already-completed
    /// node, which the cycle guard turns into a trace abort. Await those events
    /// too; a node without a dispatch-anchored in-edge keeps the established
    /// behavior, where declared channel inputs are the fan-in barrier.
    async fn await_in_edge_events(&self, node_id: &str, ctx: &Rc<TraceContext>) -> bool {
        // Registered as parked from the first event this node actually has to
        // wait for until the function returns; see `check_stall`.
        let mut park: Option<ParkGuard<'_>> = None;
        loop {
            // Collected into an owned `Vec` before awaiting: the scheduler's
            // `RefCell` borrow must not cross an `.await`, or a concurrent
            // `extend_window` call (which needs `borrow_mut`) could panic.
            let Some(node) = self.node_index.borrow().get(node_id).cloned() else {
                return true;
            };
            let unmet = {
                let scheduler = self.scheduler.borrow();
                unmet_in_edge_events(node_id, &node, &scheduler, &RuntimeFacts { ctx })
            };
            if unmet.is_empty() || ctx.is_inactive() {
                // Nothing left to wait for in this snapshot (or the trace
                // stopped; the caller checks). No `.await` runs between this
                // check and the caller's gate read, so a window extension cannot
                // slip an un-awaited edge in between.
                return true;
            }
            for requirement in unmet {
                if ctx.is_inactive() {
                    break;
                }
                self.park_for_events(&mut park, node_id, ctx);
                match requirement {
                    Unmet::FirstToken(source) => {
                        let first_token = ctx.await_first_token(&source);
                        tokio::pin!(first_token);
                        tokio::select! {
                            biased;
                            () = ctx.await_completion() => return false,
                            () = &mut first_token => {}
                            () = ctx.await_abort() => return false,
                            () = ctx.await_truncation() => return false,
                        }
                    }
                    // A node with a dispatch-anchored in-edge must observe every
                    // in-edge event before it reads its gate; that is the
                    // format's `max(not_before, max_i(event_i + delay_i))`
                    // release. The late dispatch wakes this parked task through
                    // the lifecycle notify — the scheduling call itself is
                    // deduplicated by `scheduled_node_ids`.
                    Unmet::Dispatch(source) => {
                        let dispatched = ctx.await_dispatch(&source);
                        tokio::pin!(dispatched);
                        tokio::select! {
                            biased;
                            () = ctx.await_completion() => return false,
                            () = &mut dispatched => {}
                            () = ctx.await_abort() => return false,
                            () = ctx.await_truncation() => return false,
                        }
                    }
                    Unmet::Completion(source) => {
                        let finished = ctx.await_node_finish(&source);
                        tokio::pin!(finished);
                        tokio::select! {
                            biased;
                            () = ctx.await_completion() => return false,
                            () = &mut finished => {}
                            () = ctx.await_abort() => return false,
                            () = ctx.await_truncation() => return false,
                        }
                    }
                    // In-edge event requirements never name a channel.
                    Unmet::Channel(_) => {}
                }
            }
        }
    }

    /// Register `node_id` as parked on its in-edge events (once) and check
    /// whether that completes a stall.
    fn park_for_events<'a>(
        &self,
        park: &mut Option<ParkGuard<'a>>,
        node_id: &str,
        ctx: &'a Rc<TraceContext>,
    ) {
        if !self.detect_stall {
            return;
        }
        if park.is_none() {
            *park = Some(ctx.park(node_id, ParkedOn::InEdgeEvents));
        }
        self.check_stall(ctx);
    }

    fn compute_firing_gate_us(
        &self,
        node_id: &str,
        ctx: &Rc<TraceContext>,
        gate: &DispatchGate,
    ) -> f64 {
        let node_firable_wall_us = gate.firable_wall_us;
        let mut gate_us = 0.0_f64;
        let finishes = ctx.node_finish_wall_us.borrow();
        let dispatches = ctx.node_dispatch_wall_us.borrow();
        let first_tokens = ctx.node_first_token_wall_us.borrow();
        let scheduler = self.scheduler.borrow();
        // Each incoming edge is an independent deadline, not a delay applied
        // after fan-in becomes ready. Recorded joins carry the full gap only
        // on their previous parent turn; causal child edges carry zero delay.
        // Thus a late child releases the join immediately once it completes.
        for edge in scheduler.incoming_static_edges(node_id) {
            if let Some(delay) = edge.delay_after_predecessor_first_token_us
                && let Some(ft) = first_tokens.get(&edge.source)
            {
                gate_us = gate_us.max(ft + delay);
                continue;
            }
            if let Some(delay) = edge.delay_after_predecessor_us
                && let Some(finish) = finishes.get(&edge.source)
            {
                // Under a recorded fixed schedule the end-to-start gap is a
                // dependency, not a stopwatch started at the predecessor's
                // actual completion: arming it relative to `finish` inherits
                // however late the response landed, and the replay stretches
                // the trace it exists to reproduce. The node's absolute
                // recorded start below is the real target; a late child still
                // releases the join as soon as it completes.
                gate_us = gate_us.max(if self.recorded_schedule.is_fixed_schedule() {
                    *finish
                } else {
                    finish + delay
                });
            }
            if let Some(delay) = edge.min_start_delay_us {
                // A `START` edge's delay is a deadline from when `START`
                // released the node, not a wait that starts once its inputs
                // are ready: a parent re-rooted at its join deadline fires at
                // max(deadline, children complete), never their sum (oracle
                // `join_release_delays_ms`). Other edges keep the firable
                // instant as their origin.
                let origin = if edge.source == START_NODE_ID {
                    gate.scheduled_wall_us
                } else {
                    node_firable_wall_us
                };
                gate_us = gate_us.max(origin + delay);
            }
            if let Some(delay) = edge.delay_after_predecessor_start_us
                && let Some(dispatch) = dispatches.get(&edge.source)
            {
                gate_us = gate_us.max(dispatch + delay);
            }
        }
        drop(scheduler);
        // Read the min-start delay from `node_index` (not the original
        // construction-time graph): a node admitted by `extend_window` in a
        // later streaming window only ever appears there.
        let node_min_start = self
            .node_index
            .borrow()
            .get(node_id)
            .and_then(|node| node.as_llm())
            .and_then(|node| node.min_start_delay_us);
        if let Some(node_min_start) = node_min_start {
            let anchor = match (self.absolute_start_offsets, self.anchor_wall_us.get()) {
                (true, Some(a)) => a,
                _ => node_firable_wall_us,
            };
            gate_us = gate_us.max(anchor + node_min_start);
        }
        // A fixed schedule also floors every node at its own recorded start,
        // not just start roots, so a joined parent releases at
        // `max(children done, absolute recorded target)` exactly as the
        // oracle's `_await_recorded_join_target` does. Construction refused a
        // phase-origin node that carries an offset without its projection.
        let node_index = self.node_index.borrow();
        let metadata = node_index
            .get(node_id)
            .and_then(|node| node.as_llm())
            .map(|node| &node.metadata);
        let recorded_floor_us = |key: &str| {
            metadata
                .and_then(|metadata| metadata.get(key))
                .and_then(serde_json::Value::as_f64)
        };
        match self.recorded_schedule {
            RecordedSchedule::Off => {}
            RecordedSchedule::TraceOrigin => {
                // `arrival_offset_us` is the compiler's warped recorded start
                // relative to the trace's own origin.
                if let Some(recorded_start_us) = recorded_floor_us(ARRIVAL_OFFSET_US_METADATA) {
                    let anchor = match (self.absolute_start_offsets, self.anchor_wall_us.get()) {
                        (true, Some(a)) => a,
                        _ => node_firable_wall_us,
                    };
                    gate_us = gate_us.max(anchor + recorded_start_us);
                }
            }
            RecordedSchedule::PhaseOrigin => {
                if let Some(recorded_wall_us) = recorded_floor_us(RECORDED_START_WALL_US_METADATA) {
                    gate_us = gate_us.max(recorded_wall_us);
                }
            }
        }
        gate_us
    }
}

/// Refuse a [`RecordedSchedule::PhaseOrigin`] node whose recorded offset was
/// never projected onto the phase clock.
///
/// The workload stamps [`RECORDED_START_WALL_US_METADATA`] on every timed node
/// before dispatch; a node carrying only [`ARRIVAL_OFFSET_US_METADATA`] would
/// otherwise replay unfloored, so it fails the trace instead.
fn refuse_unprojected_recorded_starts(
    nodes: &BTreeMap<String, ExecutableGraphNode>,
    recorded_schedule: RecordedSchedule,
) -> Result<(), TraceError> {
    if recorded_schedule != RecordedSchedule::PhaseOrigin {
        return Ok(());
    }
    match nodes.iter().find(|(_, node)| {
        node.as_llm().is_some_and(|node| {
            node.metadata.contains_key(ARRIVAL_OFFSET_US_METADATA)
                && !node.metadata.contains_key(RECORDED_START_WALL_US_METADATA)
        })
    }) {
        Some((node_id, _)) => Err(TraceError::Other(format!(
            "graph node {node_id:?} carries a phase-relative recorded start that was never \
             projected onto the phase clock; the workload must bind its recorded schedule"
        ))),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::materialize::SegmentItemsMaterializer;
    use crate::graph::sink::EchoSink;
    use aiperf_core::clock::driver::drive_sim;
    use aiperf_core::clock::sim_clock::SimClock;
    use aiperf_core::model::exchange::wire::OpenAiChatMessage as Msg;
    use aiperf_core::model::graph::model::{
        Count, END_NODE_ID, NoRequestSpec, ParsedGraph, ReducerName,
    };
    use aiperf_core::segment_store::LayeredSegmentBuilder;
    use async_trait::async_trait;
    use std::sync::Arc;

    struct JoinTimingContent;

    impl crate::graph::recorded_trace::content::RecordedContentSynthesizer for JoinTimingContent {
        fn block_tokens(
            &mut self,
            hashes: &[crate::graph::recorded_trace::BlockHash],
            block_size: usize,
            _: Option<&str>,
        ) -> Result<Vec<u32>, crate::graph::recorded_trace::RecordedTraceError> {
            Ok(vec![1; hashes.len() * block_size])
        }

        fn tail_tokens(&self, count: usize, _: &str) -> Vec<u32> {
            vec![1; count]
        }

        fn decode(
            &self,
            tokens: &[u32],
        ) -> Result<String, crate::graph::recorded_trace::RecordedTraceError> {
            Ok("x".repeat(tokens.len()))
        }
    }

    struct JoinTimingSink {
        handle: Handle,
        parent_duration_ns: i64,
        child_finish_ns: i64,
    }

    #[async_trait(?Send)]
    impl GraphSink<Msg> for JoinTimingSink {
        async fn dispatch(
            &self,
            node_id: &str,
            _: crate::graph::materialize::GraphPrompt,
            _: Option<usize>,
            first: &dyn Fn(),
        ) -> anyhow::Result<GraphReply<Msg>> {
            first();
            let duration = match node_id {
                "parent" => self.parent_duration_ns,
                "child" => self.child_finish_ns - self.handle.now_ns(),
                "decoy" => 60_000_000_000,
                _ => 0,
            };
            self.handle.sleep_ns(duration).await;
            Ok(GraphReply::from_text("response".to_owned()))
        }
    }

    #[test]
    fn recorded_join_simclock_releases_at_parent_deadline_or_late_child_without_extra_gap() {
        use crate::graph::recorded_trace::trie::{
            IdleWarpMode, RecordedGraphLowering, RecordedRequest, lower_recorded_graph,
        };
        for (parent_duration_ns, child_finish_ns, expected_us) in [
            (1_000_000_000, 5_000_000_000, 10_000_000.0),
            (3_000_000_000, 2_000_000_000, 12_000_000.0),
            (3_000_000_000, 20_000_000_000, 20_000_000.0),
        ] {
            let observed = Rc::new(Cell::new(0.0));
            let output = observed.clone();
            drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
                let request =
                    |id: &str, chain: &str, order, start, duration, parent: Option<&str>| {
                        RecordedRequest {
                            node_id: id.into(),
                            chain_id: chain.into(),
                            turn_index: usize::from(id == "resume"),
                            order,
                            hash_ids: vec![1],
                            input_tokens: 16,
                            output_tokens: 1,
                            start_seconds: start,
                            duration_seconds: duration,
                            model: None,
                            streaming: false,
                            ttft_seconds: None,
                            causal_parent_id: parent.map(str::to_owned),
                            async_ancestors: Default::default(),
                            max_tokens: 1,
                            extra_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
                            adapter_metadata: BTreeMap::new(),
                            explicit_tags: None,
                            block_lens: None,
                        }
                    };
                let mut store = LayeredSegmentBuilder::new();
                let graph = lower_recorded_graph(RecordedGraphLowering {
                    suppress_preparation_timing: false,
                    requests: vec![
                        request("parent", "root", 0, 0.0, 1.0, None),
                        request("child", "child-chain", 1, 0.5, 4.5, Some("parent")),
                        // This unrelated request must not gate resume. Its
                        // actual response stays active past the join in every
                        // case and must NOT block it.
                        request("decoy", "decoy-chain", 2, 0.75, 1.0, None),
                        request("resume", "root", 3, 10.0, 1.0, Some("parent")),
                    ],
                    block_size: 16,
                    idle_gap_cap_seconds: None,
                    idle_warp_mode: IdleWarpMode::BusyPeriod,
                    hash_scope: None,
                    tail_scope: "join-acceptance",
                    content: &mut JoinTimingContent,
                    store: &mut store,
                    content_parent_min_match_blocks: None,
                    fork_parent_message_layout: false,
                    emit_prefix_cache_blocks: true,
                })
                .unwrap();
                let executor = TraceExecutor::<Msg>::new(
                    Rc::new(graph),
                    Rc::new(EmptyMaterializer),
                    Rc::new(JoinTimingSink {
                        handle: handle.clone(),
                        parent_duration_ns,
                        child_finish_ns,
                    }),
                    handle.clone(),
                    ExecutorFlags::default(),
                )
                .unwrap();
                let context = executor.build_context(trace("join-acceptance")).unwrap();
                executor.schedule_entries(&context);
                handle.wait_idle().await;
                let finishes = context.node_finish_wall_us.borrow();
                assert_eq!(finishes["parent"], parent_duration_ns as f64 / 1_000.0);
                assert_eq!(finishes["child"], child_finish_ns as f64 / 1_000.0);
                assert!(finishes["decoy"] > expected_us);
                output.set(context.node_dispatch_wall_us.borrow()["resume"]);
            });
            // Late-child case: 20s, NOT child+recorded post-child gap (25s).
            // Early-child case: 12s, anchored on actual parent finish (3s),
            // NOT recorded parent finish (1s) or current fan-in readiness.
            assert_eq!(observed.get(), expected_us);
        }
    }

    #[test]
    fn fixed_schedule_join_releases_at_absolute_recorded_target_not_response_relative() {
        // Red control: under a fixed schedule the joined parent fires
        // at `max(children done, absolute recorded target)`. The relative arm
        // above fires the early-child case at 12s (parent finish 3s plus the
        // recorded 9s gap); the recorded target is 10s, so a slow response must
        // not stretch the replay.
        use crate::graph::recorded_trace::trie::{
            IdleWarpMode, RecordedGraphLowering, RecordedRequest, lower_recorded_graph,
        };
        for (parent_duration_ns, child_finish_ns, expected_us) in [
            (1_000_000_000, 5_000_000_000, 10_000_000.0),
            (3_000_000_000, 2_000_000_000, 10_000_000.0),
            (3_000_000_000, 20_000_000_000, 20_000_000.0),
        ] {
            let observed = Rc::new(Cell::new(0.0));
            let output = observed.clone();
            drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
                let request =
                    |id: &str, chain: &str, order, start, duration, parent: Option<&str>| {
                        RecordedRequest {
                            node_id: id.into(),
                            chain_id: chain.into(),
                            turn_index: usize::from(id == "resume"),
                            order,
                            hash_ids: vec![1],
                            input_tokens: 16,
                            output_tokens: 1,
                            start_seconds: start,
                            duration_seconds: duration,
                            model: None,
                            streaming: false,
                            ttft_seconds: None,
                            causal_parent_id: parent.map(str::to_owned),
                            async_ancestors: Default::default(),
                            max_tokens: 1,
                            extra_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
                            adapter_metadata: BTreeMap::new(),
                            explicit_tags: None,
                            block_lens: None,
                        }
                    };
                let mut store = LayeredSegmentBuilder::new();
                let graph = lower_recorded_graph(RecordedGraphLowering {
                    suppress_preparation_timing: false,
                    requests: vec![
                        request("parent", "root", 0, 0.0, 1.0, None),
                        request("child", "child-chain", 1, 0.5, 4.5, Some("parent")),
                        request("decoy", "decoy-chain", 2, 0.75, 1.0, None),
                        request("resume", "root", 3, 10.0, 1.0, Some("parent")),
                    ],
                    block_size: 16,
                    idle_gap_cap_seconds: None,
                    idle_warp_mode: IdleWarpMode::BusyPeriod,
                    hash_scope: None,
                    tail_scope: "fixed-join-acceptance",
                    content: &mut JoinTimingContent,
                    store: &mut store,
                    content_parent_min_match_blocks: None,
                    fork_parent_message_layout: false,
                    emit_prefix_cache_blocks: true,
                })
                .unwrap();
                let executor = TraceExecutor::<Msg>::new(
                    Rc::new(graph),
                    Rc::new(EmptyMaterializer),
                    Rc::new(JoinTimingSink {
                        handle: handle.clone(),
                        parent_duration_ns,
                        child_finish_ns,
                    }),
                    handle.clone(),
                    ExecutorFlags {
                        absolute_start_offsets: true,
                        recorded_schedule: crate::graph::executor::RecordedSchedule::TraceOrigin,
                        ..Default::default()
                    },
                )
                .unwrap();
                let context = executor
                    .build_context(trace("fixed-join-acceptance"))
                    .unwrap();
                executor.schedule_entries(&context);
                handle.wait_idle().await;
                let finishes = context.node_finish_wall_us.borrow();
                assert_eq!(finishes["parent"], parent_duration_ns as f64 / 1_000.0);
                assert_eq!(finishes["child"], child_finish_ns as f64 / 1_000.0);
                assert!(finishes["decoy"] > expected_us);
                output.set(context.node_dispatch_wall_us.borrow()["resume"]);
            });
            // Early-child case: 10s (the recorded target), NOT 12s.
            assert_eq!(observed.get(), expected_us);
        }
    }

    /// Sink that completes each node after one virtual second, except one tail
    /// node that sleeps an hour of virtual time so the trace stays alive while
    /// earlier replies are inspected.
    struct StagedReplySink {
        handle: Handle,
        reply_bytes: usize,
        tail_node: String,
        tail_duration_ns: i64,
    }

    #[async_trait(?Send)]
    impl GraphSink<Msg> for StagedReplySink {
        async fn dispatch(
            &self,
            node_id: &str,
            _: crate::graph::materialize::GraphPrompt,
            _: Option<usize>,
            first: &dyn Fn(),
        ) -> anyhow::Result<GraphReply<Msg>> {
            first();
            let duration = if node_id == self.tail_node {
                self.tail_duration_ns
            } else {
                1_000_000_000
            };
            self.handle.sleep_ns(duration).await;
            Ok(GraphReply::from_text("z".repeat(self.reply_bytes)))
        }
    }

    /// Retention control for compiler-proven unread outputs: a
    /// multi-node recorded trace is held alive mid-run after several nonempty
    /// replies; the marked arm must retain no payload bytes while readiness,
    /// completion, and cancellation semantics are preserved. The unmarked arm
    /// executes the full-retention path in the same binary and must retain
    /// every payload.
    #[test]
    fn unused_output_channels_drop_reply_payloads_mid_trace_without_blocking_readiness() {
        use crate::graph::recorded_trace::trie::{
            IdleWarpMode, RecordedGraphLowering, RecordedRequest, lower_recorded_graph,
        };
        use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;
        let request = |id: &str, order: usize, start: f64, parent: Option<&str>| RecordedRequest {
            node_id: id.into(),
            chain_id: "chain".into(),
            turn_index: order,
            order,
            hash_ids: (0..=order as i128).collect(),
            input_tokens: 16,
            output_tokens: 8,
            start_seconds: start,
            duration_seconds: 1.0,
            model: None,
            streaming: false,
            ttft_seconds: None,
            causal_parent_id: parent.map(str::to_owned),
            async_ancestors: Default::default(),
            max_tokens: 8,
            extra_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
            adapter_metadata: BTreeMap::new(),
            explicit_tags: None,
            block_lens: None,
        };
        let build_graph = |unused_output: bool| {
            let mut store = LayeredSegmentBuilder::new();
            let mut graph = lower_recorded_graph(RecordedGraphLowering {
                suppress_preparation_timing: false,
                requests: vec![
                    request("turn_0", 0, 0.0, None),
                    request("turn_1", 1, 1.0, Some("turn_0")),
                    request("turn_2", 2, 2.0, Some("turn_1")),
                ],
                block_size: 16,
                idle_gap_cap_seconds: None,
                idle_warp_mode: IdleWarpMode::BusyPeriod,
                hash_scope: None,
                tail_scope: "unused-output",
                content: &mut JoinTimingContent,
                store: &mut store,
                content_parent_min_match_blocks: None,
                fork_parent_message_layout: false,
                emit_prefix_cache_blocks: true,
            })
            .unwrap();
            for spec in Arc::make_mut(&mut graph.state).values_mut() {
                spec.unused_output = unused_output;
            }
            graph
        };
        let channel_json_bytes = |context: &Rc<TraceContext>| -> u64 {
            context
                .store
                .memory_footprint()
                .components
                .iter()
                .filter(|row| row.name.starts_with("graph.channel.json."))
                .map(|row| row.accounted_bytes)
                .sum()
        };
        for unused_output in [true, false] {
            let graph = build_graph(unused_output);
            let observed = Rc::new(Cell::new((false, false, false, 0_u64)));
            let output = observed.clone();
            drive_sim(Rc::new(SimClock::new()), move |handle: Handle| {
                let graph = graph.clone();
                let output = output.clone();
                async move {
                    let executor = TraceExecutor::<Msg>::new(
                        Rc::new(graph),
                        Rc::new(EmptyMaterializer),
                        Rc::new(StagedReplySink {
                            handle: handle.clone(),
                            reply_bytes: 8192,
                            tail_node: "turn_2".into(),
                            tail_duration_ns: 3_600_000_000_000,
                        }),
                        handle.clone(),
                        ExecutorFlags::default(),
                    )
                    .unwrap();
                    let context = executor.build_context(trace("unused-output")).unwrap();
                    executor.schedule_entries(&context);
                    // turn_0 and turn_1 complete at ~1s/~2s of virtual time;
                    // turn_2 sleeps for an hour. Wake mid-trace at 5s.
                    handle.sleep_ns(5_000_000_000).await;
                    {
                        let completed = context.completed_node_ids.borrow();
                        // Readiness over elided payloads: each continuation was
                        // gated on its predecessor's output-channel arrival.
                        assert!(completed.contains("turn_0"));
                        assert!(completed.contains("turn_1"));
                        assert!(!completed.contains("turn_2"));
                    }
                    if unused_output {
                        assert!(matches!(
                            context.store.snapshot(),
                            Err(crate::graph::channel_store::StoreError::UnusedOutputRead { .. })
                        ));
                    } else {
                        let snapshot = context.store.snapshot().unwrap();
                        assert!(snapshot["turn_0_out"].as_value().is_some());
                        assert!(snapshot["turn_1_out"].as_value().is_some());
                    }
                    let json_bytes = channel_json_bytes(&context);
                    output.set((true, unused_output, false, json_bytes));
                    // Cancellation over elided channels: aborting wakes the
                    // in-flight tail node and drains the trace without hanging.
                    context.set_abort(TraceError::Other("test abort".into()));
                    handle.wait_idle().await;
                    assert!(context.is_aborted());
                    output.set((true, unused_output, true, json_bytes));
                }
            });
            let (inspected, was_unused, drained, json_bytes) = observed.get();
            assert!(inspected);
            assert!(drained, "abort must drain the mid-trace run");
            if was_unused {
                assert_eq!(
                    json_bytes, 0,
                    "marked channels must retain no payload bytes mid-trace"
                );
            } else {
                assert!(
                    json_bytes >= 2 * 8192,
                    "unmarked control must retain both reply payloads, got {json_bytes}"
                );
            }
        }
    }

    struct PhaseActivitySink {
        handle: Handle,
        phase: Arc<crate::timing::replay_idle::PhaseIdleWatchdog>,
        response_ns: i64,
    }

    #[async_trait(?Send)]
    impl GraphSink<Msg> for PhaseActivitySink {
        async fn dispatch(
            &self,
            _: &str,
            _: crate::graph::materialize::GraphPrompt,
            _: Option<usize>,
            first: &dyn Fn(),
        ) -> anyhow::Result<GraphReply<Msg>> {
            self.phase.on_arrival();
            first();
            self.handle.sleep_ns(self.response_ns).await;
            self.phase.on_terminal(self.handle.now_ns());
            Ok(GraphReply::from_text("response".to_owned()))
        }
    }

    #[test]
    fn phase_system_watchdog_preserves_busy_gap_and_uniform_cross_worker_spacing() {
        for is_busy in [true, false] {
            let observations = Rc::new(RefCell::new(Vec::new()));
            let output = observations.clone();
            drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
                let phase = crate::timing::replay_idle::PhaseIdleWatchdog::new(
                    10_000_000_000,
                    2,
                    crate::timing::replay_idle::PhaseIdleOrigin::Fixed(handle.now_ns()),
                );
                let build = |worker, delay_us, response_ns| {
                    let mut graph = single_node_graph();
                    Arc::make_mut(&mut graph.nodes)
                        .get_mut("a")
                        .unwrap()
                        .as_llm_mut()
                        .unwrap()
                        .min_start_delay_us = Some(delay_us);
                    let executor = TraceExecutor::<Msg>::new(
                        Rc::new(graph),
                        Rc::new(EmptyMaterializer),
                        Rc::new(PhaseActivitySink {
                            handle: handle.clone(),
                            phase: phase.clone(),
                            response_ns,
                        }),
                        handle.clone(),
                        ExecutorFlags::default(),
                    )
                    .unwrap();
                    executor.set_phase_replay_timers(phase.worker(worker).unwrap());
                    executor
                };
                let lane_a = build(0, 20_000_000.0, 0);
                let lane_b = build(
                    1,
                    if is_busy { 0.0 } else { 25_000_000.0 },
                    if is_busy { 15_000_000_000 } else { 0 },
                );
                let a = lane_a.build_context(trace("a")).unwrap();
                let b = lane_b.build_context(trace("b")).unwrap();
                lane_a.schedule_entries(&a);
                lane_b.schedule_entries(&b);
                handle.wait_idle().await;
                output.borrow_mut().extend([
                    a.node_dispatch_wall_us.borrow()["a"],
                    b.node_dispatch_wall_us.borrow()["a"],
                ]);
            });
            assert_eq!(
                *observations.borrow(),
                if is_busy {
                    vec![20_000_000.0, 0.0]
                } else {
                    vec![10_000_000.0, 15_000_000.0]
                }
            );
        }
    }

    #[test]
    fn handoff_keeps_full_thirty_second_offset_after_eight_second_early_return() {
        let observed = Rc::new(Cell::new(0.0));
        let output = observed.clone();
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let phase = crate::timing::replay_idle::PhaseIdleWatchdog::new(
                i64::MAX,
                1,
                crate::timing::replay_idle::PhaseIdleOrigin::Fixed(0),
            );
            let build_warmup = |response_ns| {
                TraceExecutor::<Msg>::new(
                    Rc::new(single_node_graph()),
                    Rc::new(EmptyMaterializer),
                    Rc::new(PhaseActivitySink {
                        handle: handle.clone(),
                        phase: phase.clone(),
                        response_ns,
                    }),
                    handle.clone(),
                    ExecutorFlags::default(),
                )
                .unwrap()
            };
            let root_warmup = build_warmup(8_000_000_000);
            let sibling_warmup = build_warmup(16_000_000_000);
            root_warmup.schedule_entries(&root_warmup.build_context(trace("root-warmup")).unwrap());
            sibling_warmup.schedule_entries(
                &sibling_warmup
                    .build_context(trace("sibling-warmup"))
                    .unwrap(),
            );
            handle.wait_idle().await;
            assert_eq!(handle.now_ns(), 16_000_000_000);
            let mut graph = GraphRecord::default();
            for (id, arrival) in [("n0", 0), ("n1", 30_000_000)] {
                let mut node = llm_node(&format!("{id}_out"));
                node.as_llm_mut()
                    .unwrap()
                    .metadata
                    .insert("arrival_offset_us".to_owned(), serde_json::json!(arrival));
                Arc::make_mut(&mut graph.nodes).insert(id.to_owned(), node);
                Arc::make_mut(&mut graph.state).insert(
                    format!("{id}_out"),
                    ChannelSpec {
                        channel_type: ChannelType::Text,
                        reducer: ReducerName::Overwrite,
                        unused_output: false,
                    },
                );
            }
            let mut next = static_edge("n0", "n1");
            next.delay_after_predecessor_us = Some(30_000_000.0);
            graph.edges = vec![static_edge(START_NODE_ID, "n0"), next];
            let chopped = crate::graph::snapshot::chop_trie_at_frontier(
                &aiperf_core::model::graph::model::ParsedGraph {
                    graph,
                    ..Default::default()
                },
                0.0,
                &std::collections::HashSet::from(["n0".to_owned()]),
            );
            let profile_origin = handle.now_ns();
            let executor = TraceExecutor::<Msg>::new(
                Rc::new(chopped.graph),
                Rc::new(EmptyMaterializer),
                Rc::new(EchoSink),
                handle.clone(),
                ExecutorFlags {
                    absolute_start_offsets: true,
                    ..Default::default()
                },
            )
            .unwrap();
            let context = executor.build_context(trace("profiling")).unwrap();
            executor.schedule_entries(&context);
            handle.wait_idle().await;
            assert!(!context.completed_node_ids.borrow().contains("n0"));
            output
                .set(context.node_dispatch_wall_us.borrow()["n1"] - profile_origin as f64 / 1000.0);
        });
        assert_eq!(
            observed.get(),
            30_000_000.0,
            "elapsed warmup drain cannot shorten the replay offset to 22s"
        );
    }

    #[test]
    fn profiling_tree_watchdog_advances_idle_root_without_warping_sibling_or_warmup() {
        let observations = Rc::new(RefCell::new(Vec::new()));
        let output = observations.clone();
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let build = |gap_us: f64, phase| {
                let mut graph = single_node_graph();
                Arc::make_mut(&mut graph.state).insert(
                    "ob".to_owned(),
                    ChannelSpec {
                        channel_type: ChannelType::Text,
                        reducer: ReducerName::Overwrite,
                        unused_output: false,
                    },
                );
                Arc::make_mut(&mut graph.nodes).insert("b".to_owned(), llm_node("ob"));
                let mut edge = static_edge("a", "b");
                edge.delay_after_predecessor_us = Some(gap_us);
                graph.edges.push(edge);
                TraceExecutor::<Msg>::new_with_policies_and_dispatch_context(
                    Rc::new(graph),
                    Rc::new(EmptyMaterializer),
                    Rc::new(EchoSink),
                    Rc::new(NoopNodeDispatchPolicy),
                    Rc::new(ResilientNodeFailurePolicy),
                    handle.clone(),
                    ExecutorFlags {
                        trace_idle_gap_cap_ms: Some(5000.0),
                        ..Default::default()
                    },
                    phase,
                    TraceSubphase::Profiling,
                )
                .unwrap()
            };
            let idle = build(100_000_000.0, Phase::Profiling);
            let sibling = build(50_000.0, Phase::Profiling);
            let warmup = build(100_000_000.0, Phase::Warmup);
            let contexts = [
                idle.build_context(trace("idle")).unwrap(),
                sibling.build_context(trace("sibling")).unwrap(),
                warmup.build_context(trace("warmup")).unwrap(),
            ];
            idle.schedule_entries(&contexts[0]);
            sibling.schedule_entries(&contexts[1]);
            warmup.schedule_entries(&contexts[2]);
            handle.wait_idle().await;
            for context in contexts {
                output.borrow_mut().push(
                    context.node_dispatch_wall_us.borrow()["b"]
                        - context.node_finish_wall_us.borrow()["a"],
                );
            }
        });
        assert_eq!(
            *observations.borrow(),
            vec![5_000_000.0, 50_000.0, 100_000_000.0]
        );
    }

    /// A sibling trace is already parked for five minutes when a mid-chain
    /// request spends the last permit. Only its scheduling stops: the admitted
    /// reply still publishes, and timing-warmup work retains the full delay.
    #[test]
    fn spent_budget_stops_parked_schedulers_but_drains_requests_and_preserves_warmup() {
        use crate::graph::policy::{
            CompositeNodeDispatchPolicy, DagChildTruncationLedger, GraphRequestBudget,
            RequestBudgetNodePolicy, StopConditionNodePolicy,
        };
        use crate::timing::{RunState, StopChecker, StopConfig};

        for online in [false, true] {
            for warmup in [false, true] {
                let clock = Rc::new(SimClock::new());
                let run_clock = clock.clone();
                let outcome = drive_sim(clock, move |handle: Handle| async move {
                    let budget = GraphRequestBudget::new(2);
                    let truncations = DagChildTruncationLedger::default();
                    let cap: Rc<dyn NodeDispatchPolicy> = if online {
                        Rc::new(StopConditionNodePolicy::new(
                            Arc::new(StopChecker::new(&StopConfig::default())),
                            RunState::default().into_shared(),
                            run_clock,
                            truncations.clone(),
                            Some(budget.clone()),
                            None,
                        ))
                    } else {
                        Rc::new(RequestBudgetNodePolicy::new(
                            budget.clone(),
                            truncations.clone(),
                        ))
                    };
                    let policy = Rc::new(CompositeNodeDispatchPolicy::new(vec![
                        Rc::new(NoopNodeDispatchPolicy),
                        cap,
                    ]));
                    let build = |graph| {
                        TraceExecutor::<Msg>::new_with_policies(
                            Rc::new(graph),
                            Rc::new(EmptyMaterializer),
                            Rc::new(StagedReplySink {
                                handle: handle.clone(),
                                reply_bytes: 1,
                                tail_node: String::new(),
                                tail_duration_ns: 0,
                            }),
                            policy.clone(),
                            Rc::new(ResilientNodeFailurePolicy),
                            handle.clone(),
                            ExecutorFlags::default(),
                        )
                        .unwrap()
                    };
                    let mut parked_graph = single_node_graph();
                    Arc::make_mut(&mut parked_graph.nodes)
                        .get_mut("a")
                        .unwrap()
                        .as_llm_mut()
                        .unwrap()
                        .min_start_delay_us = Some(300_000_000.0);
                    let parked = build(parked_graph.clone());
                    let parked_ctx = parked.build_context(trace("parked")).unwrap();
                    parked.schedule_entries(&parked_ctx);
                    let warmup_ctx = warmup.then(|| {
                        let executor = build(parked_graph);
                        let context = executor.build_context(trace("paced::warmup")).unwrap();
                        executor.schedule_entries(&context);
                        context
                    });
                    let mut chain = single_node_graph();
                    for id in ["b", "c"] {
                        Arc::make_mut(&mut chain.nodes)
                            .insert(id.into(), llm_node(&format!("o{id}")));
                        Arc::make_mut(&mut chain.state)
                            .insert(format!("o{id}"), ChannelSpec::default());
                    }
                    chain
                        .edges
                        .extend([static_edge("a", "b"), static_edge("b", "c")]);
                    let active = build(chain);
                    let active_ctx = active.build_context(trace("active")).unwrap();
                    active.schedule_entries(&active_ctx);
                    handle.wait_idle().await;

                    assert_eq!(budget.issued(), 2);
                    assert_eq!(active_ctx.node_dispatch_wall_us.borrow().len(), 2);
                    assert!(!active_ctx.scheduled_node_ids.borrow().contains("c"));
                    assert_eq!(active_ctx.node_finish_wall_us.borrow()["b"], 2_000_000.0);
                    assert!(
                        active_ctx.store.snapshot().unwrap()["ob"]
                            .as_value()
                            .is_some()
                    );
                    assert!(parked_ctx.node_dispatch_wall_us.borrow().is_empty());
                    assert!(truncations.take("parked"));
                    assert!(truncations.take("active"));
                    assert!(!truncations.take("active"), "ledger is consumed once");
                    assert!(!truncations.take("paced::warmup"));
                    if let Some(context) = warmup_ctx {
                        assert_eq!(context.node_dispatch_wall_us.borrow()["a"], 300_000_000.0);
                        assert_eq!(handle.now_ns(), 301_000_000_000);
                    } else {
                        assert_eq!(
                            handle.now_ns(),
                            2_000_000_000,
                            "drain must not advance through the parked 300-second delay"
                        );
                    }
                });
                assert!(!outcome.deadlocked);
            }
        }
    }

    /// Poll the producer before its consumer after truncation so the consumer
    /// sees both an orphaned input and the stop latch ready in the same poll.
    #[test]
    fn budget_truncation_beats_orphan_error_and_preserves_inflight_sibling() {
        use crate::graph::policy::{
            DagChildTruncationLedger, GraphRequestBudget, RequestBudgetNodePolicy,
        };
        use aiperf_core::model::graph::model::{ChannelRequirement, Count};

        let outcome = drive_sim(Rc::new(SimClock::new()), |handle: Handle| async move {
            let mut graph = single_node_graph();
            for id in ["b", "c"] {
                Arc::make_mut(&mut graph.nodes).insert(id.into(), llm_node(&format!("o{id}")));
                Arc::make_mut(&mut graph.state).insert(format!("o{id}"), ChannelSpec::default());
            }
            Arc::make_mut(&mut graph.nodes)
                .get_mut("b")
                .unwrap()
                .as_llm_mut()
                .unwrap()
                .min_start_delay_us = Some(300_000_000.0);
            Arc::make_mut(&mut graph.nodes)
                .get_mut("c")
                .unwrap()
                .as_llm_mut()
                .unwrap()
                .inputs
                .push(ChannelRequirement {
                    channel: "ob".into(),
                    count: Count::N(1),
                });
            let budget = GraphRequestBudget::new(1);
            let truncations = DagChildTruncationLedger::default();
            let policy = Rc::new(RequestBudgetNodePolicy::new(
                budget.clone(),
                truncations.clone(),
            ));
            let executor = TraceExecutor::<Msg>::new_with_policies(
                Rc::new(graph),
                Rc::new(EmptyMaterializer),
                Rc::new(StagedReplySink {
                    handle: handle.clone(),
                    reply_bytes: 1,
                    tail_node: "a".into(),
                    tail_duration_ns: 2_000_000_000,
                }),
                policy.clone(),
                Rc::new(ResilientNodeFailurePolicy),
                handle.clone(),
                ExecutorFlags::default(),
            )
            .unwrap();
            let context = executor.build_context(trace("same-trace")).unwrap();
            let sibling = executor.clone().fire("a".into(), context.clone());
            let producer = executor.clone().fire("b".into(), context.clone());
            let consumer = executor.clone().fire("c".into(), context.clone());
            tokio::pin!(sibling, producer, consumer);
            assert!(futures::poll!(&mut producer).is_pending());
            assert!(futures::poll!(&mut consumer).is_pending());
            assert!(futures::poll!(&mut sibling).is_pending());
            assert!(policy.truncate_if_budget_spent(&context.trace_id));
            context.set_truncated();
            producer.await;
            consumer.await;
            assert!(
                !context.is_aborted(),
                "orphan error must not override truncation"
            );
            assert!(futures::poll!(&mut sibling).is_pending());
            sibling.await;
            assert_eq!(handle.now_ns(), 2_000_000_000);
            assert_eq!(budget.issued(), 1);
            assert_eq!(context.node_dispatch_wall_us.borrow().len(), 1);
            assert_eq!(context.node_finish_wall_us.borrow()["a"], 2_000_000.0);
            assert!(context.store.snapshot().unwrap()["oa"].as_value().is_some());
            assert!(truncations.take("same-trace"));
        });
        assert!(!outcome.deadlocked);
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

    fn llm_node(output: &str) -> ExecutableGraphNode {
        ExecutableGraphNode::Llm(LlmNode {
            output: output.to_string(),
            streaming: true,
            inputs: Vec::new(),
            min_start_delay_us: None,
            max_tokens: None,
            program: Default::default(),
            request: None,
            recorded_assistant_response: None,
            current_turn_messages: None,
            metadata: BTreeMap::new(),
        })
    }

    fn static_edge(source: &str, target: &str) -> StaticEdge {
        StaticEdge {
            source: source.to_string(),
            target: target.to_string(),
            delay_after_predecessor_us: None,
            min_start_delay_us: None,
            delay_after_predecessor_start_us: None,
            delay_after_predecessor_first_token_us: None,
        }
    }

    fn build_executor(graph: GraphRecord, handle: Handle) -> Rc<TraceExecutor<Msg>> {
        TraceExecutor::<Msg>::new(
            Rc::new(graph),
            Rc::new(EmptyMaterializer),
            Rc::new(EchoSink),
            handle,
            ExecutorFlags::default(),
        )
        .unwrap()
    }

    fn trace(id: &str) -> TraceRecord {
        TraceRecord {
            id: id.to_string(),
            graph_ref: None,
            initial_state: BTreeMap::new(),
        }
    }

    /// A single-node graph (`a`), the common window-1 starting point for the
    /// `extend_window` tests below.
    fn single_node_graph() -> GraphRecord {
        let mut graph = GraphRecord::default();
        Arc::make_mut(&mut graph.state).insert(
            "oa".to_string(),
            ChannelSpec {
                channel_type: ChannelType::Text,
                reducer: ReducerName::Overwrite,
                unused_output: false,
            },
        );
        Arc::make_mut(&mut graph.nodes).insert("a".to_string(), llm_node("oa"));
        graph.edges.push(static_edge(START_NODE_ID, "a"));
        graph
    }

    /// The single-node graph with `a` carrying only a phase-relative
    /// `arrival_offset_us`, and optionally its projected wall target.
    fn offset_only_graph(projected: bool) -> GraphRecord {
        let mut graph = single_node_graph();
        let metadata = &mut Arc::make_mut(&mut graph.nodes)
            .get_mut("a")
            .and_then(ExecutableGraphNode::as_llm_mut)
            .expect("node a is an LLM node")
            .metadata;
        metadata.insert(ARRIVAL_OFFSET_US_METADATA.into(), serde_json::json!(1_000));
        if projected {
            metadata.insert(
                RECORDED_START_WALL_US_METADATA.into(),
                serde_json::json!(1_000),
            );
        }
        graph
    }

    const UNPROJECTED_REFUSAL: &str = "graph node \"a\" carries a phase-relative recorded start \
         that was never projected onto the phase clock; the workload must bind its recorded \
         schedule";

    /// A `PhaseOrigin` executor refuses a timed node that the workload never
    /// projected onto the phase clock, at construction and when a later window
    /// adds one, instead of replaying it unfloored. Controls: the projected
    /// node, and the same unprojected node under `TraceOrigin`, are admitted.
    #[test]
    fn phase_origin_executor_refuses_an_unprojected_recorded_start() {
        let refusals = Rc::new(RefCell::new(Vec::new()));
        let observed = refusals.clone();
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let build = |graph: GraphRecord, recorded_schedule| {
                TraceExecutor::<Msg>::new(
                    Rc::new(graph),
                    Rc::new(EmptyMaterializer),
                    Rc::new(EchoSink),
                    handle.clone(),
                    ExecutorFlags {
                        recorded_schedule,
                        ..Default::default()
                    },
                )
            };
            observed.borrow_mut().push(
                build(offset_only_graph(false), RecordedSchedule::PhaseOrigin)
                    .err()
                    .expect("an unprojected phase-origin node is refused")
                    .to_string(),
            );
            build(offset_only_graph(true), RecordedSchedule::PhaseOrigin)
                .expect("a projected node is admitted");
            build(offset_only_graph(false), RecordedSchedule::TraceOrigin)
                .expect("a trace-origin offset needs no projection");

            let executor = build(single_node_graph(), RecordedSchedule::PhaseOrigin)
                .expect("an untimed graph is admitted");
            let context = executor.build_context(trace("window")).unwrap();
            let staged = Arc::unwrap_or_clone(offset_only_graph(false).nodes);
            observed.borrow_mut().push(
                executor
                    .extend_window(
                        &context,
                        staged,
                        Vec::new(),
                        BTreeMap::new(),
                        BTreeMap::new(),
                        Default::default(),
                        Default::default(),
                    )
                    .expect_err("a staged unprojected node is refused")
                    .to_string(),
            );
        });
        assert_eq!(*refusals.borrow(), [UNPROJECTED_REFUSAL; 2]);
    }

    struct NoRequestSink {
        handle: Handle,
        child_delay_ns: i64,
        requests: Cell<usize>,
        events: RefCell<Vec<String>>,
    }

    impl NoRequestSink {
        fn new(handle: Handle, child_delay_ns: i64) -> Self {
            Self {
                handle,
                child_delay_ns,
                requests: Cell::new(0),
                events: RefCell::new(Vec::new()),
            }
        }
    }

    #[async_trait(?Send)]
    impl GraphSink<Msg> for NoRequestSink {
        async fn dispatch(
            &self,
            node_id: &str,
            _: crate::graph::materialize::GraphPrompt,
            _: Option<usize>,
            first: &dyn Fn(),
        ) -> anyhow::Result<GraphReply<Msg>> {
            self.requests.set(self.requests.get() + 1);
            self.events.borrow_mut().push(format!("request:{node_id}"));
            first();
            self.handle.sleep_ns(self.child_delay_ns).await;
            Ok(GraphReply::from_text("child response".to_owned()))
        }

        fn record_parent_suspended(&self, node_id: &str, _: Phase, _: TraceSubphase) {
            self.events
                .borrow_mut()
                .push(format!("suspended:{node_id}"));
        }

        fn record_no_request_ready(
            &self,
            node_id: &str,
            _: &NoRequestNode,
            _: Phase,
            _: TraceSubphase,
        ) {
            self.events.borrow_mut().push(format!("ready:{node_id}"));
        }

        fn record_no_request_dispatched(
            &self,
            node_id: &str,
            _: &NoRequestNode,
            _: Phase,
            _: TraceSubphase,
        ) {
            self.events
                .borrow_mut()
                .push(format!("dispatched:{node_id}"));
        }
    }

    fn control_node(
        output: &str,
        think_time: Option<ThinkTimeSpec>,
        round_index: Option<usize>,
        is_graph_entry: bool,
        is_graph_terminal: bool,
    ) -> ExecutableGraphNode {
        ExecutableGraphNode::NoRequest(NoRequestNode {
            output: output.to_owned(),
            inputs: Vec::new(),
            control: NoRequestSpec {
                think_time,
                round_index,
                is_graph_entry,
                is_graph_terminal,
            },
            metadata: BTreeMap::new(),
        })
    }

    #[test]
    fn no_request_spine_waits_after_readiness_and_never_dispatches_gate_requests() {
        let observed = Rc::new(RefCell::new(None));
        let output = observed.clone();
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let sink_for_test = Rc::new(NoRequestSink::new(handle.clone(), 1_000_000));
            let mut graph = GraphRecord::default();
            for channel in ["entry-control", "join-control", "terminal-control"] {
                Arc::make_mut(&mut graph.state).insert(
                    channel.to_owned(),
                    ChannelSpec {
                        channel_type: ChannelType::Text,
                        reducer: ReducerName::Overwrite,
                        unused_output: false,
                    },
                );
            }
            Arc::make_mut(&mut graph.state).insert(
                "child-output".to_owned(),
                ChannelSpec {
                    channel_type: ChannelType::Messages,
                    reducer: ReducerName::AddMessages,
                    unused_output: false,
                },
            );
            Arc::make_mut(&mut graph.nodes).insert(
                "entry".to_owned(),
                control_node(
                    "entry-control",
                    Some(ThinkTimeSpec {
                        median_ms: 50.0,
                        sigma: None,
                        min_ms: None,
                        max_ms: None,
                    }),
                    Some(0),
                    true,
                    false,
                ),
            );
            Arc::make_mut(&mut graph.nodes).insert("child".to_owned(), llm_node("child-output"));
            let mut join = control_node(
                "join-control",
                Some(ThinkTimeSpec {
                    median_ms: 25.0,
                    sigma: None,
                    min_ms: None,
                    max_ms: None,
                }),
                Some(1),
                false,
                false,
            );
            let ExecutableGraphNode::NoRequest(join_node) = &mut join else {
                panic!("unexpected test case")
            };
            join_node.inputs.push(ChannelRequirement {
                channel: "child-output".to_owned(),
                count: Count::N(1),
            });
            Arc::make_mut(&mut graph.nodes).insert("join".to_owned(), join);
            Arc::make_mut(&mut graph.nodes).insert(
                "terminal".to_owned(),
                control_node("terminal-control", None, None, false, true),
            );
            graph.edges = vec![
                static_edge(START_NODE_ID, "entry"),
                static_edge("entry", "child"),
                static_edge("entry", "join"),
                static_edge("join", "terminal"),
                static_edge("terminal", END_NODE_ID),
            ];
            let executor = TraceExecutor::<Msg>::new(
                Rc::new(graph),
                Rc::new(EmptyMaterializer),
                sink_for_test.clone(),
                handle.clone(),
                ExecutorFlags::default(),
            )
            .unwrap();
            let context = executor.build_context(trace("root::instance-7")).unwrap();
            executor.schedule_entries(&context);
            handle.wait_idle().await;
            *output.borrow_mut() = Some((
                handle.now_ns(),
                context.node_dispatch_wall_us.borrow().clone(),
                context.node_finish_wall_us.borrow().clone(),
                sink_for_test.events.borrow().clone(),
                sink_for_test.requests.get(),
            ));
        });
        let (idle_ns, dispatches, finishes, events, requests) =
            observed.borrow_mut().take().unwrap();
        assert_eq!(requests, 1, "only the child is an inference request");
        assert_eq!(idle_ns, 76_000_000);
        assert_eq!(dispatches["entry"], 50_000.0);
        assert_eq!(dispatches["child"], 50_000.0);
        assert_eq!(dispatches["join"], 76_000.0);
        assert_eq!(dispatches["terminal"], 76_000.0);
        assert_eq!(finishes["terminal"], 76_000.0);
        assert_eq!(
            events
                .iter()
                .filter(|event| event.as_str() == "suspended:join")
                .count(),
            1,
            "the first post-spawn join genuinely blocks on its child: {events:?}"
        );
        assert!(
            !events.iter().any(|event| event == "suspended:terminal"),
            "an already-ready terminal join is not a suspension: {events:?}"
        );
        let position = |expected: &str| {
            events
                .iter()
                .position(|event| event == expected)
                .unwrap_or_else(|| panic!("missing {expected}: {events:?}"))
        };
        assert!(position("ready:entry") < position("dispatched:entry"));
        assert!(position("ready:join") < position("dispatched:join"));
        assert!(position("ready:terminal") == position("dispatched:terminal") - 1);
        assert!(position("dispatched:entry") < position("request:child"));
    }

    #[test]
    fn chopped_request_free_gate_has_finite_start_and_preserves_think_time() {
        let observed = Rc::new(RefCell::new(None));
        let output = observed.clone();
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let sink = Rc::new(NoRequestSink::new(handle.clone(), 0));
            let mut graph = GraphRecord::default();
            for channel in ["entry-control", "terminal-control"] {
                Arc::make_mut(&mut graph.state).insert(
                    channel.to_owned(),
                    ChannelSpec {
                        channel_type: ChannelType::Text,
                        reducer: ReducerName::Overwrite,
                        unused_output: false,
                    },
                );
            }
            Arc::make_mut(&mut graph.nodes).insert(
                "entry".to_owned(),
                control_node(
                    "entry-control",
                    Some(ThinkTimeSpec {
                        median_ms: 50.0,
                        sigma: None,
                        min_ms: None,
                        max_ms: None,
                    }),
                    Some(0),
                    true,
                    false,
                ),
            );
            Arc::make_mut(&mut graph.nodes).insert(
                "terminal".to_owned(),
                control_node("terminal-control", None, None, false, true),
            );
            graph.edges = vec![
                static_edge(START_NODE_ID, "entry"),
                static_edge("entry", "terminal"),
                static_edge("terminal", END_NODE_ID),
            ];
            let parsed = ParsedGraph {
                graph,
                ..Default::default()
            };
            let chopped = crate::graph::snapshot::chop_trie_at_frontier(
                &parsed,
                1_000_000.0,
                &std::collections::HashSet::new(),
            );
            assert!(
                chopped
                    .graph
                    .edges
                    .iter()
                    .all(|edge| { edge.min_start_delay_us.is_none_or(f64::is_finite) })
            );
            let entry_start = chopped
                .graph
                .edges
                .iter()
                .find(|edge| edge.source == START_NODE_ID && edge.target == "entry")
                .unwrap();
            assert_eq!(entry_start.min_start_delay_us, Some(0.0));

            let executor = TraceExecutor::<Msg>::new(
                Rc::new(chopped.graph),
                Rc::new(EmptyMaterializer),
                sink.clone(),
                handle.clone(),
                ExecutorFlags::default(),
            )
            .unwrap();
            let context = executor.build_context(trace("root::instance-7")).unwrap();
            executor.schedule_entries(&context);
            handle.wait_idle().await;
            *output.borrow_mut() = Some((
                handle.now_ns(),
                context.node_dispatch_wall_us.borrow().clone(),
                sink.events.borrow().clone(),
                sink.requests.get(),
            ));
        });
        let (idle_ns, dispatches, events, requests) = observed.borrow_mut().take().unwrap();
        assert_eq!(requests, 0, "request-free gates never mint inference calls");
        assert_eq!(idle_ns, 50_000_000);
        assert_eq!(dispatches["entry"], 50_000.0);
        assert_eq!(dispatches["terminal"], 50_000.0);
        assert!(events.contains(&"dispatched:entry".to_owned()));
        assert!(events.contains(&"dispatched:terminal".to_owned()));
    }

    #[test]
    fn chopped_lowered_orchestrator_keeps_live_child_join_and_think_time() {
        use crate::dataset::graph_input_config::GraphInputConfig;
        use crate::dataset::loader::{DatasetSource, LoadConfig};
        use aiperf_core::model::graph::input::TURN_TIMESTAMP_METADATA;
        use aiperf_core::tokenizers::TiktokenTokenizer;
        use serde_json::json;

        let turn = |text: &str, ms: u64| json!({"messages":[{"role":"user","content":text}],"timestamp":ms,"max_tokens":4});
        let records = json!([
            {
                "session_id":"root",
                "orchestrator":true,
                "rounds":[
                    {"spawns":["child"],"think_time_ms":50.0},
                    {"spawns":["seed"],"think_time_ms":25.0}
                ]
            },
            {"session_id":"seed","turns":[turn("seed", 1_000)]},
            {"session_id":"child","turns":[turn("c0", 1_000), turn("c1", 16_000)]},
        ]);
        let bundle = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(crate::graph::input::compile_dag_jsonl_input(
                GraphInputConfig {
                    load: LoadConfig::new(DatasetSource::Inline(records)),
                    root_limit: None,
                },
                &TiktokenTokenizer::builtin(),
            ))
            .unwrap();
        let mut graph = bundle.programs[0].profiling.graph.clone();
        for node in Arc::make_mut(&mut graph.nodes).values_mut() {
            let Some(node) = node.as_llm_mut() else {
                continue;
            };
            let ms = node.metadata[TURN_TIMESTAMP_METADATA].as_f64().unwrap();
            node.metadata.insert(
                "arrival_offset_us".to_owned(),
                serde_json::json!(ms * 1_000.0),
            );
        }
        let parsed = ParsedGraph {
            graph,
            ..Default::default()
        };
        let chopped = crate::graph::snapshot::chop_trie_at_frontier(
            &parsed,
            15_500_000.0,
            &std::collections::HashSet::new(),
        )
        .graph;
        let child = chopped
            .nodes
            .iter()
            .find_map(|(nid, node)| {
                node.as_llm().and_then(|node| {
                    (node.metadata["conversation_id"] == "child"
                        && node.metadata["turn_index"] == 1)
                        .then_some(nid.clone())
                })
            })
            .expect("the child's second turn survives the frontier");
        let gate = |round_index| {
            chopped
                .nodes
                .iter()
                .find_map(|(nid, node)| match node {
                    ExecutableGraphNode::NoRequest(node)
                        if node.control.round_index == Some(round_index) =>
                    {
                        Some(nid.clone())
                    }
                    _ => None,
                })
                .unwrap_or_else(|| panic!("orchestrator round {round_index} survives"))
        };
        let entry = gate(0);
        let join = gate(1);
        let terminal = chopped
            .nodes
            .iter()
            .find_map(|(nid, node)| match node {
                ExecutableGraphNode::NoRequest(node) if node.control.is_graph_terminal => {
                    Some(nid.clone())
                }
                _ => None,
            })
            .expect("the terminal control survives");
        assert_eq!(chopped.nodes.len(), 4, "three controls and the live child");
        let child_output = chopped.nodes[&child].output().to_owned();
        assert!(
            chopped.nodes[&join]
                .input_requirements()
                .iter()
                .any(|requirement| requirement.channel == child_output),
            "the second round still joins the live child"
        );
        let entry_start = chopped
            .edges
            .iter()
            .find(|edge| edge.source == START_NODE_ID && edge.target == entry)
            .unwrap();
        assert_eq!(entry_start.min_start_delay_us, Some(0.0));

        let observed = Rc::new(RefCell::new(None));
        let output = observed.clone();
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let sink = Rc::new(NoRequestSink::new(handle.clone(), 7_000_000_000));
            let executor = TraceExecutor::<Msg>::new(
                Rc::new(chopped),
                Rc::new(EmptyMaterializer),
                sink.clone(),
                handle.clone(),
                ExecutorFlags::default(),
            )
            .unwrap();
            let context = executor
                .build_context(trace("orchestrator-frontier"))
                .unwrap();
            executor.schedule_entries(&context);
            handle.wait_idle().await;
            *output.borrow_mut() = Some((
                handle.now_ns(),
                context.node_dispatch_wall_us.borrow().clone(),
                sink.events.borrow().clone(),
                sink.requests.get(),
            ));
        });
        let (idle_ns, dispatches, events, requests) = observed.borrow_mut().take().unwrap();
        assert_eq!(requests, 1, "only the surviving child mints a request");
        assert_eq!(dispatches[&entry], 50_000.0);
        assert_eq!(dispatches[&child], 500_000.0);
        assert_eq!(dispatches[&join], 7_525_000.0);
        assert_eq!(dispatches[&terminal], 7_525_000.0);
        assert_eq!(idle_ns, 7_525_000_000);
        let join_suspension = format!("suspended:{join}");
        assert!(
            events.iter().any(|event| event == &join_suspension),
            "the lowered join genuinely waits for its live child: {events:?}"
        );
    }

    #[test]
    fn no_request_think_wait_observes_cutoff_without_fabricating_dispatch() {
        let observed = Rc::new(RefCell::new(None));
        let output = observed.clone();
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let sink = Rc::new(NoRequestSink::new(handle.clone(), 0));
            let mut graph = GraphRecord::default();
            for channel in ["entry-control", "terminal-control"] {
                Arc::make_mut(&mut graph.state).insert(
                    channel.to_owned(),
                    ChannelSpec {
                        channel_type: ChannelType::Text,
                        reducer: ReducerName::Overwrite,
                        unused_output: false,
                    },
                );
            }
            Arc::make_mut(&mut graph.nodes).insert(
                "entry".to_owned(),
                control_node(
                    "entry-control",
                    Some(ThinkTimeSpec {
                        median_ms: 50.0,
                        sigma: None,
                        min_ms: None,
                        max_ms: None,
                    }),
                    Some(0),
                    true,
                    false,
                ),
            );
            Arc::make_mut(&mut graph.nodes).insert(
                "terminal".to_owned(),
                control_node("terminal-control", None, None, false, true),
            );
            graph.edges = vec![
                static_edge(START_NODE_ID, "entry"),
                static_edge("entry", "terminal"),
                static_edge("terminal", END_NODE_ID),
            ];
            let executor = TraceExecutor::<Msg>::new(
                Rc::new(graph),
                Rc::new(EmptyMaterializer),
                sink.clone(),
                handle.clone(),
                ExecutorFlags::default(),
            )
            .unwrap();
            let context = executor.build_context(trace("cutoff")).unwrap();
            executor.schedule_entries(&context);
            let cutoff_context = context.clone();
            let cutoff_handle = handle.clone();
            handle.spawn(async move {
                cutoff_handle.sleep_ns(25_000_000).await;
                cutoff_context.set_truncated();
            });
            handle.wait_idle().await;
            *output.borrow_mut() = Some((
                handle.now_ns(),
                context.node_dispatch_wall_us.borrow().clone(),
                sink.events.borrow().clone(),
                sink.requests.get(),
            ));
        });
        let (idle_ns, dispatches, events, requests) = observed.borrow_mut().take().unwrap();
        assert_eq!(idle_ns, 25_000_000);
        assert_eq!(requests, 0);
        assert!(dispatches.is_empty());
        assert_eq!(events, ["ready:entry"]);
    }

    #[test]
    fn dag_think_sampling_is_deterministic_per_round_and_applies_oracle_clamps() {
        let root = RngRoot::new(Some(42));
        let spec = ThinkTimeSpec {
            median_ms: 100.0,
            sigma: Some(0.5),
            min_ms: Some(80.0),
            max_ms: Some(120.0),
        };
        let first = sample_dag_think_time_ms(root, "7", 0, spec);
        assert_eq!(first, sample_dag_think_time_ms(root, "7", 0, spec));
        // Executed from the Python oracle's `RandomGenerator` (ai-dynamo/aiperf @ ea23bd262):
        // normals -0.48405859396784834, -0.13658522871400855, and
        // 0.5491672112102741 respectively, followed by the 80/120ms clamps.
        assert_eq!(first, 80.0);
        assert_eq!(
            sample_dag_think_time_ms(root, "7", 1, spec),
            87.23319693593142
        );
        assert_eq!(sample_dag_think_time_ms(root, "8", 0, spec), 120.0);
        assert_eq!(dag_think_instance_key("root::instance-7"), "7");
        assert_eq!(
            dag_think_instance_key("full-correlation"),
            "full-correlation"
        );
        assert_eq!(
            sample_dag_think_time_ms(
                root,
                "7",
                0,
                ThinkTimeSpec {
                    median_ms: 12.0,
                    sigma: None,
                    min_ms: Some(80.0),
                    max_ms: Some(120.0),
                }
            ),
            12.0,
            "without sigma the oracle returns the median without applying clamps"
        );
    }

    /// Service durations per node id, in nanoseconds, for the in-edge event
    /// barrier tests. A node absent from the table replies immediately.
    struct AnchoredServiceSink {
        handle: Handle,
        service_ns: &'static [(&'static str, i64)],
    }

    #[async_trait(?Send)]
    impl GraphSink<Msg> for AnchoredServiceSink {
        async fn dispatch(
            &self,
            node_id: &str,
            _: crate::graph::materialize::GraphPrompt,
            _: Option<usize>,
            first: &dyn Fn(),
        ) -> anyhow::Result<GraphReply<Msg>> {
            first();
            if let Some((_, ns)) = self.service_ns.iter().find(|(id, _)| *id == node_id) {
                self.handle.sleep_ns(*ns).await;
            }
            Ok(GraphReply::from_text("response".to_owned()))
        }

        async fn dispatch_tool_node(
            &self,
            node_id: &str,
            _node: &aiperf_core::model::graph::model::ToolNode,
            _context: &crate::graph::sink::GraphDispatchContext,
        ) -> anyhow::Result<GraphReply<Msg>> {
            if let Some((_, ns)) = self.service_ns.iter().find(|(id, _)| *id == node_id) {
                self.handle.sleep_ns(*ns).await;
            }
            Ok(GraphReply::from_text("tool".to_owned()))
        }
    }

    /// Every anchored fan-in test edge delay, in microseconds.
    const ANCHOR_DELAY_US: f64 = 1_000_000.0;

    /// A three-node anchored fan-in:
    ///
    /// - `early` is a trace entry that dispatches at 0 and completes at the
    ///   service duration the sink supplies;
    /// - `late` is a trace entry floored to dispatch at `late_dispatch_us`;
    /// - `mixed` takes a completion-triggered edge from `early` and a
    ///   dispatch-triggered edge from `late`, both delayed [`ANCHOR_DELAY_US`].
    ///
    /// `mixed` has no channel inputs, so its scheduling event alone decides
    /// when the executor first looks at its firing gate.
    fn mixed_anchor_graph(late_dispatch_us: f64) -> GraphRecord {
        let mut graph = GraphRecord::default();
        for (id, output) in [("early", "oe"), ("late", "ol"), ("mixed", "om")] {
            Arc::make_mut(&mut graph.state).insert(
                output.to_string(),
                ChannelSpec {
                    channel_type: ChannelType::Text,
                    reducer: ReducerName::Overwrite,
                    unused_output: false,
                },
            );
            Arc::make_mut(&mut graph.nodes).insert(id.to_string(), llm_node(output));
        }
        graph.edges.push(static_edge(START_NODE_ID, "early"));
        let mut late_root = static_edge(START_NODE_ID, "late");
        late_root.min_start_delay_us = Some(late_dispatch_us);
        graph.edges.push(late_root);
        let mut completion = static_edge("early", "mixed");
        completion.delay_after_predecessor_us = Some(ANCHOR_DELAY_US);
        graph.edges.push(completion);
        let mut dispatch = static_edge("late", "mixed");
        dispatch.delay_after_predecessor_start_us = Some(ANCHOR_DELAY_US);
        graph.edges.push(dispatch);
        graph
    }

    /// Two dispatch-triggered edges into one target: `first` dispatches at 0,
    /// `second` is floored to dispatch at `second_dispatch_us`, and both edges
    /// carry [`ANCHOR_DELAY_US`].
    fn two_dispatch_anchor_graph(second_dispatch_us: f64) -> GraphRecord {
        let mut graph = GraphRecord::default();
        for (id, output) in [("first", "of"), ("second", "os"), ("join", "oj")] {
            Arc::make_mut(&mut graph.state).insert(
                output.to_string(),
                ChannelSpec {
                    channel_type: ChannelType::Text,
                    reducer: ReducerName::Overwrite,
                    unused_output: false,
                },
            );
            Arc::make_mut(&mut graph.nodes).insert(id.to_string(), llm_node(output));
        }
        graph.edges.push(static_edge(START_NODE_ID, "first"));
        let mut second_root = static_edge(START_NODE_ID, "second");
        second_root.min_start_delay_us = Some(second_dispatch_us);
        graph.edges.push(second_root);
        for source in ["first", "second"] {
            let mut dispatch = static_edge(source, "join");
            dispatch.delay_after_predecessor_start_us = Some(ANCHOR_DELAY_US);
            graph.edges.push(dispatch);
        }
        graph
    }

    /// A completion-triggered parent that finishes *before* the dispatch-triggered
    /// parent dispatches must not release the mixed target at its own deadline.
    ///
    /// Timeline: `early` finishes at 1s (completion deadline 2s); `late`
    /// dispatches at 5s (dispatch deadline 6s). The target must release at 6s.
    /// Without an in-edge event barrier the completion parent schedules the
    /// target at 1s, `dispatches.get("late")` is `None`, the dispatch deadline
    /// is silently skipped, and the target fires at 2s — then `late`'s 5s
    /// dispatch re-schedules a completed node and aborts the trace as a cycle.
    #[test]
    fn mixed_anchor_node_releases_at_the_later_dispatch_deadline_not_early() {
        let observed = Rc::new(Cell::new(0.0));
        let output = observed.clone();
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let executor = TraceExecutor::<Msg>::new(
                Rc::new(mixed_anchor_graph(5_000_000.0)),
                Rc::new(EmptyMaterializer),
                Rc::new(AnchoredServiceSink {
                    handle: handle.clone(),
                    service_ns: &[("early", 1_000_000_000)],
                }),
                handle.clone(),
                ExecutorFlags::default(),
            )
            .unwrap();
            let context = executor.build_context(trace("mixed-anchor")).unwrap();
            executor.schedule_entries(&context);
            handle.wait_idle().await;
            assert_eq!(context.node_finish_wall_us.borrow()["early"], 1_000_000.0);
            assert_eq!(context.node_dispatch_wall_us.borrow()["late"], 5_000_000.0);
            assert!(
                !context.is_aborted(),
                "the late dispatch must wake the parked target, not re-schedule a completed node"
            );
            output.set(context.node_dispatch_wall_us.borrow()["mixed"]);
        });
        assert_eq!(
            observed.get(),
            6_000_000.0,
            "mixed target must release at max(dispatch+delay, completion+delay)"
        );
    }

    /// Two dispatch-triggered in-edges: the target waits for the LATER dispatch.
    #[test]
    fn two_dispatch_anchor_node_waits_for_the_later_dispatch() {
        let observed = Rc::new(Cell::new(0.0));
        let output = observed.clone();
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let executor = TraceExecutor::<Msg>::new(
                Rc::new(two_dispatch_anchor_graph(4_000_000.0)),
                Rc::new(EmptyMaterializer),
                Rc::new(AnchoredServiceSink {
                    handle: handle.clone(),
                    service_ns: &[],
                }),
                handle.clone(),
                ExecutorFlags::default(),
            )
            .unwrap();
            let context = executor
                .build_context(trace("two-dispatch-anchor"))
                .unwrap();
            executor.schedule_entries(&context);
            handle.wait_idle().await;
            assert_eq!(
                context.node_dispatch_wall_us.borrow()["second"],
                4_000_000.0
            );
            assert!(!context.is_aborted());
            output.set(context.node_dispatch_wall_us.borrow()["join"]);
        });
        assert_eq!(
            observed.get(),
            5_000_000.0,
            "join must release at the later dispatch plus its own edge delay"
        );
    }

    /// A completion-triggered parent that finishes *after* the dispatch that
    /// scheduled the target still gates it: the target waits for both events.
    #[test]
    fn mixed_anchor_node_waits_for_a_completion_parent_that_finishes_last() {
        let observed = Rc::new(Cell::new(0.0));
        let output = observed.clone();
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let executor = TraceExecutor::<Msg>::new(
                Rc::new(mixed_anchor_graph(0.0)),
                Rc::new(EmptyMaterializer),
                Rc::new(AnchoredServiceSink {
                    handle: handle.clone(),
                    service_ns: &[("early", 7_000_000_000)],
                }),
                handle.clone(),
                ExecutorFlags::default(),
            )
            .unwrap();
            let context = executor.build_context(trace("completion-last")).unwrap();
            executor.schedule_entries(&context);
            handle.wait_idle().await;
            assert_eq!(context.node_finish_wall_us.borrow()["early"], 7_000_000.0);
            assert!(!context.is_aborted());
            output.set(context.node_dispatch_wall_us.borrow()["mixed"]);
        });
        assert_eq!(
            observed.get(),
            8_000_000.0,
            "mixed target must wait for the completion edge it was not scheduled by"
        );
    }

    /// The dispatch instant of a parent re-rooted from `START` at a 4 s join
    /// deadline and gated on its child's channel, the shape a t* chop leaves
    /// for a parent waiting at a SPAWN join on a live child. The child is a
    /// trace entry served for `child_service_ns`.
    fn start_gated_join_dispatch_us(child_service_ns: &'static [(&'static str, i64)]) -> f64 {
        let observed = Rc::new(Cell::new(0.0));
        let output = observed.clone();
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let mut graph = GraphRecord::default();
            declare_text_channels(&mut graph, &["oc", "op"]);
            Arc::make_mut(&mut graph.nodes).insert("child".into(), llm_node("oc"));
            reader(&mut graph, "parent", "op", "oc");
            graph.edges.push(static_edge(START_NODE_ID, "child"));
            let mut deadline = static_edge(START_NODE_ID, "parent");
            deadline.min_start_delay_us = Some(4_000_000.0);
            graph.edges.push(deadline);
            let executor = TraceExecutor::<Msg>::new(
                Rc::new(graph),
                Rc::new(EmptyMaterializer),
                Rc::new(AnchoredServiceSink {
                    handle: handle.clone(),
                    service_ns: child_service_ns,
                }),
                handle.clone(),
                ExecutorFlags::default(),
            )
            .unwrap();
            let context = executor.build_context(trace("gated-join")).unwrap();
            executor.schedule_entries(&context);
            handle.wait_idle().await;
            assert!(!context.is_aborted());
            output.set(context.node_dispatch_wall_us.borrow()["parent"]);
        });
        observed.get()
    }

    /// A child that completes after the join deadline releases its parent the
    /// moment it completes: max(4 s, 7 s), not their 11 s sum.
    #[test]
    fn a_start_gated_join_fires_when_a_late_child_completes() {
        assert_eq!(
            start_gated_join_dispatch_us(&[("child", 7_000_000_000)]),
            7_000_000.0
        );
    }

    /// A child that completes before the join deadline leaves the parent on
    /// its deadline: max(4 s, 1 s), not their 5 s sum.
    #[test]
    fn a_start_gated_join_keeps_its_deadline_when_the_child_completes_first() {
        assert_eq!(
            start_gated_join_dispatch_us(&[("child", 1_000_000_000)]),
            4_000_000.0
        );
    }

    /// Only a `START` edge measures its `min_start_delay_us` from the release
    /// instant. A non-`START` edge's delay starts once the node's inputs are
    /// ready: `prev` (2 s) releases `target`, whose input from `slow` lands at
    /// 5 s, so it dispatches at 5 s + 1 s, not max(2 s + 1 s, 5 s).
    #[test]
    fn a_non_start_edge_delay_counts_from_ready_inputs() {
        let observed = Rc::new(Cell::new(0.0));
        let output = observed.clone();
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let mut graph = GraphRecord::default();
            declare_text_channels(&mut graph, &["op", "os", "ot"]);
            Arc::make_mut(&mut graph.nodes).insert("prev".into(), llm_node("op"));
            Arc::make_mut(&mut graph.nodes).insert("slow".into(), llm_node("os"));
            reader(&mut graph, "target", "ot", "os");
            graph.edges.push(static_edge(START_NODE_ID, "prev"));
            graph.edges.push(static_edge(START_NODE_ID, "slow"));
            let mut delayed = static_edge("prev", "target");
            delayed.min_start_delay_us = Some(1_000_000.0);
            graph.edges.push(delayed);
            let executor = TraceExecutor::<Msg>::new(
                Rc::new(graph),
                Rc::new(EmptyMaterializer),
                Rc::new(AnchoredServiceSink {
                    handle: handle.clone(),
                    service_ns: &[("prev", 2_000_000_000), ("slow", 5_000_000_000)],
                }),
                handle.clone(),
                ExecutorFlags::default(),
            )
            .unwrap();
            let context = executor.build_context(trace("non-start-gate")).unwrap();
            executor.schedule_entries(&context);
            handle.wait_idle().await;
            assert!(!context.is_aborted());
            assert_eq!(context.node_finish_wall_us.borrow()["prev"], 2_000_000.0);
            assert_eq!(context.node_finish_wall_us.borrow()["slow"], 5_000_000.0);
            output.set(context.node_dispatch_wall_us.borrow()["target"]);
        });
        assert_eq!(observed.get(), 6_000_000.0);
    }

    /// Execute the warmup-handoff frontier of a lowered `dag_jsonl` SPAWN
    /// join and return `p:2`'s dispatch instant.
    ///
    /// `p` spawns `c` at 0 s and joins it at `p:2` (20 s); `c:0` is at 1 s and
    /// `c:1` at 16 s. At t* = 15.5 s with nothing executed the frontier chop
    /// keeps `p:2` and `c:1`, re-roots both from `START` (4.5 s and 0.5 s), and
    /// keeps `p:2`'s join on `c:1`'s `reply_*` channel. `c:1` is served for
    /// `child_service_ns`.
    fn frontier_kept_join_dispatch_us(child_service_ns: i64) -> f64 {
        use crate::dataset::graph_input_config::GraphInputConfig;
        use crate::dataset::loader::{DatasetSource, LoadConfig};
        use aiperf_core::model::graph::input::TURN_TIMESTAMP_METADATA;
        use aiperf_core::tokenizers::TiktokenTokenizer;
        use serde_json::json;

        let turn = |text: &str, ms: u64| json!({"messages":[{"role":"user","content":text}],"timestamp":ms,"max_tokens":4});
        let mut p0 = turn("p0", 0);
        p0["spawns"] = json!([{"children":["c"],"join_at":2}]);
        let records = json!([
            {"session_id":"p","turns":[p0, turn("p1", 10_000), turn("p2", 20_000)]},
            {"session_id":"c","turns":[turn("c0", 1_000), turn("c1", 16_000)]},
        ]);
        let bundle = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(crate::graph::input::compile_dag_jsonl_input(
                GraphInputConfig {
                    load: LoadConfig::new(DatasetSource::Inline(records)),
                    root_limit: None,
                },
                &TiktokenTokenizer::builtin(),
            ))
            .unwrap();
        let mut graph = bundle.programs[0].profiling.graph.clone();
        for node in Arc::make_mut(&mut graph.nodes).values_mut() {
            let node = node.as_llm_mut().unwrap();
            let ms = node.metadata[TURN_TIMESTAMP_METADATA].as_f64().unwrap();
            node.metadata.insert(
                "arrival_offset_us".to_owned(),
                serde_json::json!(ms * 1_000.0),
            );
        }
        let turn_node = |graph: &GraphRecord, conversation: &str, turn: u64| -> String {
            graph
                .nodes
                .iter()
                .find(|(_, node)| {
                    node.as_llm().is_some_and(|node| {
                        node.metadata["conversation_id"] == conversation
                            && node.metadata["turn_index"] == turn
                    })
                })
                .map(|(nid, _)| nid.clone())
                .unwrap_or_else(|| panic!("{conversation}:{turn} not lowered"))
        };
        let parent = turn_node(&graph, "p", 2);
        let child = turn_node(&graph, "c", 1);
        let parsed = ParsedGraph {
            graph,
            ..Default::default()
        };
        let frontier = crate::graph::snapshot::chop_trie_at_frontier(
            &parsed,
            15_500_000.0,
            &std::collections::HashSet::new(),
        )
        .graph;
        assert_eq!(
            frontier.nodes.keys().collect::<BTreeSet<_>>(),
            BTreeSet::from([&parent, &child]),
            "the frontier keeps only p:2 and c:1"
        );
        let child_output = frontier.nodes[&child].output().to_owned();
        assert!(child_output.starts_with("reply_"), "{child_output}");
        assert_eq!(
            frontier.nodes[&parent]
                .input_requirements()
                .iter()
                .map(|requirement| requirement.channel.as_str())
                .collect::<Vec<_>>(),
            [child_output.as_str()],
            "the frontier keeps p:2's join on its live child"
        );

        let child_id: &'static str = Box::leak(child.into_boxed_str());
        let service: &'static [(&'static str, i64)] =
            Box::leak(vec![(child_id, child_service_ns)].into_boxed_slice());
        let observed = Rc::new(Cell::new(0.0));
        let output = observed.clone();
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let executor = TraceExecutor::<Msg>::new(
                Rc::new(frontier),
                Rc::new(EmptyMaterializer),
                Rc::new(AnchoredServiceSink {
                    handle: handle.clone(),
                    service_ns: service,
                }),
                handle.clone(),
                ExecutorFlags::default(),
            )
            .unwrap();
            let context = executor.build_context(trace("frontier-join")).unwrap();
            executor.schedule_entries(&context);
            handle.wait_idle().await;
            assert!(!context.is_aborted());
            output.set(context.node_dispatch_wall_us.borrow()[&parent]);
        });
        observed.get()
    }

    /// The handoff frontier's kept join releases its parent when the live
    /// child completes (0.5 s + 7 s), past the 4.5 s deadline, and not at
    /// their 12 s sum.
    #[test]
    fn a_frontier_kept_join_fires_when_its_late_child_completes() {
        assert_eq!(frontier_kept_join_dispatch_us(7_000_000_000), 7_500_000.0);
    }

    /// A live child done at 1.5 s leaves the frontier parent on its 4.5 s
    /// deadline, not at their 6 s sum.
    #[test]
    fn a_frontier_kept_join_keeps_its_deadline_when_the_child_completes_first() {
        assert_eq!(frontier_kept_join_dispatch_us(1_000_000_000), 4_500_000.0);
    }

    /// The dispatch instant of a gated parent admitted by `extend_window` at
    /// 2 s with a 4 s `START` deadline on its child's channel. The child is a
    /// trace entry served for `child_service_ns`.
    fn late_admitted_start_gated_join_dispatch_us(
        child_service_ns: &'static [(&'static str, i64)],
    ) -> f64 {
        use aiperf_core::model::graph::model::{ChannelRequirement, Count};
        let observed = Rc::new(Cell::new(0.0));
        let output = observed.clone();
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let mut graph = GraphRecord::default();
            declare_text_channels(&mut graph, &["oc"]);
            Arc::make_mut(&mut graph.nodes).insert("child".into(), llm_node("oc"));
            graph.edges.push(static_edge(START_NODE_ID, "child"));
            let executor = TraceExecutor::<Msg>::new(
                Rc::new(graph),
                Rc::new(EmptyMaterializer),
                Rc::new(AnchoredServiceSink {
                    handle: handle.clone(),
                    service_ns: child_service_ns,
                }),
                handle.clone(),
                ExecutorFlags::default(),
            )
            .unwrap();
            let context = executor.build_context(trace("late-gated-join")).unwrap();
            executor.schedule_entries(&context);
            handle.sleep_ns(2_000_000_000).await;

            let mut parent = llm_node("op");
            parent
                .as_llm_mut()
                .unwrap()
                .inputs
                .push(ChannelRequirement {
                    channel: "oc".into(),
                    count: Count::N(1),
                });
            let mut deadline = static_edge(START_NODE_ID, "parent");
            deadline.min_start_delay_us = Some(4_000_000.0);
            let mut specs = BTreeMap::new();
            specs.insert(
                "op".to_string(),
                ChannelSpec {
                    channel_type: ChannelType::Text,
                    reducer: ReducerName::Overwrite,
                    unused_output: false,
                },
            );
            executor
                .extend_window(
                    &context,
                    BTreeMap::from([("parent".to_string(), parent)]),
                    vec![deadline],
                    specs,
                    BTreeMap::from([("op".to_string(), 1)]),
                    Default::default(),
                    Default::default(),
                )
                .unwrap();
            handle.wait_idle().await;
            assert!(!context.is_aborted());
            output.set(context.node_dispatch_wall_us.borrow()["parent"]);
        });
        observed.get()
    }

    /// A `START` edge admitted by a later window counts its deadline from the
    /// instant the window released the node (2 s), not from the trace start
    /// and not from when its inputs became ready. A child done at 3 s leaves
    /// the parent on its 6 s deadline: the trace-start origin would give 4 s
    /// and the inputs-ready origin 7 s.
    #[test]
    fn a_late_admitted_start_gated_join_keeps_its_deadline_from_admission() {
        assert_eq!(
            late_admitted_start_gated_join_dispatch_us(&[("child", 3_000_000_000)]),
            6_000_000.0
        );
    }

    /// A late-admitted parent whose child outlasts its deadline releases the
    /// moment the child completes: max(2 s + 4 s, 7 s), not 7 s + 4 s.
    #[test]
    fn a_late_admitted_start_gated_join_fires_when_a_late_child_completes() {
        assert_eq!(
            late_admitted_start_gated_join_dispatch_us(&[("child", 7_000_000_000)]),
            7_000_000.0
        );
    }

    fn tool_node(output: &str) -> ExecutableGraphNode {
        ExecutableGraphNode::Tool(aiperf_core::model::graph::model::ToolNode {
            output: output.to_string(),
            commands: vec!["echo tool".to_string()],
            tool_call_ids: Vec::new(),
            dispositions: Vec::new(),
            execution_semantics: Default::default(),
            timeout_ns: None,
        })
    }

    /// `early` completes at 1s, `late` dispatches at `late_dispatch_us`, and a
    /// TOOL target takes a completion-triggered edge from `early` and a
    /// dispatch-triggered edge from `late`, both delayed [`ANCHOR_DELAY_US`].
    fn mixed_anchor_tool_graph(late_dispatch_us: f64) -> GraphRecord {
        let mut graph = GraphRecord::default();
        for (id, output) in [("early", "oe"), ("late", "ol")] {
            Arc::make_mut(&mut graph.state).insert(
                output.to_string(),
                ChannelSpec {
                    channel_type: ChannelType::Text,
                    reducer: ReducerName::Overwrite,
                    unused_output: false,
                },
            );
            Arc::make_mut(&mut graph.nodes).insert(id.to_string(), llm_node(output));
        }
        Arc::make_mut(&mut graph.state).insert(
            "ot".to_string(),
            ChannelSpec {
                channel_type: ChannelType::Text,
                reducer: ReducerName::Overwrite,
                unused_output: false,
            },
        );
        Arc::make_mut(&mut graph.nodes).insert("tool".to_string(), tool_node("ot"));
        graph.edges.push(static_edge(START_NODE_ID, "early"));
        let mut late_root = static_edge(START_NODE_ID, "late");
        late_root.min_start_delay_us = Some(late_dispatch_us);
        graph.edges.push(late_root);
        let mut completion = static_edge("early", "tool");
        completion.delay_after_predecessor_us = Some(ANCHOR_DELAY_US);
        graph.edges.push(completion);
        let mut dispatch = static_edge("late", "tool");
        dispatch.delay_after_predecessor_start_us = Some(ANCHOR_DELAY_US);
        graph.edges.push(dispatch);
        graph
    }

    /// A tool node is a dispatch event: a mixed-anchor tool target must await
    /// every in-edge event and its gate exactly like an LLM target.
    #[test]
    fn mixed_anchor_tool_target_waits_for_every_in_edge_event() {
        let observed = Rc::new(Cell::new(0.0));
        let output = observed.clone();
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let executor = TraceExecutor::<Msg>::new(
                Rc::new(mixed_anchor_tool_graph(5_000_000.0)),
                Rc::new(EmptyMaterializer),
                Rc::new(AnchoredServiceSink {
                    handle: handle.clone(),
                    service_ns: &[("early", 1_000_000_000)],
                }),
                handle.clone(),
                ExecutorFlags::default(),
            )
            .unwrap();
            let context = executor.build_context(trace("mixed-tool-target")).unwrap();
            executor.schedule_entries(&context);
            handle.wait_idle().await;
            assert_eq!(context.node_finish_wall_us.borrow()["early"], 1_000_000.0);
            assert_eq!(context.node_dispatch_wall_us.borrow()["late"], 5_000_000.0);
            assert!(!context.is_aborted());
            output.set(context.node_dispatch_wall_us.borrow()["tool"]);
        });
        assert_eq!(
            observed.get(),
            6_000_000.0,
            "tool target must release at max(dispatch+delay, completion+delay)"
        );
    }

    /// A tool node records its own dispatch, so a dispatch-triggered successor
    /// is scheduled by it and the tool's dispatch instant enters the gate.
    #[test]
    fn tool_dispatch_anchor_releases_its_successor() {
        let observed = Rc::new(Cell::new((0.0, 0.0)));
        let output = observed.clone();
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let mut graph = GraphRecord::default();
            for output in ["ot", "oc"] {
                Arc::make_mut(&mut graph.state).insert(
                    output.to_string(),
                    ChannelSpec {
                        channel_type: ChannelType::Text,
                        reducer: ReducerName::Overwrite,
                        unused_output: false,
                    },
                );
            }
            Arc::make_mut(&mut graph.nodes).insert("tool".to_string(), tool_node("ot"));
            Arc::make_mut(&mut graph.nodes).insert("c".to_string(), llm_node("oc"));
            graph.edges.push(static_edge(START_NODE_ID, "tool"));
            let mut dispatch = static_edge("tool", "c");
            dispatch.delay_after_predecessor_start_us = Some(ANCHOR_DELAY_US);
            graph.edges.push(dispatch);
            let executor = TraceExecutor::<Msg>::new(
                Rc::new(graph),
                Rc::new(EmptyMaterializer),
                Rc::new(AnchoredServiceSink {
                    handle: handle.clone(),
                    service_ns: &[("tool", 2_000_000_000)],
                }),
                handle.clone(),
                ExecutorFlags::default(),
            )
            .unwrap();
            let context = executor
                .build_context(trace("tool-dispatch-anchor"))
                .unwrap();
            executor.schedule_entries(&context);
            handle.wait_idle().await;
            assert_eq!(
                context.node_dispatch_wall_us.borrow()["tool"],
                0.0,
                "the tool's own dispatch instant is recorded"
            );
            assert!(!context.is_aborted());
            output.set((
                context.node_dispatch_wall_us.borrow()["tool"],
                context.node_dispatch_wall_us.borrow()["c"],
            ));
        });
        assert_eq!(
            observed.get(),
            (0.0, 1_000_000.0),
            "the dispatch-triggered successor releases at the tool's dispatch plus its delay"
        );
    }

    /// A target parked on a known dispatch must honour an edge admitted while
    /// it waits: the barrier re-reads its in-edges after each event.
    #[test]
    fn parked_target_honours_an_edge_admitted_by_extend_window() {
        let observed = Rc::new(Cell::new(0.0));
        let output = observed.clone();
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let mut graph = GraphRecord::default();
            for (id, output) in [
                ("early", "oe"),
                ("late", "ol"),
                ("other", "oo"),
                ("c", "oc"),
            ] {
                Arc::make_mut(&mut graph.state).insert(
                    output.to_string(),
                    ChannelSpec {
                        channel_type: ChannelType::Text,
                        reducer: ReducerName::Overwrite,
                        unused_output: false,
                    },
                );
                Arc::make_mut(&mut graph.nodes).insert(id.to_string(), llm_node(output));
            }
            graph.edges.push(static_edge(START_NODE_ID, "early"));
            let mut late_root = static_edge(START_NODE_ID, "late");
            late_root.min_start_delay_us = Some(5_000_000.0);
            graph.edges.push(late_root);
            let mut other_root = static_edge(START_NODE_ID, "other");
            other_root.min_start_delay_us = Some(8_000_000.0);
            graph.edges.push(other_root);
            let mut completion = static_edge("early", "c");
            completion.delay_after_predecessor_us = Some(ANCHOR_DELAY_US);
            graph.edges.push(completion);
            let mut dispatch = static_edge("late", "c");
            dispatch.delay_after_predecessor_start_us = Some(ANCHOR_DELAY_US);
            graph.edges.push(dispatch);

            let executor = TraceExecutor::<Msg>::new(
                Rc::new(graph),
                Rc::new(EmptyMaterializer),
                Rc::new(AnchoredServiceSink {
                    handle: handle.clone(),
                    service_ns: &[],
                }),
                handle.clone(),
                ExecutorFlags::default(),
            )
            .unwrap();
            let context = executor.build_context(trace("late-edge")).unwrap();
            executor.schedule_entries(&context);
            // Let `c` park on `late`'s dispatch, then admit a completion edge
            // whose deadline is later than anything `c` already knows.
            handle.sleep_ns(2_000_000_000).await;
            assert!(!context.node_dispatch_wall_us.borrow().contains_key("c"));
            let mut late_completion = static_edge("other", "c");
            late_completion.delay_after_predecessor_us = Some(ANCHOR_DELAY_US);
            executor
                .extend_window(
                    &context,
                    BTreeMap::new(),
                    vec![late_completion],
                    BTreeMap::new(),
                    BTreeMap::new(),
                    Default::default(),
                    Default::default(),
                )
                .unwrap();
            handle.wait_idle().await;
            assert!(!context.is_aborted());
            output.set(context.node_dispatch_wall_us.borrow()["c"]);
        });
        assert_eq!(
            observed.get(),
            9_000_000.0,
            "the parked target must wait for the edge admitted while it was parked"
        );
    }

    /// An edge into a target that already released cannot gate it, so the
    /// window is refused by name instead of being accepted with no effect.
    #[test]
    fn extend_window_refuses_an_edge_into_an_already_released_target() {
        let observed = Rc::new(RefCell::new(None));
        let output = observed.clone();
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let mut graph = single_node_graph();
            for (id, output) in [("x", "ox"), ("c", "oc")] {
                Arc::make_mut(&mut graph.state).insert(
                    output.to_string(),
                    ChannelSpec {
                        channel_type: ChannelType::Text,
                        reducer: ReducerName::Overwrite,
                        unused_output: false,
                    },
                );
                Arc::make_mut(&mut graph.nodes).insert(id.to_string(), llm_node(output));
            }
            graph.edges.push(static_edge(START_NODE_ID, "x"));
            graph.edges.push(static_edge("x", "c"));
            let executor = build_executor(graph, handle.clone());
            let context = executor.build_context(trace("released")).unwrap();
            executor.schedule_entries(&context);
            handle.wait_idle().await;
            assert!(context.completed_node_ids.borrow().contains("c"));

            let mut mixed_edge = static_edge("a", "c");
            mixed_edge.delay_after_predecessor_start_us = Some(5.0);
            let error = executor
                .extend_window(
                    &context,
                    BTreeMap::new(),
                    vec![mixed_edge],
                    BTreeMap::new(),
                    BTreeMap::new(),
                    Default::default(),
                    Default::default(),
                )
                .expect_err("an edge into a released target must be refused");
            *output.borrow_mut() = Some(error.to_string());
        });
        let error = observed.borrow_mut().take().expect("refusal");
        assert!(error.contains("already released"), "{error}");
        assert!(error.contains("late in-edge"), "{error}");
    }

    fn stall_flags() -> ExecutorFlags {
        ExecutorFlags {
            detect_stall: true,
            ..Default::default()
        }
    }

    /// `ok` and `a` complete, while `c` parks on `b`'s completion (its dispatch
    /// source `a` did dispatch) and `b` parks on `c`'s output channel. No timer
    /// is armed and nothing can wake either node. `with_downstream` hangs `d`
    /// off `c`, which can then never be scheduled.
    fn barrier_cycle_beside_a_completing_branch(with_downstream: bool) -> GraphRecord {
        use aiperf_core::model::graph::model::{ChannelRequirement, Count};
        let mut graph = GraphRecord::default();
        declare_text_channels(&mut graph, &["ook", "oa", "ob", "oc", "od"]);
        for (id, output) in [
            ("ok", "ook"),
            ("a", "oa"),
            ("b", "ob"),
            ("c", "oc"),
            ("d", "od"),
        ] {
            if id == "d" && !with_downstream {
                continue;
            }
            Arc::make_mut(&mut graph.nodes).insert(id.to_string(), llm_node(output));
        }
        Arc::make_mut(&mut graph.nodes)
            .get_mut("b")
            .unwrap()
            .as_llm_mut()
            .unwrap()
            .inputs
            .push(ChannelRequirement {
                channel: "oc".into(),
                count: Count::N(1),
            });
        for root in ["ok", "a", "b"] {
            graph.edges.push(static_edge(START_NODE_ID, root));
        }
        let mut dispatch = static_edge("a", "c");
        dispatch.delay_after_predecessor_start_us = Some(5.0);
        graph.edges.push(dispatch);
        graph.edges.push(static_edge("b", "c"));
        if with_downstream {
            graph.edges.push(static_edge("c", "d"));
        }
        graph
    }

    /// The trace context and whether `wait_idle` returned.
    type IdleObservation = (Rc<TraceContext>, bool);

    fn run_to_idle(graph: GraphRecord, flags: ExecutorFlags) -> (Rc<TraceContext>, bool, bool) {
        let observed: Rc<RefCell<Option<IdleObservation>>> = Rc::new(RefCell::new(None));
        let slot = observed.clone();
        let outcome = drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let executor = TraceExecutor::<Msg>::new(
                Rc::new(graph),
                Rc::new(EmptyMaterializer),
                Rc::new(AnchoredServiceSink {
                    handle: handle.clone(),
                    service_ns: &[],
                }),
                handle.clone(),
                flags,
            )
            .unwrap();
            let context = executor.build_context(trace("stall")).unwrap();
            executor.schedule_entries(&context);
            *slot.borrow_mut() = Some((context, false));
            handle.wait_idle().await;
            if let Some((_, drained)) = slot.borrow_mut().as_mut() {
                *drained = true;
            }
        });
        let (context, drained) = observed.borrow_mut().take().expect("context");
        (context, drained, outcome.deadlocked)
    }

    /// The observation the stall requirement started from, now with the real
    /// assertions: the runnable branch completes and the trace then fails by
    /// name with the exact parked nodes, what each awaits and the unreached node.
    #[test]
    fn a_barrier_cycle_beside_a_completing_branch_stalls_with_exact_lists() {
        let (context, drained, deadlocked) = run_to_idle(
            barrier_cycle_beside_a_completing_branch(true),
            stall_flags(),
        );
        assert!(!deadlocked, "the stall is reported, not a sim deadlock");
        assert!(drained, "wait_idle returns once the stall aborts the trace");
        // The abort wakes the parked nodes and they retire as failed, so the
        // completed set does not separate the branches; the dispatch record
        // does: only the runnable branch ever reached the wire.
        let dispatched: Vec<String> = context
            .node_dispatch_wall_us
            .borrow()
            .keys()
            .cloned()
            .collect();
        assert_eq!(
            dispatched,
            ["a", "ok"],
            "only the runnable branch dispatched"
        );
        let abort = context.abort.borrow().clone();
        assert_eq!(
            abort,
            Some(TraceError::Stalled {
                trace_id: "stall".into(),
                parked: vec![
                    crate::graph::errors::StalledNode {
                        node: "b".into(),
                        awaiting: vec!["channel \"oc\" (written by \"c\")".into()],
                    },
                    crate::graph::errors::StalledNode {
                        node: "c".into(),
                        awaiting: vec!["completion of \"b\"".into()],
                    },
                ],
                never_scheduled: vec!["d".into()],
            })
        );
    }

    /// Streaming keeps detection off: a later window can still release a parked
    /// node, so the same graph neither aborts nor drains under the default
    /// flags (the pre-existing behavior the streaming dispatcher relies on).
    #[test]
    fn stall_detection_is_off_by_default() {
        let (context, drained, deadlocked) = run_to_idle(
            barrier_cycle_beside_a_completing_branch(false),
            ExecutorFlags::default(),
        );
        assert!(deadlocked && !drained);
        assert!(!context.is_aborted());
    }

    /// A parked reader whose producer is waiting for admission is not a stall.
    #[test]
    fn a_reader_parked_beside_a_producer_in_its_admission_wait_is_not_a_stall() {
        use aiperf_core::model::graph::model::{ChannelRequirement, Count};
        let observed = Rc::new(Cell::new(false));
        let output = observed.clone();
        let outcome = drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let mut graph = GraphRecord::default();
            declare_text_channels(&mut graph, &["op", "oq"]);
            Arc::make_mut(&mut graph.nodes).insert("p".into(), llm_node("op"));
            Arc::make_mut(&mut graph.nodes).insert("q".into(), llm_node("oq"));
            Arc::make_mut(&mut graph.nodes)
                .get_mut("q")
                .unwrap()
                .as_llm_mut()
                .unwrap()
                .inputs
                .push(ChannelRequirement {
                    channel: "op".into(),
                    count: Count::N(1),
                });
            graph.edges.push(static_edge(START_NODE_ID, "p"));
            graph.edges.push(static_edge(START_NODE_ID, "q"));
            let executor = TraceExecutor::<Msg>::new_with_policies(
                Rc::new(graph),
                Rc::new(EmptyMaterializer),
                Rc::new(AnchoredServiceSink {
                    handle: handle.clone(),
                    service_ns: &[],
                }),
                Rc::new(SlowAdmissionPolicy {
                    handle: handle.clone(),
                    node_id: "p",
                    hold_ns: 4_000_000_000,
                }),
                Rc::new(ResilientNodeFailurePolicy),
                handle.clone(),
                stall_flags(),
            )
            .unwrap();
            let context = executor.build_context(trace("admission-negative")).unwrap();
            executor.schedule_entries(&context);
            handle.wait_idle().await;
            output.set(
                !context.is_aborted()
                    && context.completed_node_ids.borrow().contains("p")
                    && context.completed_node_ids.borrow().contains("q"),
            );
        });
        assert!(!outcome.deadlocked);
        assert!(
            observed.get(),
            "both nodes complete after the admission wait"
        );
    }

    /// Sink whose dispatch for one node first waits for `release` and then
    /// panics, standing in for any sink, materializer, policy or callback that
    /// panics while another node is parked.
    struct PanickingSink {
        node_id: &'static str,
        release: Rc<tokio::sync::Notify>,
    }

    #[async_trait(?Send)]
    impl GraphSink<Msg> for PanickingSink {
        async fn dispatch(
            &self,
            node_id: &str,
            _: crate::graph::materialize::GraphPrompt,
            _: Option<usize>,
            first: &dyn Fn(),
        ) -> anyhow::Result<GraphReply<Msg>> {
            first();
            if node_id == self.node_id {
                self.release.notified().await;
                panic!("injected sink panic for node {node_id}");
            }
            Ok(GraphReply::from_text("response".to_owned()))
        }
    }

    /// A node future that panics must retire its live-node accounting: a phantom
    /// live node would make `parked == live` false forever and suppress
    /// detection, so the parked reader would hang (wall clock) or deadlock the
    /// simulation. The panic is held back until the reader has actually PARKED,
    /// so the test establishes the dangerous state (a parked reader whose only
    /// producer is gone); both ledgers must then drain and the trace must fail by
    /// the named panic abort.
    #[test]
    fn a_panicking_producer_never_leaves_a_phantom_live_node() {
        use aiperf_core::model::graph::model::{ChannelRequirement, Count};
        let observed: Rc<RefCell<Option<Rc<TraceContext>>>> = Rc::new(RefCell::new(None));
        let slot = observed.clone();
        let outcome = drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let mut graph = GraphRecord::default();
            declare_text_channels(&mut graph, &["op", "oq"]);
            Arc::make_mut(&mut graph.nodes).insert("p".into(), llm_node("op"));
            Arc::make_mut(&mut graph.nodes).insert("q".into(), llm_node("oq"));
            Arc::make_mut(&mut graph.nodes)
                .get_mut("q")
                .unwrap()
                .as_llm_mut()
                .unwrap()
                .inputs
                .push(ChannelRequirement {
                    channel: "op".into(),
                    count: Count::N(1),
                });
            graph.edges.push(static_edge(START_NODE_ID, "p"));
            graph.edges.push(static_edge(START_NODE_ID, "q"));
            let release = Rc::new(tokio::sync::Notify::new());
            let executor = TraceExecutor::<Msg>::new(
                Rc::new(graph),
                Rc::new(EmptyMaterializer),
                Rc::new(PanickingSink {
                    node_id: "p",
                    release: release.clone(),
                }),
                handle.clone(),
                stall_flags(),
            )
            .unwrap();
            let context = executor.build_context(trace("panicking-producer")).unwrap();
            executor.schedule_entries(&context);
            *slot.borrow_mut() = Some(context.clone());
            // Let the reader park behind the producer, which is still in flight.
            while context.parked_len() < 1 {
                handle.sleep_ns(1_000).await;
            }
            assert_eq!(context.live_nodes(), 2, "producer in flight, reader parked");
            release.notify_one();
            handle.wait_idle().await;
        });
        assert!(
            !outcome.deadlocked,
            "a panicking producer must not leave its reader parked forever"
        );
        let context = observed.borrow_mut().take().expect("context");
        assert_eq!(context.live_nodes(), 0, "the live ledger must drain");
        assert_eq!(context.parked_len(), 0, "the parked ledger must drain");
        let abort = context.abort.borrow().clone();
        let Some(TraceError::Other(message)) = abort else {
            panic!("the trace must fail by a named error, got {abort:?}");
        };
        assert!(
            message.contains("\"p\"") && message.contains("panicked"),
            "{message}"
        );
    }

    /// Run `graph` with stall detection on, latch truncation at `cut_ns` (a
    /// sending cutoff) and return the trace context once it drains.
    fn run_with_cutoff(
        graph: GraphRecord,
        service_ns: &'static [(&'static str, i64)],
        cut_ns: i64,
    ) -> Rc<TraceContext> {
        let observed: Rc<RefCell<Option<Rc<TraceContext>>>> = Rc::new(RefCell::new(None));
        let slot = observed.clone();
        let outcome = drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let executor = TraceExecutor::<Msg>::new(
                Rc::new(graph),
                Rc::new(EmptyMaterializer),
                Rc::new(AnchoredServiceSink {
                    handle: handle.clone(),
                    service_ns,
                }),
                handle.clone(),
                stall_flags(),
            )
            .unwrap();
            let context = executor.build_context(trace("cutoff")).unwrap();
            executor.schedule_entries(&context);
            *slot.borrow_mut() = Some(context.clone());
            handle.sleep_ns(cut_ns).await;
            context.set_truncated();
            handle.wait_idle().await;
        });
        assert!(!outcome.deadlocked);
        let context = observed.borrow_mut().take().expect("context");
        assert!(context.is_truncated());
        assert!(
            !context.is_aborted(),
            "a cutoff stays a success: {:?}",
            context.abort.borrow()
        );
        context
    }

    fn reader(graph: &mut GraphRecord, id: &str, output: &str, channel: &str) {
        use aiperf_core::model::graph::model::{ChannelRequirement, Count};
        Arc::make_mut(&mut graph.nodes).insert(id.into(), llm_node(output));
        Arc::make_mut(&mut graph.nodes)
            .get_mut(id)
            .unwrap()
            .as_llm_mut()
            .unwrap()
            .inputs
            .push(ChannelRequirement {
                channel: channel.into(),
                count: Count::N(1),
            });
    }

    /// Cutoff criterion, stalled side: a channel cycle (`x` <-> `y`) and a node
    /// (`z`) waiting on a node (`u`) that only the cycle could ever schedule are
    /// already deadlocked with or without the cutoff, even though an independent
    /// node (`slow`) is still in flight. They are named; `slow` is not.
    #[test]
    fn a_cutoff_names_the_nodes_that_were_already_deadlocked() {
        let mut graph = GraphRecord::default();
        declare_text_channels(&mut graph, &["os", "ox", "oy", "oz", "ou"]);
        Arc::make_mut(&mut graph.nodes).insert("slow".into(), llm_node("os"));
        reader(&mut graph, "x", "ox", "oy");
        reader(&mut graph, "y", "oy", "ox");
        reader(&mut graph, "z", "oz", "ou");
        Arc::make_mut(&mut graph.nodes).insert("u".into(), llm_node("ou"));
        for root in ["slow", "x", "y", "z"] {
            graph.edges.push(static_edge(START_NODE_ID, root));
        }
        // `u` can only be scheduled by `y`, which is itself parked on `x`.
        graph.edges.push(static_edge("y", "u"));

        let context = run_with_cutoff(graph, &[("slow", 10_000_000_000)], 1_000_000_000);
        assert_eq!(
            context.stalled_at_cutoff(),
            vec![
                crate::graph::errors::StalledNode {
                    node: "x".into(),
                    awaiting: vec!["channel \"oy\" (written by \"y\")".into()],
                },
                crate::graph::errors::StalledNode {
                    node: "y".into(),
                    awaiting: vec!["channel \"ox\" (written by \"x\")".into()],
                },
                crate::graph::errors::StalledNode {
                    node: "z".into(),
                    awaiting: vec!["channel \"ou\" (written by \"u\")".into()],
                },
            ]
        );
    }

    /// Readiness requirements are ANDs: one unsatisfiable input dooms a node
    /// however much cut-off work it also waits on. `n` requires a channel written
    /// by a parked cycle member AND one written by an in-flight node, in either
    /// input order: the cycle channel can never arrive, so `n` can never run and is
    /// named, together with the cycle and `m` (two cycle channels).
    #[test]
    fn a_cutoff_classifies_a_node_over_all_of_its_unmet_inputs() {
        use aiperf_core::model::graph::model::{ChannelRequirement, Count};
        for cycle_first in [true, false] {
            let mut graph = GraphRecord::default();
            declare_text_channels(&mut graph, &["op", "ox", "oy", "on", "om"]);
            Arc::make_mut(&mut graph.nodes).insert("p".into(), llm_node("op"));
            reader(&mut graph, "x", "ox", "oy");
            reader(&mut graph, "y", "oy", "ox");
            Arc::make_mut(&mut graph.nodes).insert("n".into(), llm_node("on"));
            Arc::make_mut(&mut graph.nodes).insert("m".into(), llm_node("om"));
            let requirement = |channel: &str| ChannelRequirement {
                channel: channel.into(),
                count: Count::N(1),
            };
            let n_inputs = if cycle_first {
                vec![requirement("ox"), requirement("op")]
            } else {
                vec![requirement("op"), requirement("ox")]
            };
            Arc::make_mut(&mut graph.nodes)
                .get_mut("n")
                .unwrap()
                .as_llm_mut()
                .unwrap()
                .inputs = n_inputs;
            Arc::make_mut(&mut graph.nodes)
                .get_mut("m")
                .unwrap()
                .as_llm_mut()
                .unwrap()
                .inputs = vec![requirement("ox"), requirement("oy")];
            for root in ["p", "x", "y", "n", "m"] {
                graph.edges.push(static_edge(START_NODE_ID, root));
            }
            let context = run_with_cutoff(graph, &[("p", 10_000_000_000)], 1_000_000_000);
            let named: Vec<String> = context
                .stalled_at_cutoff()
                .into_iter()
                .map(|stalled| stalled.node)
                .collect();
            assert_eq!(
                named,
                ["m", "n", "x", "y"],
                "cycle_first={cycle_first}: `n` can never run (its cycle input never arrives)"
            );
        }
    }

    /// Collects the warn-level events a closure emits, as `field=value` text.
    #[derive(Clone, Default)]
    struct WarnCapture {
        events: Arc<std::sync::Mutex<Vec<String>>>,
    }

    impl tracing::Subscriber for WarnCapture {
        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            *metadata.level() <= tracing::Level::WARN
        }

        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}

        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            struct Fields(String);
            impl tracing::field::Visit for Fields {
                fn record_debug(
                    &mut self,
                    field: &tracing::field::Field,
                    value: &dyn std::fmt::Debug,
                ) {
                    self.0.push_str(&format!("{}={value:?} ", field.name()));
                }
            }
            let mut fields = Fields(String::new());
            event.record(&mut fields);
            self.events.lock().unwrap().push(fields.0);
        }

        fn enter(&self, _: &tracing::span::Id) {}

        fn exit(&self, _: &tracing::span::Id) {}
    }

    /// The user-visible surface of a stalled-at-cutoff trace is one warn line per
    /// affected trace naming the nodes; a cutoff with nothing stalled logs nothing.
    #[test]
    fn a_cutoff_logs_one_warn_line_naming_the_stalled_nodes() {
        // A tracing callsite's interest is cached process-wide, so a concurrent
        // first hit from another test thread that has no subscriber can leave the
        // callsite disabled for this scoped subscriber: run in a fresh process.
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(a_cutoff_logs_one_warn_line_naming_the_stalled_nodes)
            ),
            &[],
        ) {
            return;
        }
        let capture = WarnCapture::default();
        tracing::subscriber::with_default(capture.clone(), || {
            // Nothing stalled: a gate-sleeping producer with a parked reader.
            let mut clean = GraphRecord::default();
            declare_text_channels(&mut clean, &["og", "ow"]);
            Arc::make_mut(&mut clean.nodes).insert("gated".into(), llm_node("og"));
            reader(&mut clean, "w", "ow", "og");
            let mut gated_root = static_edge(START_NODE_ID, "gated");
            gated_root.min_start_delay_us = Some(5_000_000.0);
            clean.edges.push(gated_root);
            clean.edges.push(static_edge(START_NODE_ID, "w"));
            run_with_cutoff(clean, &[], 1_000_000_000);
            assert!(
                capture.events.lock().unwrap().is_empty(),
                "a cutoff with nothing stalled must not log a warning"
            );

            // A cycle beside in-flight independent work.
            let mut cycle = GraphRecord::default();
            declare_text_channels(&mut cycle, &["os", "ox", "oy"]);
            Arc::make_mut(&mut cycle.nodes).insert("slow".into(), llm_node("os"));
            reader(&mut cycle, "x", "ox", "oy");
            reader(&mut cycle, "y", "oy", "ox");
            for root in ["slow", "x", "y"] {
                cycle.edges.push(static_edge(START_NODE_ID, root));
            }
            run_with_cutoff(cycle, &[("slow", 10_000_000_000)], 1_000_000_000);
        });
        let events = capture.events.lock().unwrap().clone();
        assert_eq!(
            events.len(),
            1,
            "one warn line per affected trace: {events:?}"
        );
        let line = &events[0];
        assert!(line.contains("trace_id=cutoff"), "{line}");
        assert!(
            line.contains("\"x\"") && line.contains("\"y\""),
            "the line names the stalled nodes: {line}"
        );
        assert!(!line.contains("slow"), "running work is not named: {line}");
    }

    /// The live accounting is retired even when a spawned node future is dropped
    /// before its first poll (the runtime shuts down right after scheduling): the
    /// guard must exist before the spawn, or the node stays a phantom live node
    /// and suppresses stall detection for the rest of the trace.
    #[test]
    fn a_node_future_dropped_before_its_first_poll_retires_its_accounting() {
        let observed: Rc<RefCell<Option<Rc<TraceContext>>>> = Rc::new(RefCell::new(None));
        let slot = observed.clone();
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let mut graph = GraphRecord::default();
            declare_text_channels(&mut graph, &["on"]);
            Arc::make_mut(&mut graph.nodes).insert("n".into(), llm_node("on"));
            graph.edges.push(static_edge(START_NODE_ID, "n"));
            let executor = TraceExecutor::<Msg>::new(
                Rc::new(graph),
                Rc::new(EmptyMaterializer),
                Rc::new(AnchoredServiceSink {
                    handle: handle.clone(),
                    service_ns: &[],
                }),
                handle.clone(),
                stall_flags(),
            )
            .unwrap();
            let context = executor.build_context(trace("dropped-unpolled")).unwrap();
            executor.schedule_entries(&context);
            assert_eq!(context.live_nodes(), 1, "scheduling registers the node");
            // Return without ever yielding: the spawned future is never polled
            // and is dropped with the runtime.
            *slot.borrow_mut() = Some(context);
        });
        let context = observed.borrow_mut().take().expect("context");
        assert_eq!(
            context.live_nodes(),
            0,
            "a future dropped before its first poll must not leave a phantom live node"
        );
    }

    /// A cycle beside in-flight work is deadlocked however many abandoned inputs
    /// a member also waits on: `x` requires [y's output, slow's output] (or the
    /// reverse), `y` requires x's output, `z` requires x's output, and `slow` is in
    /// flight when truncation latches. The abandoned `slow` is assumed to complete,
    /// but `x` and `y` still wait on each other, so all of `x`, `y` and the
    /// transitive dependent `z` are named in either input order.
    #[test]
    fn a_cutoff_names_a_cycle_member_that_also_waits_on_in_flight_work() {
        use aiperf_core::model::graph::model::{ChannelRequirement, Count};
        for slow_first in [false, true] {
            let mut graph = GraphRecord::default();
            declare_text_channels(&mut graph, &["os", "ox", "oy", "oz"]);
            Arc::make_mut(&mut graph.nodes).insert("slow".into(), llm_node("os"));
            reader(&mut graph, "x", "ox", "oy");
            reader(&mut graph, "y", "oy", "ox");
            reader(&mut graph, "z", "oz", "ox");
            let requirement = |channel: &str| ChannelRequirement {
                channel: channel.into(),
                count: Count::N(1),
            };
            Arc::make_mut(&mut graph.nodes)
                .get_mut("x")
                .unwrap()
                .as_llm_mut()
                .unwrap()
                .inputs = if slow_first {
                vec![requirement("os"), requirement("oy")]
            } else {
                vec![requirement("oy"), requirement("os")]
            };
            for root in ["slow", "x", "y", "z"] {
                graph.edges.push(static_edge(START_NODE_ID, root));
            }
            let context = run_with_cutoff(graph, &[("slow", 10_000_000_000)], 1_000_000_000);
            let named: Vec<String> = context
                .stalled_at_cutoff()
                .into_iter()
                .map(|stalled| stalled.node)
                .collect();
            assert_eq!(
                named,
                ["x", "y", "z"],
                "slow_first={slow_first}: the cycle is deadlocked even with `slow` assumed to complete"
            );
        }
    }

    /// Pins the AND semantics of the cutoff criterion on its smallest case. `x`
    /// requires BOTH the output of the in-flight `slow` and the output of `y`, and
    /// `y` requires `x`'s output. Assuming every cutoff-abandoned node (`slow`)
    /// completes satisfies the first requirement but not the second: `x` waits on
    /// `y` and `y` waits on `x`, so both are stalled at the cutoff whichever order
    /// `x` declares its inputs in, and `slow`, which was merely cut off, is not
    /// named.
    #[test]
    fn a_cutoff_names_x_and_y_but_not_slow_when_x_also_waits_on_slow() {
        use aiperf_core::model::graph::model::{ChannelRequirement, Count};
        for slow_first in [false, true] {
            let mut graph = GraphRecord::default();
            declare_text_channels(&mut graph, &["os", "ox", "oy"]);
            Arc::make_mut(&mut graph.nodes).insert("slow".into(), llm_node("os"));
            reader(&mut graph, "x", "ox", "oy");
            reader(&mut graph, "y", "oy", "ox");
            let requirement = |channel: &str| ChannelRequirement {
                channel: channel.into(),
                count: Count::N(1),
            };
            Arc::make_mut(&mut graph.nodes)
                .get_mut("x")
                .unwrap()
                .as_llm_mut()
                .unwrap()
                .inputs = if slow_first {
                vec![requirement("os"), requirement("oy")]
            } else {
                vec![requirement("oy"), requirement("os")]
            };
            for root in ["slow", "x", "y"] {
                graph.edges.push(static_edge(START_NODE_ID, root));
            }
            let context = run_with_cutoff(graph, &[("slow", 10_000_000_000)], 1_000_000_000);
            let stalled = context.stalled_at_cutoff();
            let named: Vec<&str> = stalled.iter().map(|node| node.node.as_str()).collect();
            assert_eq!(
                named,
                ["x", "y"],
                "slow_first={slow_first}: `x` and `y` wait on each other; `slow` is only cut off"
            );
            assert_eq!(
                stalled[1].awaiting,
                vec!["channel \"ox\" (written by \"x\")".to_string()],
                "slow_first={slow_first}"
            );
        }
    }

    /// A cycle whose member also waits on an in-edge EVENT from abandoned work is
    /// still deadlocked: input preparation precedes the event barrier, so `x` parks
    /// on its inputs first, but `x` and `y` require each other's outputs, so neither
    /// can ever run whether or not `a` (dispatch) and `slow` (completion) trigger
    /// `x`. Both are named with `slow` in flight and with `slow` already completed.
    #[test]
    fn a_cutoff_names_a_cycle_whose_member_also_waits_on_an_in_edge_event() {
        for slow_in_flight in [true, false] {
            let mut graph = GraphRecord::default();
            declare_text_channels(&mut graph, &["oa", "os", "oo", "ox", "oy"]);
            for (id, output) in [("a", "oa"), ("slow", "os"), ("other", "oo")] {
                Arc::make_mut(&mut graph.nodes).insert(id.into(), llm_node(output));
            }
            reader(&mut graph, "x", "ox", "oy");
            reader(&mut graph, "y", "oy", "ox");
            for root in ["a", "slow", "other", "y"] {
                graph.edges.push(static_edge(START_NODE_ID, root));
            }
            let mut dispatch = static_edge("a", "x");
            dispatch.delay_after_predecessor_start_us = Some(5.0);
            graph.edges.push(dispatch);
            graph.edges.push(static_edge("slow", "x"));
            let service: &'static [(&'static str, i64)] = if slow_in_flight {
                &[("slow", 10_000_000_000), ("other", 10_000_000_000)]
            } else {
                &[("other", 10_000_000_000)]
            };
            let context = run_with_cutoff(graph, service, 1_000_000_000);
            let named: Vec<String> = context
                .stalled_at_cutoff()
                .into_iter()
                .map(|stalled| stalled.node)
                .collect();
            assert_eq!(
                named,
                ["x", "y"],
                "slow_in_flight={slow_in_flight}: the cycle is deadlocked either way"
            );
        }
    }

    /// An event-source cycle beside in-flight work: `c` is dispatch-triggered by
    /// `a` and completion-triggered by `b`, and `b` requires `c`'s output. `slow` is
    /// in flight when truncation latches; `b` (inputs) and `c` (barrier) are named.
    #[test]
    fn a_cutoff_names_a_barrier_cycle_beside_in_flight_work() {
        use aiperf_core::model::graph::model::{ChannelRequirement, Count};
        let mut graph = GraphRecord::default();
        declare_text_channels(&mut graph, &["oa", "ob", "oc", "os"]);
        for (id, output) in [("a", "oa"), ("b", "ob"), ("c", "oc"), ("slow", "os")] {
            Arc::make_mut(&mut graph.nodes).insert(id.into(), llm_node(output));
        }
        Arc::make_mut(&mut graph.nodes)
            .get_mut("b")
            .unwrap()
            .as_llm_mut()
            .unwrap()
            .inputs
            .push(ChannelRequirement {
                channel: "oc".into(),
                count: Count::N(1),
            });
        for root in ["a", "b", "slow"] {
            graph.edges.push(static_edge(START_NODE_ID, root));
        }
        let mut dispatch = static_edge("a", "c");
        dispatch.delay_after_predecessor_start_us = Some(5.0);
        graph.edges.push(dispatch);
        graph.edges.push(static_edge("b", "c"));
        let context = run_with_cutoff(graph, &[("slow", 10_000_000_000)], 1_000_000_000);
        let named: Vec<String> = context
            .stalled_at_cutoff()
            .into_iter()
            .map(|stalled| stalled.node)
            .collect();
        assert_eq!(named, ["b", "c"]);
    }

    /// A tool node parked in the in-edge barrier on a dispatch that a deadlocked
    /// node can never make is named too: `t` is dispatch-triggered by `a` (which
    /// dispatched) and by `p`, and `p`/`q` require each other's outputs. `slow` is
    /// in flight when truncation latches.
    #[test]
    fn a_cutoff_names_a_tool_node_waiting_on_a_deadlocked_dispatch() {
        let mut graph = GraphRecord::default();
        declare_text_channels(&mut graph, &["oa", "op", "oq", "os", "ot"]);
        Arc::make_mut(&mut graph.nodes).insert("a".into(), llm_node("oa"));
        Arc::make_mut(&mut graph.nodes).insert("slow".into(), llm_node("os"));
        reader(&mut graph, "p", "op", "oq");
        reader(&mut graph, "q", "oq", "op");
        Arc::make_mut(&mut graph.nodes).insert("t".into(), tool_node("ot"));
        for root in ["a", "p", "q", "slow"] {
            graph.edges.push(static_edge(START_NODE_ID, root));
        }
        for source in ["a", "p"] {
            let mut dispatch = static_edge(source, "t");
            dispatch.delay_after_predecessor_start_us = Some(5.0);
            graph.edges.push(dispatch);
        }
        let observed: Rc<RefCell<Option<Rc<TraceContext>>>> = Rc::new(RefCell::new(None));
        let slot = observed.clone();
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let executor = TraceExecutor::<Msg>::new(
                Rc::new(graph),
                Rc::new(EmptyMaterializer),
                Rc::new(AnchoredServiceSink {
                    handle: handle.clone(),
                    service_ns: &[("slow", 10_000_000_000)],
                }),
                handle.clone(),
                stall_flags(),
            )
            .unwrap();
            let context = executor.build_context(trace("tool-cutoff")).unwrap();
            executor.schedule_entries(&context);
            *slot.borrow_mut() = Some(context.clone());
            handle.sleep_ns(1_000_000_000).await;
            context.set_truncated();
            handle.wait_idle().await;
        });
        let context = observed.borrow_mut().take().expect("context");
        let named: Vec<String> = context
            .stalled_at_cutoff()
            .into_iter()
            .map(|stalled| stalled.node)
            .collect();
        assert_eq!(named, ["p", "q", "t"]);
    }

    /// The shared readiness predicate must mirror the executor's ACTUAL tool-node
    /// behavior: `run_tool_node` skips the in-edge event barrier for a tool with
    /// no dispatch-anchored in-edge and fires when scheduled, so a first-token
    /// edge into such a tool is not a requirement. `t` (a tool) and `a` (an LLM
    /// node reading `t`'s output) are both scheduled at the start, and `a` has a
    /// first-token edge into `t`: static validation must not report a readiness
    /// deadlock (the executor does not wait for that first token). The executor
    /// does dispatch both `t` and `a`, but `a`'s first token then schedules `t` again,
    /// and the existing cycle guard ends the trace by name (`cycle detected: node
    /// "t" re-scheduled after completing`): a graph whose first-token trigger
    /// comes from a reader of its own output is not cleanly executable, but it
    /// fails by name rather than hanging or stalling.
    #[test]
    fn a_first_token_edge_into_a_tool_without_a_dispatch_edge_is_no_requirement() {
        let mut graph = GraphRecord::default();
        declare_text_channels(&mut graph, &["ot", "oa"]);
        Arc::make_mut(&mut graph.nodes).insert("t".into(), tool_node("ot"));
        reader(&mut graph, "a", "oa", "ot");
        graph.edges.push(static_edge(START_NODE_ID, "t"));
        graph.edges.push(static_edge(START_NODE_ID, "a"));
        let mut first_token = static_edge("a", "t");
        first_token.delay_after_predecessor_first_token_us = Some(0.0);
        graph.edges.push(first_token);

        let issues = crate::graph::validate::validate_detailed(&graph);
        assert!(
            issues
                .iter()
                .all(|issue| issue.code != "static-channel-readiness-deadlock"),
            "the executor does not wait for that first token, so the graph is not a readiness deadlock: {issues:?}"
        );

        let observed: Rc<RefCell<Option<Rc<TraceContext>>>> = Rc::new(RefCell::new(None));
        let slot = observed.clone();
        let outcome = drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let executor = TraceExecutor::<Msg>::new(
                Rc::new(graph),
                Rc::new(EmptyMaterializer),
                Rc::new(AnchoredServiceSink {
                    handle: handle.clone(),
                    service_ns: &[],
                }),
                handle.clone(),
                stall_flags(),
            )
            .unwrap();
            let context = executor.build_context(trace("tool-first-token")).unwrap();
            executor.schedule_entries(&context);
            *slot.borrow_mut() = Some(context);
            handle.wait_idle().await;
        });
        assert!(!outcome.deadlocked, "it must not hang");
        let context = observed.borrow_mut().take().expect("context");
        let dispatched: Vec<String> = context
            .node_dispatch_wall_us
            .borrow()
            .keys()
            .cloned()
            .collect();
        // The keys come from a map sorted by node id, so this checks THAT both
        // nodes dispatched, not their order.
        assert_eq!(
            dispatched,
            ["a", "t"],
            "both the tool and the reader dispatched"
        );
        let abort = context.abort.borrow().clone();
        assert_eq!(
            abort,
            Some(TraceError::Other(
                "cycle detected: node \"t\" re-scheduled after completing".into()
            )),
            "the existing cycle guard ends it by name, not a stall"
        );
    }

    /// The cutoff criterion uses the same tool rule: `t` is not yet scheduled (it
    /// follows the in-flight `r`) and has a first-token edge from `a`, which reads
    /// `t`'s output. The edge is no requirement for a tool without a dispatch edge,
    /// so `t` would run once `r` completes and release `a`, which is therefore not
    /// stalled.
    #[test]
    fn a_cutoff_does_not_name_a_reader_an_unscheduled_tool_could_release() {
        let mut graph = GraphRecord::default();
        declare_text_channels(&mut graph, &["or", "ot", "oa"]);
        Arc::make_mut(&mut graph.nodes).insert("r".into(), llm_node("or"));
        Arc::make_mut(&mut graph.nodes).insert("t".into(), tool_node("ot"));
        reader(&mut graph, "a", "oa", "ot");
        graph.edges.push(static_edge(START_NODE_ID, "r"));
        graph.edges.push(static_edge(START_NODE_ID, "a"));
        graph.edges.push(static_edge("r", "t"));
        let mut first_token = static_edge("a", "t");
        first_token.delay_after_predecessor_first_token_us = Some(0.0);
        graph.edges.push(first_token);
        let context = run_with_cutoff(graph, &[("r", 10_000_000_000)], 1_000_000_000);
        assert_eq!(context.stalled_at_cutoff(), vec![]);
    }

    /// The exact set is the fixpoint's, not a waiter's pending state: an input waiter whose
    /// last input has been written but that has not been polled yet when truncation
    /// latches is still parked, and if one of its in-edge events can never happen it
    /// is deadlocked and must be named (with the events that remain unmet). `x`
    /// requires `op` (written just before the cutoff) and a dispatch from `y`,
    /// which is parked in a cycle with `z`.
    #[test]
    fn a_cutoff_names_a_woken_but_unpolled_input_waiter_with_an_unsatisfiable_event() {
        let mut graph = GraphRecord::default();
        declare_text_channels(&mut graph, &["op", "oy", "oz", "ox"]);
        Arc::make_mut(&mut graph.nodes).insert("p".into(), llm_node("op"));
        reader(&mut graph, "y", "oy", "oz");
        reader(&mut graph, "z", "oz", "oy");
        reader(&mut graph, "x", "ox", "op");
        for root in ["p", "y", "z", "x"] {
            graph.edges.push(static_edge(START_NODE_ID, root));
        }
        let mut dispatch = static_edge("y", "x");
        dispatch.delay_after_predecessor_start_us = Some(5.0);
        graph.edges.push(dispatch);
        let observed: Rc<RefCell<Option<Rc<TraceContext>>>> = Rc::new(RefCell::new(None));
        let slot = observed.clone();
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let executor = TraceExecutor::<Msg>::new(
                Rc::new(graph),
                Rc::new(EmptyMaterializer),
                Rc::new(AnchoredServiceSink {
                    handle: handle.clone(),
                    service_ns: &[("p", 10_000_000_000)],
                }),
                handle.clone(),
                stall_flags(),
            )
            .unwrap();
            let context = executor.build_context(trace("woken-unpolled")).unwrap();
            executor.schedule_entries(&context);
            *slot.borrow_mut() = Some(context.clone());
            handle.sleep_ns(1_000_000_000).await;
            // `x`'s last input lands and the cutoff latches in the same instant,
            // before `x` has been polled again.
            context
                .store
                .write(&["op".to_string()], &serde_json::json!("v"), "p")
                .expect("write the awaited input");
            context.set_truncated();
            handle.wait_idle().await;
        });
        let context = observed.borrow_mut().take().expect("context");
        let named: Vec<String> = context
            .stalled_at_cutoff()
            .into_iter()
            .map(|stalled| stalled.node)
            .collect();
        assert_eq!(named, ["x", "y", "z"]);
        let x = context
            .stalled_at_cutoff()
            .into_iter()
            .find(|stalled| stalled.node == "x")
            .expect("x is named");
        assert_eq!(
            x.awaiting,
            vec!["dispatch of \"y\"".to_string()],
            "x's input is satisfied; only the event it can never see remains"
        );
    }

    /// The cutoff fixpoint must not be quadratic in the length of a dependency
    /// chain: a not-yet-started chain of 1 500 nodes hangs off the in-flight `r`,
    /// a parked join `j` waits for the end of the chain, and `x`/`y` are a parked
    /// cycle. Node ids are chosen so the chain runs against key order. The exact
    /// stalled set is the cycle (`j` is reachable through LIVE), and the work is a
    /// bound linear in the node count (single requirement checks, no timing).
    #[test]
    fn a_cutoff_over_a_long_chain_makes_a_linear_number_of_evaluations() {
        const CHAIN: usize = 1_500;
        let id = |k: usize| format!("n{:05}", CHAIN - k);
        let mut graph = GraphRecord::default();
        declare_text_channels(&mut graph, &["or", "oj", "ox", "oy"]);
        Arc::make_mut(&mut graph.nodes).insert("r".into(), llm_node("or"));
        for k in 0..CHAIN {
            let output = format!("o{}", id(k));
            declare_text_channels(&mut graph, &[output.as_str()]);
            Arc::make_mut(&mut graph.nodes).insert(id(k), llm_node(&output));
            let source = if k == 0 { "r".to_string() } else { id(k - 1) };
            graph.edges.push(static_edge(&source, &id(k)));
        }
        reader(&mut graph, "j", "oj", &format!("o{}", id(CHAIN - 1)));
        reader(&mut graph, "x", "ox", "oy");
        reader(&mut graph, "y", "oy", "ox");
        for root in ["r", "j", "x", "y"] {
            graph.edges.push(static_edge(START_NODE_ID, root));
        }
        FIXPOINT_CHECKS.with(|checks| checks.set(0));
        let context = run_with_cutoff(graph, &[("r", 10_000_000_000)], 1_000_000_000);
        let named: Vec<String> = context
            .stalled_at_cutoff()
            .into_iter()
            .map(|stalled| stalled.node)
            .collect();
        assert_eq!(named, ["x", "y"], "the cycle is stalled; `j` is reachable");
        let checks = FIXPOINT_CHECKS.with(std::cell::Cell::get);
        assert!(
            checks <= 3 * (CHAIN + 4),
            "the fixpoint made {checks} requirement checks over a {CHAIN}-node chain"
        );
    }

    /// The edge-chain test above hands the fixpoint candidates in dependency order.
    /// Channel-only dependencies are not edges, so a chain authored against its
    /// dependency order is not helped by candidate order: 1 500 roots scheduled from
    /// START, each reading the previous one's output, the first reading the output
    /// of the in-flight `r`, edges authored in reverse dependency order, and a
    /// parked join `j` that reads the end of the chain. The exact stalled set is the
    /// parked cycle `x`/`y`, and the work is counted in single requirement checks (no
    /// timing): a bound linear in the node count, not one node joining per pass.
    #[test]
    fn a_cutoff_over_a_channel_only_chain_authored_in_reverse_is_linear() {
        const CHAIN: usize = 1_500;
        let id = |k: usize| format!("c{k:05}");
        let mut graph = GraphRecord::default();
        declare_text_channels(&mut graph, &["or", "oj", "ox", "oy"]);
        Arc::make_mut(&mut graph.nodes).insert("r".into(), llm_node("or"));
        for k in 0..CHAIN {
            let output = format!("o{}", id(k));
            declare_text_channels(&mut graph, &[output.as_str()]);
            let input = if k == 0 {
                "or".to_string()
            } else {
                format!("o{}", id(k - 1))
            };
            reader(&mut graph, &id(k), &output, &input);
        }
        reader(&mut graph, "j", "oj", &format!("o{}", id(CHAIN - 1)));
        reader(&mut graph, "x", "ox", "oy");
        reader(&mut graph, "y", "oy", "ox");
        // Reverse dependency order: the END of the chain is authored first.
        for k in (0..CHAIN).rev() {
            graph.edges.push(static_edge(START_NODE_ID, &id(k)));
        }
        for root in ["j", "x", "y", "r"] {
            graph.edges.push(static_edge(START_NODE_ID, root));
        }
        FIXPOINT_CHECKS.with(|checks| checks.set(0));
        let context = run_with_cutoff(graph, &[("r", 10_000_000_000)], 1_000_000_000);
        let named: Vec<String> = context
            .stalled_at_cutoff()
            .into_iter()
            .map(|stalled| stalled.node)
            .collect();
        assert_eq!(named, ["x", "y"], "the cycle is stalled; `j` is reachable");
        let checks = FIXPOINT_CHECKS.with(std::cell::Cell::get);
        assert!(
            checks <= 3 * (CHAIN + 4),
            "the fixpoint made {checks} requirement checks over a {CHAIN}-node chain"
        );
    }

    /// The worklist's cost is in single requirement checks, not evaluations: one
    /// evaluation of a node with N requirements scans all N. `chain_ids` builds a
    /// chain of `n` parked roots authored against dependency order (the first reads
    /// the in-flight `r`, each other reads the previous one's output); `x`/`y` are a
    /// parked cycle and `join` is a parked reader of the node under test's output.
    fn requirement_check_graph(
        n: usize,
        attach: impl FnOnce(&mut GraphRecord, &[String]),
    ) -> GraphRecord {
        let id = |k: usize| format!("c{k:05}");
        let mut graph = GraphRecord::default();
        declare_text_channels(&mut graph, &["or", "ot", "oj", "ox", "oy"]);
        Arc::make_mut(&mut graph.nodes).insert("r".into(), llm_node("or"));
        let ids: Vec<String> = (0..n).map(id).collect();
        for k in 0..n {
            let output = format!("o{}", ids[k]);
            declare_text_channels(&mut graph, &[output.as_str()]);
            let input = if k == 0 {
                "or".to_string()
            } else {
                format!("o{}", ids[k - 1])
            };
            reader(&mut graph, &ids[k], &output, &input);
        }
        reader(&mut graph, "j", "oj", "ot");
        reader(&mut graph, "x", "ox", "oy");
        reader(&mut graph, "y", "oy", "ox");
        attach(&mut graph, &ids);
        for k in (0..n).rev() {
            graph.edges.push(static_edge(START_NODE_ID, &ids[k]));
        }
        for root in ["j", "x", "y", "r"] {
            graph.edges.push(static_edge(START_NODE_ID, root));
        }
        graph
    }

    fn stalled_names_and_checks(graph: GraphRecord) -> (Vec<String>, usize) {
        FIXPOINT_CHECKS.with(|checks| checks.set(0));
        let context = run_with_cutoff(graph, &[("r", 10_000_000_000)], 1_000_000_000);
        let named = context
            .stalled_at_cutoff()
            .into_iter()
            .map(|stalled| stalled.node)
            .collect();
        (named, FIXPOINT_CHECKS.with(std::cell::Cell::get))
    }

    /// A reader with N distinct input requirements, each written by one of N
    /// chain nodes authored in reverse dependency order, is woken N times as the
    /// chain joins LIVE. Re-evaluating it each time rescans all N requirements
    /// (N^2 checks); counting unmet requirements down checks each once.
    #[test]
    fn a_cutoff_reader_of_many_distinct_inputs_is_not_rescanned_per_writer() {
        const CHAIN: usize = 1_500;
        let graph = requirement_check_graph(CHAIN, |graph, ids| {
            use aiperf_core::model::graph::model::{ChannelRequirement, Count};
            reader(graph, "t", "ot", &format!("o{}", ids[0]));
            for id in &ids[1..] {
                Arc::make_mut(&mut graph.nodes)
                    .get_mut("t")
                    .unwrap()
                    .as_llm_mut()
                    .unwrap()
                    .inputs
                    .push(ChannelRequirement {
                        channel: format!("o{id}"),
                        count: Count::N(1),
                    });
            }
            graph.edges.push(static_edge(START_NODE_ID, "t"));
        });
        let (named, checks) = stalled_names_and_checks(graph);
        assert_eq!(named, ["x", "y"], "`t` is reachable, so `j` is not stalled");
        assert!(
            checks <= 5 * (CHAIN + 4),
            "{checks} requirement checks for a {CHAIN}-requirement reader"
        );
    }

    /// The same for in-edge events: a node with N dispatch-anchored in-edges from
    /// N reverse-authored chain nodes is woken N times and must not rescan its N
    /// in-edges each time.
    #[test]
    fn a_cutoff_node_with_many_dispatch_in_edges_is_not_rescanned_per_source() {
        const CHAIN: usize = 1_500;
        let graph = requirement_check_graph(CHAIN, |graph, ids| {
            Arc::make_mut(&mut graph.nodes).insert("t".into(), llm_node("ot"));
            for id in ids {
                let mut dispatch = static_edge(id, "t");
                dispatch.delay_after_predecessor_start_us = Some(0.0);
                graph.edges.push(dispatch);
            }
        });
        let (named, checks) = stalled_names_and_checks(graph);
        assert_eq!(named, ["x", "y"], "`t` is reachable, so `j` is not stalled");
        assert!(
            checks <= 5 * (CHAIN + 4),
            "{checks} requirement checks for a {CHAIN}-in-edge node"
        );
    }

    /// Cutoff criterion, other side: a node waiting (directly or transitively) on
    /// work the cutoff abandoned was merely cut off and is never named: a
    /// gate-sleeping producer, an in-flight producer, and a node that a running
    /// node would have scheduled (a not-yet-started / future-arrival node).
    #[test]
    fn a_cutoff_does_not_name_nodes_that_wait_on_abandoned_work() {
        // Gate-sleeping producer: `gated` has not started (5 s start).
        let mut gated = GraphRecord::default();
        declare_text_channels(&mut gated, &["og", "ow"]);
        Arc::make_mut(&mut gated.nodes).insert("gated".into(), llm_node("og"));
        reader(&mut gated, "w", "ow", "og");
        let mut gated_root = static_edge(START_NODE_ID, "gated");
        gated_root.min_start_delay_us = Some(5_000_000.0);
        gated.edges.push(gated_root);
        gated.edges.push(static_edge(START_NODE_ID, "w"));
        let context = run_with_cutoff(gated, &[], 1_000_000_000);
        assert_eq!(
            context.stalled_at_cutoff(),
            vec![],
            "gate-sleeping producer"
        );

        // In-flight producer: `p`'s request is still outstanding at the cutoff.
        let mut inflight = GraphRecord::default();
        declare_text_channels(&mut inflight, &["op", "oq"]);
        Arc::make_mut(&mut inflight.nodes).insert("p".into(), llm_node("op"));
        reader(&mut inflight, "q", "oq", "op");
        inflight.edges.push(static_edge(START_NODE_ID, "p"));
        inflight.edges.push(static_edge(START_NODE_ID, "q"));
        let context = run_with_cutoff(inflight, &[("p", 10_000_000_000)], 1_000_000_000);
        assert_eq!(context.stalled_at_cutoff(), vec![], "in-flight producer");

        // Not-yet-started node: `late` has not been scheduled, but the running
        // node `r` would schedule it, so `q2`, which waits on it, was only cut off.
        let mut future = GraphRecord::default();
        declare_text_channels(&mut future, &["or", "ol", "oq2"]);
        Arc::make_mut(&mut future.nodes).insert("r".into(), llm_node("or"));
        Arc::make_mut(&mut future.nodes).insert("late".into(), llm_node("ol"));
        reader(&mut future, "q2", "oq2", "ol");
        future.edges.push(static_edge(START_NODE_ID, "r"));
        future.edges.push(static_edge(START_NODE_ID, "q2"));
        future.edges.push(static_edge("r", "late"));
        let context = run_with_cutoff(future, &[("r", 10_000_000_000)], 1_000_000_000);
        assert_eq!(context.stalled_at_cutoff(), vec![], "future-arrival node");
    }

    /// A parked reader whose producer has a request in flight is not a stall,
    /// and neither is one parked behind a node sleeping on its firing gate.
    #[test]
    fn a_reader_parked_beside_an_inflight_or_gated_producer_is_not_a_stall() {
        use aiperf_core::model::graph::model::{ChannelRequirement, Count};
        for gated in [false, true] {
            let completed = Rc::new(Cell::new(false));
            let output = completed.clone();
            let outcome = drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
                let mut graph = GraphRecord::default();
                declare_text_channels(&mut graph, &["op", "oq"]);
                Arc::make_mut(&mut graph.nodes).insert("p".into(), llm_node("op"));
                Arc::make_mut(&mut graph.nodes).insert("q".into(), llm_node("oq"));
                Arc::make_mut(&mut graph.nodes)
                    .get_mut("q")
                    .unwrap()
                    .as_llm_mut()
                    .unwrap()
                    .inputs
                    .push(ChannelRequirement {
                        channel: "op".into(),
                        count: Count::N(1),
                    });
                let mut producer_root = static_edge(START_NODE_ID, "p");
                if gated {
                    // A root whose start is still ahead is pending work.
                    producer_root.min_start_delay_us = Some(3_000_000.0);
                }
                graph.edges.push(producer_root);
                graph.edges.push(static_edge(START_NODE_ID, "q"));
                let executor = TraceExecutor::<Msg>::new(
                    Rc::new(graph),
                    Rc::new(EmptyMaterializer),
                    Rc::new(AnchoredServiceSink {
                        handle: handle.clone(),
                        // Not gated: the request itself takes 3 s to answer.
                        service_ns: if gated { &[] } else { &[("p", 3_000_000_000)] },
                    }),
                    handle.clone(),
                    stall_flags(),
                )
                .unwrap();
                let context = executor.build_context(trace("pending-work")).unwrap();
                executor.schedule_entries(&context);
                handle.wait_idle().await;
                output.set(!context.is_aborted() && context.completed_node_ids.borrow().len() == 2);
            });
            assert!(!outcome.deadlocked, "gated={gated}");
            assert!(completed.get(), "gated={gated}: both nodes complete");
        }
    }

    /// Declare `channels` as text outputs in `graph`.
    fn declare_text_channels(graph: &mut GraphRecord, channels: &[&str]) {
        for output in channels {
            Arc::make_mut(&mut graph.state).insert(
                (*output).to_string(),
                ChannelSpec {
                    channel_type: ChannelType::Text,
                    reducer: ReducerName::Overwrite,
                    unused_output: false,
                },
            );
        }
    }

    /// Admission policy that holds one node's admission for a fixed time, so a
    /// window extension can land while that node waits for its permit.
    struct SlowAdmissionPolicy {
        handle: Handle,
        node_id: &'static str,
        hold_ns: i64,
    }

    struct SlowAdmissionPermit;

    impl crate::graph::policy::NodeDispatchPermit for SlowAdmissionPermit {}

    #[async_trait(?Send)]
    impl crate::graph::policy::NodeDispatchPolicy for SlowAdmissionPolicy {
        async fn admit(
            &self,
            info: &crate::graph::policy::NodeDispatchInfo,
        ) -> Result<
            Box<dyn crate::graph::policy::NodeDispatchPermit>,
            crate::graph::policy::GraphPolicyError,
        > {
            if info.node_id == self.node_id {
                self.handle.sleep_ns(self.hold_ns).await;
            }
            Ok(Box::new(SlowAdmissionPermit))
        }
    }

    /// Admission policy that holds one node's admission for a fixed time and
    /// then refuses it with an ordinary (non-stop) policy error.
    struct FailingAdmissionPolicy {
        handle: Handle,
        node_id: &'static str,
        hold_ns: i64,
    }

    #[async_trait(?Send)]
    impl crate::graph::policy::NodeDispatchPolicy for FailingAdmissionPolicy {
        async fn admit(
            &self,
            info: &crate::graph::policy::NodeDispatchInfo,
        ) -> Result<
            Box<dyn crate::graph::policy::NodeDispatchPermit>,
            crate::graph::policy::GraphPolicyError,
        > {
            if info.node_id == self.node_id {
                self.handle.sleep_ns(self.hold_ns).await;
                return Err(crate::graph::policy::GraphPolicyError::Other(
                    "admission refused".into(),
                ));
            }
            Ok(Box::new(SlowAdmissionPermit))
        }
    }

    fn dispatch_edge_extension(
        executor: &Rc<TraceExecutor<Msg>>,
        context: &Rc<TraceContext>,
        source: &str,
        target: &str,
    ) -> Result<(), TraceError> {
        let mut edge = static_edge(source, target);
        edge.delay_after_predecessor_start_us = Some(ANCHOR_DELAY_US);
        executor.extend_window(
            context,
            BTreeMap::new(),
            vec![edge],
            BTreeMap::new(),
            BTreeMap::new(),
            Default::default(),
            Default::default(),
        )
    }

    /// An edge admitted while its target sleeps on an already-computed firing
    /// gate must still gate the target: the dispatch decision is not committed
    /// until the gate is re-read from the current adjacency.
    #[test]
    fn extension_during_the_gate_sleep_delays_the_dispatch() {
        let observed = Rc::new(Cell::new(0.0));
        let output = observed.clone();
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let mut graph = GraphRecord::default();
            declare_text_channels(&mut graph, &["oe", "oo", "oc"]);
            for (id, output) in [("early", "oe"), ("other", "oo"), ("c", "oc")] {
                Arc::make_mut(&mut graph.nodes).insert(id.to_string(), llm_node(output));
            }
            graph.edges.push(static_edge(START_NODE_ID, "early"));
            let mut other_root = static_edge(START_NODE_ID, "other");
            other_root.min_start_delay_us = Some(8_000_000.0);
            graph.edges.push(other_root);
            // `early` completes at once, so `c` sleeps on a 5 s completion gate.
            let mut completion = static_edge("early", "c");
            completion.delay_after_predecessor_us = Some(5_000_000.0);
            graph.edges.push(completion);

            let executor = build_executor(graph, handle.clone());
            let context = executor.build_context(trace("gate-sleep")).unwrap();
            executor.schedule_entries(&context);
            handle.sleep_ns(2_000_000_000).await;
            assert!(!context.node_dispatch_wall_us.borrow().contains_key("c"));
            dispatch_edge_extension(&executor, &context, "other", "c")
                .expect("an edge into a parked target is admitted");
            handle.wait_idle().await;
            assert!(!context.is_aborted());
            output.set(context.node_dispatch_wall_us.borrow()["c"]);
        });
        assert_eq!(
            observed.get(),
            9_000_000.0,
            "an edge admitted during the gate sleep must delay the dispatch to its deadline"
        );
    }

    /// Control for the deadline sleep: `c` arms its 6 s deadline at
    /// 5 s (the `late` dispatch plus 1 s), and an edge admitted at 5.5 s requires
    /// release at 9 s. `c` must still wait for it rather than dispatching at 6 s
    /// and letting `other`'s later completion re-schedule a completed node.
    #[test]
    fn extension_during_an_armed_deadline_sleep_delays_the_dispatch() {
        let observed = Rc::new(Cell::new(0.0));
        let output = observed.clone();
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let mut graph = GraphRecord::default();
            declare_text_channels(&mut graph, &["oe", "ol", "oo", "oc"]);
            for (id, output) in [
                ("early", "oe"),
                ("late", "ol"),
                ("other", "oo"),
                ("c", "oc"),
            ] {
                Arc::make_mut(&mut graph.nodes).insert(id.to_string(), llm_node(output));
            }
            graph.edges.push(static_edge(START_NODE_ID, "early"));
            let mut late_root = static_edge(START_NODE_ID, "late");
            late_root.min_start_delay_us = Some(5_000_000.0);
            graph.edges.push(late_root);
            let mut other_root = static_edge(START_NODE_ID, "other");
            other_root.min_start_delay_us = Some(8_000_000.0);
            graph.edges.push(other_root);
            let mut completion = static_edge("early", "c");
            completion.delay_after_predecessor_us = Some(ANCHOR_DELAY_US);
            graph.edges.push(completion);
            let mut dispatch = static_edge("late", "c");
            dispatch.delay_after_predecessor_start_us = Some(ANCHOR_DELAY_US);
            graph.edges.push(dispatch);

            let executor = build_executor(graph, handle.clone());
            let context = executor.build_context(trace("armed-deadline")).unwrap();
            executor.schedule_entries(&context);
            handle.sleep_ns(5_500_000_000).await;
            assert!(!context.node_dispatch_wall_us.borrow().contains_key("c"));
            let mut late_completion = static_edge("other", "c");
            late_completion.delay_after_predecessor_us = Some(ANCHOR_DELAY_US);
            executor
                .extend_window(
                    &context,
                    BTreeMap::new(),
                    vec![late_completion],
                    BTreeMap::new(),
                    BTreeMap::new(),
                    Default::default(),
                    Default::default(),
                )
                .expect("an edge into a target sleeping on its deadline is admitted");
            handle.wait_idle().await;
            assert!(
                !context.is_aborted(),
                "the late completion must not re-schedule an already-dispatched target"
            );
            output.set(context.node_dispatch_wall_us.borrow()["c"]);
        });
        assert_eq!(
            observed.get(),
            9_000_000.0,
            "the target must wait for the edge admitted while its deadline was armed"
        );
    }

    /// Same contract while the target waits for its admission permit: the edge
    /// is honoured before the permit is committed to a dispatch.
    #[test]
    fn extension_during_the_admission_wait_delays_the_dispatch() {
        let observed = Rc::new(Cell::new(0.0));
        let output = observed.clone();
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let mut graph = GraphRecord::default();
            declare_text_channels(&mut graph, &["oo", "oc"]);
            for (id, output) in [("other", "oo"), ("c", "oc")] {
                Arc::make_mut(&mut graph.nodes).insert(id.to_string(), llm_node(output));
            }
            let mut other_root = static_edge(START_NODE_ID, "other");
            other_root.min_start_delay_us = Some(8_000_000.0);
            graph.edges.push(other_root);
            graph.edges.push(static_edge(START_NODE_ID, "c"));

            let executor = TraceExecutor::<Msg>::new_with_policies(
                Rc::new(graph),
                Rc::new(EmptyMaterializer),
                Rc::new(AnchoredServiceSink {
                    handle: handle.clone(),
                    service_ns: &[],
                }),
                Rc::new(SlowAdmissionPolicy {
                    handle: handle.clone(),
                    node_id: "c",
                    hold_ns: 4_000_000_000,
                }),
                Rc::new(ResilientNodeFailurePolicy),
                handle.clone(),
                ExecutorFlags::default(),
            )
            .unwrap();
            let context = executor.build_context(trace("admission-wait")).unwrap();
            executor.schedule_entries(&context);
            handle.sleep_ns(2_000_000_000).await;
            assert!(!context.node_dispatch_wall_us.borrow().contains_key("c"));
            dispatch_edge_extension(&executor, &context, "other", "c")
                .expect("an edge into a target waiting for admission is admitted");
            handle.wait_idle().await;
            assert!(!context.is_aborted());
            output.set(context.node_dispatch_wall_us.borrow()["c"]);
        });
        assert_eq!(
            observed.get(),
            9_000_000.0,
            "an edge admitted during the admission wait must delay the dispatch to its deadline"
        );
    }

    /// The admission error arm is also a dispatch decision: it records a dispatch
    /// and, under the resilient failure policy, publishes a value that releases
    /// the node's successors. An edge admitted while admission waited must be
    /// applied before it, exactly as on the success arm.
    #[test]
    fn extension_during_an_admission_wait_that_fails_is_still_applied() {
        let observed = Rc::new(Cell::new(0.0));
        let output = observed.clone();
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let mut graph = GraphRecord::default();
            declare_text_channels(&mut graph, &["oo", "oc"]);
            for (id, output) in [("other", "oo"), ("c", "oc")] {
                Arc::make_mut(&mut graph.nodes).insert(id.to_string(), llm_node(output));
            }
            let mut other_root = static_edge(START_NODE_ID, "other");
            other_root.min_start_delay_us = Some(8_000_000.0);
            graph.edges.push(other_root);
            graph.edges.push(static_edge(START_NODE_ID, "c"));

            let executor = TraceExecutor::<Msg>::new_with_policies(
                Rc::new(graph),
                Rc::new(EmptyMaterializer),
                Rc::new(AnchoredServiceSink {
                    handle: handle.clone(),
                    service_ns: &[],
                }),
                Rc::new(FailingAdmissionPolicy {
                    handle: handle.clone(),
                    node_id: "c",
                    hold_ns: 4_000_000_000,
                }),
                Rc::new(ResilientNodeFailurePolicy),
                handle.clone(),
                ExecutorFlags::default(),
            )
            .unwrap();
            let context = executor
                .build_context(trace("failing-admission-wait"))
                .unwrap();
            executor.schedule_entries(&context);
            handle.sleep_ns(2_000_000_000).await;
            assert!(!context.node_dispatch_wall_us.borrow().contains_key("c"));
            dispatch_edge_extension(&executor, &context, "other", "c")
                .expect("an edge into a target waiting for admission is admitted");
            handle.wait_idle().await;
            assert!(
                !context.is_aborted(),
                "aborted: {:?}",
                context.abort.borrow()
            );
            output.set(context.node_dispatch_wall_us.borrow()["c"]);
        });
        assert_eq!(
            observed.get(),
            9_000_000.0,
            "a refused admission must still wait for the edge admitted while it waited"
        );
    }

    /// A tool target honours an edge admitted during its own gate sleep.
    #[test]
    fn extension_during_a_tool_gate_sleep_delays_the_dispatch() {
        let observed = Rc::new(Cell::new(0.0));
        let output = observed.clone();
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let mut graph = GraphRecord::default();
            declare_text_channels(&mut graph, &["ol", "oo", "ot"]);
            for (id, output) in [("late", "ol"), ("other", "oo")] {
                Arc::make_mut(&mut graph.nodes).insert(id.to_string(), llm_node(output));
            }
            Arc::make_mut(&mut graph.nodes).insert("tool".to_string(), tool_node("ot"));
            let mut late_root = static_edge(START_NODE_ID, "late");
            late_root.min_start_delay_us = Some(2_000_000.0);
            graph.edges.push(late_root);
            let mut other_root = static_edge(START_NODE_ID, "other");
            other_root.min_start_delay_us = Some(8_000_000.0);
            graph.edges.push(other_root);
            // `late` dispatches at 2 s, so the tool sleeps on a 6 s gate.
            let mut dispatch = static_edge("late", "tool");
            dispatch.delay_after_predecessor_start_us = Some(4_000_000.0);
            graph.edges.push(dispatch);

            let executor = TraceExecutor::<Msg>::new(
                Rc::new(graph),
                Rc::new(EmptyMaterializer),
                Rc::new(AnchoredServiceSink {
                    handle: handle.clone(),
                    service_ns: &[],
                }),
                handle.clone(),
                ExecutorFlags::default(),
            )
            .unwrap();
            let context = executor.build_context(trace("tool-gate-sleep")).unwrap();
            executor.schedule_entries(&context);
            handle.sleep_ns(3_000_000_000).await;
            assert!(!context.node_dispatch_wall_us.borrow().contains_key("tool"));
            dispatch_edge_extension(&executor, &context, "other", "tool")
                .expect("an edge into a parked tool target is admitted");
            handle.wait_idle().await;
            assert!(
                !context.is_aborted(),
                "aborted: {:?}",
                context.abort.borrow()
            );
            output.set(context.node_dispatch_wall_us.borrow()["tool"]);
        });
        assert_eq!(
            observed.get(),
            9_000_000.0,
            "an edge admitted during a tool's gate sleep must delay its dispatch"
        );
    }

    /// A dispatch-anchored edge whose source already dispatched must schedule
    /// its target through catch-up, not only terminal successors.
    #[test]
    fn extend_window_catches_up_a_dispatch_anchored_edge() {
        let observed = Rc::new(Cell::new(0.0));
        let output = observed.clone();
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let mut graph = GraphRecord::default();
            for (id, output) in [("src", "os"), ("c", "oc")] {
                Arc::make_mut(&mut graph.state).insert(
                    output.to_string(),
                    ChannelSpec {
                        channel_type: ChannelType::Text,
                        reducer: ReducerName::Overwrite,
                        unused_output: false,
                    },
                );
                Arc::make_mut(&mut graph.nodes).insert(id.to_string(), llm_node(output));
            }
            let mut src_root = static_edge(START_NODE_ID, "src");
            src_root.min_start_delay_us = Some(2_000_000.0);
            graph.edges.push(src_root);
            let executor = TraceExecutor::<Msg>::new(
                Rc::new(graph),
                Rc::new(EmptyMaterializer),
                Rc::new(AnchoredServiceSink {
                    handle: handle.clone(),
                    service_ns: &[("src", 10_000_000_000)],
                }),
                handle.clone(),
                ExecutorFlags::default(),
            )
            .unwrap();
            let context = executor.build_context(trace("dispatch-catch-up")).unwrap();
            executor.schedule_entries(&context);
            handle.sleep_ns(3_000_000_000).await;
            assert!(context.node_dispatch_wall_us.borrow().contains_key("src"));
            assert!(!context.scheduled_node_ids.borrow().contains("c"));

            let mut dispatch = static_edge("src", "c");
            dispatch.delay_after_predecessor_start_us = Some(ANCHOR_DELAY_US);
            executor
                .extend_window(
                    &context,
                    BTreeMap::new(),
                    vec![dispatch],
                    BTreeMap::new(),
                    BTreeMap::new(),
                    Default::default(),
                    Default::default(),
                )
                .unwrap();
            handle.wait_idle().await;
            assert!(!context.is_aborted());
            output.set(context.node_dispatch_wall_us.borrow()["c"]);
        });
        assert_eq!(
            observed.get(),
            3_000_000.0,
            "the late dispatch-anchored edge releases its target at the recorded dispatch plus its delay"
        );
    }

    /// Ignoring or compressing delays drops the delay, never the AND
    /// dependency: the mixed target still awaits every in-edge event.
    #[test]
    fn ignored_or_compressed_delays_still_await_every_in_edge_event() {
        for flags in [
            ExecutorFlags {
                ignore_edge_delays: true,
                ..Default::default()
            },
            ExecutorFlags {
                compress_edge_delays: true,
                ..Default::default()
            },
        ] {
            let observed = Rc::new(Cell::new(0.0));
            let output = observed.clone();
            drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
                let executor = TraceExecutor::<Msg>::new(
                    Rc::new(mixed_anchor_graph(0.0)),
                    Rc::new(EmptyMaterializer),
                    Rc::new(AnchoredServiceSink {
                        handle: handle.clone(),
                        service_ns: &[("early", 7_000_000_000)],
                    }),
                    handle.clone(),
                    flags,
                )
                .unwrap();
                let context = executor.build_context(trace("ignored-delays")).unwrap();
                executor.schedule_entries(&context);
                handle.wait_idle().await;
                assert!(!context.is_aborted());
                output.set(context.node_dispatch_wall_us.borrow()["mixed"]);
            });
            assert_eq!(
                observed.get(),
                7_000_000.0,
                "the mixed target must still wait for the completion event with delays ignored"
            );
        }
    }

    #[test]
    fn window_channel_declarations_reject_both_marker_flips_without_mutation() {
        for initial_marker in [false, true] {
            for incoming_marker in [false, true] {
                drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
                    let pool = LayeredSegmentBuilder::new();
                    let mut programs = aiperf_core::segment_store::program::ProgramBuilder::new();
                    let program = programs.node(None, &[], 0, 0, &pool).unwrap();
                    let mut graph = single_node_graph();
                    Arc::make_mut(&mut graph.state)
                        .get_mut("oa")
                        .unwrap()
                        .unused_output = initial_marker;
                    Arc::make_mut(&mut graph.nodes)
                        .get_mut("a")
                        .unwrap()
                        .as_llm_mut()
                        .unwrap()
                        .program = program;
                    graph.programs = programs.finish();
                    let programs = graph.programs.clone();
                    let channels = graph.program_channels.clone();
                    let exec = TraceExecutor::<Msg>::new(
                        Rc::new(graph),
                        Rc::new(EmptyMaterializer),
                        Rc::new(EchoSink),
                        handle.clone(),
                        ExecutorFlags::default(),
                    )
                    .unwrap();
                    let ctx = exec.build_context(trace("declaration-retention")).unwrap();
                    exec.schedule_entries(&ctx);
                    handle.wait_idle().await;
                    let before_specs = exec.channel_specs.borrow().clone();
                    let before_seq = ctx.store.current_seq();
                    let mut incoming_spec = before_specs["oa"].clone();
                    incoming_spec.unused_output = incoming_marker;
                    let admitted = exec.extend_window(
                        &ctx,
                        BTreeMap::from([("b".into(), llm_node("ob"))]),
                        vec![static_edge("a", "b")],
                        BTreeMap::from([
                            ("oa".into(), incoming_spec),
                            ("ob".into(), ChannelSpec::default()),
                        ]),
                        BTreeMap::from([("ob".into(), 1)]),
                        programs,
                        channels,
                    );
                    if initial_marker != incoming_marker {
                        assert!(
                            admitted
                                .unwrap_err()
                                .to_string()
                                .contains("changes channel declaration")
                        );
                        assert_eq!(exec.node_index.borrow().len(), 1);
                        assert!(!exec.node_index.borrow().contains_key("b"));
                        assert_eq!(*exec.channel_specs.borrow(), before_specs);
                        assert_eq!(ctx.store.current_seq(), before_seq);
                    } else {
                        admitted.unwrap();
                        handle.wait_idle().await;
                        assert!(ctx.completed_node_ids.borrow().contains("b"));
                        assert_eq!(
                            exec.channel_specs.borrow()["oa"].unused_output,
                            initial_marker
                        );
                        assert_eq!(ctx.store.current_seq(), before_seq + 1);
                    }
                });
            }
        }
    }

    #[test]
    fn result_rejects_unused_channels_added_after_context_construction() {
        use crate::graph::channel_store::VersionedChannelStore;
        for unused_output in [true, false] {
            let store = Rc::new(
                VersionedChannelStore::new(&BTreeMap::new(), &BTreeMap::new(), &BTreeMap::new())
                    .unwrap(),
            );
            let context = TraceContext::new(trace("result-retention"), store.clone());
            store
                .add_channels(
                    &BTreeMap::from([(
                        "later".into(),
                        ChannelSpec {
                            unused_output,
                            ..ChannelSpec::default()
                        },
                    )]),
                    &BTreeMap::new(),
                )
                .unwrap();
            store
                .write(
                    &["later".into()],
                    &serde_json::json!("nonempty reply"),
                    "writer",
                )
                .unwrap();
            let result = TraceExecutor::<Msg>::result(&context);
            if unused_output {
                assert!(
                    result
                        .unwrap_err()
                        .to_string()
                        .contains("observable channel snapshots")
                );
            } else {
                assert_eq!(
                    result.unwrap().channels["later"].as_value(),
                    Some(&serde_json::json!("nonempty reply"))
                );
            }
        }
    }

    #[test]
    fn unused_output_consumers_are_rejected_before_constructor_or_window_effects() {
        use aiperf_core::segment_store::program::{ProgramBuilder, PromptItem, SpliceKey};
        for unused_output in [false, true] {
            drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
                let pool = LayeredSegmentBuilder::new();
                let mut programs = ProgramBuilder::new();
                let source = programs.node(None, &[], 0, 0, &pool).unwrap();
                let consumer = programs
                    .node(None, &[PromptItem::Splice(SpliceKey(0))], 0, 0, &pool)
                    .unwrap();
                let mut graph = single_node_graph();
                let spec = Arc::make_mut(&mut graph.state).get_mut("oa").unwrap();
                spec.channel_type = ChannelType::Messages;
                spec.unused_output = unused_output;
                Arc::make_mut(&mut graph.nodes)
                    .get_mut("a")
                    .unwrap()
                    .as_llm_mut()
                    .unwrap()
                    .program = source;
                graph.programs = programs.finish();
                graph.program_channels = Arc::new(vec!["oa".into()]);
                let mut successor = llm_node("ob");
                successor.as_llm_mut().unwrap().program = consumer;
                let new_nodes = BTreeMap::from([("b".into(), successor)]);
                let new_specs = BTreeMap::from([("ob".into(), ChannelSpec::default())]);
                let edges = vec![static_edge("a", "b")];
                let materializer = Rc::new(SegmentItemsMaterializer::new(Arc::new(
                    pool.freeze().unwrap(),
                )));
                let mut full = graph.clone();
                Arc::make_mut(&mut full.nodes).extend(new_nodes.clone());
                Arc::make_mut(&mut full.state).extend(new_specs.clone());
                full.edges.extend(edges.clone());
                let built = TraceExecutor::<Msg>::new(
                    Rc::new(full),
                    materializer.clone(),
                    Rc::new(EchoSink),
                    handle.clone(),
                    ExecutorFlags::default(),
                );
                assert_eq!(built.is_err(), unused_output);
                let programs = graph.programs.clone();
                let channels = graph.program_channels.clone();
                let exec = TraceExecutor::<Msg>::new(
                    Rc::new(graph),
                    materializer,
                    Rc::new(EchoSink),
                    handle.clone(),
                    ExecutorFlags::default(),
                )
                .unwrap();
                let ctx = exec.build_context(trace("retention-admission")).unwrap();
                // Complete the source before admitting its value consumer.
                exec.schedule_entries(&ctx);
                handle.wait_idle().await;
                let before_seq = ctx.store.current_seq();
                let admitted = exec.extend_window(
                    &ctx,
                    new_nodes,
                    edges,
                    new_specs,
                    BTreeMap::from([("ob".into(), 1)]),
                    programs,
                    channels,
                );
                assert_eq!(admitted.is_err(), unused_output);
                if unused_output {
                    assert!(!exec.node_index.borrow().contains_key("b"));
                    assert!(!exec.channel_specs.borrow().contains_key("ob"));
                    assert_eq!(ctx.store.current_seq(), before_seq);
                } else {
                    handle.wait_idle().await;
                    let values = ctx.store.snapshot().unwrap();
                    let output = values["ob"].as_value().unwrap().to_string();
                    assert!(
                        output.contains("assistant"),
                        "unmarked splice must carry the reply: {output}"
                    );
                }
            });
        }
    }

    #[test]
    fn ready_node_keeps_gate_wire_while_later_node_uses_admitted_catalog() {
        struct CaptureSink(Rc<RefCell<BTreeMap<String, Bytes>>>);
        #[async_trait(?Send)]
        impl GraphSink<Msg> for CaptureSink {
            async fn dispatch(
                &self,
                node_id: &str,
                prompt: crate::graph::materialize::GraphPrompt,
                _: Option<usize>,
                _: &dyn Fn(),
            ) -> anyhow::Result<GraphReply<Msg>> {
                self.0
                    .borrow_mut()
                    .insert(node_id.into(), prompt.message_array()?);
                Ok(GraphReply::from_text("done".into()))
            }
        }
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;
            use aiperf_core::segment_store::program::{ProgramBuilder, PromptItem, SpliceKey};
            let pool = LayeredSegmentBuilder::new();
            let mut programs = ProgramBuilder::new();
            let gate_program = programs
                .node(None, &[PromptItem::Splice(SpliceKey(0))], 0, 0, &pool)
                .unwrap();
            let later_program = programs
                .node(None, &[PromptItem::Splice(SpliceKey(1))], 0, 0, &pool)
                .unwrap();
            let programs = programs.finish();
            let mut graph = single_node_graph();
            graph.programs = programs.clone();
            graph.program_channels = Arc::new(vec!["gate".into()]);
            for name in ["gate", "replacement"] {
                Arc::make_mut(&mut graph.state).insert(
                    name.into(),
                    ChannelSpec {
                        channel_type: ChannelType::Messages,
                        reducer: ReducerName::AddMessages,
                        unused_output: false,
                    },
                );
            }
            let a = Arc::make_mut(&mut graph.nodes)
                .get_mut("a")
                .unwrap()
                .as_llm_mut()
                .unwrap();
            a.program = gate_program;
            a.min_start_delay_us = Some(1_000.0);
            let wires = Rc::new(RefCell::new(BTreeMap::new()));
            let exec = TraceExecutor::<Msg>::new(
                Rc::new(graph),
                Rc::new(SegmentItemsMaterializer::new(Arc::new(
                    pool.freeze().unwrap(),
                ))),
                Rc::new(CaptureSink(wires.clone())),
                handle.clone(),
                ExecutorFlags::default(),
            )
            .unwrap();
            let mut seed = trace("window-during-delay");
            seed.initial_state.insert(
                "gate".into(),
                serde_json::json!([{"role":"user","content":"gate"}]),
            );
            seed.initial_state.insert(
                "replacement".into(),
                serde_json::json!([{"role":"user","content":"replacement"}]),
            );
            let ctx = exec.build_context(seed).unwrap();
            exec.schedule_entries(&ctx);
            let writer_exec = exec.clone();
            let writer_ctx = ctx.clone();
            let writer_handle = handle.clone();
            handle.spawn(async move {
                writer_handle.sleep_ns(100_000).await;
                let census = writer_ctx.memory_footprint();
                assert_eq!(
                    census
                        .components
                        .iter()
                        .find(|row| row.name == "graph.context.published_prompts")
                        .unwrap()
                        .elements,
                    1
                );
                let mut b = llm_node("ob");
                b.as_llm_mut().unwrap().program = later_program;
                writer_exec
                    .extend_window(
                        &writer_ctx,
                        BTreeMap::from([("b".into(), b)]),
                        vec![static_edge("a", "b")],
                        BTreeMap::from([(
                            "ob".into(),
                            ChannelSpec {
                                channel_type: ChannelType::Text,
                                reducer: ReducerName::Overwrite,
                                unused_output: false,
                            },
                        )]),
                        BTreeMap::from([("ob".into(), 1)]),
                        programs,
                        Arc::new(vec!["gate".into(), "replacement".into()]),
                    )
                    .unwrap();
            });
            handle.wait_idle().await;
            assert_eq!(
                wires.borrow()["a"].as_ref(),
                serde_json::to_vec(&serde_json::json!([{"role":"user","content":"gate"}])).unwrap()
            );
            assert_eq!(
                wires.borrow()["b"].as_ref(),
                serde_json::to_vec(&serde_json::json!([{"role":"user","content":"replacement"}]))
                    .unwrap()
            );
            assert_eq!(
                ctx.memory_footprint()
                    .components
                    .iter()
                    .find(|row| row.name == "graph.context.published_prompts")
                    .unwrap()
                    .elements,
                0
            );
        });
    }

    #[test]
    fn firing_delay_keeps_the_channel_owner_captured_at_the_gate() {
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let mut graph = single_node_graph();
            Arc::make_mut(&mut graph.state).insert(
                "messages".into(),
                ChannelSpec {
                    channel_type: ChannelType::Messages,
                    reducer: ReducerName::AddMessages,
                    unused_output: false,
                },
            );
            Arc::make_mut(&mut graph.nodes)
                .get_mut("a")
                .unwrap()
                .as_llm_mut()
                .unwrap()
                .min_start_delay_us = Some(1_000.0);
            let node = graph.nodes["a"].as_llm().unwrap().clone();
            let exec = build_executor(graph, handle.clone());
            let mut input = trace("gate");
            input.initial_state.insert(
                "messages".into(),
                serde_json::json!([{"id":"message","role":"user","content":"gate"}]),
            );
            let ctx = exec.build_context(input).unwrap();
            let mut gate = DispatchGate::default();
            let (captured, ()) = tokio::join!(
                exec.prepare_node_inputs("a", &node.inputs, &ctx, ["messages"], &mut gate, Ok),
                async {
                    handle.sleep_ns(100_000).await;
                    ctx.store
                        .write(
                            &["messages".into()],
                            &serde_json::json!([{"id":"message","role":"user","content":"later"}]),
                            "later-writer",
                        )
                        .unwrap();
                }
            );
            let captured = captured.unwrap().unwrap();
            assert!(handle.now_ns() >= 1_000_000);
            assert_eq!(
                captured["messages"].as_value().unwrap()[0]["content"],
                "gate"
            );
            assert_eq!(
                ctx.store.capture_selected(["messages"]).unwrap()["messages"]
                    .as_value()
                    .unwrap()[0]["content"],
                "later"
            );
        });
    }

    /// Proves the core catch-up claim: a completion-anchored edge from an
    /// already-completed predecessor, arriving in a later window via
    /// `extend_window`, still fires its (also new) target — honoring the real
    /// firing-gate delay — because the gate reads `a`'s recorded finish
    /// timestamp rather than wall-clock "now".
    #[test]
    fn extend_window_fires_completion_gated_successor_of_already_completed_predecessor() {
        let out: Rc<RefCell<Option<(bool, i64)>>> = Rc::new(RefCell::new(None));
        let out2 = out.clone();
        let body = move |handle: Handle| async move {
            let exec = build_executor(single_node_graph(), handle.clone());
            let ctx = exec.build_context(trace("t1")).unwrap();
            exec.schedule_entries(&ctx);
            handle.wait_idle().await;
            assert!(
                ctx.completed_node_ids.borrow().contains("a"),
                "window 1 must complete node a before window 2 arrives"
            );

            let mut new_nodes = BTreeMap::new();
            new_nodes.insert("b".to_string(), llm_node("ob"));
            let mut edge = static_edge("a", "b");
            edge.delay_after_predecessor_us = Some(1_000.0); // 1000us completion gate
            let mut new_specs = BTreeMap::new();
            new_specs.insert(
                "ob".to_string(),
                ChannelSpec {
                    channel_type: ChannelType::Text,
                    reducer: ReducerName::Overwrite,
                    unused_output: false,
                },
            );
            let mut new_producers = BTreeMap::new();
            new_producers.insert("ob".to_string(), 1);

            let t0 = handle.now_ns();
            exec.extend_window(
                &ctx,
                new_nodes,
                vec![edge],
                new_specs,
                new_producers,
                Default::default(),
                Default::default(),
            )
            .unwrap();
            handle.wait_idle().await;
            let elapsed_ns = handle.now_ns() - t0;

            *out2.borrow_mut() = Some((ctx.completed_node_ids.borrow().contains("b"), elapsed_ns));
        };
        drive_sim(Rc::new(SimClock::new()), body);

        let (b_completed, elapsed_ns) = out.borrow_mut().take().unwrap();
        assert!(b_completed, "b must fire from a's catch-up successor pass");
        assert!(
            elapsed_ns >= 1_000_000,
            "the 1000us completion gate must be honored (elapsed {elapsed_ns}ns)"
        );
    }

    /// A window that redeclares an already-known node id must fail cleanly
    /// and leave the executor otherwise usable.
    #[test]
    fn extend_window_rejects_duplicate_node_id_without_corrupting_state() {
        let out: Rc<RefCell<Option<bool>>> = Rc::new(RefCell::new(None));
        let out2 = out.clone();
        let body = move |handle: Handle| async move {
            let exec = build_executor(single_node_graph(), handle.clone());
            let ctx = exec.build_context(trace("t1")).unwrap();
            exec.schedule_entries(&ctx);
            handle.wait_idle().await;

            let mut dup_nodes = BTreeMap::new();
            dup_nodes.insert("a".to_string(), llm_node("oa"));
            let err = exec
                .extend_window(
                    &ctx,
                    dup_nodes,
                    Vec::new(),
                    BTreeMap::new(),
                    BTreeMap::new(),
                    Default::default(),
                    Default::default(),
                )
                .unwrap_err();
            assert!(err.to_string().contains("redeclared node"));
            // The rejected window must not have disturbed the existing node.
            assert_eq!(exec.node_index.borrow().len(), 1);

            // The executor is still fully usable for a genuinely new window.
            let mut new_nodes = BTreeMap::new();
            new_nodes.insert("b".to_string(), llm_node("ob"));
            let mut new_specs = BTreeMap::new();
            new_specs.insert(
                "ob".to_string(),
                ChannelSpec {
                    channel_type: ChannelType::Text,
                    reducer: ReducerName::Overwrite,
                    unused_output: false,
                },
            );
            let mut new_producers = BTreeMap::new();
            new_producers.insert("ob".to_string(), 1);
            exec.extend_window(
                &ctx,
                new_nodes,
                vec![static_edge("a", "b")],
                new_specs,
                new_producers,
                Default::default(),
                Default::default(),
            )
            .unwrap();
            handle.wait_idle().await;

            *out2.borrow_mut() = Some(ctx.completed_node_ids.borrow().contains("b"));
        };
        drive_sim(Rc::new(SimClock::new()), body);

        assert_eq!(out.borrow_mut().take(), Some(true));
    }

    /// A cross-window mixed fan-in (an existing dispatch edge plus a newly
    /// arriving completion edge on the same target) is admitted across the
    /// window boundary, routed by anchor kind, and actually gates the target.
    ///
    /// It pins the window boundary: the extension succeeds, the earlier window's `late -> c` edge is the one
    /// the scheduler routes as dispatch-anchored, the arriving `early -> c`
    /// edge is completion-anchored, and the target ends with exactly those two
    /// in-edges. It then proves the edge has an effect: `early` already
    /// finished, so catch-up schedules `c` while it parks on `late`'s dispatch,
    /// and `c` releases at the later of the two deadlines.
    #[test]
    fn extend_window_admits_cross_window_mixed_anchor_fan_in() {
        let observed = Rc::new(Cell::new(0.0));
        let output = observed.clone();
        let body = move |handle: Handle| async move {
            let mut graph = GraphRecord::default();
            for (id, output) in [("early", "oe"), ("late", "ol"), ("c", "oc")] {
                Arc::make_mut(&mut graph.state).insert(
                    output.to_string(),
                    ChannelSpec {
                        channel_type: ChannelType::Text,
                        reducer: ReducerName::Overwrite,
                        unused_output: false,
                    },
                );
                Arc::make_mut(&mut graph.nodes).insert(id.to_string(), llm_node(output));
            }
            graph.edges.push(static_edge(START_NODE_ID, "early"));
            let mut late_root = static_edge(START_NODE_ID, "late");
            late_root.min_start_delay_us = Some(5_000_000.0);
            graph.edges.push(late_root);
            let mut dispatch = static_edge("late", "c");
            dispatch.delay_after_predecessor_start_us = Some(ANCHOR_DELAY_US);
            graph.edges.push(dispatch);

            let exec = build_executor(graph, handle.clone());
            let ctx = exec.build_context(trace("cross-window")).unwrap();
            exec.schedule_entries(&ctx);
            // `early` finishes at 0; let that land before the window arrives.
            handle.sleep_ns(1_000_000_000).await;
            assert!(!ctx.scheduled_node_ids.borrow().contains("c"));

            let mut completion = static_edge("early", "c");
            completion.delay_after_predecessor_us = Some(ANCHOR_DELAY_US);
            exec.extend_window(
                &ctx,
                BTreeMap::new(),
                vec![completion],
                BTreeMap::new(),
                BTreeMap::new(),
                Default::default(),
                Default::default(),
            )
            .unwrap();
            // The earlier dispatch-anchored edge is untouched and the arriving
            // edge is routed as completion-anchored.
            assert_eq!(
                exec.scheduler
                    .borrow()
                    .start_anchored_successors("late")
                    .map(String::from)
                    .collect::<Vec<_>>(),
                vec!["c"]
            );
            assert_eq!(
                exec.scheduler
                    .borrow()
                    .successors_after("early")
                    .map(String::from)
                    .collect::<Vec<_>>(),
                vec!["c"]
            );
            assert_eq!(exec.scheduler.borrow().incoming_static_edges("c").len(), 2);

            handle.wait_idle().await;
            assert!(!ctx.is_aborted());
            output.set(ctx.node_dispatch_wall_us.borrow()["c"]);
        };
        drive_sim(Rc::new(SimClock::new()), body);

        assert_eq!(
            observed.get(),
            6_000_000.0,
            "the late completion edge must gate the target, not be accepted with no effect"
        );
    }

    struct CancelledResponseSink;

    #[async_trait(?Send)]
    impl GraphSink<Msg> for CancelledResponseSink {
        async fn dispatch(
            &self,
            _node_id: &str,
            _messages: crate::graph::materialize::GraphPrompt,
            _max_tokens: Option<usize>,
            _on_first_token: &dyn Fn(),
        ) -> anyhow::Result<GraphReply<Msg>> {
            Ok(GraphReply::cancelled())
        }
    }

    #[test]
    fn cancelled_strict_source_call_never_writes_recorded_assistant_wire() {
        let recorded_wire = Bytes::from_static(
            br#"{ "role" : "assistant", "content" : "recorded source must not mask cancellation" }"#,
        );
        let mut pool = LayeredSegmentBuilder::new();
        let recorded_assistant_response = pool
            .intern_raw(recorded_wire)
            .expect("recorded assistant response segment");
        let materializer = Rc::new(SegmentItemsMaterializer::new(Arc::new(
            pool.freeze().unwrap(),
        )));
        let mut graph = GraphRecord::default();
        Arc::make_mut(&mut graph.state).insert(
            "reply".into(),
            ChannelSpec {
                channel_type: ChannelType::Messages,
                reducer: ReducerName::AddMessages,
                unused_output: false,
            },
        );
        Arc::make_mut(&mut graph.nodes).insert(
            "llm".into(),
            ExecutableGraphNode::Llm(LlmNode {
                output: "reply".into(),
                streaming: true,
                inputs: Vec::new(),
                min_start_delay_us: None,
                max_tokens: None,
                program: Default::default(),
                request: None,
                recorded_assistant_response: Some(recorded_assistant_response),
                current_turn_messages: None,
                metadata: BTreeMap::new(),
            }),
        );
        graph.edges.push(static_edge(START_NODE_ID, "llm"));

        let result = Rc::new(RefCell::new(None));
        let result_out = result.clone();
        let body = move |handle: Handle| async move {
            let executor = TraceExecutor::new(
                Rc::new(graph),
                materializer,
                Rc::new(CancelledResponseSink),
                handle.clone(),
                ExecutorFlags::default(),
            )
            .expect("executor");
            let context = executor
                .build_context(trace("cancelled-strict-source"))
                .expect("context");
            executor.schedule_entries(&context);
            handle.wait_idle().await;
            *result_out.borrow_mut() =
                Some(TraceExecutor::<Msg>::result(&context).expect("result"));
        };
        drive_sim(Rc::new(SimClock::new()), body);

        let result = result.borrow_mut().take().expect("trace result");
        assert!(
            !matches!(
                result.channels.get("reply"),
                Some(ChanVal::EncodedMessages { wires, .. })
                    if wires == &vec![Bytes::from_static(
                        br#"{ "role" : "assistant", "content" : "recorded source must not mask cancellation" }"#
                    )]
            ),
            "a cancelled live call must not install its strict recorded successor"
        );
    }

    struct LiveResponseSink {
        dispatched: Rc<Cell<bool>>,
    }

    #[async_trait(?Send)]
    impl GraphSink<Msg> for LiveResponseSink {
        async fn dispatch(
            &self,
            _node_id: &str,
            _messages: crate::graph::materialize::GraphPrompt,
            _max_tokens: Option<usize>,
            on_first_token: &dyn Fn(),
        ) -> anyhow::Result<GraphReply<Msg>> {
            self.dispatched.set(true);
            on_first_token();
            Ok(GraphReply::from_text("live endpoint response".into()))
        }
    }

    struct CompletingBranchSink {
        started_branches: Rc<Cell<usize>>,
        branch_started: Rc<tokio::sync::Notify>,
        release_branches: Rc<tokio::sync::Notify>,
        side_effects: Rc<RefCell<Vec<String>>>,
    }

    #[async_trait(?Send)]
    impl GraphSink<Msg> for CompletingBranchSink {
        async fn dispatch(
            &self,
            node_id: &str,
            _messages: crate::graph::materialize::GraphPrompt,
            _max_tokens: Option<usize>,
            on_first_token: &dyn Fn(),
        ) -> anyhow::Result<GraphReply<Msg>> {
            if node_id == "complete" {
                on_first_token();
                while self.started_branches.get() < 3 {
                    self.branch_started.notified().await;
                }
                self.release_branches.notify_waiters();
                return Ok(GraphReply::trace_completed());
            }

            self.started_branches
                .set(self.started_branches.get().saturating_add(1));
            self.branch_started.notify_waiters();
            self.release_branches.notified().await;
            self.side_effects.borrow_mut().push(node_id.to_owned());
            anyhow::bail!("branch {node_id} continued after trace completion")
        }
    }

    #[test]
    fn node_completion_stops_parallel_start_and_first_token_branches() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(tokio::task::LocalSet::new().run_until(async {
            let mut graph = GraphRecord::default();
            for node_id in ["complete", "parallel", "start-child", "first-token-child"] {
                Arc::make_mut(&mut graph.state).insert(
                    format!("{node_id}-output"),
                    ChannelSpec {
                        channel_type: ChannelType::Messages,
                        reducer: ReducerName::AddMessages,
                        unused_output: false,
                    },
                );
                Arc::make_mut(&mut graph.nodes)
                    .insert(node_id.into(), llm_node(&format!("{node_id}-output")));
            }
            graph.edges = vec![
                static_edge(START_NODE_ID, "complete"),
                static_edge(START_NODE_ID, "parallel"),
                StaticEdge {
                    delay_after_predecessor_start_us: Some(0.0),
                    ..static_edge("complete", "start-child")
                },
                StaticEdge {
                    delay_after_predecessor_first_token_us: Some(0.0),
                    ..static_edge("complete", "first-token-child")
                },
            ];
            let side_effects = Rc::new(RefCell::new(Vec::new()));
            let sink = Rc::new(CompletingBranchSink {
                started_branches: Rc::new(Cell::new(0)),
                branch_started: Rc::new(tokio::sync::Notify::new()),
                release_branches: Rc::new(tokio::sync::Notify::new()),
                side_effects: side_effects.clone(),
            });
            let handle = Handle::new(Rc::new(SimClock::new()));
            let executor = TraceExecutor::new(
                Rc::new(graph),
                Rc::new(EmptyMaterializer),
                sink,
                handle.clone(),
                ExecutorFlags::default(),
            )
            .unwrap();
            let context = executor
                .build_context(trace("complete-branched-trace"))
                .unwrap();

            executor.schedule_entries(&context);
            handle.wait_idle().await;

            assert!(context.abort.borrow().is_none());
            assert!(side_effects.borrow().is_empty());
            for cancelled in ["parallel", "start-child", "first-token-child"] {
                assert!(!context.completed_node_ids.borrow().contains(cancelled));
                assert!(!context.node_finish_wall_us.borrow().contains_key(cancelled));
            }
            assert_eq!(
                TraceExecutor::<Msg>::result(&context).unwrap().completion,
                TraceCompletion::completed_by_node()
            );
        }));
    }

    #[test]
    fn completed_strict_source_call_writes_exact_recorded_assistant_wire() {
        let recorded_wire = Bytes::from_static(
            br#"{ "role" : "assistant", "content" : null, "tool_calls" : [{"id":"call_source_id","type":"function","function":{"name":"bash","arguments":"{\"command\":\"pwd\"}"}}] }"#,
        );
        let mut pool = LayeredSegmentBuilder::new();
        let recorded_assistant_response = pool
            .intern_raw(recorded_wire.clone())
            .expect("recorded assistant response segment");
        let materializer = Rc::new(SegmentItemsMaterializer::new(Arc::new(
            pool.freeze().unwrap(),
        )));
        let dispatched = Rc::new(Cell::new(false));
        let sink = Rc::new(LiveResponseSink {
            dispatched: dispatched.clone(),
        });
        let mut graph = GraphRecord::default();
        Arc::make_mut(&mut graph.state).insert(
            "reply".into(),
            ChannelSpec {
                channel_type: ChannelType::Messages,
                reducer: ReducerName::AddMessages,
                unused_output: false,
            },
        );
        Arc::make_mut(&mut graph.nodes).insert(
            "llm".into(),
            ExecutableGraphNode::Llm(LlmNode {
                output: "reply".into(),
                streaming: true,
                inputs: Vec::new(),
                min_start_delay_us: None,
                max_tokens: None,
                program: Default::default(),
                request: None,
                recorded_assistant_response: Some(recorded_assistant_response),
                current_turn_messages: None,
                metadata: BTreeMap::new(),
            }),
        );
        graph.edges.push(static_edge(START_NODE_ID, "llm"));

        let result = Rc::new(RefCell::new(None));
        let result_out = result.clone();
        let body = move |handle: Handle| async move {
            let executor = TraceExecutor::new(
                Rc::new(graph),
                materializer,
                sink,
                handle.clone(),
                ExecutorFlags::default(),
            )
            .expect("executor");
            let context = executor
                .build_context(trace("strict-source"))
                .expect("context");
            executor.schedule_entries(&context);
            handle.wait_idle().await;
            *result_out.borrow_mut() =
                Some(TraceExecutor::<Msg>::result(&context).expect("result"));
        };
        drive_sim(Rc::new(SimClock::new()), body);

        assert!(dispatched.get(), "the live endpoint call must still occur");
        let result = result.borrow_mut().take().expect("trace result");
        let ChanVal::EncodedMessages { wires, .. } = &result.channels["reply"] else {
            panic!("strict source response must write a messages channel")
        };
        assert_eq!(wires, &vec![recorded_wire.clone()]);
        let ChanVal::EncodedMessages { forms, .. } = &result.channels["reply"] else {
            panic!("strict source response must retain separate canonical forms")
        };
        let reference: Value = serde_json::from_slice(&recorded_wire).unwrap();
        let canonical = forms.canonical().unwrap();
        assert_eq!(
            canonical.wires()[0].as_ref(),
            serde_json::to_vec(&reference).unwrap()
        );
        assert_ne!(canonical.wires()[0], recorded_wire);
        assert_eq!(canonical.first_role("assistant"), Some(0));
    }

    #[test]
    fn explicit_reply_wire_keeps_its_rendering_separate_from_reducer_value() {
        let mut graph = GraphRecord::default();
        Arc::make_mut(&mut graph.state).insert(
            "reply".into(),
            ChannelSpec {
                channel_type: ChannelType::Messages,
                reducer: ReducerName::AddMessages,
                unused_output: false,
            },
        );
        let executor = TraceExecutor::new(
            Rc::new(graph),
            Rc::new(EmptyMaterializer),
            Rc::new(LiveResponseSink {
                dispatched: Rc::new(Cell::new(false)),
            }),
            Handle::new(Rc::new(SimClock::new())),
            ExecutorFlags::default(),
        )
        .unwrap();
        let original = Bytes::from_static(br#"{ "role":"assistant", "content":"wire" }"#);
        let mut reply = GraphReply::<Msg>::from_text("decoded".into());
        reply.wire = Some(original.clone());
        let channel = executor.reply_value_for_output("reply", reply);
        let ChanVal::EncodedMessages {
            value,
            wires,
            forms,
        } = channel
        else {
            panic!("reply must publish encoded messages")
        };
        assert_eq!(value[0]["content"], "decoded");
        assert_eq!(wires[0], original);
        let canonical = forms.canonical().unwrap();
        let reference: Value = serde_json::from_slice(&original).unwrap();
        assert_eq!(
            canonical.wires()[0].as_ref(),
            serde_json::to_vec(&reference).unwrap()
        );
        assert_eq!(reference["content"], "wire");
    }

    /// Sink with fixed per-node virtual durations for the background-branch guard.
    struct BackgroundBranchSink {
        handle: Handle,
        durations_ns: BTreeMap<&'static str, i64>,
    }

    #[async_trait(?Send)]
    impl GraphSink<Msg> for BackgroundBranchSink {
        async fn dispatch(
            &self,
            node_id: &str,
            _: crate::graph::materialize::GraphPrompt,
            _: Option<usize>,
            first: &dyn Fn(),
        ) -> anyhow::Result<GraphReply<Msg>> {
            first();
            self.handle.sleep_ns(self.durations_ns[node_id]).await;
            Ok(GraphReply::from_text(node_id.to_owned()))
        }
    }

    /// Premise guard for `generated_agent` stream anchoring: a background
    /// (non-joined) branch keeps its trace live, so the trace's admission scope
    /// outlives the root session's final node until the branch finishes.
    ///
    /// Graph: `root0 -> root1` is the root session (`root1` is its final node);
    /// `root0 -> bg` is a background branch that nothing joins. Virtual
    /// durations: `root0` 1s, `root1` 2s, `bg` 100s.
    ///
    /// Mechanism:
    /// - `TraceExecutor::schedule` spawns every node task on the clock
    ///   `Handle` (`self.handle.spawn`), which counts it in-flight.
    /// - Trace completion is `Handle::wait_idle`, which returns only at zero
    ///   in-flight tasks; the backend awaits it (`idle.await`) in
    ///   `LocalGraphTraceExecutionBackend::execute_static_trace`. A caller's
    ///   admission permit is held across that future, so it is released only
    ///   when the background branch finishes.
    /// - Nothing releases the trace at the root's final node: a trace completes
    ///   early only via an explicit `CompleteTrace` reply
    ///   (`ctx.complete_by_node`), which cancels siblings rather than letting
    ///   them trail, and no node here requests it.
    ///
    /// Therefore a stream's next tree waits for its background children. This
    /// guard is about whole-trace lifetime only: it pins that the trace, and
    /// the admission scope held across it, outlives the root session's final
    /// node while a background branch runs. It says nothing about stream-slot
    /// reuse, which the stream anchor governs separately and which does not
    /// change this mechanism. If this test fails, the trace-lifetime mechanism
    /// changed, and the generated-agent stream pacing that relies on it must be
    /// revisited with this guard.
    #[test]
    fn background_branch_keeps_trace_live_after_root_final_node_completes() {
        const ROOT_FINAL_FINISH_NS: i64 = 3_000_000_000;
        const BACKGROUND_FINISH_NS: i64 = 101_000_000_000;
        let graph_with_background_branch = || {
            let mut graph = GraphRecord::default();
            for node_id in ["root0", "root1", "bg"] {
                Arc::make_mut(&mut graph.state).insert(
                    format!("{node_id}-output"),
                    ChannelSpec {
                        channel_type: ChannelType::Messages,
                        reducer: ReducerName::AddMessages,
                        unused_output: false,
                    },
                );
                Arc::make_mut(&mut graph.nodes)
                    .insert(node_id.into(), llm_node(&format!("{node_id}-output")));
            }
            graph.edges = vec![
                static_edge(START_NODE_ID, "root0"),
                static_edge("root0", "root1"),
                static_edge("root0", "bg"),
            ];
            graph
        };
        let durations_ns = || {
            BTreeMap::from([
                ("root0", 1_000_000_000),
                ("root1", 2_000_000_000),
                ("bg", 100_000_000_000),
            ])
        };

        // Executor level: wait_idle resolves only after the background branch.
        let observed = Rc::new(RefCell::new(None));
        let out = observed.clone();
        let graph = graph_with_background_branch();
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let executor = TraceExecutor::<Msg>::new(
                Rc::new(graph),
                Rc::new(EmptyMaterializer),
                Rc::new(BackgroundBranchSink {
                    handle: handle.clone(),
                    durations_ns: durations_ns(),
                }),
                handle.clone(),
                ExecutorFlags::default(),
            )
            .unwrap();
            let context = executor.build_context(trace("background-branch")).unwrap();
            executor.schedule_entries(&context);
            handle.wait_idle().await;
            let finishes = context.node_finish_wall_us.borrow().clone();
            *out.borrow_mut() = Some((
                handle.now_ns(),
                finishes,
                context.abort.borrow().is_none(),
                context.completion.get(),
            ));
        });
        let (idle_at_ns, finishes, no_abort, completion) = observed.borrow_mut().take().unwrap();
        assert!(no_abort);
        assert_eq!(finishes["root1"], ROOT_FINAL_FINISH_NS as f64 / 1_000.0);
        assert_eq!(finishes["bg"], BACKGROUND_FINISH_NS as f64 / 1_000.0);
        assert_eq!(
            idle_at_ns, BACKGROUND_FINISH_NS,
            "the trace stays live until the background branch finishes, not at the root's final node"
        );
        assert_eq!(completion, TraceCompletion::Exhausted);

        // Backend level: the future a caller holds its admission permit across.
        let released_at = Rc::new(Cell::new(None));
        let out = released_at.clone();
        let graph = graph_with_background_branch();
        let clock = Rc::new(SimClock::new());
        let backend_clock = clock.clone();
        drive_sim(clock, move |handle: Handle| async move {
            let backend = crate::graph::execution::LocalGraphTraceExecutionBackend::<Msg>::new(
                backend_clock,
                Rc::new(EmptyMaterializer),
                Rc::new(BackgroundBranchSink {
                    handle: handle.clone(),
                    durations_ns: durations_ns(),
                }),
            )
            .with_force_full(true);
            let completion = backend
                .execute_static_trace(
                    aiperf_core::model::graph::model::GraphTracePlan {
                        graph,
                        trace: trace("background-branch-backend"),
                        arrival_offset_ns: None,
                    },
                    Phase::Profiling,
                    TraceSubphase::Profiling,
                    None,
                )
                .await
                .unwrap();
            assert_eq!(completion, TraceCompletion::Exhausted);
            out.set(Some(handle.now_ns()));
        });
        assert_eq!(released_at.get(), Some(BACKGROUND_FINISH_NS));
    }

    /// The planned-abort node's own deadline, in milliseconds.
    const PLANNED_ABORT_MS: u64 = 100;

    /// A sink that honours the dispatch's post-send cancellation deadline the
    /// way the native transport does: a node dispatched with `cancel_after_ns`
    /// sleeps that long on the injected clock and settles `Cancelled`; any
    /// other node completes immediately. Every dispatch is logged with the
    /// deadline it received and the instant it settled.
    struct CancelAfterSink {
        handle: Handle,
        dispatched: RefCell<Vec<(String, Option<i64>, i64)>>,
    }

    #[async_trait(?Send)]
    impl GraphSink<Msg> for CancelAfterSink {
        async fn dispatch(
            &self,
            node_id: &str,
            _: crate::graph::materialize::GraphPrompt,
            _: Option<usize>,
            first: &dyn Fn(),
        ) -> anyhow::Result<GraphReply<Msg>> {
            first();
            Ok(GraphReply::from_text(format!("[{node_id}]")))
        }

        async fn dispatch_request_with_context(
            &self,
            node_id: &str,
            request: crate::graph::materialize::MaterializedGraphRequest,
            _context: &GraphDispatchContext,
            options: GraphDispatchOptions,
            first: &dyn Fn(),
        ) -> anyhow::Result<GraphReply<Msg>> {
            let reply = match options.cancel_after_ns {
                Some(cancel_after_ns) => {
                    self.handle.sleep_ns(cancel_after_ns).await;
                    GraphReply::cancelled()
                }
                None => {
                    self.dispatch(node_id, request.prompt, request.max_tokens, first)
                        .await?
                }
            };
            self.dispatched.borrow_mut().push((
                node_id.to_owned(),
                options.cancel_after_ns,
                self.handle.now_ns(),
            ));
            Ok(reply)
        }
    }

    /// A competing client deadline from some other source, such as a phase
    /// request-cancellation policy, applied to the planned-abort node only so
    /// its successor completes normally.
    struct CompetingDeadlinePolicy(Option<i64>);

    struct CompetingDeadlinePermit(Option<i64>);

    impl crate::graph::policy::NodeDispatchPermit for CompetingDeadlinePermit {
        fn options(&self) -> GraphDispatchOptions {
            GraphDispatchOptions {
                cancel_after_ns: self.0,
                issue: None,
            }
        }
    }

    #[async_trait(?Send)]
    impl NodeDispatchPolicy for CompetingDeadlinePolicy {
        async fn admit(
            &self,
            info: &NodeDispatchInfo,
        ) -> Result<Box<dyn crate::graph::policy::NodeDispatchPermit>, GraphPolicyError> {
            Ok(Box::new(CompetingDeadlinePermit(
                self.0.filter(|_| info.node_id == "abort"),
            )))
        }
    }

    /// Records every failure the executor reports and lets the DAG drain.
    #[derive(Default)]
    struct RecordingFailurePolicy(RefCell<Vec<NodeFailure>>);

    impl NodeFailurePolicy for RecordingFailurePolicy {
        fn on_failure(&self, failure: &NodeFailure) -> NodeFailureDisposition {
            self.0.borrow_mut().push(failure.clone());
            NodeFailureDisposition::ContinueWithEmpty
        }
    }

    /// `abort` (planned to abort `PLANNED_ABORT_MS` after dispatch) → `after`.
    fn planned_abort_graph() -> GraphRecord {
        let mut graph = GraphRecord::default();
        for channel in ["o_abort", "o_after"] {
            Arc::make_mut(&mut graph.state).insert(
                channel.to_string(),
                ChannelSpec {
                    channel_type: ChannelType::Text,
                    reducer: ReducerName::Overwrite,
                    unused_output: false,
                },
            );
        }
        let mut abort = llm_node("o_abort");
        let ExecutableGraphNode::Llm(node) = &mut abort else {
            panic!("llm_node builds an LLM node")
        };
        node.metadata.insert(
            PLANNED_ABORT_AFTER_MS_METADATA_KEY.to_owned(),
            serde_json::json!(PLANNED_ABORT_MS),
        );
        Arc::make_mut(&mut graph.nodes).insert("abort".to_string(), abort);
        Arc::make_mut(&mut graph.nodes).insert("after".to_string(), llm_node("o_after"));
        graph.edges.push(static_edge(START_NODE_ID, "abort"));
        graph.edges.push(static_edge("abort", "after"));
        graph
    }

    struct PlannedAbortOutcome {
        failures: Vec<NodeFailure>,
        dispatched: Vec<(String, Option<i64>, i64)>,
        completed: Vec<String>,
    }

    /// Run [`planned_abort_graph`] under `competing_deadline_ns` on a SimClock.
    fn run_planned_abort(competing_deadline_ns: Option<i64>) -> PlannedAbortOutcome {
        let outcome = Rc::new(RefCell::new(None));
        let out = outcome.clone();
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            let sink = Rc::new(CancelAfterSink {
                handle: handle.clone(),
                dispatched: RefCell::new(Vec::new()),
            });
            let failures = Rc::new(RecordingFailurePolicy::default());
            let executor = TraceExecutor::<Msg>::new_with_policies(
                Rc::new(planned_abort_graph()),
                Rc::new(EmptyMaterializer),
                sink.clone(),
                Rc::new(CompetingDeadlinePolicy(competing_deadline_ns)),
                failures.clone(),
                handle.clone(),
                ExecutorFlags::default(),
            )
            .unwrap();
            let ctx = executor.build_context(trace("planned-abort")).unwrap();
            executor.schedule_entries(&ctx);
            handle.wait_idle().await;
            let mut completed: Vec<String> =
                ctx.completed_node_ids.borrow().iter().cloned().collect();
            completed.sort();
            *out.borrow_mut() = Some(PlannedAbortOutcome {
                failures: failures.0.borrow().clone(),
                dispatched: sink.dispatched.borrow().clone(),
                completed,
            });
        });
        outcome.borrow_mut().take().expect("simulation ran")
    }

    /// The plan's own abort deadline is the only client deadline: the
    /// cancellation it causes is the expected plan outcome, so the node
    /// completes without a `CancelledReply` failure and releases its successor.
    #[test]
    fn a_planned_abort_that_fires_completes_the_node_without_a_failure() {
        let planned_ns = i64::try_from(PLANNED_ABORT_MS).unwrap() * 1_000_000;
        let outcome = run_planned_abort(None);
        assert_eq!(
            outcome.dispatched,
            vec![
                ("abort".to_owned(), Some(planned_ns), planned_ns),
                ("after".to_owned(), None, planned_ns),
            ],
            "the planned deadline reaches the sink and the successor dispatches when it fires"
        );
        assert!(
            outcome.failures.is_empty(),
            "a planned abort is never a node failure: {:?}",
            outcome.failures
        );
        assert_eq!(outcome.completed, vec!["abort", "after"]);
    }

    /// A later competing deadline loses the merge: the plan's deadline is the
    /// one dispatched, so its cancellation is still the planned outcome.
    #[test]
    fn a_planned_abort_beating_a_later_competing_deadline_is_not_a_failure() {
        let planned_ns = i64::try_from(PLANNED_ABORT_MS).unwrap() * 1_000_000;
        let outcome = run_planned_abort(Some(planned_ns * 5));
        assert_eq!(
            outcome.dispatched[0],
            ("abort".to_owned(), Some(planned_ns), planned_ns)
        );
        assert!(outcome.failures.is_empty(), "{:?}", outcome.failures);
        assert_eq!(outcome.completed, vec!["abort", "after"]);
    }

    /// An earlier competing deadline (for example a request timeout) fires
    /// first. The cancellation belongs to that source, not to the plan, so it
    /// is reported as the `CancelledReply` failure it is rather than excused as
    /// a planned abort.
    #[test]
    fn an_earlier_competing_deadline_on_a_planned_abort_node_is_still_a_failure() {
        let competing_ns = 20_000_000;
        let outcome = run_planned_abort(Some(competing_ns));
        assert_eq!(
            outcome.dispatched[0],
            ("abort".to_owned(), Some(competing_ns), competing_ns),
            "the merge keeps the earlier of the two deadlines"
        );
        assert_eq!(outcome.failures.len(), 1, "{:?}", outcome.failures);
        assert_eq!(outcome.failures[0].node_id, "abort");
        assert_eq!(outcome.failures[0].kind, NodeFailureKind::CancelledReply);
    }

    #[test]
    fn non_projected_fixed_schedule_preserves_late_node_and_edge_origins() {
        let observed = Rc::new(RefCell::new(Vec::new()));
        let output = observed.clone();
        drive_sim(Rc::new(SimClock::new()), move |handle: Handle| async move {
            for (node_min_us, edge_min_us, expected_offset_us) in [
                (Some(2_000_000.0), None, 2_000_000.0),
                (None, Some(3_000_000.0), 3_000_000.0),
            ] {
                let mut graph = GraphRecord::default();
                for output in ["oa", "ob"] {
                    Arc::make_mut(&mut graph.state).insert(
                        output.to_owned(),
                        ChannelSpec {
                            channel_type: ChannelType::Text,
                            reducer: ReducerName::Overwrite,
                            unused_output: false,
                        },
                    );
                }
                Arc::make_mut(&mut graph.nodes).insert("a".to_owned(), llm_node("oa"));
                let mut b = llm_node("ob");
                let b_llm = b.as_llm_mut().unwrap();
                b_llm.min_start_delay_us = node_min_us;
                b_llm
                    .metadata
                    .insert("arrival_offset_us".to_owned(), serde_json::json!(0));
                Arc::make_mut(&mut graph.nodes).insert("b".to_owned(), b);
                let mut recorded_edge = static_edge("a", "b");
                recorded_edge.min_start_delay_us = edge_min_us;
                graph.edges = vec![static_edge(START_NODE_ID, "a"), recorded_edge];
                let executor = TraceExecutor::<Msg>::new(
                    Rc::new(graph),
                    Rc::new(EmptyMaterializer),
                    Rc::new(EchoSink),
                    handle.clone(),
                    ExecutorFlags {
                        absolute_start_offsets: true,
                        recorded_schedule: RecordedSchedule::TraceOrigin,
                        ..Default::default()
                    },
                )
                .unwrap();
                // Model a trace whose executor is constructed only after a 4s
                // admission wait, without the DAG phase-origin projection.
                handle.sleep_ns(4_000_000_000).await;
                let context = executor.build_context(trace("late-admission")).unwrap();
                let anchor_us = handle.now_ns() as f64 / 1_000.0;
                let gate = DispatchGate {
                    scheduled_wall_us: anchor_us,
                    firable_wall_us: anchor_us,
                    epoch: context.adjacency_epoch(),
                };
                let gate_us = executor.compute_firing_gate_us("b", &context, &gate);
                assert_eq!(gate_us, anchor_us + expected_offset_us);
                output.borrow_mut().push(gate_us - anchor_us);
            }
        });
        assert_eq!(*observed.borrow(), vec![2_000_000.0, 3_000_000.0]);
    }
}
