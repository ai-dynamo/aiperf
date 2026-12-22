// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Phase-ready multi-trace graph workload policy around the one executor.
//!
//! Arrival pacing, root-session admission, phase observation, node policy, and
//! run-failure behavior are independent traits. Every admitted trace still
//! dispatches exclusively through [`crate::graph::executor::TraceExecutor`]; this
//! module does not implement a second benchmark or backend path.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, VecDeque};
use std::error::Error;
use std::fmt::{self, Display};
use std::rc::Rc;

use crate::adaptive::{IntervalGenerator, SlotGuard, SlotPool};
use crate::timing::{FirstArrival, WhenBehind, next_arrival_target};
use aiperf_core::clock::Clock;
use async_trait::async_trait;

use crate::graph::errors::TraceError;
use crate::graph::execution::{TraceCompletion, TracePlacement};
use crate::graph::executor::RecordedSchedule;
use crate::graph::policy::{ContinueRunFailurePolicy, RunFailurePolicy};
use crate::graph::tstar::PermutationDraw;
use aiperf_core::model::graph::input::{
    ARRIVAL_OFFSET_US_METADATA, RECORDED_START_WALL_US_METADATA,
};
use aiperf_core::model::graph::model::GraphTraceProgram;
use aiperf_core::model::graph::timing::checked_add_microseconds;

/// Stateful root-trace selection seam.
///
/// `async` because a source need not own its own schedule: under
/// controller-owned distributed routing the run's single issuer lives in the
/// controller process and a worker group executes only what it is handed, so
/// its source has to *park* until the next credit arrives. A synchronous seam
/// could only answer "here is a trace" or "sending is complete", and the second
/// answer ends the phase — there would be no way to say "nothing yet, wait".
///
/// Every locally-driven implementer is still immediate and never yields;
/// `?Send` because a graph workload runs entirely on the caller's
/// current-thread `LocalSet`.
#[async_trait(?Send)]
pub trait GraphTraceSource {
    /// Return the next trace plan, or `None` when sending is complete.
    async fn next_trace(&self) -> Result<Option<GraphTraceProgram>, GraphWorkloadError>;

    /// Return the next plan and its authored template identity. Local capped
    /// sources use this to prove whether every template has been tried without
    /// relying on generated execution-instance ids.
    async fn next_trace_with_template(
        &self,
    ) -> Result<Option<(GraphTraceProgram, String)>, GraphWorkloadError> {
        Ok(self.next_trace().await?.map(|plan| {
            let template_id = plan.profiling.trace.id.clone();
            (plan, template_id)
        }))
    }

    /// Authored template ids this source can actually produce. Capped local
    /// sources use this finite inventory for all-zero-wire termination.
    fn reachable_template_ids(&self) -> Option<Vec<String>> {
        None
    }

    /// Trace-local authority created by the source before placement can queue.
    /// Ordinary local sources do not need controller-directed cancellation.
    fn trace_cancellation(
        &self,
        _trace_id: &str,
    ) -> Option<crate::graph::execution::TraceCancellation> {
        None
    }

    /// Stop root admission and service source-owned control/report obligations.
    /// The workload polls this while trace cleanup and the record drain remain
    /// alive. Local finite sources have no asynchronous obligations.
    async fn finish(&self) -> Result<(), GraphWorkloadError> {
        Ok(())
    }

    /// Release a source-owned in-flight admission after one trace settles.
    fn on_trace_complete(&self, _trace_id: &str) {}

    /// Release a trace selected by the source but never spawned (stop,
    /// deadline, admission failure, or arrival error before spawn).
    fn on_trace_abandoned(&self, _trace_id: &str) {}

    /// Whether dropping a pending [`Self::next_trace`] future loses nothing.
    ///
    /// A source that waits on its own schedule (a closed-loop stream waiting
    /// out a startup offset, a restart delay or an anchor) answers `true`, so
    /// the workload races that wait against the stop deadline and external
    /// cancellation instead of running past them. A source that parks on a
    /// controller command keeps the default `false`: dropping it mid-receive
    /// would lose a credit the controller still expects back.
    fn is_wait_cancel_safe(&self) -> bool {
        false
    }
}

/// Authored-order finite trace source.
pub struct VecGraphTraceSource {
    plans: RefCell<VecDeque<GraphTraceProgram>>,
}

impl VecGraphTraceSource {
    /// Construct from plans in desired admission order.
    pub fn new(plans: impl IntoIterator<Item = GraphTraceProgram>) -> Self {
        Self {
            plans: RefCell::new(plans.into_iter().collect()),
        }
    }
}

#[async_trait(?Send)]
impl GraphTraceSource for VecGraphTraceSource {
    async fn next_trace(&self) -> Result<Option<GraphTraceProgram>, GraphWorkloadError> {
        Ok(self.plans.borrow_mut().pop_front())
    }
}

/// Sequential root-template cycling with unique execution-instance identities.
///
/// This source gives bounded phase request/session counts their ordinary
/// resampling behavior without reparsing or relowering the authored DAG. Both
/// budgets may be absent when a duration policy owns termination.
pub struct CyclingGraphTraceSource {
    templates: Vec<GraphTraceProgram>,
    session_limit: Option<u64>,
    request_limit: Option<u64>,
    next: Cell<u64>,
    admitted_requests: Cell<u64>,
    instance_sequence: GraphTraceInstanceSequence,
    /// Corpus draw offset inherited from an earlier phase.
    start_ordinal: u64,
    /// Sampling strategy used to map draw ordinals to templates.
    draw: PermutationDraw,
}

/// Fresh-instance sequence shared by sources within one graph phase.
///
/// Each phase owns a new sequence: timing-bounded warmup cannot shift a later
/// phase's fresh request coordinates. A live warmup continuation retains its
/// explicit source identity instead of drawing a replacement ordinal. Report
/// admission numbering has separate phase-local custody.
///
/// The default sequence is the dense single-process space (start 0, step 1).
/// A distributed worker-group process strides it — start `worker_group_id`,
/// step `worker_group_count`, see [`Self::with_stride`] — so every
/// [`take`](Self::take)-based fresh/recycle arm mints group-disjoint ordinals.
/// Pressure instead splits this space once with [`Self::for_lane`], then each
/// lane advances its own subsequence. Uneven pressure progress can leave holes;
/// no equality of timed handoff sets is implied. Ordinary cycling across groups
/// retains the dense phase-local interleave.
#[derive(Clone)]
pub struct GraphTraceInstanceSequence {
    next: Rc<Cell<u64>>,
    stride: u64,
    phase: Option<usize>,
}

impl GraphTraceInstanceSequence {
    /// Construct the strided sequence minting `start, start + stride, …`.
    ///
    /// `stride` must be positive: a zero stride would re-mint `start` forever,
    /// colliding with itself. With `stride > 1` the u64 exhaustion bound
    /// shrinks by that factor: an ordinal mints only while its successor still
    /// fits, so the last minted ordinal is the greatest `start + n·stride`
    /// not exceeding `u64::MAX - stride`; [`take`](Self::take) keeps its
    /// checked exhaustion error when the next ordinal would overflow.
    pub fn with_stride(start: u64, stride: u64) -> Result<Self, GraphWorkloadError> {
        if stride == 0 {
            return Err(GraphWorkloadError(
                "graph trace instance sequence stride must be positive".into(),
            ));
        }
        Ok(Self {
            next: Rc::new(Cell::new(start)),
            stride,
            phase: None,
        })
    }

    /// Bind fresh instance names to an authored phase without changing the stride.
    /// Composition supplies this before sharing the sequence with phase sources.
    pub fn in_phase(mut self, phase: usize) -> Self {
        self.phase = Some(phase);
        self
    }

    /// Format a source-assigned ordinal with an unambiguous leading phase domain.
    /// Standalone sources without a phase owner retain their unscoped namespace.
    pub fn instance_id(&self, template: &str, ordinal: u64) -> String {
        aiperf_core::model::graph::model::graph_trace_instance_id(template, self.phase, ordinal)
    }

    /// Split this phase's remaining identity space into independent logical lanes.
    ///
    /// The owner must use these lane sequences instead of continuing to draw the
    /// parent. Lane `l` receives `base + l * stride`, then steps by
    /// `lane_count * stride`, independent of other lanes' completion order.
    pub fn for_lane(&self, lane: u64, lane_count: u64) -> Result<Self, GraphWorkloadError> {
        if lane >= lane_count {
            return Err(GraphWorkloadError(
                "graph identity lane is outside its width".into(),
            ));
        }
        let start = lane
            .checked_mul(self.stride)
            .and_then(|offset| self.next.get().checked_add(offset))
            .ok_or_else(|| GraphWorkloadError("graph lane identity base exceeds u64".into()))?;
        let stride = lane_count
            .checked_mul(self.stride)
            .ok_or_else(|| GraphWorkloadError("graph lane identity stride exceeds u64".into()))?;
        let mut sequence = Self::with_stride(start, stride)?;
        sequence.phase = self.phase;
        Ok(sequence)
    }

    /// Draw the next phase-local ordinal. Every trace source that mints a
    /// fresh instance id consumes the phase's shared sequence, or one of its
    /// exclusively owned pressure-lane subsequences.
    pub fn take(&self) -> Result<u64, GraphWorkloadError> {
        let ordinal = self.next.get();
        self.next
            .set(ordinal.checked_add(self.stride).ok_or_else(|| {
                GraphWorkloadError("graph trace instance identity exhausted u64".into())
            })?);
        Ok(ordinal)
    }
}

impl Default for GraphTraceInstanceSequence {
    /// The dense single-process space (start 0, step 1): the contract the
    /// single-process e2e pin depends on, so `Default` must never stride.
    fn default() -> Self {
        Self {
            next: Rc::new(Cell::new(0)),
            stride: 1,
            phase: None,
        }
    }
}

impl CyclingGraphTraceSource {
    /// Construct a sequential cycle over at least one root template.
    #[cfg(any(test, feature = "test-util"))]
    pub fn new(
        templates: Vec<GraphTraceProgram>,
        session_limit: Option<u64>,
    ) -> Result<Self, GraphWorkloadError> {
        Self::with_budgets(templates, session_limit, None)
    }

    /// Construct with independent session and static-node budgets.
    ///
    /// A trace may consume the remaining request budget even when its full
    /// graph has more nodes: child admission enforces the cap on the wire.
    /// The source stops once no budget remains for another root.
    #[cfg(any(test, feature = "test-util"))]
    pub fn with_budgets(
        templates: Vec<GraphTraceProgram>,
        session_limit: Option<u64>,
        request_limit: Option<u64>,
    ) -> Result<Self, GraphWorkloadError> {
        Self::with_budgets_and_sequence(
            templates,
            session_limit,
            request_limit,
            GraphTraceInstanceSequence::default(),
        )
    }

    /// Construct with budgets and a phase-scoped instance identity sequence.
    pub fn with_budgets_and_sequence(
        templates: Vec<GraphTraceProgram>,
        session_limit: Option<u64>,
        request_limit: Option<u64>,
        instance_sequence: GraphTraceInstanceSequence,
    ) -> Result<Self, GraphWorkloadError> {
        if templates.is_empty() {
            return Err(GraphWorkloadError(
                "graph trace cycling requires at least one root template".into(),
            ));
        }
        if session_limit == Some(0) || request_limit == Some(0) {
            return Err(GraphWorkloadError(
                "graph trace session/request budgets must be positive when configured".into(),
            ));
        }
        Ok(Self {
            templates,
            session_limit,
            request_limit,
            next: Cell::new(0),
            admitted_requests: Cell::new(0),
            instance_sequence,
            start_ordinal: 0,
            draw: PermutationDraw::sequential(),
        })
    }

    /// Resume the corpus draw from `start_ordinal` (the handoff `corpus_cursor`).
    ///
    /// The first `next_trace` then serves template `start_ordinal % len` and the
    /// cycle continues from there, so the bounded profiling recycle does not
    /// re-serve the templates a cache-pressure warmup already consumed. Session
    /// and static-request budgets are unaffected because they count from `0`.
    pub fn starting_at(mut self, start_ordinal: u64) -> Self {
        self.start_ordinal = start_ordinal;
        self
    }

    /// Apply `draw` when mapping recycle ordinals to templates.
    pub fn with_sampling(mut self, draw: PermutationDraw) -> Self {
        self.draw = draw;
        self
    }
}

#[async_trait(?Send)]
impl GraphTraceSource for CyclingGraphTraceSource {
    fn reachable_template_ids(&self) -> Option<Vec<String>> {
        Some(
            self.templates
                .iter()
                .map(|template| template.profiling.trace.id.clone())
                .collect(),
        )
    }

    async fn next_trace(&self) -> Result<Option<GraphTraceProgram>, GraphWorkloadError> {
        Ok(self
            .next_trace_with_template()
            .await?
            .map(|(plan, _template_id)| plan))
    }

    async fn next_trace_with_template(
        &self,
    ) -> Result<Option<(GraphTraceProgram, String)>, GraphWorkloadError> {
        let ordinal = self.next.get();
        if self.session_limit.is_some_and(|limit| ordinal >= limit) {
            return Ok(None);
        }
        // The corpus draw position is the session ordinal shifted by the handoff
        // resume cursor; the session-limit gate above stays on the raw ordinal, so
        // the cursor moves only which template each draw picks.
        let draw = ordinal
            .checked_add(self.start_ordinal)
            .ok_or_else(|| GraphWorkloadError("graph resumed draw ordinal exceeds u64".into()))?;
        // The remap changes template selection without changing draw counters.
        let template_index = self.draw.index(draw, self.templates.len());
        let mut plan = self.templates[template_index].clone();
        let requests = u64::try_from(plan.profiling.graph.llm_node_count()).map_err(|_| {
            GraphWorkloadError("graph template static node count exceeds u64".into())
        })?;
        let admitted_requests = self.admitted_requests.get();
        let reserved = match self.request_limit {
            Some(limit) => requests.min(limit.saturating_sub(admitted_requests)),
            None => requests,
        };
        if reserved == 0 && self.request_limit.is_some() {
            return Ok(None);
        }
        let next_requests = admitted_requests.checked_add(reserved).ok_or_else(|| {
            GraphWorkloadError("graph admitted static node count exceeds u64".into())
        })?;
        let next_ordinal = ordinal
            .checked_add(1)
            .ok_or_else(|| GraphWorkloadError("graph admitted root count exceeds u64".into()))?;
        let instance = self.instance_sequence.take()?;
        let template_id = plan.profiling.trace.id.clone();
        plan.profiling.trace.id = self.instance_sequence.instance_id(&template_id, instance);
        self.next.set(next_ordinal);
        self.admitted_requests.set(next_requests);
        Ok(Some((plan, template_id)))
    }
}

/// A worker-group-partitioned graph trace source: worker group `worker_group_id` of `worker_group_count` owns the
/// interleaved GLOBAL session ordinals `worker_group_id, worker_group_id + worker_group_count, worker_group_id + 2·C, …`
/// and cycles the root templates by that global ordinal. The union across all worker groups
/// therefore reproduces a single-worker-group run's trace set and per-template distribution
/// (the design's *deterministic-per-topology* contract), and each trace's
/// globally-unique ordinal rides its `trace.id` (`"{template}::instance-{global}"`) so
/// the controller can merge worker groups' records in one global order — the graph analogue of
/// the scheduled path's `DistributedAutonomousIssuer` absolute slot (`base + within·C + id`).
///
/// One formula covers both partition modes the runtime needs:
/// - **finite** (SharedIterations, e.g. `--num-conversations`): a `session_limit` bounds
///   the global count from the selected start ordinal, so each worker group stops once its
///   interleave passes the shared interval;
/// - **unbounded sampler-loop** (duration-driven GraphAgentic): `session_limit = None`
///   and a phase duration policy owns termination.
///
/// Ownership uses deterministic modulo interleaving of global trace ordinals.
/// The partition applies to session limits; static-node `request_limit` values
/// are not partitioned.
pub struct PartitionedGraphTraceSource {
    templates: Vec<GraphTraceProgram>,
    session_limit: Option<u64>,
    worker_group_id: u64,
    worker_group_count: u64,
    next_local: Cell<u64>,
    instance_sequence: GraphTraceInstanceSequence,
    /// First global ordinal retained from an earlier phase's corpus cursor.
    start_ordinal: u64,
    /// Strategy-aware corpus-index remap keyed on the GLOBAL session ordinal.
    ///
    /// `Sequential` (the default) is `global_ordinal % len`. Under
    /// `Shuffle`/`Random` each worker group draws
    /// `epoch[global / len][global % len]`; because the union of all worker groups' global
    /// ordinals is the contiguous `0..N`, each persistent-epoch pass is still
    /// covered exactly once across the worker groups, so the deterministic-per-topology
    /// cover-the-corpus-once contract holds and equals a single-worker-group cycling run
    /// under the identical draw.
    draw: PermutationDraw,
}

impl PartitionedGraphTraceSource {
    /// Construct a partitioned cycle for worker group `worker_group_id` of `worker_group_count`
    /// (`worker_group_count >= 1`, `worker_group_id < worker_group_count`). `session_limit` bounds the GLOBAL
    /// session count (the same cap a 1-worker-group run would use), or `None` for the
    /// unbounded duration-driven case. With [`Self::starting_at`], the retained
    /// interval is `[start_ordinal, start_ordinal + session_limit)`. At the default
    /// start ordinal, `worker_group_count == 1` reproduces [`CyclingGraphTraceSource`] exactly.
    pub fn new(
        templates: Vec<GraphTraceProgram>,
        session_limit: Option<u64>,
        worker_group_id: u32,
        worker_group_count: u32,
    ) -> Result<Self, GraphWorkloadError> {
        if templates.is_empty() {
            return Err(GraphWorkloadError(
                "graph trace cycling requires at least one root template".into(),
            ));
        }
        if worker_group_count == 0 || worker_group_id >= worker_group_count {
            return Err(GraphWorkloadError(
                "graph worker group partition requires worker_group_count >= 1 and worker_group_id < worker_group_count".into(),
            ));
        }
        if session_limit == Some(0) {
            return Err(GraphWorkloadError(
                "graph trace session budget must be positive when configured".into(),
            ));
        }
        Ok(Self {
            templates,
            session_limit,
            worker_group_id: u64::from(worker_group_id),
            worker_group_count: u64::from(worker_group_count),
            next_local: Cell::new(0),
            instance_sequence: GraphTraceInstanceSequence::with_stride(
                u64::from(worker_group_id),
                u64::from(worker_group_count),
            )?,
            start_ordinal: 0,
            draw: PermutationDraw::sequential(),
        })
    }

    /// Consume the phase's shared, partition-strided identity sequence.
    /// Draw selection and budget accounting retain this source's own cursor;
    /// a prior source in the same phase may already have consumed identities.
    pub fn with_instance_sequence(
        mut self,
        sequence: GraphTraceInstanceSequence,
    ) -> Result<Self, GraphWorkloadError> {
        if sequence.stride != self.worker_group_count
            || sequence.next.get() % self.worker_group_count != self.worker_group_id
        {
            return Err(GraphWorkloadError(
                "graph identity sequence does not match its worker-group partition".into(),
            ));
        }
        self.instance_sequence = sequence;
        Ok(self)
    }

    /// Resume the global interleave at `start_ordinal` without changing its budget.
    pub fn starting_at(mut self, start_ordinal: u64) -> Self {
        self.start_ordinal = start_ordinal;
        self
    }

    /// Route the interleave template pick through a resolved strategy-aware draw.
    ///
    /// See [`CyclingGraphTraceSource::with_sampling`]: `Sequential` is the
    /// byte-unchanged `global_ordinal % len` pick; `Shuffle`/`Random` picks the
    /// same draw pressure warmup and the single-worker-group cycler use, keyed
    /// on the global ordinal so the per-topology cover-the-corpus-once union is
    /// preserved (`Shuffle`; `Random` is with replacement, so the union matches a
    /// single-worker-group run but need not cover every template each pass).
    pub fn with_sampling(mut self, draw: PermutationDraw) -> Self {
        self.draw = draw;
        self
    }
}

#[async_trait(?Send)]
impl GraphTraceSource for PartitionedGraphTraceSource {
    fn reachable_template_ids(&self) -> Option<Vec<String>> {
        if !self.draw.is_sequential() {
            return Some(
                self.templates
                    .iter()
                    .map(|template| template.profiling.trace.id.clone())
                    .collect(),
            );
        }
        let total = self.templates.len();
        let first_offset = (self.worker_group_id + self.worker_group_count
            - self.start_ordinal % self.worker_group_count)
            % self.worker_group_count;
        let mut seen = vec![false; total];
        let mut reachable = Vec::new();
        for local in 0..total {
            let Some(relative) = u64::try_from(local)
                .ok()
                .and_then(|local| local.checked_mul(self.worker_group_count))
                .and_then(|scaled| scaled.checked_add(first_offset))
            else {
                break;
            };
            if self.session_limit.is_some_and(|limit| relative >= limit) {
                break;
            }
            let Some(global) = self.start_ordinal.checked_add(relative) else {
                break;
            };
            let index = self.draw.index(global, total);
            if seen[index] {
                break;
            }
            seen[index] = true;
            reachable.push(self.templates[index].profiling.trace.id.clone());
        }
        Some(reachable)
    }

    async fn next_trace(&self) -> Result<Option<GraphTraceProgram>, GraphWorkloadError> {
        Ok(self
            .next_trace_with_template()
            .await?
            .map(|(plan, _template_id)| plan))
    }

    async fn next_trace_with_template(
        &self,
    ) -> Result<Option<(GraphTraceProgram, String)>, GraphWorkloadError> {
        let local = self.next_local.get();
        let first_offset = (self.worker_group_id + self.worker_group_count
            - self.start_ordinal % self.worker_group_count)
            % self.worker_group_count;
        let relative_ordinal = local
            .checked_mul(self.worker_group_count)
            .and_then(|scaled| scaled.checked_add(first_offset))
            .ok_or_else(|| GraphWorkloadError("graph partitioned ordinal exceeds u64".into()))?;
        if self
            .session_limit
            .is_some_and(|limit| relative_ordinal >= limit)
        {
            return Ok(None);
        }
        let global_ordinal = self
            .start_ordinal
            .checked_add(relative_ordinal)
            .ok_or_else(|| GraphWorkloadError("graph partitioned ordinal exceeds u64".into()))?;
        let template_index = self.draw.index(global_ordinal, self.templates.len());
        let mut plan = self.templates[template_index].clone();
        let template_id = plan.profiling.trace.id.clone();
        let identity_ordinal = self.instance_sequence.take()?;
        plan.profiling.trace.id = self
            .instance_sequence
            .instance_id(&template_id, identity_ordinal);
        self.next_local.set(local.checked_add(1).ok_or_else(|| {
            GraphWorkloadError("graph partitioned local ordinal exceeds u64".into())
        })?);
        Ok(Some((plan, template_id)))
    }
}

/// Arrival-pacing extension point.
#[async_trait(?Send)]
pub trait GraphArrivalPolicy {
    /// Wait until `plan` may arrive. `run_start_ns` anchors authored offsets.
    async fn wait_for_arrival(
        &self,
        clock: Rc<dyn Clock>,
        run_start_ns: i64,
        ordinal: u64,
        plan: &GraphTraceProgram,
    ) -> Result<(), GraphWorkloadError>;
}

/// Run-level admission stop policy owned by the graph coordinator.
pub trait GraphStopPolicy {
    /// Optional absolute stop deadline derived from the workload start.
    fn deadline_ns(&self, run_start_ns: i64) -> Option<i64>;
}

/// No run-level admission deadline.
#[derive(Debug, Clone, Copy, Default)]
pub struct UnlimitedGraphStop;

impl GraphStopPolicy for UnlimitedGraphStop {
    fn deadline_ns(&self, _run_start_ns: i64) -> Option<i64> {
        None
    }
}

/// Workload-relative duration bound that stops new roots and drains active traces.
#[derive(Debug, Clone, Copy)]
pub struct DurationGraphStop {
    duration_ns: i64,
}

impl DurationGraphStop {
    /// Construct a non-negative duration admission bound.
    #[cfg(any(test, feature = "test-util"))]
    pub fn new(duration_ns: i64) -> Result<Self, GraphWorkloadError> {
        if duration_ns < 0 {
            return Err(GraphWorkloadError(
                "graph stop duration must be non-negative".into(),
            ));
        }
        Ok(Self { duration_ns })
    }
}

impl GraphStopPolicy for DurationGraphStop {
    fn deadline_ns(&self, run_start_ns: i64) -> Option<i64> {
        Some(run_start_ns.saturating_add(self.duration_ns))
    }
}

/// Immediate arrivals; session capacity governs throughput.
#[derive(Debug, Clone, Copy, Default)]
pub struct ImmediateGraphArrival;

#[async_trait(?Send)]
impl GraphArrivalPolicy for ImmediateGraphArrival {
    async fn wait_for_arrival(
        &self,
        _clock: Rc<dyn Clock>,
        _run_start_ns: i64,
        _ordinal: u64,
        _plan: &GraphTraceProgram,
    ) -> Result<(), GraphWorkloadError> {
        Ok(())
    }
}

/// Arrival policy that schedules each trace at its authored offset from the run start.
#[derive(Debug, Clone, Copy, Default)]
pub struct ScheduledGraphArrival;

#[async_trait(?Send)]
impl GraphArrivalPolicy for ScheduledGraphArrival {
    async fn wait_for_arrival(
        &self,
        clock: Rc<dyn Clock>,
        run_start_ns: i64,
        _ordinal: u64,
        plan: &GraphTraceProgram,
    ) -> Result<(), GraphWorkloadError> {
        let Some(offset) = plan.profiling.arrival_offset_ns else {
            return Ok(());
        };
        if offset < 0 {
            return Err(GraphWorkloadError(format!(
                "trace {:?} has negative arrival offset {offset}ns",
                plan.profiling.trace.id
            )));
        }
        let target = run_start_ns.saturating_add(offset);
        clock.sleep_until(target).await;
        Ok(())
    }
}

/// Interval-generator arrivals whose live rate is shared with ramp/adaptive controls.
pub struct IntervalGraphArrival {
    generator: Rc<RefCell<Box<dyn IntervalGenerator>>>,
    next_at_ns: Cell<Option<i64>>,
}

impl IntervalGraphArrival {
    /// Bind to a live interval generator.
    pub fn new(generator: Rc<RefCell<Box<dyn IntervalGenerator>>>) -> Self {
        Self {
            generator,
            next_at_ns: Cell::new(None),
        }
    }
}

#[async_trait(?Send)]
impl GraphArrivalPolicy for IntervalGraphArrival {
    async fn wait_for_arrival(
        &self,
        clock: Rc<dyn Clock>,
        run_start_ns: i64,
        ordinal: u64,
        _plan: &GraphTraceProgram,
    ) -> Result<(), GraphWorkloadError> {
        // The first arrival targets run_start; subsequent targets remain anchored
        // to the prior target.
        let prev = if ordinal == 0 {
            None
        } else {
            Some(self.next_at_ns.get().unwrap_or(run_start_ns))
        };
        let target = next_arrival_target(
            prev,
            run_start_ns,
            clock.now_ns(),
            FirstArrival::AtStart,
            WhenBehind::KeepAbsolute,
            || self.generator.borrow_mut().next_interval_ns().max(0),
        );
        self.next_at_ns.set(Some(target));
        // Arm the absolute target rather than the duration measured from the
        // read above, so arm cost cannot be added to the arrival.
        clock.sleep_until(target).await;
        Ok(())
    }
}

/// Immutable context supplied to root-session admission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceAdmissionInfo {
    /// Trace identifier.
    pub trace_id: String,
    /// Static node/request count in the trace.
    pub node_count: usize,
    /// Clock time at which arrival pacing completed.
    pub arrival_ns: i64,
}

/// Permit held for the complete root trace, including every child node.
pub trait TraceAdmissionPermit {}

/// Root-session admission seam. DAG children never reacquire this permit.
#[async_trait(?Send)]
pub trait TraceAdmissionPolicy {
    /// Acquire capacity for one whole trace.
    async fn acquire(
        &self,
        info: &TraceAdmissionInfo,
    ) -> Result<Box<dyn TraceAdmissionPermit>, GraphWorkloadError>;
}

/// Admission policy with no cap.
#[derive(Debug, Clone, Copy, Default)]
pub struct UnlimitedTraceAdmission;

struct UnlimitedTracePermit;

impl TraceAdmissionPermit for UnlimitedTracePermit {}

#[async_trait(?Send)]
impl TraceAdmissionPolicy for UnlimitedTraceAdmission {
    async fn acquire(
        &self,
        _info: &TraceAdmissionInfo,
    ) -> Result<Box<dyn TraceAdmissionPermit>, GraphWorkloadError> {
        Ok(Box::new(UnlimitedTracePermit))
    }
}

/// Dynamic root-session cap over the shared timing [`SlotPool`].
pub struct SlotPoolTraceAdmission {
    pool: Rc<SlotPool>,
}

impl SlotPoolTraceAdmission {
    /// Bind whole-trace admission to a live pool.
    pub fn new(pool: Rc<SlotPool>) -> Self {
        Self { pool }
    }
}

struct SlotPoolTracePermit {
    _guard: SlotGuard,
}

impl TraceAdmissionPermit for SlotPoolTracePermit {}

#[async_trait(?Send)]
impl TraceAdmissionPolicy for SlotPoolTraceAdmission {
    async fn acquire(
        &self,
        _info: &TraceAdmissionInfo,
    ) -> Result<Box<dyn TraceAdmissionPermit>, GraphWorkloadError> {
        Ok(Box::new(SlotPoolTracePermit {
            _guard: self.pool.acquire().await,
        }))
    }
}

/// Phase/run hooks emitted by the graph workload.
pub trait GraphWorkloadObserver {
    /// Arrival pacing completed.
    fn on_trace_arrival(&self, _info: &TraceAdmissionInfo) {}
    /// Root-session admission completed.
    fn on_trace_admit(&self, _info: &TraceAdmissionInfo, _admit_ns: i64) {}
    /// One trace drained through the executor.
    fn on_trace_complete(&self, _result: &GraphTraceRunResult) {}
    /// The finite source stopped producing new roots.
    fn on_sending_complete(&self, _at_ns: i64) {}
}

/// Register the compact settlement obligation of one drained trace.
///
/// This hook may await local record-finalization fences. Execution admission
/// and HTTP resources have already been released. Controller-owned sources
/// retain the terminal identity/result and submit through their single driver,
/// which remains polled by [`GraphTraceSource::finish`] after admission stops.
/// No per-trace network waiter is needed.
#[async_trait(?Send)]
pub trait GraphTraceCompletionReporter {
    /// Settle `result` with whoever is waiting on it. Best effort: a reporting
    /// failure must not abort the trace that already completed.
    async fn report_trace_complete(&self, result: &GraphTraceRunResult);
}

/// No-op workload observer.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopGraphWorkloadObserver;

impl GraphWorkloadObserver for NoopGraphWorkloadObserver {}

/// One drained trace outcome.
#[derive(Debug, Clone)]
pub struct GraphTraceRunResult {
    /// Trace identifier.
    pub trace_id: String,
    /// Success or trace-aborting failure.
    pub result: Result<TraceCompletion, TraceError>,
}

/// Returns a selected-but-unspawned trace to its source on drop.
///
/// Armed from the moment the source hands out a trace until the executor
/// spawns it; any early exit in between reports the trace as abandoned.
struct SelectedTraceGuard<'a> {
    source: &'a Rc<dyn GraphTraceSource>,
    trace_id: Option<String>,
}

impl<'a> SelectedTraceGuard<'a> {
    fn new(source: &'a Rc<dyn GraphTraceSource>, trace_id: &str) -> Self {
        Self {
            source,
            trace_id: Some(trace_id.to_owned()),
        }
    }

    /// The trace was spawned; its completion now settles the source.
    fn disarm(mut self) {
        self.trace_id = None;
    }
}

impl Drop for SelectedTraceGuard<'_> {
    fn drop(&mut self) {
        if let Some(trace_id) = self.trace_id.take() {
            self.source.on_trace_abandoned(&trace_id);
        }
    }
}

/// Aggregate workload outcome.
#[derive(Debug, Clone, Default)]
pub struct GraphWorkloadReport {
    /// Root traces that acquired session admission.
    pub admitted: u64,
    /// Successfully drained traces.
    pub completed: u64,
    /// Traces terminated by configured or phase-driven cancellation.
    pub cancelled: u64,
    /// Traces that aborted.
    pub failed: u64,
    /// Results in completion order.
    pub traces: Vec<GraphTraceRunResult>,
}

struct OwnedGraphTraceTask {
    trace_id: String,
    task: tokio::task::JoinHandle<()>,
}

/// Policy-composed coordinator delegating complete traces to one backend.
pub struct GraphWorkload {
    clock: Rc<dyn Clock>,
    source: Rc<dyn GraphTraceSource>,
    arrival: Rc<dyn GraphArrivalPolicy>,
    admission: Rc<dyn TraceAdmissionPolicy>,
    stop: Rc<dyn GraphStopPolicy>,
    backend: Rc<dyn TracePlacement>,
    run_failure: Rc<dyn RunFailurePolicy>,
    observer: Rc<dyn GraphWorkloadObserver>,
    /// Settlement hook awaited inside each trace task. `None` for every
    /// locally-driven run, which then spawns exactly the task it always did.
    completion_reporter: Option<Rc<dyn GraphTraceCompletionReporter>>,
    cancelled: Rc<Cell<bool>>,
    /// Wakes a cancel-safe source wait when [`Self::cancel`] latches.
    cancel_notify: Rc<tokio::sync::Notify>,
    trace_tasks: RefCell<BTreeMap<u64, OwnedGraphTraceTask>>,
    has_force_aborted_trace_tasks: Cell<bool>,
    recorded_schedule: RecordedSchedule,
}

/// Project every phase-relative recorded floor onto the phase origin before
/// the trace can wait for arrival pacing or session admission. Placement
/// implementations serialize node metadata with the plan, so local and remote
/// executors receive the same absolute target without adding a public
/// run-contract field.
///
/// Only [`RecordedSchedule::PhaseOrigin`] (a timestamped `dag_jsonl` fixed
/// schedule) projects; a `weka_trace`/`tracelab` offset is relative to its own
/// trace's origin and stays with the executor's anchor.
///
/// Cost: the source shares each root's node map with the phase's anchored
/// input, so stamping copies this one trace's node map (`Arc::make_mut`) once
/// per admitted trace — O(nodes in the trace), node metadata and handles only;
/// prompt content stays in the shared segment arena. It runs at trace
/// admission, not per request, and never for any other phase or format.
fn bind_recorded_start_origin(
    plan: &mut GraphTraceProgram,
    origin_ns: i64,
    recorded_schedule: RecordedSchedule,
) -> Result<(), GraphWorkloadError> {
    if recorded_schedule != RecordedSchedule::PhaseOrigin {
        return Ok(());
    }
    let origin_us = origin_ns as f64 / 1_000.0;
    let graphs = [&mut plan.profiling.graph]
        .into_iter()
        .chain(plan.warmup.as_mut().map(|warmup| &mut warmup.graph));
    for graph in graphs {
        if !graph.nodes.values().any(|node| {
            node.as_llm()
                .is_some_and(|node| node.metadata.contains_key(ARRIVAL_OFFSET_US_METADATA))
        }) {
            continue;
        }
        for (node_id, node) in std::sync::Arc::make_mut(&mut graph.nodes).iter_mut() {
            let Some(node) = node.as_llm_mut() else {
                continue;
            };
            let Some(offset_us) = node
                .metadata
                .get(ARRIVAL_OFFSET_US_METADATA)
                .and_then(serde_json::Value::as_f64)
            else {
                continue;
            };
            let wall_us = checked_add_microseconds(origin_us, offset_us).map_err(|error| {
                GraphWorkloadError(format!(
                    "recorded start for graph node {node_id:?} cannot be placed on the \
                     phase clock: {error}"
                ))
            })?;
            node.metadata.insert(
                RECORDED_START_WALL_US_METADATA.into(),
                serde_json::Value::from(wall_us),
            );
        }
    }
    Ok(())
}

impl GraphWorkload {
    /// Construct the default immediate/unlimited/resilient workload.
    pub fn new(
        clock: Rc<dyn Clock>,
        source: Rc<dyn GraphTraceSource>,
        backend: Rc<dyn TracePlacement>,
    ) -> Self {
        Self {
            clock,
            source,
            arrival: Rc::new(ImmediateGraphArrival),
            admission: Rc::new(UnlimitedTraceAdmission),
            stop: Rc::new(UnlimitedGraphStop),
            backend,
            run_failure: Rc::new(ContinueRunFailurePolicy),
            observer: Rc::new(NoopGraphWorkloadObserver),
            completion_reporter: None,
            cancelled: Rc::new(Cell::new(false)),
            cancel_notify: Rc::new(tokio::sync::Notify::new()),
            trace_tasks: RefCell::new(BTreeMap::new()),
            has_force_aborted_trace_tasks: Cell::new(false),
            recorded_schedule: RecordedSchedule::Off,
        }
    }

    /// Bind the phase's recorded schedule: the same value its executors run
    /// with ([`crate::graph::executor::ExecutorFlags::recorded_schedule`]).
    /// [`RecordedSchedule::PhaseOrigin`] projects each trace's recorded floors
    /// onto this phase's origin at admission.
    pub fn with_recorded_schedule(mut self, recorded_schedule: RecordedSchedule) -> Self {
        self.recorded_schedule = recorded_schedule;
        self
    }

    /// Inject arrival pacing.
    pub fn with_arrival(mut self, arrival: Rc<dyn GraphArrivalPolicy>) -> Self {
        self.arrival = arrival;
        self
    }

    /// Inject root-session admission.
    pub fn with_admission(mut self, admission: Rc<dyn TraceAdmissionPolicy>) -> Self {
        self.admission = admission;
        self
    }

    /// Inject a run-level admission stop policy.
    #[cfg(any(test, feature = "test-util"))]
    pub fn with_stop_policy(mut self, stop: Rc<dyn GraphStopPolicy>) -> Self {
        self.stop = stop;
        self
    }

    /// Inject run-level admission-after-failure behavior.
    pub fn with_run_failure(mut self, policy: Rc<dyn RunFailurePolicy>) -> Self {
        self.run_failure = policy;
        self
    }

    /// Inject phase/report observation.
    pub fn with_observer(mut self, observer: Rc<dyn GraphWorkloadObserver>) -> Self {
        self.observer = observer;
        self
    }

    /// Inject the settlement hook awaited inside each trace task.
    ///
    /// Only controller-owned routing supplies one; without it no trace task
    /// awaits anything after [`GraphWorkloadObserver::on_trace_complete`].
    pub fn with_completion_reporter(
        mut self,
        reporter: Rc<dyn GraphTraceCompletionReporter>,
    ) -> Self {
        self.completion_reporter = Some(reporter);
        self
    }

    /// Stop admitting new traces. Existing traces drain through their sink.
    pub fn cancel(&self) {
        self.cancelled.set(true);
        self.cancel_notify.notify_waiters();
    }

    /// Latch truncation on every trace still executing through this workload.
    ///
    /// The sending cutoff calls this alongside [`Self::cancel`]: roots stop
    /// being admitted, and each in-flight trace that is still waiting out an
    /// edge or firing delay wakes, refuses the gated dispatch, and ends `Ok`
    /// with its downstream subtree truncated instead of idling through the
    /// grace period. Idempotent and never a cancellation.
    pub fn truncate_inflight(&self) -> Result<(), TraceError> {
        self.backend.truncate_inflight()
    }

    /// Whether external cancellation has latched.
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.get()
    }

    /// Abort placement tasks that did not honor graceful cancellation.
    pub fn force_abort_trace_tasks(&self) {
        self.has_force_aborted_trace_tasks.set(true);
        let _ = self.backend.cancel_inflight();
        for task in self.trace_tasks.borrow().values() {
            task.task.abort();
        }
    }

    /// Join every placement task still owned by this workload.
    pub async fn join_trace_tasks(&self) -> Result<(), GraphWorkloadError> {
        let tasks = std::mem::take(&mut *self.trace_tasks.borrow_mut());
        let mut first_error = None;
        for (task_id, owned) in tasks {
            if let Err(error) = owned.task.await {
                let expected_cancel =
                    error.is_cancelled() && self.has_force_aborted_trace_tasks.get();
                if !expected_cancel {
                    first_error.get_or_insert_with(|| {
                        GraphWorkloadError(format!("graph trace task {task_id} ended unexpectedly"))
                    });
                }
                // A force-aborted caller is only an execution/report waiter.
                // Native placement still owns the actual operation and finalizer.
                let cancelled = Err(TraceError::Cancelled(format!(
                    "graph trace {:?} workload waiter ended",
                    owned.trace_id
                )));
                if let Some(report_error) = self
                    .backend
                    .finish_trace_reports(&owned.trace_id, cancelled)
                    .await
                    .finalization_error()
                {
                    let secondary = format!(
                        "graph trace {:?} report/evidence recovery failed: {report_error}",
                        owned.trace_id
                    );
                    first_error = Some(GraphWorkloadError(match first_error {
                        Some(primary) => format!("{primary}; {secondary}"),
                        None => secondary,
                    }));
                }
            }
        }
        first_error.map_or(Ok(()), Err)
    }

    /// Execute all admitted traces on the caller's current-thread `LocalSet`.
    pub async fn execute(&self) -> Result<GraphWorkloadReport, GraphWorkloadError> {
        let run_start_ns = self.clock.now_ns();
        let deadline_ns = self.stop.deadline_ns(run_start_ns);
        // One compact completion per admitted trace. Reporting may outlive its
        // released execution permit; pending report obligations are not bounded
        // by execution concurrency.
        let (completed_tx, mut completed_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut active = 0_u64;
        let mut admitted = 0_u64;
        let mut ordinal = 0_u64;
        let mut report = GraphWorkloadReport::default();
        let report_failures = Rc::new(RefCell::new(Vec::new()));

        let admission_result = async {
            loop {
                self.drain_ready_results(&mut completed_rx, &mut active, &mut report);
                if self.cancelled.get()
                    || !self.run_failure.may_admit()
                    || !report_failures.borrow().is_empty()
                    || deadline_ns.is_some_and(|deadline| self.clock.now_ns() >= deadline)
                {
                    break;
                }
                // A source that parks (controller-owned routing) ends its own
                // phase on the controller's boundary command, and on a lane that
                // closed under it; racing a deadline there would have to *drop* a
                // partially-received command, losing a credit the controller
                // still expects back. Only a source whose wait is cancel-safe is
                // raced against the stop deadline and cancellation.
                let next = if self.source.is_wait_cancel_safe() {
                    let next = self.source.next_trace();
                    tokio::pin!(next);
                    let cancelled = self.cancel_notify.notified();
                    tokio::pin!(cancelled);
                    // Register before re-reading the latch so a cancel between
                    // the check above and this await cannot be missed.
                    cancelled.as_mut().enable();
                    if self.cancelled.get() {
                        break;
                    }
                    let stop = async {
                        match deadline_ns {
                            Some(deadline) => {
                                self.clock
                                    .clone()
                                    .sleep(deadline.saturating_sub(self.clock.now_ns()))
                                    .await;
                            }
                            None => std::future::pending::<()>().await,
                        }
                    };
                    tokio::pin!(stop);
                    tokio::select! {
                        biased;
                        () = &mut cancelled => break,
                        () = &mut stop => break,
                        next = &mut next => next?,
                    }
                } else {
                    self.source.next_trace().await?
                };
                let Some(mut plan) = next else {
                    break;
                };
                // Any exit between selection and spawn (stop, deadline, admission
                // failure, or arrival error) returns the selection to the source.
                let selection = SelectedTraceGuard::new(&self.source, &plan.profiling.trace.id);
                bind_recorded_start_origin(&mut plan, run_start_ns, self.recorded_schedule)?;
                {
                    let arrival = self.arrival.wait_for_arrival(
                        self.clock.clone(),
                        run_start_ns,
                        ordinal,
                        &plan,
                    );
                    tokio::pin!(arrival);
                    if let Some(deadline) = deadline_ns {
                        let stop = self
                            .clock
                            .clone()
                            .sleep(deadline.saturating_sub(self.clock.now_ns()));
                        tokio::pin!(stop);
                        tokio::select! {
                            biased;
                            () = &mut stop => break,
                            result = &mut arrival => result?,
                        }
                    } else {
                        arrival.as_mut().await?;
                    }
                }
                ordinal = ordinal.saturating_add(1);
                self.drain_ready_results(&mut completed_rx, &mut active, &mut report);
                if self.cancelled.get()
                    || !self.run_failure.may_admit()
                    || !report_failures.borrow().is_empty()
                    || deadline_ns.is_some_and(|deadline| self.clock.now_ns() >= deadline)
                {
                    break;
                }

                let info = TraceAdmissionInfo {
                    trace_id: plan.profiling.trace.id.clone(),
                    node_count: plan.profiling.graph.llm_node_count(),
                    arrival_ns: self.clock.now_ns(),
                };
                self.observer.on_trace_arrival(&info);
                let acquire = self.admission.acquire(&info);
                tokio::pin!(acquire);
                let permit = if let Some(deadline) = deadline_ns {
                    let stop = self
                        .clock
                        .clone()
                        .sleep(deadline.saturating_sub(self.clock.now_ns()));
                    tokio::pin!(stop);
                    tokio::select! {
                        biased;
                        () = &mut stop => break,
                        permit = &mut acquire => permit?,
                    }
                } else {
                    acquire.await?
                };
                self.drain_ready_results(&mut completed_rx, &mut active, &mut report);
                if self.cancelled.get()
                    || !self.run_failure.may_admit()
                    || !report_failures.borrow().is_empty()
                    || deadline_ns.is_some_and(|deadline| self.clock.now_ns() >= deadline)
                {
                    drop(permit);
                    break;
                }
                self.observer.on_trace_admit(&info, self.clock.now_ns());
                admitted = admitted.saturating_add(1);
                active = active.saturating_add(1);
                let task_id = admitted;

                let trace_id = plan.profiling.trace.id.clone();
                let backend = self.backend.clone();
                let source = self.source.clone();
                let observer = self.observer.clone();
                let run_failure = self.run_failure.clone();
                let completion_reporter = self.completion_reporter.clone();
                let report_failures = report_failures.clone();
                let completed_tx = completed_tx.clone();
                let cancellation = source.trace_cancellation(&trace_id);
                let task_trace_id = trace_id.clone();
                let task = tokio::task::spawn_local(async move {
                    let execution = backend.execute_trace(plan, cancellation).await;
                    run_failure.on_trace_result(&trace_id, &execution);
                    // Execution capacity ends at the operation terminal. Retain
                    // placement and trace identity in this same task through
                    // report/evidence finalization, without another admission.
                    drop(permit);
                    source.on_trace_complete(&trace_id);
                    if let Some(reporter) = completion_reporter {
                        reporter.report_trace_complete(&GraphTraceRunResult {
                            trace_id: trace_id.clone(), result: execution.clone(),
                        }).await;
                    }
                    let original = execution.clone();
                    let finalized = backend.finish_trace_reports(&trace_id, execution).await;
                    drop(backend);
                    let result = if let Some(report_error) = finalized.finalization_error() {
                        // Keep reporting and retirement failures independently of
                        // inference classification; never manufacture another credit.
                        report_failures.borrow_mut().push(format!(
                            "graph trace {trace_id:?} operation={original:?}; report/evidence finalization failed: {report_error}"
                        ));
                        original
                    } else {
                        match original {
                            Err(primary) => Err(primary),
                            Ok(_) => finalized.execution,
                        }
                    };
                    let outcome = GraphTraceRunResult { trace_id, result };
                    observer.on_trace_complete(&outcome);
                    let _ = completed_tx.send((task_id, outcome));
                });
                self.trace_tasks.borrow_mut().insert(task_id, OwnedGraphTraceTask { trace_id: task_trace_id, task });
                selection.disarm();

                // Let a same-instant failure latch before another burst admission.
                tokio::task::yield_now().await;
            }

            Ok::<(), GraphWorkloadError>(())
        }
        .await;
        let mut failure = admission_result.err();
        // A run-failure policy may also require that a latched failure cancel
        // the traces still in flight rather than wait for their terminals.
        if failure.is_some()
            || (!self.run_failure.may_admit() && self.run_failure.cancels_inflight_on_failure())
        {
            let _ = self.backend.cancel_inflight();
        }
        self.observer.on_sending_complete(self.clock.now_ns());
        drop(completed_tx);
        let finish = self.source.finish();
        tokio::pin!(finish);
        let mut source_finished = false;
        while active > 0 || !source_finished {
            tokio::select! {
                result = &mut finish, if !source_finished => {
                    source_finished = true;
                    if let Err(error) = result {
                        failure.get_or_insert(error);
                        // A failed reporting boundary is phase-fatal. Normal
                        // full windows stay Pending and never enter this path.
                        let _ = self.backend.cancel_inflight();
                    }
                }
                completed = completed_rx.recv(), if active > 0 => {
                    let Some((task_id, outcome)) = completed else {
                        failure.get_or_insert_with(|| GraphWorkloadError("trace completion channel closed with active work".into()));
                        let _ = self.backend.cancel_inflight();
                        break;
                    };
                    active -= 1;
                    self.trace_tasks.borrow_mut().remove(&task_id);
                    push_result(&mut report, outcome);
                }
            }
        }
        report.admitted = admitted;
        let reporting = report_failures.borrow().join("; ");
        if !reporting.is_empty() {
            failure = Some(GraphWorkloadError(match failure {
                Some(primary) => format!("{primary}; {reporting}"),
                None => reporting,
            }));
        }
        match failure {
            Some(error) => Err(error),
            None => Ok(report),
        }
    }

    fn drain_ready_results(
        &self,
        completed_rx: &mut tokio::sync::mpsc::UnboundedReceiver<(u64, GraphTraceRunResult)>,
        active: &mut u64,
        report: &mut GraphWorkloadReport,
    ) {
        while let Ok((task_id, outcome)) = completed_rx.try_recv() {
            *active = active.saturating_sub(1);
            self.trace_tasks.borrow_mut().remove(&task_id);
            push_result(report, outcome);
        }
    }
}

fn push_result(report: &mut GraphWorkloadReport, outcome: GraphTraceRunResult) {
    match &outcome.result {
        Ok(_) => report.completed = report.completed.saturating_add(1),
        Err(TraceError::Cancelled(_)) => {
            report.cancelled = report.cancelled.saturating_add(1);
        }
        Err(_) => report.failed = report.failed.saturating_add(1),
    }
    report.traces.push(outcome);
}

/// Workload/source/admission error outside an individual trace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphWorkloadError(pub String);

impl Display for GraphWorkloadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl Error for GraphWorkloadError {}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use anyhow::anyhow;

    use super::*;
    use crate::graph::policy::GraphRequestBudget;

    /// Blocking adapter for the async trace seam, so the pure source-arithmetic
    /// tests below stay straight-line assertions instead of each growing a
    /// runtime. Test-only: production always awaits `next_trace` directly.
    trait BlockingTraceSource {
        fn next_trace_blocking(&self) -> Result<Option<GraphTraceProgram>, GraphWorkloadError>;
    }

    impl<T: GraphTraceSource + ?Sized> BlockingTraceSource for T {
        fn next_trace_blocking(&self) -> Result<Option<GraphTraceProgram>, GraphWorkloadError> {
            tokio::runtime::Builder::new_current_thread()
                .build()
                .expect("a current-thread runtime for a synchronous source test")
                .block_on(self.next_trace())
        }
    }
    use crate::graph::materialize::{PromptMaterializer, SegmentItemsMaterializer};
    use crate::graph::policy::{
        AbortTraceNodeFailurePolicy, DagChildTruncationLedger, FailFastRunFailurePolicy,
        StopConditionNodePolicy,
    };
    use crate::graph::sink::{GraphReply, GraphSink};
    use crate::timing::{RunState, StopChecker, StopConfig};
    use aiperf_core::clock::sim_clock::SimClock;
    use aiperf_core::model::exchange::wire::OpenAiChatMessage;
    use aiperf_core::model::graph::model::{
        ChannelSpec, ChannelType, ExecutableGraphNode, GraphRecord, GraphTracePlan, LlmNode,
        ReducerName, StaticEdge, TraceRecord,
    };
    use aiperf_core::model::graph::segment::intern_message;
    use aiperf_core::segment_store::LayeredSegmentBuilder;
    use aiperf_core::tokenizers::TiktokenTokenizer;

    use aiperf_core::segment_store::program::{ProgramBuilder, ProgramId, PromptItem};
    use aiperf_core::segment_store::segment::SegmentStore;

    fn static_program(
        graph: &mut GraphRecord,
        store: &dyn SegmentStore,
        handle: aiperf_core::model::exchange::endpoint::Handle,
    ) -> ProgramId {
        let mut builder = ProgramBuilder::default();
        let id = builder
            .node(
                None,
                &[PromptItem::Seg((store).view(handle).unwrap())],
                0,
                0,
                store,
            )
            .unwrap();
        graph.programs = builder.finish();
        id
    }

    fn one_node_plan(
        id: &str,
        handle: aiperf_core::model::exchange::endpoint::Handle,
        store: &dyn SegmentStore,
    ) -> GraphTraceProgram {
        let output = format!("out-{id}");
        let mut graph = GraphRecord::default();
        let program = static_program(&mut graph, store, handle);
        Arc::make_mut(&mut graph.state).insert(
            output.clone(),
            ChannelSpec {
                channel_type: ChannelType::Messages,
                reducer: ReducerName::AddMessages,
                unused_output: false,
            },
        );
        Arc::make_mut(&mut graph.nodes).insert(
            id.to_string(),
            aiperf_core::model::graph::model::ExecutableGraphNode::Llm(LlmNode {
                output,
                streaming: true,
                inputs: Vec::new(),
                min_start_delay_us: None,
                max_tokens: Some(1),
                program,
                request: None,
                recorded_assistant_response: None,
                current_turn_messages: None,
                metadata: BTreeMap::new(),
            }),
        );
        graph.edges.push(StaticEdge {
            source: aiperf_core::model::graph::model::START_NODE_ID.into(),
            target: id.into(),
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

    #[test]
    fn cycling_source_reuses_templates_with_unique_instance_ids() {
        let mut store = LayeredSegmentBuilder::new();
        let handle = intern_message(
            &mut store,
            &OpenAiChatMessage::new("user", "hello"),
            &TiktokenTokenizer::builtin(),
        )
        .unwrap();
        let source = CyclingGraphTraceSource::new(
            vec![
                one_node_plan("a", handle, &store),
                one_node_plan("b", handle, &store),
            ],
            Some(3),
        )
        .unwrap();
        assert_eq!(
            source
                .next_trace_blocking()
                .unwrap()
                .unwrap()
                .profiling
                .trace
                .id,
            "a::instance-0"
        );
        assert_eq!(
            source
                .next_trace_blocking()
                .unwrap()
                .unwrap()
                .profiling
                .trace
                .id,
            "b::instance-1"
        );
        assert_eq!(
            source
                .next_trace_blocking()
                .unwrap()
                .unwrap()
                .profiling
                .trace
                .id,
            "a::instance-2"
        );
        assert!(source.next_trace_blocking().unwrap().is_none());
    }

    #[test]
    fn cycling_source_resumes_from_start_ordinal() {
        let mut store = LayeredSegmentBuilder::new();
        let handle = intern_message(
            &mut store,
            &OpenAiChatMessage::new("user", "hello"),
            &TiktokenTokenizer::builtin(),
        )
        .unwrap();
        // corpus_cursor = 3 over a 2-template cycle: first draw is template
        // 3 % 2 = 1 ("b"), NOT the 0th; the session budget still counts from 0.
        let source = CyclingGraphTraceSource::new(
            vec![
                one_node_plan("a", handle, &store),
                one_node_plan("b", handle, &store),
            ],
            Some(3),
        )
        .unwrap()
        .starting_at(3);
        assert_eq!(
            source
                .next_trace_blocking()
                .unwrap()
                .unwrap()
                .profiling
                .trace
                .id,
            "b::instance-0"
        );
        assert_eq!(
            source
                .next_trace_blocking()
                .unwrap()
                .unwrap()
                .profiling
                .trace
                .id,
            "a::instance-1"
        );
        assert_eq!(
            source
                .next_trace_blocking()
                .unwrap()
                .unwrap()
                .profiling
                .trace
                .id,
            "b::instance-2"
        );
        // session_limit (3) is anchored to the raw ordinal, not the shifted draw.
        assert!(source.next_trace_blocking().unwrap().is_none());
    }

    #[test]
    fn cycling_source_default_start_ordinal_is_unchanged() {
        let mut store = LayeredSegmentBuilder::new();
        let handle = intern_message(
            &mut store,
            &OpenAiChatMessage::new("user", "hello"),
            &TiktokenTokenizer::builtin(),
        )
        .unwrap();
        let source = CyclingGraphTraceSource::new(
            vec![
                one_node_plan("a", handle, &store),
                one_node_plan("b", handle, &store),
            ],
            Some(2),
        )
        .unwrap();
        assert_eq!(
            source
                .next_trace_blocking()
                .unwrap()
                .unwrap()
                .profiling
                .trace
                .id,
            "a::instance-0"
        );
        assert_eq!(
            source
                .next_trace_blocking()
                .unwrap()
                .unwrap()
                .profiling
                .trace
                .id,
            "b::instance-1"
        );
        assert!(source.next_trace_blocking().unwrap().is_none());
    }

    #[test]
    fn cycling_source_shuffle_matches_shared_draw_and_covers_each_pass() {
        // (b) Shuffle: the profiling recycle `next_trace` template order equals the
        // shared persistent-epoch `PermutationDraw` on the same
        // `ShuffleSampler` child seed, and every full pass covers each template once.
        let (store, handle) = sample_handle();
        let letters = ["a", "b", "c", "d", "e"];
        let total = letters.len();
        let templates: Vec<GraphTraceProgram> = letters
            .iter()
            .map(|id| one_node_plan(id, handle, &store))
            .collect();
        let base_seed = 5203359018791016587u64;
        // Two full passes over the 5-template corpus.
        let source = CyclingGraphTraceSource::new(templates, Some(2 * total as u64))
            .unwrap()
            .with_sampling(PermutationDraw::shuffle(base_seed));
        let drawn: Vec<String> = std::iter::from_fn(|| {
            source.next_trace_blocking().unwrap().map(|plan| {
                plan.profiling
                    .trace
                    .id
                    .split_once("::")
                    .unwrap()
                    .0
                    .to_owned()
            })
        })
        .collect();
        let reference = PermutationDraw::shuffle(base_seed);
        for pass in 0u64..2 {
            let mut seen = Vec::new();
            for offset in 0..total {
                let x = pass * total as u64 + offset as u64;
                let drawn_letter = &drawn[pass as usize * total + offset];
                let idx = reference.index(x, total);
                assert_eq!(drawn_letter, letters[idx]);
                seen.push(idx);
            }
            seen.sort_unstable();
            assert_eq!(seen, (0..total).collect::<Vec<_>>(), "pass {pass} coverage");
        }
    }

    #[test]
    fn cycling_source_shuffle_continues_pressure_shared_sampler_order() {
        // (c) Shared-sampler-with-pressure: a freed profiling lane that resumes at
        // corpus cursor `k` (`starting_at(k)`) serves the SAME template the shared
        // `PermutationDraw` (the pressure-warmup remap) yields for counter `k+i`,
        // so profiling never re-serves a template pressure warmup replayed
        // under a different order. Both route through the identical remap on the
        // identical `(base_seed, total)`.
        let (store, handle) = sample_handle();
        let letters = ["a", "b", "c", "d", "e"];
        let total = letters.len();
        let templates: Vec<GraphTraceProgram> = letters
            .iter()
            .map(|id| one_node_plan(id, handle, &store))
            .collect();
        let base_seed = 7u64;
        let start = 3u64;
        let source = CyclingGraphTraceSource::new(templates, Some(total as u64))
            .unwrap()
            .starting_at(start)
            .with_sampling(PermutationDraw::shuffle(base_seed));
        // The reference sampler pressure warmup draws from on the same counter.
        let pressure = PermutationDraw::shuffle(base_seed);
        for i in 0..total as u64 {
            let id = source
                .next_trace_blocking()
                .unwrap()
                .unwrap()
                .profiling
                .trace
                .id;
            let letter = id.split_once("::").unwrap().0;
            let expected = letters[pressure.index(start + i, total)];
            assert_eq!(letter, expected, "counter {}", start + i);
        }
    }

    #[test]
    fn cycling_source_sequential_default_ignores_seed_and_is_byte_unchanged() {
        // (a) HARD guard: default (no `with_sampling`) and an explicit
        // `Sequential` draw (even with a nonzero seed) both keep `draw % len`.
        let (store, handle) = sample_handle();
        let templates = || {
            vec![
                one_node_plan("a", handle, &store),
                one_node_plan("b", handle, &store),
            ]
        };
        let default_source = CyclingGraphTraceSource::new(templates(), Some(3)).unwrap();
        let sequential_source = CyclingGraphTraceSource::new(templates(), Some(3))
            .unwrap()
            .with_sampling(PermutationDraw::sequential());
        for _ in 0..3 {
            assert_eq!(
                default_source
                    .next_trace_blocking()
                    .unwrap()
                    .unwrap()
                    .profiling
                    .trace
                    .id,
                sequential_source
                    .next_trace_blocking()
                    .unwrap()
                    .unwrap()
                    .profiling
                    .trace
                    .id
            );
        }
        assert!(default_source.next_trace_blocking().unwrap().is_none());
    }

    fn sample_handle() -> (
        LayeredSegmentBuilder,
        aiperf_core::model::exchange::endpoint::Handle,
    ) {
        let mut store = LayeredSegmentBuilder::new();
        let handle = intern_message(
            &mut store,
            &OpenAiChatMessage::new("user", "hello"),
            &TiktokenTokenizer::builtin(),
        )
        .unwrap();
        (store, handle)
    }

    fn instance_ordinal(id: &str) -> u64 {
        id.split_once("::instance-").unwrap().1.parse().unwrap()
    }

    #[test]
    fn partitioned_source_interleaves_and_covers_the_single_worker_group_set() {
        let (store, handle) = sample_handle();
        let templates = || {
            vec![
                one_node_plan("a", handle, &store),
                one_node_plan("b", handle, &store),
            ]
        };
        // 3 worker groups over a 2-template cycle, shared global session cap 10.
        let mut owned: Vec<Vec<String>> = Vec::new();
        for worker_group_id in 0..3u32 {
            let source =
                PartitionedGraphTraceSource::new(templates(), Some(10), worker_group_id, 3)
                    .unwrap();
            let mut ids = Vec::new();
            while let Some(plan) = source.next_trace_blocking().unwrap() {
                ids.push(plan.profiling.trace.id);
            }
            owned.push(ids);
        }
        // Interleave: worker group k owns exactly the global ordinals ≡ k (mod 3), below the cap.
        assert_eq!(
            owned[0]
                .iter()
                .map(|id| instance_ordinal(id))
                .collect::<Vec<_>>(),
            vec![0, 3, 6, 9]
        );
        assert_eq!(
            owned[1]
                .iter()
                .map(|id| instance_ordinal(id))
                .collect::<Vec<_>>(),
            vec![1, 4, 7]
        );
        assert_eq!(
            owned[2]
                .iter()
                .map(|id| instance_ordinal(id))
                .collect::<Vec<_>>(),
            vec![2, 5, 8]
        );
        // Union is exactly the single-worker-group set 0..10, each template drawn by ordinal
        // parity (the same template a 1-worker-group run assigns that global ordinal).
        let mut all: Vec<String> = owned.into_iter().flatten().collect();
        for id in &all {
            let (template, _) = id.split_once("::instance-").unwrap();
            let expected = if instance_ordinal(id).is_multiple_of(2) {
                "a"
            } else {
                "b"
            };
            assert_eq!(template, expected, "template drift at {id}");
        }
        all.sort_by_key(|id| instance_ordinal(id));
        assert_eq!(
            all.iter()
                .map(|id| instance_ordinal(id))
                .collect::<Vec<_>>(),
            (0..10).collect::<Vec<_>>()
        );
    }

    #[test]
    fn partitioned_shuffle_union_matches_single_worker_group_cycling_shuffle() {
        // Under Shuffle the distributed union still covers the corpus once per pass:
        // each worker group draws `perm[global/len][global%len]` on its interleaved global
        // ordinals, and the union (contiguous 0..cap) reproduces exactly the
        // single-worker-group shuffle cycling sequence — the deterministic-per-topology
        // contract, preserved by routing both through the shared `PermutationDraw`.
        let (store, handle) = sample_handle();
        let letters = ["a", "b", "c", "d", "e"];
        let templates = || {
            letters
                .iter()
                .map(|id| one_node_plan(id, handle, &store))
                .collect::<Vec<_>>()
        };
        let base_seed = 3u64;
        let cap = 10u64;
        // Single-worker-group shuffle cycler = the reference global order.
        let single = CyclingGraphTraceSource::new(templates(), Some(cap))
            .unwrap()
            .with_sampling(PermutationDraw::shuffle(base_seed));
        let mut reference: BTreeMap<u64, String> = BTreeMap::new();
        while let Some(plan) = single.next_trace_blocking().unwrap() {
            let (letter, ord) = plan.profiling.trace.id.split_once("::instance-").unwrap();
            reference.insert(ord.parse().unwrap(), letter.to_owned());
        }
        // The three worker groups' interleaved draws, keyed by global ordinal, must equal
        // that reference exactly (same template at each global ordinal).
        let mut union: BTreeMap<u64, String> = BTreeMap::new();
        for worker_group_id in 0..3u32 {
            let source =
                PartitionedGraphTraceSource::new(templates(), Some(cap), worker_group_id, 3)
                    .unwrap()
                    .with_sampling(PermutationDraw::shuffle(base_seed));
            while let Some(plan) = source.next_trace_blocking().unwrap() {
                let (letter, ord) = plan.profiling.trace.id.split_once("::instance-").unwrap();
                union.insert(ord.parse().unwrap(), letter.to_owned());
            }
        }
        assert_eq!(union, reference);
        // And each full pass covers every template once (music-shuffle contract).
        for pass in 0u64..(cap / letters.len() as u64) {
            let mut seen: Vec<&String> = (0..letters.len() as u64)
                .map(|o| &union[&(pass * letters.len() as u64 + o)])
                .collect();
            seen.sort();
            let mut expected: Vec<&str> = letters.to_vec();
            expected.sort();
            assert_eq!(
                seen.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
                expected
            );
        }
    }

    #[test]
    fn single_worker_group_partition_matches_the_cycling_source() {
        let (store, handle) = sample_handle();
        let part = PartitionedGraphTraceSource::new(
            vec![one_node_plan("a", handle, &store)],
            Some(3),
            0,
            1,
        )
        .unwrap();
        let cyc = CyclingGraphTraceSource::new(vec![one_node_plan("a", handle, &store)], Some(3))
            .unwrap();
        for _ in 0..3 {
            assert_eq!(
                part.next_trace_blocking()
                    .unwrap()
                    .unwrap()
                    .profiling
                    .trace
                    .id,
                cyc.next_trace_blocking()
                    .unwrap()
                    .unwrap()
                    .profiling
                    .trace
                    .id
            );
        }
        assert!(part.next_trace_blocking().unwrap().is_none());
        assert!(cyc.next_trace_blocking().unwrap().is_none());
    }

    #[test]
    fn unbounded_partition_owns_only_its_interleave() {
        let (store, handle) = sample_handle();
        // worker group 1 of 3, no session cap (duration-driven): owns 1, 4, 7, 10, …
        let source =
            PartitionedGraphTraceSource::new(vec![one_node_plan("a", handle, &store)], None, 1, 3)
                .unwrap();
        for expected in [1u64, 4, 7, 10] {
            assert_eq!(
                instance_ordinal(
                    &source
                        .next_trace_blocking()
                        .unwrap()
                        .unwrap()
                        .profiling
                        .trace
                        .id
                ),
                expected
            );
        }
    }

    #[test]
    fn partitioned_source_rejects_bad_partitions() {
        let (store, handle) = sample_handle();
        assert!(
            PartitionedGraphTraceSource::new(
                vec![one_node_plan("a", handle, &store)],
                Some(4),
                4,
                4
            )
            .is_err(),
            "worker_group_id must be < worker_group_count"
        );
        assert!(
            PartitionedGraphTraceSource::new(vec![one_node_plan("a", handle, &store)], None, 0, 0)
                .is_err(),
            "worker_group_count must be >= 1"
        );
        assert!(
            PartitionedGraphTraceSource::new(Vec::new(), None, 0, 1).is_err(),
            "at least one template required"
        );
    }

    #[test]
    fn cycling_source_enforces_static_request_budget_at_trace_boundaries() {
        let mut store = LayeredSegmentBuilder::new();
        let handle = intern_message(
            &mut store,
            &OpenAiChatMessage::new("user", "hello"),
            &TiktokenTokenizer::builtin(),
        )
        .unwrap();
        let small = one_node_plan("small", handle, &store);
        let mut large = one_node_plan("large", handle, &store);
        let node = large.profiling.graph.nodes.values().next().unwrap().clone();
        Arc::make_mut(&mut large.profiling.graph.nodes)
            .insert("large-extra-1".into(), node.clone());
        Arc::make_mut(&mut large.profiling.graph.nodes).insert("large-extra-2".into(), node);

        let exact = CyclingGraphTraceSource::with_budgets(
            vec![small.clone(), large.clone()],
            Some(10),
            Some(4),
        )
        .unwrap();
        assert_eq!(
            exact
                .next_trace_blocking()
                .unwrap()
                .unwrap()
                .profiling
                .graph
                .nodes
                .len(),
            1
        );
        assert_eq!(
            exact
                .next_trace_blocking()
                .unwrap()
                .unwrap()
                .profiling
                .graph
                .nodes
                .len(),
            3
        );
        assert!(exact.next_trace_blocking().unwrap().is_none());

        let partial = CyclingGraphTraceSource::with_budgets(
            vec![small.clone(), large.clone()],
            Some(10),
            Some(3),
        )
        .unwrap();
        assert_eq!(
            partial
                .next_trace_blocking()
                .unwrap()
                .unwrap()
                .profiling
                .graph
                .nodes
                .len(),
            1
        );
        assert_eq!(
            partial
                .next_trace_blocking()
                .unwrap()
                .unwrap()
                .profiling
                .graph
                .nodes
                .len(),
            3,
            "the last trace is admitted for a partial wire budget"
        );
        assert!(partial.next_trace_blocking().unwrap().is_none());

        let sessions_first = CyclingGraphTraceSource::with_budgets(
            vec![small.clone(), large.clone()],
            Some(1),
            Some(100),
        )
        .unwrap();
        assert_eq!(
            sessions_first
                .next_trace_blocking()
                .unwrap()
                .unwrap()
                .profiling
                .graph
                .nodes
                .len(),
            1
        );
        assert!(sessions_first.next_trace_blocking().unwrap().is_none());

        let requests_first =
            CyclingGraphTraceSource::with_budgets(vec![small, large], Some(100), Some(3)).unwrap();
        assert_eq!(
            requests_first
                .next_trace_blocking()
                .unwrap()
                .unwrap()
                .profiling
                .graph
                .nodes
                .len(),
            1
        );
        assert_eq!(
            requests_first
                .next_trace_blocking()
                .unwrap()
                .unwrap()
                .profiling
                .graph
                .nodes
                .len(),
            3
        );
        assert!(requests_first.next_trace_blocking().unwrap().is_none());
    }

    #[test]
    fn independently_budgeted_sources_can_share_one_phase_instance_sequence() {
        let mut store = LayeredSegmentBuilder::new();
        let handle = intern_message(
            &mut store,
            &OpenAiChatMessage::new("user", "hello"),
            &TiktokenTokenizer::builtin(),
        )
        .unwrap();
        let sequence = GraphTraceInstanceSequence::default();
        let warmup = CyclingGraphTraceSource::with_budgets_and_sequence(
            vec![one_node_plan("root", handle, &store)],
            Some(1),
            None,
            sequence.clone(),
        )
        .unwrap();
        let profiling = CyclingGraphTraceSource::with_budgets_and_sequence(
            vec![one_node_plan("root", handle, &store)],
            Some(1),
            None,
            sequence,
        )
        .unwrap();

        assert_eq!(
            warmup
                .next_trace_blocking()
                .unwrap()
                .unwrap()
                .profiling
                .trace
                .id,
            "root::instance-0"
        );
        assert_eq!(
            profiling
                .next_trace_blocking()
                .unwrap()
                .unwrap()
                .profiling
                .trace
                .id,
            "root::instance-1"
        );
    }

    #[test]
    fn partitioned_recycle_consumes_shared_identity_not_its_draw_cursor() {
        let mut store = LayeredSegmentBuilder::new();
        let handle = intern_message(
            &mut store,
            &OpenAiChatMessage::new("user", "hello"),
            &TiktokenTokenizer::builtin(),
        )
        .unwrap();
        for group in 0..3u32 {
            let sequence = GraphTraceInstanceSequence::with_stride(u64::from(group), 3)
                .unwrap()
                .in_phase(1);
            // A prior source in this phase has already admitted this root. A
            // resumed source may restart its budget/draw cursor, never identity.
            let prior = sequence.take().unwrap();
            let source = PartitionedGraphTraceSource::new(
                vec![one_node_plan("root", handle, &store)],
                Some(6),
                group,
                3,
            )
            .unwrap()
            .with_instance_sequence(sequence.clone())
            .unwrap()
            .starting_at(12);
            let mut ids = std::collections::BTreeSet::from([sequence.instance_id("root", prior)]);
            for occurrence in 1..=2 {
                let plan = source.next_trace_blocking().unwrap().unwrap();
                let id = plan.profiling.trace.id;
                assert!(ids.insert(id.clone()), "partitioned recycle reused {id}");
                assert_eq!(
                    id,
                    sequence.instance_id("root", u64::from(group) + occurrence * 3),
                    "the draw cursor and budget must not assign identity"
                );
            }
            assert!(source.next_trace_blocking().unwrap().is_none());
            assert_eq!(sequence.take().unwrap(), u64::from(group) + 9);
        }
    }

    #[test]
    fn partitioned_source_rejects_wrong_identity_stride_or_residue() {
        let mut store = LayeredSegmentBuilder::new();
        let handle = intern_message(
            &mut store,
            &OpenAiChatMessage::new("user", "hello"),
            &TiktokenTokenizer::builtin(),
        )
        .unwrap();
        let source = || {
            PartitionedGraphTraceSource::new(
                vec![one_node_plan("root", handle, &store)],
                Some(6),
                1,
                3,
            )
            .unwrap()
        };
        assert!(
            source()
                .with_instance_sequence(GraphTraceInstanceSequence::default())
                .is_err()
        );
        assert!(
            source()
                .with_instance_sequence(GraphTraceInstanceSequence::with_stride(0, 3).unwrap())
                .is_err()
        );
        assert!(
            source()
                .with_instance_sequence(GraphTraceInstanceSequence::with_stride(1, 2).unwrap())
                .is_err()
        );
        assert!(
            source()
                .with_instance_sequence(GraphTraceInstanceSequence::with_stride(4, 3).unwrap())
                .is_ok()
        );
    }

    #[test]
    fn phase_namespaces_are_distinct_and_each_phase_keeps_dense_group_residues() {
        let mut all_ids = std::collections::BTreeSet::new();
        for phase in 0..3 {
            let mut ordinals = Vec::new();
            for group in 0..3 {
                let sequence = GraphTraceInstanceSequence::with_stride(group, 3)
                    .unwrap()
                    .in_phase(phase);
                for _ in 0..2 {
                    let ordinal = sequence.take().unwrap();
                    ordinals.push(ordinal);
                    assert!(all_ids.insert(sequence.instance_id("root", ordinal)));
                }
            }
            ordinals.sort_unstable();
            assert_eq!(ordinals, (0..6).collect::<Vec<_>>());
        }
        assert_eq!(all_ids.len(), 18);
    }

    #[test]
    fn pressure_lane_subsequences_keep_group_residues_under_uneven_arrival() {
        let parent = GraphTraceInstanceSequence::with_stride(1, 3)
            .unwrap()
            .in_phase(2);
        let lanes = [
            parent.for_lane(0, 2).unwrap(),
            parent.for_lane(1, 2).unwrap(),
        ];
        let mut observed = [Vec::new(), Vec::new()];
        for lane in [0, 1, 1, 0, 1, 0] {
            observed[lane].push(lanes[lane].take().unwrap());
        }
        assert_eq!(observed, [vec![1, 7, 13], vec![4, 10, 16]]);
        assert_eq!(
            lanes[0].instance_id("root", 13),
            "phase-2::root::instance-13"
        );
        assert!(parent.for_lane(0, 0).is_err());
        assert!(parent.for_lane(2, 2).is_err());
        assert!(parent.for_lane(1, u64::MAX).is_err());
        assert!(
            GraphTraceInstanceSequence::with_stride(u64::MAX - 1, 2)
                .unwrap()
                .for_lane(1, 2)
                .is_err()
        );
    }

    #[test]
    fn instance_sequence_default_mints_the_dense_space() {
        // Byte-identity pin: Default is the single-process (start 0, step 1)
        // space the e2e fixture exports.
        let sequence = GraphTraceInstanceSequence::default();
        for expected in 0..4 {
            assert_eq!(sequence.take().unwrap(), expected);
        }
    }

    #[test]
    fn instance_sequence_with_stride_mints_the_residue_class() {
        let sequence = GraphTraceInstanceSequence::with_stride(1, 3).unwrap();
        assert_eq!(sequence.take().unwrap(), 1);
        assert_eq!(sequence.take().unwrap(), 4);
        assert_eq!(sequence.take().unwrap(), 7);
    }

    #[test]
    fn instance_sequence_clone_shares_strided_state() {
        let sequence = GraphTraceInstanceSequence::with_stride(1, 2).unwrap();
        let clone = sequence.clone();
        assert_eq!(sequence.take().unwrap(), 1);
        assert_eq!(clone.take().unwrap(), 3);
        assert_eq!(sequence.take().unwrap(), 5);
    }

    #[test]
    fn instance_sequence_rejects_zero_stride() {
        assert!(GraphTraceInstanceSequence::with_stride(0, 0).is_err());
        assert!(GraphTraceInstanceSequence::with_stride(7, 0).is_err());
    }

    #[test]
    fn instance_sequence_strided_exhaustion_keeps_the_u64_error() {
        let sequence = GraphTraceInstanceSequence::with_stride(u64::MAX - 2, 2).unwrap();
        assert_eq!(sequence.take().unwrap(), u64::MAX - 2);
        let error = sequence.take().unwrap_err();
        assert!(
            error.to_string().contains("exhausted u64"),
            "unexpected exhaustion error: {error}"
        );
    }

    #[test]
    fn strided_worker_group_sequences_mint_disjoint_dense_covering_ids() {
        // The distributed shape: two worker groups, each with its own strided
        // phase-scoped sequence, feeding the take()-based cycler arm. The groups'
        // exported instance ordinals must be disjoint and their union the dense
        // phase-local space — the cross-group collision this closes.
        let mut store = LayeredSegmentBuilder::new();
        let handle = intern_message(
            &mut store,
            &OpenAiChatMessage::new("user", "hello"),
            &TiktokenTokenizer::builtin(),
        )
        .unwrap();
        let group0 = CyclingGraphTraceSource::with_budgets_and_sequence(
            vec![one_node_plan("root", handle, &store)],
            Some(2),
            None,
            GraphTraceInstanceSequence::with_stride(0, 2).unwrap(),
        )
        .unwrap();
        let group1 = CyclingGraphTraceSource::with_budgets_and_sequence(
            vec![one_node_plan("root", handle, &store)],
            Some(2),
            None,
            GraphTraceInstanceSequence::with_stride(1, 2).unwrap(),
        )
        .unwrap();

        let mut minted = Vec::new();
        for source in [&group0, &group1] {
            while let Some(plan) = source.next_trace_blocking().unwrap() {
                minted.push(plan.profiling.trace.id);
            }
        }
        minted.sort();
        assert_eq!(
            minted,
            vec![
                "root::instance-0",
                "root::instance-1",
                "root::instance-2",
                "root::instance-3"
            ],
            "two worker groups must mint group-disjoint ordinals covering the dense space"
        );
    }

    struct SelectiveSink;

    #[async_trait(?Send)]
    impl GraphSink<OpenAiChatMessage> for SelectiveSink {
        async fn dispatch(
            &self,
            node_id: &str,
            _messages: crate::graph::materialize::GraphPrompt,
            _max_tokens: Option<usize>,
            on_first_token: &dyn Fn(),
        ) -> anyhow::Result<GraphReply<OpenAiChatMessage>> {
            if node_id == "fail" {
                return Err(anyhow!("selected failure"));
            }
            on_first_token();
            Ok(GraphReply::from_text("ok".into()))
        }
    }

    struct RecordingBackend {
        plans: Rc<RefCell<Vec<GraphTraceProgram>>>,
    }

    #[async_trait(?Send)]
    impl crate::graph::execution::TracePlacement for RecordingBackend {
        async fn execute_trace(
            &self,
            plan: GraphTraceProgram,
            cancellation: Option<crate::graph::execution::TraceCancellation>,
        ) -> Result<TraceCompletion, TraceError> {
            assert!(
                cancellation.is_none(),
                "test backend does not support trace-local cancellation"
            );
            self.plans.borrow_mut().push(plan);
            Ok(TraceCompletion::Exhausted)
        }
        async fn finish_trace_reports(
            &self,
            _trace_id: &str,
            execution: Result<TraceCompletion, TraceError>,
        ) -> crate::graph::execution::TraceFinalization {
            crate::graph::execution::TraceFinalization::reportless(execution)
        }
    }

    #[test]
    fn coordinator_delegates_a_complete_trace_through_the_backend_trait() {
        let clock = Rc::new(SimClock::new());
        let mut graph = GraphRecord::default();
        Arc::make_mut(&mut graph.nodes).insert(
            "left".into(),
            ExecutableGraphNode::Llm(LlmNode {
                output: "left-output".into(),
                streaming: true,
                inputs: Vec::new(),
                min_start_delay_us: None,
                max_tokens: Some(7),
                program: Default::default(),
                request: None,
                recorded_assistant_response: None,
                current_turn_messages: None,
                metadata: BTreeMap::new(),
            }),
        );
        Arc::make_mut(&mut graph.nodes).insert(
            "right".into(),
            ExecutableGraphNode::Llm(LlmNode {
                output: "right-output".into(),
                streaming: true,
                inputs: Vec::new(),
                min_start_delay_us: None,
                max_tokens: Some(11),
                program: Default::default(),
                request: None,
                recorded_assistant_response: None,
                current_turn_messages: None,
                metadata: BTreeMap::new(),
            }),
        );
        let source: Rc<dyn GraphTraceSource> =
            Rc::new(VecGraphTraceSource::new([GraphTraceProgram::static_graph(
                GraphTracePlan {
                    graph,
                    trace: TraceRecord {
                        id: "whole-trace".into(),
                        graph_ref: Some("resolved-before-placement".into()),
                        initial_state: BTreeMap::from([(
                            "seed".into(),
                            serde_json::Value::String("value".into()),
                        )]),
                    },
                    arrival_offset_ns: Some(123),
                },
            )]));
        let received = Rc::new(RefCell::new(Vec::new()));
        let backend: Rc<dyn crate::graph::execution::TracePlacement> = Rc::new(RecordingBackend {
            plans: received.clone(),
        });
        let workload = GraphWorkload::new(clock.clone(), source, backend);
        let report = Rc::new(RefCell::new(None));
        let report_slot = report.clone();
        let outcome = aiperf_core::clock::drive_sim(clock, move |_handle| async move {
            *report_slot.borrow_mut() = Some(workload.execute().await.unwrap());
        });

        assert!(!outcome.deadlocked);
        assert_eq!(report.borrow().as_ref().unwrap().completed, 1);
        let received = received.borrow();
        assert_eq!(received.len(), 1);
        assert_eq!(received[0].profiling.trace.id, "whole-trace");
        assert_eq!(received[0].profiling.trace.initial_state["seed"], "value");
        assert_eq!(received[0].profiling.arrival_offset_ns, Some(123));
        assert_eq!(
            received[0]
                .profiling
                .graph
                .nodes
                .keys()
                .cloned()
                .collect::<Vec<_>>(),
            vec!["left", "right"]
        );
    }

    struct SleepingBackend {
        clock: Rc<dyn Clock>,
        completed: Rc<RefCell<Vec<String>>>,
    }

    #[async_trait(?Send)]
    impl crate::graph::execution::TracePlacement for SleepingBackend {
        async fn execute_trace(
            &self,
            plan: GraphTraceProgram,
            cancellation: Option<crate::graph::execution::TraceCancellation>,
        ) -> Result<TraceCompletion, TraceError> {
            assert!(
                cancellation.is_none(),
                "test backend does not support trace-local cancellation"
            );
            self.clock.clone().sleep(20).await;
            self.completed.borrow_mut().push(plan.profiling.trace.id);
            Ok(TraceCompletion::Exhausted)
        }
        async fn finish_trace_reports(
            &self,
            _trace_id: &str,
            execution: Result<TraceCompletion, TraceError>,
        ) -> crate::graph::execution::TraceFinalization {
            crate::graph::execution::TraceFinalization::reportless(execution)
        }
    }

    #[test]
    fn duration_stop_cancels_root_admission_and_drains_active_trace() {
        let clock = Rc::new(SimClock::new());
        let plans = [
            GraphTraceProgram::static_graph(GraphTracePlan {
                graph: GraphRecord::default(),
                trace: TraceRecord {
                    id: "active".into(),
                    graph_ref: None,
                    initial_state: BTreeMap::new(),
                },
                arrival_offset_ns: Some(0),
            }),
            GraphTraceProgram::static_graph(GraphTracePlan {
                graph: GraphRecord::default(),
                trace: TraceRecord {
                    id: "after-deadline".into(),
                    graph_ref: None,
                    initial_state: BTreeMap::new(),
                },
                arrival_offset_ns: Some(15),
            }),
        ];
        let source: Rc<dyn GraphTraceSource> = Rc::new(VecGraphTraceSource::new(plans));
        let completed = Rc::new(RefCell::new(Vec::new()));
        let backend: Rc<dyn crate::graph::execution::TracePlacement> = Rc::new(SleepingBackend {
            clock: clock.clone(),
            completed: completed.clone(),
        });
        let workload = GraphWorkload::new(clock.clone(), source, backend)
            .with_arrival(Rc::new(ScheduledGraphArrival))
            .with_stop_policy(Rc::new(DurationGraphStop::new(10).unwrap()));
        let report = Rc::new(RefCell::new(None));
        let report_slot = report.clone();
        let outcome = aiperf_core::clock::drive_sim(clock, move |_handle| async move {
            *report_slot.borrow_mut() = Some(workload.execute().await.unwrap());
        });

        assert!(!outcome.deadlocked);
        assert_eq!(report.borrow().as_ref().unwrap().admitted, 1);
        assert_eq!(report.borrow().as_ref().unwrap().completed, 1);
        assert_eq!(&*completed.borrow(), &["active"]);
    }

    /// A cancel-safe source that never yields a trace: a stream waiting on an
    /// anchor or a restart delay longer than the phase.
    struct ParkedCancelSafeSource;

    #[async_trait(?Send)]
    impl GraphTraceSource for ParkedCancelSafeSource {
        async fn next_trace(&self) -> Result<Option<GraphTraceProgram>, GraphWorkloadError> {
            std::future::pending().await
        }

        fn is_wait_cancel_safe(&self) -> bool {
            true
        }
    }

    fn parked_workload(clock: &Rc<SimClock>) -> GraphWorkload {
        let backend: Rc<dyn crate::graph::execution::TracePlacement> = Rc::new(SleepingBackend {
            clock: clock.clone(),
            completed: Rc::new(RefCell::new(Vec::new())),
        });
        GraphWorkload::new(clock.clone(), Rc::new(ParkedCancelSafeSource), backend)
    }

    /// Records each truncation the workload forwards to its placement.
    struct TruncationRecordingBackend {
        truncations: Rc<Cell<usize>>,
    }

    #[async_trait(?Send)]
    impl crate::graph::execution::TracePlacement for TruncationRecordingBackend {
        async fn execute_trace(
            &self,
            _plan: GraphTraceProgram,
            cancellation: Option<crate::graph::execution::TraceCancellation>,
        ) -> Result<TraceCompletion, TraceError> {
            assert!(
                cancellation.is_none(),
                "test backend does not support trace-local cancellation"
            );
            Ok(TraceCompletion::Exhausted)
        }
        fn truncate_inflight(&self) -> Result<(), TraceError> {
            self.truncations.set(self.truncations.get() + 1);
            Ok(())
        }
        async fn finish_trace_reports(
            &self,
            _trace_id: &str,
            execution: Result<TraceCompletion, TraceError>,
        ) -> crate::graph::execution::TraceFinalization {
            crate::graph::execution::TraceFinalization::reportless(execution)
        }
    }

    /// The sending cutoff reaches the placement through the workload: this is
    /// the `stop_issuing` → `GraphWorkload::truncate_inflight` →
    /// `TracePlacement::truncate_inflight` link.
    #[test]
    fn truncate_inflight_delegates_to_the_placement_backend() {
        let clock = Rc::new(SimClock::new());
        let truncations = Rc::new(Cell::new(0));
        let backend: Rc<dyn crate::graph::execution::TracePlacement> =
            Rc::new(TruncationRecordingBackend {
                truncations: truncations.clone(),
            });
        let workload = GraphWorkload::new(clock, Rc::new(ParkedCancelSafeSource), backend);
        workload.truncate_inflight().unwrap();
        assert_eq!(truncations.get(), 1, "the cutoff must reach the placement");
    }

    /// A waiting cancel-safe source ends the phase at its stop deadline rather
    /// than when its own wait would have ended.
    #[test]
    fn a_waiting_cancel_safe_source_stops_at_the_deadline() {
        let clock = Rc::new(SimClock::new());
        let workload =
            parked_workload(&clock).with_stop_policy(Rc::new(DurationGraphStop::new(50).unwrap()));
        let ended_at = Rc::new(Cell::new(None));
        let record = ended_at.clone();
        let driver_clock = clock.clone();
        let outcome = aiperf_core::clock::drive_sim(clock, move |_handle| async move {
            let start = driver_clock.now_ns();
            let report = workload.execute().await.unwrap();
            assert_eq!(report.admitted, 0);
            record.set(Some(driver_clock.now_ns() - start));
        });
        assert!(!outcome.deadlocked);
        assert_eq!(ended_at.get(), Some(50));
    }

    /// External cancellation wakes a waiting cancel-safe source; the cancel
    /// latch alone would never be re-read while the source waits.
    #[test]
    fn cancellation_wakes_a_waiting_cancel_safe_source() {
        let clock = Rc::new(SimClock::new());
        let workload = Rc::new(parked_workload(&clock));
        let ended_at = Rc::new(Cell::new(None));
        let record = ended_at.clone();
        let driver_clock = clock.clone();
        let outcome = aiperf_core::clock::drive_sim(clock, move |_handle| async move {
            let start = driver_clock.now_ns();
            let canceller = workload.clone();
            let cancel_clock: Rc<dyn Clock> = driver_clock.clone();
            tokio::task::spawn_local(async move {
                cancel_clock.sleep(30).await;
                canceller.cancel();
            });
            let report = workload.execute().await.unwrap();
            assert_eq!(report.admitted, 0);
            record.set(Some(driver_clock.now_ns() - start));
        });
        assert!(!outcome.deadlocked);
        assert_eq!(ended_at.get(), Some(30));
    }

    /// Records every dispatched node and advances virtual time by one hop, so a
    /// duration bound can expire between two hops of a chain.
    struct HopRecordingSink {
        clock: Rc<dyn Clock>,
        dispatched: Rc<RefCell<Vec<String>>>,
        hop_ns: i64,
        /// Node id whose dispatch returns a genuine backend failure.
        fail_node: Option<&'static str>,
    }

    #[async_trait(?Send)]
    impl GraphSink<OpenAiChatMessage> for HopRecordingSink {
        async fn dispatch(
            &self,
            node_id: &str,
            _messages: crate::graph::materialize::GraphPrompt,
            _max_tokens: Option<usize>,
            on_first_token: &dyn Fn(),
        ) -> anyhow::Result<GraphReply<OpenAiChatMessage>> {
            self.dispatched.borrow_mut().push(node_id.to_string());
            self.clock.clone().sleep(self.hop_ns).await;
            if self.fail_node == Some(node_id) {
                return Err(anyhow!("selected node failure"));
            }
            on_first_token();
            Ok(GraphReply::from_text("ok".into()))
        }
    }

    fn chained_llm_node(
        output: &str,
        input_channel: Option<&str>,
        program: ProgramId,
    ) -> ExecutableGraphNode {
        ExecutableGraphNode::Llm(LlmNode {
            output: output.into(),
            streaming: true,
            inputs: input_channel
                .map(|channel| {
                    vec![aiperf_core::model::graph::model::ChannelRequirement {
                        channel: channel.into(),
                        count: aiperf_core::model::graph::model::Count::N(1),
                    }]
                })
                .unwrap_or_default(),
            min_start_delay_us: None,
            max_tokens: Some(1),
            program,
            request: None,
            recorded_assistant_response: None,
            current_turn_messages: None,
            metadata: BTreeMap::new(),
        })
    }

    /// Run a `root -> child -> grandchild` chain one virtual hop apart under a
    /// 15ns duration bound: the first hop's child still fits, the second hop's
    /// grandchild does not. Returns the dispatched node ids and the report.
    fn run_duration_bounded_chain(
        abort_on_node_failure: bool,
        fail_node: Option<&'static str>,
    ) -> (Vec<String>, GraphWorkloadReport) {
        let clock = Rc::new(SimClock::new());
        let tokenizer = TiktokenTokenizer::builtin();
        let mut store = LayeredSegmentBuilder::new();
        let message =
            intern_message(&mut store, &OpenAiChatMessage::new("user", "u"), &tokenizer).unwrap();

        let mut graph = GraphRecord::default();
        let program = static_program(&mut graph, &store, message);
        for channel in ["root-out", "child-out", "grandchild-out"] {
            Arc::make_mut(&mut graph.state).insert(
                channel.into(),
                ChannelSpec {
                    channel_type: ChannelType::Messages,
                    reducer: ReducerName::AddMessages,
                    unused_output: false,
                },
            );
        }
        Arc::make_mut(&mut graph.nodes)
            .insert("root".into(), chained_llm_node("root-out", None, program));
        Arc::make_mut(&mut graph.nodes).insert(
            "child".into(),
            chained_llm_node("child-out", Some("root-out"), program),
        );
        Arc::make_mut(&mut graph.nodes).insert(
            "grandchild".into(),
            chained_llm_node("grandchild-out", Some("child-out"), program),
        );
        graph.edges.extend([
            StaticEdge {
                source: aiperf_core::model::graph::model::START_NODE_ID.into(),
                target: "root".into(),
                delay_after_predecessor_us: None,
                min_start_delay_us: None,
                delay_after_predecessor_start_us: None,
                delay_after_predecessor_first_token_us: None,
            },
            StaticEdge {
                source: "root".into(),
                target: "child".into(),
                delay_after_predecessor_us: None,
                min_start_delay_us: None,
                delay_after_predecessor_start_us: None,
                delay_after_predecessor_first_token_us: None,
            },
            StaticEdge {
                source: "child".into(),
                target: "grandchild".into(),
                delay_after_predecessor_us: None,
                min_start_delay_us: None,
                delay_after_predecessor_start_us: None,
                delay_after_predecessor_first_token_us: None,
            },
        ]);

        let source: Rc<dyn GraphTraceSource> =
            Rc::new(VecGraphTraceSource::new([GraphTraceProgram::static_graph(
                GraphTracePlan {
                    graph,
                    trace: TraceRecord {
                        id: "chain".into(),
                        graph_ref: None,
                        initial_state: BTreeMap::new(),
                    },
                    arrival_offset_ns: None,
                },
            )]));
        let dispatched = Rc::new(RefCell::new(Vec::new()));
        let materializer: Rc<dyn PromptMaterializer> = Rc::new(SegmentItemsMaterializer::new(
            Arc::new(store.freeze().unwrap()),
        ));
        let sink: Rc<dyn GraphSink<OpenAiChatMessage>> = Rc::new(HopRecordingSink {
            clock: clock.clone(),
            dispatched: dispatched.clone(),
            hop_ns: 10,
            fail_node,
        });

        // The phase started at t=0 and runs for 15ns.
        let run_state = RunState {
            started_at_ns: 0,
            ..RunState::default()
        }
        .into_shared();
        let stop_checker = Arc::new(StopChecker::new(&StopConfig {
            expected_duration_ns: Some(15),
            ..StopConfig::default()
        }));
        let mut backend = crate::graph::execution::LocalGraphTraceExecutionBackend::new(
            clock.clone(),
            materializer,
            sink,
        )
        .with_node_policy(Rc::new(StopConditionNodePolicy::new(
            stop_checker,
            run_state,
            clock.clone(),
            DagChildTruncationLedger::default(),
            None,
            None,
        )));
        if abort_on_node_failure {
            backend = backend.with_node_failure(Rc::new(AbortTraceNodeFailurePolicy));
        }
        let workload = GraphWorkload::new(clock.clone(), source, Rc::new(backend));
        let report = Rc::new(RefCell::new(None));
        let report_slot = report.clone();
        let outcome = aiperf_core::clock::drive_sim(clock, move |_handle| async move {
            *report_slot.borrow_mut() = Some(workload.execute().await.unwrap());
        });

        assert!(!outcome.deadlocked);
        let dispatched = dispatched.borrow().clone();
        let report = report.borrow_mut().take().unwrap();
        (dispatched, report)
    }

    #[test]
    fn dag_child_stop_condition_truncates_the_chain_at_the_hop_that_trips_it() {
        let (dispatched, report) = run_duration_bounded_chain(false, None);
        // The root and the first-hop child dispatched; the second-hop child was
        // re-checked at its own dispatch and refused.
        assert_eq!(dispatched, ["root", "child"]);
        // The admitted trace still drained rather than failing the run.
        assert_eq!(report.completed, 1);
    }

    /// A stop-condition refusal is not a node failure, so it must not reach the
    /// failure policy: under the graph default `AbortTraceNodeFailurePolicy` the
    /// truncated trace still completes instead of aborting the run.
    #[test]
    fn dag_child_stop_condition_truncation_does_not_abort_under_abort_on_failure() {
        let (dispatched, report) = run_duration_bounded_chain(true, None);
        assert_eq!(dispatched, ["root", "child"]);
        assert_eq!(report.completed, 1);
        assert_eq!(report.failed, 0);
    }

    /// The companion to the test above: a genuine backend failure on the same
    /// chain still aborts the trace under that policy, proving the refusal
    /// exemption did not make every admission/dispatch error non-fatal.
    #[test]
    fn genuine_node_failure_still_aborts_the_chain_under_abort_on_failure() {
        let (dispatched, report) = run_duration_bounded_chain(true, Some("child"));
        assert_eq!(dispatched, ["root", "child"]);
        assert_eq!(report.completed, 0);
        assert_eq!(report.failed, 1);
    }

    /// A request budget spent mid-fan-out truncates the trace even when a join
    /// is waiting on a branch that can never run.
    ///
    /// `root` fans out to `a` and `b1`; `b1 -> b2`; `j` joins `a` and `b2`. With
    /// a budget of two, `root` and `a` are admitted and `b1` is refused, so `b2`
    /// is never scheduled. The truncation latch must wake `j`; without it `j`
    /// parks on `b2-out` forever — `producers_remaining` for that channel never
    /// reaches zero and the reachability check never trips — and the trace
    /// never completes.
    #[test]
    fn spent_budget_truncates_a_join_whose_branch_was_never_scheduled() {
        let clock = Rc::new(SimClock::new());
        let tokenizer = TiktokenTokenizer::builtin();
        let mut store = LayeredSegmentBuilder::new();
        let message =
            intern_message(&mut store, &OpenAiChatMessage::new("user", "u"), &tokenizer).unwrap();
        let mut graph = GraphRecord::default();
        let program = static_program(&mut graph, &store, message);
        for channel in ["root-out", "a-out", "b1-out", "b2-out", "j-out"] {
            Arc::make_mut(&mut graph.state).insert(
                channel.into(),
                ChannelSpec {
                    channel_type: ChannelType::Messages,
                    reducer: ReducerName::AddMessages,
                    unused_output: false,
                },
            );
        }
        Arc::make_mut(&mut graph.nodes)
            .insert("root".into(), chained_llm_node("root-out", None, program));
        Arc::make_mut(&mut graph.nodes).insert(
            "a".into(),
            chained_llm_node("a-out", Some("root-out"), program),
        );
        Arc::make_mut(&mut graph.nodes).insert(
            "b1".into(),
            chained_llm_node("b1-out", Some("root-out"), program),
        );
        Arc::make_mut(&mut graph.nodes).insert(
            "b2".into(),
            chained_llm_node("b2-out", Some("b1-out"), program),
        );
        Arc::make_mut(&mut graph.nodes).insert(
            "j".into(),
            ExecutableGraphNode::Llm(LlmNode {
                output: "j-out".into(),
                streaming: true,
                inputs: ["a-out", "b2-out"]
                    .into_iter()
                    .map(
                        |channel| aiperf_core::model::graph::model::ChannelRequirement {
                            channel: channel.into(),
                            count: aiperf_core::model::graph::model::Count::N(1),
                        },
                    )
                    .collect(),
                min_start_delay_us: None,
                max_tokens: Some(1),
                program,
                request: None,
                recorded_assistant_response: None,
                current_turn_messages: None,
                metadata: BTreeMap::new(),
            }),
        );
        let edge = |source: &str, target: &str| StaticEdge {
            source: source.into(),
            target: target.into(),
            delay_after_predecessor_us: None,
            min_start_delay_us: None,
            delay_after_predecessor_start_us: None,
            delay_after_predecessor_first_token_us: None,
        };
        graph.edges.extend([
            edge(aiperf_core::model::graph::model::START_NODE_ID, "root"),
            edge("root", "a"),
            edge("root", "b1"),
            edge("b1", "b2"),
            edge("a", "j"),
            edge("b2", "j"),
        ]);

        let source: Rc<dyn GraphTraceSource> =
            Rc::new(VecGraphTraceSource::new([GraphTraceProgram::static_graph(
                GraphTracePlan {
                    graph,
                    trace: TraceRecord {
                        id: "join".into(),
                        graph_ref: None,
                        initial_state: BTreeMap::new(),
                    },
                    arrival_offset_ns: None,
                },
            )]));
        let dispatched = Rc::new(RefCell::new(Vec::new()));
        let materializer: Rc<dyn PromptMaterializer> = Rc::new(SegmentItemsMaterializer::new(
            Arc::new(store.freeze().unwrap()),
        ));
        let sink: Rc<dyn GraphSink<OpenAiChatMessage>> = Rc::new(HopRecordingSink {
            clock: clock.clone(),
            dispatched: dispatched.clone(),
            hop_ns: 10,
            fail_node: None,
        });
        let truncations = DagChildTruncationLedger::default();
        let backend = crate::graph::execution::LocalGraphTraceExecutionBackend::new(
            clock.clone(),
            materializer,
            sink,
        )
        .with_node_policy(Rc::new(StopConditionNodePolicy::new(
            Arc::new(StopChecker::new(&StopConfig::default())),
            RunState::default().into_shared(),
            clock.clone(),
            truncations.clone(),
            Some(GraphRequestBudget::new(2)),
            None,
        )));
        let workload = GraphWorkload::new(clock.clone(), source, Rc::new(backend));
        let report = Rc::new(RefCell::new(None));
        let report_slot = report.clone();
        let outcome = aiperf_core::clock::drive_sim(clock, move |_handle| async move {
            *report_slot.borrow_mut() = Some(workload.execute().await.unwrap());
        });

        assert!(!outcome.deadlocked, "the join must not park forever");
        assert_eq!(dispatched.borrow().clone(), ["root", "a"]);
        let report = report.borrow_mut().take().unwrap();
        assert_eq!(report.completed, 1, "the truncated trace completes");
        assert_eq!(report.failed, 0, "a budget stop is not a failure");
        assert!(
            truncations.take("join"),
            "the refusal is recorded as a truncation"
        );
    }

    /// Other traces have already registered five-minute delays when the last
    /// budget slot is claimed. No subsequent refusal is needed to wake them,
    /// and the final in-flight reply still drains through the sink.
    #[test]
    fn phase_budget_wakes_parked_traces_without_advancing_think_time() {
        use crate::graph::policy::{CompositeNodeDispatchPolicy, RequestBudgetNodePolicy};

        for offline in [false, true] {
            for warmup in [false, true] {
                let clock = Rc::new(SimClock::new());
                let mut store = LayeredSegmentBuilder::new();
                let message = intern_message(
                    &mut store,
                    &OpenAiChatMessage::new("user", "u"),
                    &TiktokenTokenizer::builtin(),
                )
                .unwrap();
                let delayed = |id: &str, delay_us| {
                    let mut plan = one_node_plan(id, message, &store);
                    let ExecutableGraphNode::Llm(node) =
                        Arc::make_mut(&mut plan.profiling.graph.nodes)
                            .get_mut(id)
                            .unwrap()
                    else {
                        panic!("one-node plan must be an LLM node")
                    };
                    node.min_start_delay_us = Some(delay_us);
                    plan
                };
                let mut plans = vec![
                    delayed("parked-a", 300_000_000.0),
                    delayed("parked-b", 300_000_000.0),
                    delayed("last-request", 1_000.0),
                ];
                if warmup {
                    plans.push(delayed("timing::warmup", 2_000.0));
                }
                let dispatched = Rc::new(RefCell::new(Vec::new()));
                let completed = Rc::new(RefCell::new(Vec::new()));
                let sink = Rc::new(BudgetDrainSink {
                    clock: clock.clone(),
                    dispatched: dispatched.clone(),
                    completed: completed.clone(),
                });
                let budget = GraphRequestBudget::new(1);
                let truncations = DagChildTruncationLedger::default();
                let policy: Rc<dyn crate::graph::policy::NodeDispatchPolicy> = if offline {
                    Rc::new(RequestBudgetNodePolicy::new(
                        budget.clone(),
                        truncations.clone(),
                    ))
                } else {
                    Rc::new(StopConditionNodePolicy::new(
                        Arc::new(StopChecker::new(&StopConfig::default())),
                        RunState::default().into_shared(),
                        clock.clone(),
                        truncations.clone(),
                        Some(budget.clone()),
                        None,
                    ))
                };
                let backend = crate::graph::execution::LocalGraphTraceExecutionBackend::new(
                    clock.clone(),
                    Rc::new(SegmentItemsMaterializer::new(Arc::new(
                        store.freeze().unwrap(),
                    ))),
                    sink,
                )
                .with_force_full(true)
                .with_node_policy(Rc::new(CompositeNodeDispatchPolicy::new(vec![
                    Rc::new(crate::graph::policy::NoopNodeDispatchPolicy),
                    policy,
                ])));
                let workload = GraphWorkload::new(
                    clock.clone(),
                    Rc::new(VecGraphTraceSource::new(plans)),
                    Rc::new(backend),
                );
                let report = Rc::new(RefCell::new(None));
                let report_slot = report.clone();
                let outcome =
                    aiperf_core::clock::drive_sim(clock.clone(), move |_handle| async move {
                        *report_slot.borrow_mut() = Some(workload.execute().await.unwrap());
                    });
                assert!(!outcome.deadlocked);
                let report = report.borrow_mut().take().unwrap();
                assert_eq!(report.completed, if warmup { 4 } else { 3 });
                assert_eq!((report.failed, report.cancelled), (0, 0));
                assert_eq!(budget.issued(), 1);
                let expected = if warmup {
                    vec!["last-request", "timing::warmup"]
                } else {
                    vec!["last-request"]
                };
                assert_eq!(*dispatched.borrow(), expected);
                assert_eq!(*completed.borrow(), expected, "in-flight replies drain");
                assert_eq!(clock.now_ns(), if warmup { 2_000_010 } else { 1_000_010 });
                for id in ["parked-a", "parked-b"] {
                    assert!(truncations.take(id));
                    assert!(!truncations.take(id), "ledger marks are consumed once");
                }
                assert!(!truncations.take("last-request"));
                assert!(!truncations.take("timing::warmup"));
            }
        }
    }

    struct BudgetDrainSink {
        clock: Rc<dyn Clock>,
        dispatched: Rc<RefCell<Vec<String>>>,
        completed: Rc<RefCell<Vec<String>>>,
    }

    #[async_trait(?Send)]
    impl GraphSink<OpenAiChatMessage> for BudgetDrainSink {
        async fn dispatch(
            &self,
            node_id: &str,
            _messages: crate::graph::materialize::GraphPrompt,
            _max_tokens: Option<usize>,
            on_first_token: &dyn Fn(),
        ) -> anyhow::Result<GraphReply<OpenAiChatMessage>> {
            self.dispatched.borrow_mut().push(node_id.to_owned());
            self.clock.clone().sleep(10).await;
            on_first_token();
            self.completed.borrow_mut().push(node_id.to_owned());
            Ok(GraphReply::from_text("ok".into()))
        }
    }

    #[test]
    fn fail_fast_stops_new_trace_admission_while_resilient_runs_all() {
        fn run(fail_fast: bool) -> GraphWorkloadReport {
            let clock = Rc::new(SimClock::new());
            let tokenizer = TiktokenTokenizer::builtin();
            let mut store = LayeredSegmentBuilder::new();
            let message =
                intern_message(&mut store, &OpenAiChatMessage::new("user", "u"), &tokenizer)
                    .unwrap();
            let source: Rc<dyn GraphTraceSource> = Rc::new(VecGraphTraceSource::new([
                one_node_plan("fail", message, &store),
                one_node_plan("after", message, &store),
            ]));
            let materializer: Rc<dyn PromptMaterializer> = Rc::new(SegmentItemsMaterializer::new(
                Arc::new(store.freeze().unwrap()),
            ));
            let sink: Rc<dyn GraphSink<OpenAiChatMessage>> = Rc::new(SelectiveSink);
            let slots = Rc::new(SlotPool::new(1));
            let mut backend = crate::graph::execution::LocalGraphTraceExecutionBackend::new(
                clock.clone(),
                materializer,
                sink,
            );
            if fail_fast {
                backend = backend.with_node_failure(Rc::new(AbortTraceNodeFailurePolicy));
            }
            let mut workload = GraphWorkload::new(clock.clone(), source, Rc::new(backend))
                .with_admission(Rc::new(SlotPoolTraceAdmission::new(slots)));
            if fail_fast {
                workload = workload.with_run_failure(Rc::new(FailFastRunFailurePolicy::default()));
            }
            let result = Rc::new(RefCell::new(None));
            let result_slot = result.clone();
            let outcome = aiperf_core::clock::drive_sim(clock, move |_handle| async move {
                *result_slot.borrow_mut() = Some(workload.execute().await.unwrap());
            });
            assert!(!outcome.deadlocked);
            result.borrow_mut().take().unwrap()
        }

        let resilient = run(false);
        assert_eq!(resilient.admitted, 2);
        assert_eq!(resilient.completed, 2);
        assert_eq!(resilient.failed, 0);

        let fail_fast = run(true);
        assert_eq!(fail_fast.admitted, 1);
        assert_eq!(fail_fast.completed, 0);
        assert_eq!(fail_fast.failed, 1);
        assert_eq!(fail_fast.traces[0].trace_id, "fail");
    }

    #[test]
    fn interval_arrival_and_session_pool_share_simclock_policy_path() {
        let clock = Rc::new(SimClock::new());
        let generator: Rc<RefCell<Box<dyn IntervalGenerator>>> = Rc::new(RefCell::new(Box::new(
            crate::adaptive::intervals::Constant::new(10.0).unwrap(),
        )));
        let arrival = IntervalGraphArrival::new(generator.clone());
        let plan = GraphTraceProgram::static_graph(GraphTracePlan {
            graph: GraphRecord::default(),
            trace: TraceRecord {
                id: "t".into(),
                graph_ref: None,
                initial_state: BTreeMap::new(),
            },
            arrival_offset_ns: None,
        });
        let observed = Rc::new(RefCell::new(Vec::new()));
        let observed_slot = observed.clone();
        let drive_clock = clock.clone();
        let outcome = aiperf_core::clock::drive_sim(clock, move |_handle| async move {
            let start = drive_clock.now_ns();
            arrival
                .wait_for_arrival(drive_clock.clone(), start, 0, &plan)
                .await
                .unwrap();
            observed_slot.borrow_mut().push(drive_clock.now_ns());
            arrival
                .wait_for_arrival(drive_clock.clone(), start, 1, &plan)
                .await
                .unwrap();
            observed_slot.borrow_mut().push(drive_clock.now_ns());
            generator.borrow_mut().set_rate(20.0).unwrap();
            arrival
                .wait_for_arrival(drive_clock.clone(), start, 2, &plan)
                .await
                .unwrap();
            observed_slot.borrow_mut().push(drive_clock.now_ns());
        });
        assert!(!outcome.deadlocked);
        assert_eq!(*observed.borrow(), vec![0, 100_000_000, 150_000_000]);
    }

    #[test]
    fn scheduled_arrival_honors_exact_virtual_offset() {
        let clock = Rc::new(SimClock::new());
        let plan = GraphTraceProgram::static_graph(GraphTracePlan {
            graph: GraphRecord::default(),
            trace: TraceRecord {
                id: "scheduled".into(),
                graph_ref: None,
                initial_state: BTreeMap::new(),
            },
            arrival_offset_ns: Some(42_000),
        });
        let observed = Rc::new(Cell::new(-1));
        let observed_slot = observed.clone();
        let drive_clock = clock.clone();
        let outcome = aiperf_core::clock::drive_sim(clock, move |_handle| async move {
            ScheduledGraphArrival
                .wait_for_arrival(drive_clock.clone(), 0, 0, &plan)
                .await
                .unwrap();
            observed_slot.set(drive_clock.now_ns());
        });
        assert!(!outcome.deadlocked);
        assert_eq!(observed.get(), 42_000);
    }

    #[test]
    fn fail_fast_wakes_fan_in_waiting_on_a_never_scheduled_producer() {
        let clock = Rc::new(SimClock::new());
        let tokenizer = TiktokenTokenizer::builtin();
        let mut store = LayeredSegmentBuilder::new();
        let message =
            intern_message(&mut store, &OpenAiChatMessage::new("user", "u"), &tokenizer).unwrap();
        let mut graph = GraphRecord::default();
        let program = static_program(&mut graph, &store, message);
        for channel in ["a", "b", "gate"] {
            Arc::make_mut(&mut graph.state).insert(
                channel.into(),
                ChannelSpec {
                    channel_type: ChannelType::Messages,
                    reducer: ReducerName::AddMessages,
                    unused_output: false,
                },
            );
        }
        Arc::make_mut(&mut graph.nodes).insert(
            "fail".into(),
            ExecutableGraphNode::Llm(LlmNode {
                output: "a".into(),
                streaming: true,
                inputs: Vec::new(),
                min_start_delay_us: None,
                max_tokens: Some(1),
                program,
                request: None,
                recorded_assistant_response: None,
                current_turn_messages: None,
                metadata: BTreeMap::new(),
            }),
        );
        Arc::make_mut(&mut graph.nodes).insert(
            "never".into(),
            ExecutableGraphNode::Llm(LlmNode {
                output: "b".into(),
                streaming: true,
                inputs: Vec::new(),
                min_start_delay_us: None,
                max_tokens: Some(1),
                program,
                request: None,
                recorded_assistant_response: None,
                current_turn_messages: None,
                metadata: BTreeMap::new(),
            }),
        );
        Arc::make_mut(&mut graph.nodes).insert(
            "waiting".into(),
            ExecutableGraphNode::Llm(LlmNode {
                output: "gate".into(),
                streaming: true,
                inputs: vec![aiperf_core::model::graph::model::ChannelRequirement {
                    channel: "b".into(),
                    count: aiperf_core::model::graph::model::Count::N(1),
                }],
                min_start_delay_us: None,
                max_tokens: Some(1),
                program,
                request: None,
                recorded_assistant_response: None,
                current_turn_messages: None,
                metadata: BTreeMap::new(),
            }),
        );
        Arc::make_mut(&mut graph.nodes).insert(
            "first-token-waiting".into(),
            ExecutableGraphNode::Llm(LlmNode {
                output: "gate".into(),
                streaming: true,
                inputs: Vec::new(),
                min_start_delay_us: None,
                max_tokens: Some(1),
                program,
                request: None,
                recorded_assistant_response: None,
                current_turn_messages: None,
                metadata: BTreeMap::new(),
            }),
        );
        graph.edges.extend([
            StaticEdge {
                source: aiperf_core::model::graph::model::START_NODE_ID.into(),
                target: "fail".into(),
                delay_after_predecessor_us: None,
                min_start_delay_us: None,
                delay_after_predecessor_start_us: None,
                delay_after_predecessor_first_token_us: None,
            },
            StaticEdge {
                source: aiperf_core::model::graph::model::START_NODE_ID.into(),
                target: "waiting".into(),
                delay_after_predecessor_us: None,
                min_start_delay_us: None,
                delay_after_predecessor_start_us: None,
                delay_after_predecessor_first_token_us: None,
            },
            StaticEdge {
                source: "fail".into(),
                target: "never".into(),
                delay_after_predecessor_us: None,
                min_start_delay_us: None,
                delay_after_predecessor_start_us: None,
                delay_after_predecessor_first_token_us: None,
            },
            StaticEdge {
                source: "never".into(),
                target: "first-token-waiting".into(),
                delay_after_predecessor_us: None,
                min_start_delay_us: None,
                delay_after_predecessor_start_us: None,
                delay_after_predecessor_first_token_us: Some(1.0),
            },
            StaticEdge {
                source: aiperf_core::model::graph::model::START_NODE_ID.into(),
                target: "first-token-waiting".into(),
                delay_after_predecessor_us: None,
                min_start_delay_us: None,
                delay_after_predecessor_start_us: None,
                delay_after_predecessor_first_token_us: None,
            },
        ]);
        let source: Rc<dyn GraphTraceSource> =
            Rc::new(VecGraphTraceSource::new([GraphTraceProgram::static_graph(
                GraphTracePlan {
                    graph,
                    trace: TraceRecord {
                        id: "stranded".into(),
                        graph_ref: None,
                        initial_state: BTreeMap::new(),
                    },
                    arrival_offset_ns: None,
                },
            )]));
        let materializer: Rc<dyn PromptMaterializer> = Rc::new(SegmentItemsMaterializer::new(
            Arc::new(store.freeze().unwrap()),
        ));
        let backend = crate::graph::execution::LocalGraphTraceExecutionBackend::new(
            clock.clone(),
            materializer,
            Rc::new(SelectiveSink),
        )
        .with_node_failure(Rc::new(AbortTraceNodeFailurePolicy));
        let workload = GraphWorkload::new(clock.clone(), source, Rc::new(backend))
            .with_run_failure(Rc::new(FailFastRunFailurePolicy::default()));
        let report = Rc::new(RefCell::new(None));
        let report_slot = report.clone();
        let outcome = aiperf_core::clock::drive_sim(clock, move |_handle| async move {
            *report_slot.borrow_mut() = Some(workload.execute().await.unwrap());
        });

        assert!(!outcome.deadlocked);
        let report = report.borrow_mut().take().unwrap();
        assert_eq!(report.failed, 1);
        assert_eq!(report.admitted, 1);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn join_trace_tasks_waits_for_every_handle_and_returns_first_non_cancel_error() {
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                struct NoopPlacement;

                #[async_trait(?Send)]
                impl TracePlacement for NoopPlacement {
                    async fn execute_trace(
                        &self,
                        _program: GraphTraceProgram,
                        cancellation: Option<crate::graph::execution::TraceCancellation>,
                    ) -> Result<TraceCompletion, TraceError> {
                        assert!(
                            cancellation.is_none(),
                            "test backend does not support trace-local cancellation"
                        );
                        Ok(TraceCompletion::Exhausted)
                    }
                    async fn finish_trace_reports(
                        &self,
                        _trace_id: &str,
                        execution: Result<TraceCompletion, TraceError>,
                    ) -> crate::graph::execution::TraceFinalization {
                        crate::graph::execution::TraceFinalization::reportless(execution)
                    }
                }

                let workload = GraphWorkload::new(
                    Rc::new(SimClock::new()),
                    Rc::new(VecGraphTraceSource::new(Vec::<GraphTraceProgram>::new())),
                    Rc::new(NoopPlacement),
                );
                let joined = Rc::new(Cell::new(0_u64));

                workload.trace_tasks.borrow_mut().insert(
                    7,
                    OwnedGraphTraceTask {
                        trace_id: "first".into(),
                        task: tokio::task::spawn_local(async {
                            panic!("first failure");
                        }),
                    },
                );

                let joined_slot = joined.clone();
                workload.trace_tasks.borrow_mut().insert(
                    9,
                    OwnedGraphTraceTask {
                        trace_id: "second".into(),
                        task: tokio::task::spawn_local(async move {
                            tokio::task::yield_now().await;
                            joined_slot.set(joined_slot.get() + 1);
                            panic!("second failure");
                        }),
                    },
                );

                let error = workload
                    .join_trace_tasks()
                    .await
                    .expect_err("first non-cancel join error should be returned");
                assert!(
                    error
                        .to_string()
                        .contains("graph trace task 7 ended unexpectedly"),
                    "{error}"
                );
                assert_eq!(joined.get(), 1, "later handles must still be joined");
            })
            .await;
    }

    /// Two two-turn roots, `a` (offsets 0 s / 4 s) and `b` (1 s / 3 s), run
    /// through one admission slot under `recorded_schedule`, so `b` is admitted
    /// only when `a` drains at t=4 s. Returns each node's dispatch instant.
    fn backpressured_fixed_schedule_dispatches(
        recorded_schedule: RecordedSchedule,
        absolute_start_offsets: bool,
    ) -> BTreeMap<String, i64> {
        struct DispatchClockSink {
            clock: Rc<dyn Clock>,
            seen: Rc<RefCell<BTreeMap<String, i64>>>,
        }

        #[async_trait(?Send)]
        impl GraphSink<OpenAiChatMessage> for DispatchClockSink {
            async fn dispatch(
                &self,
                node_id: &str,
                _: crate::graph::materialize::GraphPrompt,
                _: Option<usize>,
                on_first_token: &dyn Fn(),
            ) -> anyhow::Result<GraphReply<OpenAiChatMessage>> {
                on_first_token();
                self.seen
                    .borrow_mut()
                    .insert(node_id.to_owned(), self.clock.now_ns());
                Ok(GraphReply::from_text("ok".to_owned()))
            }
        }

        let clock = Rc::new(SimClock::new());
        let tokenizer = TiktokenTokenizer::builtin();
        let mut store = LayeredSegmentBuilder::new();
        let message =
            intern_message(&mut store, &OpenAiChatMessage::new("user", "u"), &tokenizer).unwrap();
        let plan = |root: &str, first_offset_us: u64, second_offset_us: u64| {
            let mut graph = GraphRecord::default();
            let program = static_program(&mut graph, &store, message);
            let first = format!("{root}-first");
            let second = format!("{root}-second");
            // The second turn reads the first turn's output channel, not its
            // node id: the channel store knows only declared channels.
            for (node_id, input, offset) in [
                (first.clone(), None, first_offset_us),
                (
                    second.clone(),
                    Some(format!("{first}-out")),
                    second_offset_us,
                ),
            ] {
                let output = format!("{node_id}-out");
                Arc::make_mut(&mut graph.state).insert(
                    output.clone(),
                    ChannelSpec {
                        channel_type: ChannelType::Messages,
                        reducer: ReducerName::AddMessages,
                        unused_output: false,
                    },
                );
                let mut node = chained_llm_node(&output, input.as_deref(), program);
                node.as_llm_mut().unwrap().metadata.insert(
                    ARRIVAL_OFFSET_US_METADATA.to_owned(),
                    serde_json::Value::from(offset),
                );
                Arc::make_mut(&mut graph.nodes).insert(node_id, node);
            }
            graph.edges.extend([
                StaticEdge {
                    source: aiperf_core::model::graph::model::START_NODE_ID.into(),
                    target: first,
                    delay_after_predecessor_us: None,
                    min_start_delay_us: None,
                    delay_after_predecessor_start_us: None,
                    delay_after_predecessor_first_token_us: None,
                },
                StaticEdge {
                    source: format!("{root}-first"),
                    target: second,
                    delay_after_predecessor_us: None,
                    min_start_delay_us: None,
                    delay_after_predecessor_start_us: None,
                    delay_after_predecessor_first_token_us: None,
                },
            ]);
            GraphTraceProgram::static_graph(GraphTracePlan {
                graph,
                trace: TraceRecord {
                    id: root.into(),
                    graph_ref: None,
                    initial_state: BTreeMap::new(),
                },
                arrival_offset_ns: None,
            })
        };
        let source: Rc<dyn GraphTraceSource> = Rc::new(VecGraphTraceSource::new([
            plan("a", 0, 4_000_000),
            plan("b", 1_000_000, 3_000_000),
        ]));
        let materializer: Rc<dyn PromptMaterializer> = Rc::new(SegmentItemsMaterializer::new(
            Arc::new(store.freeze().unwrap()),
        ));
        let seen = Rc::new(RefCell::new(BTreeMap::new()));
        let sink: Rc<dyn GraphSink<OpenAiChatMessage>> = Rc::new(DispatchClockSink {
            clock: clock.clone(),
            seen: seen.clone(),
        });
        let backend = crate::graph::execution::LocalGraphTraceExecutionBackend::new(
            clock.clone(),
            materializer,
            sink,
        )
        .with_force_full(true)
        .with_executor_flags(crate::graph::executor::ExecutorFlags {
            absolute_start_offsets,
            recorded_schedule,
            ..Default::default()
        });
        let workload = GraphWorkload::new(clock.clone(), source, Rc::new(backend))
            .with_recorded_schedule(recorded_schedule)
            .with_admission(Rc::new(SlotPoolTraceAdmission::new(Rc::new(
                SlotPool::new(1),
            ))));
        let report = Rc::new(RefCell::new(None));
        let report_slot = report.clone();
        let outcome = aiperf_core::clock::drive_sim(clock, move |_handle| async move {
            *report_slot.borrow_mut() = Some(workload.execute().await.unwrap());
        });

        assert!(!outcome.deadlocked);
        let report = report.borrow_mut().take().unwrap();
        assert_eq!(report.completed, 2, "{report:#?}");
        seen.take()
    }

    /// A timestamped `dag_jsonl` fixed schedule (phase-relative offsets) keeps
    /// the phase timeline even when admission delays a root.
    #[test]
    fn fixed_schedule_roots_keep_phase_origin_when_admission_is_backpressured() {
        let seen = backpressured_fixed_schedule_dispatches(RecordedSchedule::PhaseOrigin, false);
        assert_eq!(seen["a-first"], 0);
        assert_eq!(seen["a-second"], 4_000_000_000);
        // Root B is admitted only when A drains at t=4s. Both of its recorded
        // targets are overdue then; neither may be shifted by that admission wait.
        assert_eq!(seen["b-first"], 4_000_000_000);
        assert_eq!(seen["b-second"], 4_000_000_000);
    }

    /// `weka_trace`/`tracelab` offsets are relative to each trace's own origin:
    /// a late-admitted root shifts its whole timeline from its executor's
    /// anchor instead of firing its turns as overdue against the phase start.
    #[test]
    fn trace_origin_fixed_schedule_shifts_a_late_root_from_its_own_anchor() {
        let seen = backpressured_fixed_schedule_dispatches(RecordedSchedule::TraceOrigin, true);
        assert_eq!(seen["a-first"], 0);
        assert_eq!(seen["a-second"], 4_000_000_000);
        // Root B starts at t=4s: its executor anchors there, so its recorded
        // 1s and 3s offsets land at 5s and 7s, not at 4s.
        assert_eq!(seen["b-first"], 5_000_000_000);
        assert_eq!(seen["b-second"], 7_000_000_000);
    }

    #[test]
    fn phase_origin_pre_session_and_spawn_join_dispatch_instants() {
        struct DispatchClockSink {
            clock: Rc<dyn Clock>,
            seen: Rc<RefCell<BTreeMap<String, i64>>>,
            labels: BTreeMap<String, String>,
        }

        #[async_trait(?Send)]
        impl GraphSink<OpenAiChatMessage> for DispatchClockSink {
            async fn dispatch(
                &self,
                node_id: &str,
                _: crate::graph::materialize::GraphPrompt,
                _: Option<usize>,
                on_first_token: &dyn Fn(),
            ) -> anyhow::Result<GraphReply<OpenAiChatMessage>> {
                on_first_token();
                let label = self
                    .labels
                    .get(node_id)
                    .cloned()
                    .unwrap_or_else(|| node_id.to_owned());
                self.seen.borrow_mut().insert(label, self.clock.now_ns());
                Ok(GraphReply::from_text("ok".to_owned()))
            }
        }

        let clock = Rc::new(SimClock::new());
        let records = serde_json::json!([
            {
                "session_id":"root",
                "pre_session_spawns":["pre"],
                "turns":[
                    {"messages":[{"role":"user","content":"q"}],
                     "forks":[{"child":"fork","background":true}],
                     "spawns":[{"children":["spawn"],"join_at":1}],
                     "timestamp":0},
                    {"messages":[{"role":"user","content":"joined"}],"timestamp":3000}
                ]
            },
            {"session_id":"fork","turns":[{"messages":[{"role":"user","content":"f"}],"timestamp":1000}]},
            {"session_id":"spawn","turns":[{"messages":[{"role":"user","content":"s"}],"timestamp":2000}]},
            {"session_id":"pre","turns":[{"messages":[{"role":"user","content":"p"}],"timestamp":500}]}
        ]);
        let input = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("outer runtime for async DAG lowering")
            .block_on(aiperf_workloads::graph::input::compile_dag_jsonl_input(
                aiperf_workloads::dataset::graph_input_config::GraphInputConfig {
                    load: aiperf_workloads::dataset::LoadConfig::new(
                        aiperf_workloads::dataset::DatasetSource::Inline(records),
                    ),
                    root_limit: None,
                },
                &TiktokenTokenizer::builtin(),
            ))
            .expect("compile branch fixture");
        let expected_completed = input.programs.len() as u64;
        let input =
            aiperf_workloads::input::graph_input::recorded_schedule::anchor_dag_fixed_schedule(
                &input, true,
            )
            .expect("anchor the branch fixture");
        let labels = input
            .programs
            .iter()
            .flat_map(|program| program.profiling.graph.nodes.iter())
            .filter_map(|(node_id, node)| {
                let node = node.as_llm()?;
                let conversation = node.metadata.get("conversation_id")?.as_str()?;
                let turn = node.metadata.get("turn_index")?.as_u64()?;
                Some((node_id.clone(), format!("{conversation}:{turn}")))
            })
            .collect::<BTreeMap<_, _>>();
        let materializer: Rc<dyn PromptMaterializer> = Rc::new(
            crate::graph::materialize::SegmentItemsMaterializer::new(input.segments.clone()),
        );
        let source: Rc<dyn GraphTraceSource> =
            Rc::new(VecGraphTraceSource::new(input.programs.clone()));
        let seen = Rc::new(RefCell::new(BTreeMap::new()));
        let sink: Rc<dyn GraphSink<OpenAiChatMessage>> = Rc::new(DispatchClockSink {
            clock: clock.clone(),
            seen: seen.clone(),
            labels,
        });
        let backend = crate::graph::execution::LocalGraphTraceExecutionBackend::new(
            clock.clone(),
            materializer,
            sink,
        )
        .with_force_full(true)
        .with_executor_flags(crate::graph::executor::ExecutorFlags {
            absolute_start_offsets: false,
            recorded_schedule: RecordedSchedule::PhaseOrigin,
            ..Default::default()
        });
        let workload = GraphWorkload::new(clock.clone(), source, Rc::new(backend))
            .with_recorded_schedule(RecordedSchedule::PhaseOrigin);
        let report = Rc::new(RefCell::new(None));
        let report_slot = report.clone();
        let outcome = aiperf_core::clock::drive_sim(clock, move |_handle| async move {
            *report_slot.borrow_mut() = Some(workload.execute().await.unwrap());
        });

        assert!(!outcome.deadlocked);
        assert_eq!(
            report.borrow_mut().take().unwrap().completed,
            expected_completed,
            "every branch root completes"
        );
        let seen = seen.borrow();
        assert_eq!(seen["root:0"], 0, "root first turn");
        assert_eq!(seen["pre:0"], 500_000_000, "pre-session entry");
        assert_eq!(seen["fork:0"], 1_000_000_000, "fork branch");
        assert_eq!(seen["spawn:0"], 2_000_000_000, "spawn branch");
        assert_eq!(seen["root:1"], 3_000_000_000, "join after both branches");
    }

    #[test]
    fn recorded_start_origin_rejects_clock_overflow_by_node_name() {
        let (store, handle) = sample_handle();
        let mut plan = one_node_plan("overflow", handle, &store);
        Arc::make_mut(&mut plan.profiling.graph.nodes)
            .get_mut("overflow")
            .unwrap()
            .as_llm_mut()
            .unwrap()
            .metadata
            .insert(
                ARRIVAL_OFFSET_US_METADATA.to_owned(),
                serde_json::Value::from(10_000_000_000_000_000.0),
            );
        let error = bind_recorded_start_origin(&mut plan, 0, RecordedSchedule::PhaseOrigin)
            .unwrap_err()
            .to_string();
        assert_eq!(
            error,
            "recorded start for graph node \"overflow\" cannot be placed on the phase clock: \
             the value is outside the graph clock's signed 64-bit nanosecond range"
        );
    }

    #[test]
    fn only_phase_origin_schedules_copy_or_project_recorded_floors() {
        let (store, handle) = sample_handle();
        let mut plan = one_node_plan("ordinary", handle, &store);
        Arc::make_mut(&mut plan.profiling.graph.nodes)
            .get_mut("ordinary")
            .unwrap()
            .as_llm_mut()
            .unwrap()
            .metadata
            .insert(
                ARRIVAL_OFFSET_US_METADATA.to_owned(),
                serde_json::Value::from(0),
            );
        let nodes = plan.profiling.graph.nodes.clone();
        // Neither an ordinary phase nor a trace-origin (weka_trace/tracelab)
        // fixed schedule copies the node map or projects a floor.
        for recorded_schedule in [RecordedSchedule::Off, RecordedSchedule::TraceOrigin] {
            bind_recorded_start_origin(&mut plan, 0, recorded_schedule).unwrap();
            assert!(Arc::ptr_eq(&nodes, &plan.profiling.graph.nodes));
        }
        assert!(
            !plan.profiling.graph.nodes["ordinary"]
                .as_llm()
                .unwrap()
                .metadata
                .contains_key(RECORDED_START_WALL_US_METADATA)
        );
    }
}
