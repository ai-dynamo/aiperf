// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Executing **controller-issued** credits on a graph/DAG worker group.
//!
//! The graph analogue of [`crate::scheduling::credit_work`]'s
//! `ControllerCreditWorkload` (available with the `distributed` feature).
//! A scheduled worker group drives credits through
//! [`ScheduledRuntime`](crate::scheduling::scheduled::ScheduledRuntime); a graph worker
//! group has no `ScheduledRuntime` at all — it runs
//! [`GraphWorkload`](crate::graph::workload::GraphWorkload), whose only
//! "what next, and when" seam is [`GraphTraceSource`]. So controller-owned
//! routing plugs in *there*, and everything below the seam (lowering,
//! placement, DAG execution, record capture, artifacts) is reused unchanged.
//!
//! # One credit is one whole trace
//!
//! Whole-trace placement is what graph execution already does everywhere else:
//! locally through `CyclingGraphTraceSource` and in the autonomous distributed
//! path through `PartitionedGraphTraceSource`, a trace's entire lowered DAG
//! runs on one worker group atomically. A controller-issued graph credit is
//! therefore structurally a *single-turn* credit (`turn_index: 0`,
//! `is_final_turn: true`, no forks, no parked continuation), and the
//! controller's issuer builds exactly that from
//! `CorpusConversationCursor::uniform(templates, 1)`.
//!
//! # Logical identity is phase-local; transport dispatch is run-global
//!
//! Without a live handoff source, template selection, fresh trace names and
//! report session numbers use the issuer's `phase_credit_index`, assigned before
//! placement. It is global across groups within the phase, not a local arrival/
//! response count. Prior excluded warmup consumption cannot shift it. All sampling
//! modes use `PermutationDraw::index(phase_credit_index, templates.len())`, never
//! the cursor's `conversation_index` (which does not describe shuffled/random picks).
//!
//! A numeric/duration resumed source is an explicit exception: its continued/
//! fallback/recycle work and fresh names follow credit-arrival admission order,
//! then receive the arriving issuer's report session number. The exact credit is
//! retained for settlement, but full session-number/trace-origin tuples are not
//! arrival-order invariant. A full-pass resume instead uses the controller's
//! run-global phase draw base plus `phase_credit_index`, rotated within the current
//! epoch; every worker group therefore maps the same credit to the same authored root.
//!
//! `dispatch_ordinal` remains the run-global transport/credit ledger coordinate.
//! It is neither reset nor used as a logical graph identity. Phase-qualified
//! trace names keep fresh requests distinct across phases and group placement.
//!
//! # Settlement
//!
//! A trace's task releases execution/admission resources, then registers its
//! original terminal result through [`GraphTraceCompletionReporter`] before
//! ordinary reporting/evidence drains. [`GraphCreditLedger`] retains that credit
//! until the run's one report future submits it. The source polls this driver alongside
//! commands and timers, including through [`GraphTraceSource::finish`] after
//! root admission stops. Normal full report windows therefore retain compact
//! obligations without blocking named cancellation or creating report tasks.

use std::cell::Cell;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::{Rc, Weak};

use async_trait::async_trait;

/// Phase-start, node-target, and no-credit warmup lifecycle coordination.
pub mod directive;
/// A worker group's half of the controller-driven graph loop.
pub mod graph_loop;

use crate::graph::errors::TraceError;
use crate::graph::execution::TracePlacement;
use crate::graph::tstar::PermutationDraw;
use crate::routing::events::CreditReturnKind;
use crate::routing::ids::CreditId;
use aiperf_core::model::graph::model::GraphTraceProgram;
use {
    crate::graph::workload::GraphTraceCompletionReporter,
    crate::graph::workload::GraphTraceRunResult, crate::graph::workload::GraphTraceSource,
    crate::graph::workload::GraphWorkloadError,
};

use crate::adaptive::SharedWindowSampler;
use aiperf_core::clock::Clock;

use {
    crate::scheduling::credit_work::AdaptiveWindowFeed,
    crate::scheduling::credit_work::ControllerWorkCommand,
    crate::scheduling::credit_work::CreditWorkSource,
    crate::scheduling::credit_work::WorkerCreditEvent,
    crate::scheduling::credit_work::adaptive_window_feed,
};

struct GraphNodeTarget {
    // Phase execution owns placement lifetime; retained lane clones must not
    // prevent worker teardown and terminal output handoffs on any run exit.
    placement: Weak<dyn TracePlacement>,
    applied: Cell<Option<(u64, u32)>>,
    maximum: Option<u32>,
}

impl GraphNodeTarget {
    fn apply(&self, generation: u64, limit: u32) -> anyhow::Result<(u64, u32)> {
        anyhow::ensure!(limit > 0, "graph node prefill target must be positive");
        anyhow::ensure!(
            self.maximum.is_some_and(|maximum| limit <= maximum),
            "graph node prefill target exceeds this worker group's authored control bound"
        );
        let placement = self
            .placement
            .upgrade()
            .ok_or_else(|| anyhow::anyhow!("graph node actuator placement is no longer active"))?;
        if let Some((previous, actual)) = self.applied.get() {
            if generation < previous {
                return Ok((previous, actual));
            }
            if generation == previous {
                anyhow::ensure!(
                    limit == actual,
                    "graph node target revision changed its limit"
                );
                return Ok((previous, actual));
            }
        }
        placement
            .set_prefill_limit(limit as usize)
            .map_err(|error| anyhow::anyhow!("applying graph node prefill target: {error}"))?;
        self.applied.set(Some((generation, limit)));
        Ok((generation, limit))
    }
}

struct GraphAdaptiveFeed {
    clock: Rc<dyn Clock>,
    feed: AdaptiveWindowFeed,
}

/// Upper bound on the logical `phase_credit_index` used to index a draw.
///
/// This index arrives over the controller→worker-group wire and feeds directly
/// into [`PermutationDraw::index`], whose `Shuffle`/`Random` variants
/// do `O(phase_credit_index)` work and allocation to materialize every draw
/// position up to it (`ShuffleEpochs::pass`, `RandomStream::value`). A
/// well-behaved controller's own counter only ever advances by one per credit
/// it issues, so no real run approaches this value; a corrupted or hostile
/// frame naming an enormous ordinal is refused instead of accepted as a
/// resource-exhaustion request. `Sequential`'s `x % total` is O(1) and would
/// never need this, but the bound is checked before dispatch on any mode.
const MAX_GRAPH_PHASE_CREDIT_INDEX: u64 = 10_000_000;

/// Cancellation authority retained until original execution settles. Report
/// identity and artifact census remain owned by placement and phase progress.
#[derive(Debug)]
struct PlacedGraphCredit {
    cancellation: crate::graph::execution::TraceCancellation,
}

/// Live trace bindings and compact terminal obligations retained until submission.
#[derive(Default)]
pub struct GraphCreditLedger {
    traces: RefCell<HashMap<String, CreditId>>,
    signals: RefCell<crate::scheduling::credit_work::signals::CreditSignals<PlacedGraphCredit>>,
    changed: tokio::sync::Notify,
}

impl GraphCreditLedger {
    /// Create the exact trace authority before placement can await its queue.
    fn bind(&self, trace_id: String, credit: CreditId) -> Result<(), GraphWorkloadError> {
        if self.traces.borrow().contains_key(&trace_id) {
            return Err(GraphWorkloadError(
                "graph source reused a live trace identity".into(),
            ));
        }
        self.signals
            .borrow_mut()
            .insert(
                credit,
                PlacedGraphCredit {
                    cancellation: crate::graph::execution::TraceCancellation::default(),
                },
            )
            .map_err(|error| GraphWorkloadError(error.to_string()))?;
        self.traces.borrow_mut().insert(trace_id, credit);
        Ok(())
    }

    fn cancellation(&self, trace_id: &str) -> Option<crate::graph::execution::TraceCancellation> {
        let credit = *self.traces.borrow().get(trace_id)?;
        self.signals
            .borrow()
            .get(&credit)
            .map(|entry| entry.cancellation.clone())
    }

    fn cancel(&self, credits: &[CreditId]) {
        let signals = self.signals.borrow();
        // An empty list means "cancel everything"; otherwise index the named
        // credits once so the scan stays linear in the active set instead of
        // quadratic in (active credits × cancelled ids).
        let named: Option<HashSet<CreditId>> =
            (!credits.is_empty()).then(|| credits.iter().copied().collect());
        for credit in signals.active_keys() {
            if named.as_ref().is_none_or(|named| named.contains(credit))
                && let Some(entry) = signals.get(credit)
            {
                entry.cancellation.cancel();
            }
        }
    }

    /// Release trace-owned state before network submission; retain only its credit result.
    fn terminal(&self, trace_id: &str, kind: CreditReturnKind) -> Option<CreditId> {
        let credit = self.traces.borrow_mut().remove(trace_id)?;
        self.signals.borrow_mut().terminal(credit, kind);
        self.changed.notify_one();
        Some(credit)
    }

    /// Credits executing or retained until their exact terminal report submits.
    #[must_use]
    pub fn outstanding(&self) -> usize {
        self.signals.borrow().len()
    }
}

#[derive(Clone, Copy)]
enum GraphReport {
    Credit(crate::scheduling::credit_work::signals::SignalKey),
    Control,
    Adaptive,
    Ready,
    Fence(u32),
}

#[derive(Default)]
struct GraphReports {
    driver: crate::scheduling::credit_work::signals::ReportDriver<GraphReport>,
    controls: std::collections::VecDeque<WorkerCreditEvent>,
    adaptive: Option<crate::scheduling::credit_work::signals::AdaptiveReportCursor>,
    ready: Option<u32>,
    announced: Option<u32>,
    // A fence owns one accepted lifecycle operation. Its final sample cursor
    // must drain before the authenticated application acknowledgement submits.
    flush: Option<(u32, bool)>,
    finalized: Option<u32>,
    next_class: u8,
}

impl GraphReports {
    fn is_empty(&self) -> bool {
        !self.driver.is_pending()
            && self.controls.is_empty()
            && self.adaptive.is_none()
            && self.ready.is_none()
            && self.flush.is_none()
    }
}

/// Worker-group graph control and its single run-scoped report driver.
///
/// Each phase has its own [`ControllerGraphTraceSource`], records and clocks.
/// The admitted lane and any pending submission survive those phase boundaries.
#[derive(Clone)]
pub struct ControllerGraphLane {
    lane: Rc<dyn CreditWorkSource>,
    ledger: Rc<GraphCreditLedger>,
    reports: Rc<RefCell<GraphReports>>,
    /// One prefetched next-phase command, still charged to command ownership.
    deferred: Rc<RefCell<Option<ControllerWorkCommand>>>,
    adaptive: Rc<RefCell<HashMap<u32, Rc<GraphAdaptiveFeed>>>>,
    connected: Rc<Cell<bool>>,
    node_targets: Rc<RefCell<HashMap<u32, Rc<GraphNodeTarget>>>>,
    phase_clocks: Rc<RefCell<HashMap<u32, Rc<dyn Clock>>>>,
}

impl ControllerGraphLane {
    /// Bind the graph phase runtime to an already-connected credit lane.
    #[must_use]
    pub fn new(lane: Rc<dyn CreditWorkSource>) -> Self {
        Self {
            lane,
            ledger: Rc::new(GraphCreditLedger::default()),
            reports: Rc::new(RefCell::new(GraphReports::default())),
            deferred: Rc::new(RefCell::new(None)),
            adaptive: Rc::new(RefCell::new(HashMap::new())),
            connected: Rc::new(Cell::new(false)),
            node_targets: Rc::new(RefCell::new(HashMap::new())),
            phase_clocks: Rc::new(RefCell::new(HashMap::new())),
        }
    }

    async fn recv(&self) -> anyhow::Result<Option<ControllerWorkCommand>> {
        let deferred = self.deferred.borrow_mut().take();
        match deferred {
            Some(command) => Ok(Some(command)),
            None => self.lane.recv().await,
        }
    }

    fn queue_report(&self, event: WorkerCreditEvent) {
        let mut reports = self.reports.borrow_mut();
        match event {
            WorkerCreditEvent::GraphPhaseReady { phase } if reports.announced != Some(phase) => {
                reports.announced = Some(phase);
                reports.ready = None;
                reports
                    .controls
                    .push_back(WorkerCreditEvent::GraphPhaseReady { phase });
            }
            WorkerCreditEvent::GraphPhaseReady { phase } => reports.ready = Some(phase),
            event => reports.controls.push_back(event),
        }
        self.ledger.changed.notify_one();
    }

    fn retain_window(&self, phase: u32) {
        let mut reports = self.reports.borrow_mut();
        if reports.adaptive.is_none()
            && reports.finalized != Some(phase)
            && let Some(feed) = self.adaptive.borrow().get(&phase)
        {
            reports.adaptive = Some(
                crate::scheduling::credit_work::signals::AdaptiveReportCursor::new(
                    phase,
                    feed.feed.take(feed.clock.now_ns()),
                ),
            );
        }
    }

    fn prepare_report(&self) -> anyhow::Result<()> {
        let mut reports = self.reports.borrow_mut();
        if reports.driver.is_pending() {
            return Ok(());
        }
        if let Some((phase, false)) = reports.flush
            && self.ledger.outstanding() == 0
            && reports.controls.is_empty()
            && reports.adaptive.is_none()
        {
            if let Some(feed) = self.adaptive.borrow().get(&phase) {
                reports.adaptive = Some(
                    crate::scheduling::credit_work::signals::AdaptiveReportCursor::new(
                        phase,
                        feed.feed.take(feed.clock.now_ns()),
                    ),
                );
            }
            reports.flush = Some((phase, true));
        }
        for offset in 0..5 {
            let class = (reports.next_class + offset) % 5;
            let next = match class {
                0 => reports
                    .controls
                    .pop_front()
                    .map(|event| (GraphReport::Control, event)),
                1 => self
                    .ledger
                    .signals
                    .borrow()
                    .next()
                    .map(|(key, event)| (GraphReport::Credit(key), event)),
                2 => {
                    let next = reports.adaptive.as_mut().and_then(
                        crate::scheduling::credit_work::signals::AdaptiveReportCursor::next,
                    );
                    if next.is_none() {
                        reports.adaptive = None;
                    }
                    next.map(|event| (GraphReport::Adaptive, event))
                }
                3 => reports.ready.take().map(|phase| {
                    (
                        GraphReport::Ready,
                        WorkerCreditEvent::GraphPhaseReady { phase },
                    )
                }),
                4 if reports.adaptive.is_none()
                    && reports.controls.is_empty()
                    && self.ledger.outstanding() == 0 =>
                {
                    reports.flush.and_then(|(phase, sampled)| {
                        sampled.then_some((
                            GraphReport::Fence(phase),
                            WorkerCreditEvent::GraphWindowFlushed { phase },
                        ))
                    })
                }
                _ => None,
            };
            if let Some((key, event)) = next {
                reports.next_class = (class + 1) % 5;
                reports.driver.start(key, self.lane.clone(), event)?;
                break;
            }
        }
        Ok(())
    }

    fn poll_report(&self, cx: &mut std::task::Context<'_>) -> std::task::Poll<anyhow::Result<()>> {
        if let Err(error) = self.prepare_report() {
            return std::task::Poll::Ready(Err(error));
        }
        let result = self.reports.borrow_mut().driver.poll(cx);
        match result {
            std::task::Poll::Pending => std::task::Poll::Pending,
            std::task::Poll::Ready((key, result)) => {
                if let Err(error) = result {
                    return std::task::Poll::Ready(Err(error));
                }
                match key {
                    GraphReport::Credit(key) => {
                        if let Err(error) = self.ledger.signals.borrow_mut().submitted(key) {
                            return std::task::Poll::Ready(Err(error));
                        }
                    }
                    GraphReport::Fence(phase) => {
                        let mut reports = self.reports.borrow_mut();
                        reports.flush = None;
                        reports.finalized = Some(phase);
                    }
                    _ => {}
                }
                std::task::Poll::Ready(Ok(()))
            }
        }
    }

    async fn service_report(&self) -> anyhow::Result<()> {
        std::future::poll_fn(|cx| self.poll_report(cx)).await
    }

    async fn drain_reports(&self) -> anyhow::Result<()> {
        loop {
            self.prepare_report()?;
            if self.reports.borrow().is_empty() {
                return Ok(());
            }
            self.service_report().await?;
        }
    }

    /// Observe the owned original execution terminal independently of any
    /// abortable workload waiter. Late records never release another credit.
    pub fn observe_execution(&self, event: &crate::graph::events::GraphExecutionEvent) {
        if let crate::graph::events::GraphExecutionEvent::TraceFinished {
            trace_id, result, ..
        } = event
        {
            self.ledger
                .terminal(trace_id, graph_credit_return_kind(result));
        }
    }

    /// Submit retained execution returns after failure cleanup has joined the
    /// native trace owners and drained their ordered events. No report counts
    /// or remote phase acknowledgement are prerequisites for these returns.
    pub async fn finish_execution_returns(&self) -> anyhow::Result<()> {
        self.drain_reports().await
    }

    /// Bind the phase's node-slot actuator to its controller lane.
    /// The executing phase owns placement lifetime; this binding is non-owning.
    pub fn bind_node_target(
        &self,
        phase: u32,
        placement: Rc<dyn TracePlacement>,
        maximum: Option<u32>,
    ) {
        self.node_targets.borrow_mut().insert(
            phase,
            Rc::new(GraphNodeTarget {
                placement: Rc::downgrade(&placement),
                applied: Cell::new(None),
                maximum,
            }),
        );
    }

    /// Build a lifecycle control gate. Setup completes before the phase clock starts.
    pub fn phase_control(
        &self,
        phase: u32,
        clock: Rc<dyn Clock>,
        warmup_directive: bool,
    ) -> Rc<directive::GraphPhaseControl> {
        self.phase_clocks.borrow_mut().insert(phase, clock.clone());
        Rc::new(directive::GraphPhaseControl::new(
            self.clone(),
            phase,
            clock,
            warmup_directive,
        ))
    }

    fn announce_phase(&self, phase: u32, dispatchable: bool) {
        if phase == 0 && !self.connected.replace(true) {
            self.queue_report(WorkerCreditEvent::Connected {
                worker_slots: self.lane.worker_slots(),
            });
        }
        self.queue_report(WorkerCreditEvent::Dispatchable(dispatchable));
        self.queue_report(WorkerCreditEvent::GraphPhaseReady { phase });
    }

    fn apply_node_target(&self, phase: u32, generation: u64, limit: u32) -> anyhow::Result<()> {
        let target = self
            .node_targets
            .borrow()
            .get(&phase)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("graph phase {phase} has no node actuator"))?;
        let (generation, limit) = target.apply(generation, limit)?;
        self.queue_report(WorkerCreditEvent::GraphPrefillApplied {
            phase,
            generation,
            limit,
        });
        Ok(())
    }

    /// Bind a phase's worker-local measurement sampler to the controller lane.
    /// The controller, not this worker group, owns adaptive assessment and actuation.
    pub fn adaptive_sampler(
        &self,
        phase: u32,
        clock: Rc<dyn Clock>,
        period_ns: i64,
    ) -> anyhow::Result<SharedWindowSampler> {
        let (sampler, feed) = adaptive_window_feed(clock.now_ns(), period_ns)?;
        self.adaptive
            .borrow_mut()
            .insert(phase, Rc::new(GraphAdaptiveFeed { clock, feed }));
        Ok(sampler)
    }

    /// Build the phase at `phase_index`'s trace source over `templates`.
    ///
    /// `templates` is the phase's own lowered root list, in the same order the
    /// autonomous sources see it, and `draw` its resolved sampling strategy.
    pub fn trace_source(
        &self,
        templates: Vec<GraphTraceProgram>,
        draw: PermutationDraw,
        phase_index: u32,
        full_pass_start: Option<u64>,
        profiling: bool,
    ) -> Result<Rc<ControllerGraphTraceSource>, GraphWorkloadError> {
        if templates.is_empty() {
            return Err(GraphWorkloadError(
                "controller-owned graph routing requires at least one root template".into(),
            ));
        }
        Ok(Rc::new(ControllerGraphTraceSource {
            control: self.clone(),
            templates,
            draw,
            phase_index,
            profiling,
            full_pass_start,
            resumed: None,
            graph_loop: None,
            next_heartbeat_ns: Cell::new(None),
            announced: Cell::new(false),
            finished: Cell::new(false),
            boundary: Cell::new(false),
            left: Cell::new(false),
            lane_closed: Cell::new(false),
        }))
    }

    /// Admit tickets over a worker-owned warmup frontier and its subsequent
    /// corpus recycle. Resumed trace identities retain their warmup cache lineage.
    pub fn resumed_source(
        &self,
        resumed: Rc<dyn GraphTraceSource>,
        phase_index: u32,
        profiling: bool,
    ) -> Rc<dyn GraphTraceSource> {
        Rc::new(ControllerGraphTraceSource {
            control: self.clone(),
            templates: Vec::new(),
            draw: PermutationDraw::sequential(),
            phase_index,
            profiling,
            resumed: Some(resumed),
            graph_loop: None,
            full_pass_start: None,
            next_heartbeat_ns: Cell::new(None),
            announced: Cell::new(false),
            finished: Cell::new(false),
            boundary: Cell::new(false),
            left: Cell::new(false),
            lane_closed: Cell::new(false),
        })
    }

    /// Admit the controller-driven loop's lane instances for one phase.
    pub fn loop_source(
        &self,
        graph_loop: Rc<graph_loop::ControllerGraphLoop>,
        phase_index: u32,
        profiling: bool,
    ) -> Rc<ControllerGraphTraceSource> {
        Rc::new(ControllerGraphTraceSource {
            control: self.clone(),
            templates: Vec::new(),
            draw: PermutationDraw::sequential(),
            phase_index,
            profiling,
            resumed: None,
            graph_loop: Some(graph_loop),
            full_pass_start: None,
            next_heartbeat_ns: Cell::new(None),
            announced: Cell::new(false),
            finished: Cell::new(false),
            boundary: Cell::new(false),
            left: Cell::new(false),
            lane_closed: Cell::new(false),
        })
    }

    /// The run-scoped settlement hook every phase's workload shares.
    #[must_use]
    pub fn completion_reporter(&self) -> Rc<dyn GraphTraceCompletionReporter> {
        Rc::new(ControllerGraphCreditReporter {
            ledger: self.ledger.clone(),
        })
    }

    /// The run's trace-id → credit ledger, for callers that need to observe
    /// unsettled placements.
    #[must_use]
    pub fn ledger(&self) -> Rc<GraphCreditLedger> {
        self.ledger.clone()
    }
}

/// One phase's credit-driven graph trace source.
///
/// Selects roots and services the shared report driver without awaiting a
/// nested submission from a command or timer handler.
pub struct ControllerGraphTraceSource {
    control: ControllerGraphLane,
    resumed: Option<Rc<dyn GraphTraceSource>>,
    /// The phase's controller-driven loop: every credit names a loop lane
    /// instance, rebuilt here instead of drawn from `templates`.
    graph_loop: Option<Rc<graph_loop::ControllerGraphLoop>>,
    next_heartbeat_ns: Cell<Option<i64>>,
    /// This phase's lowered root templates, indexed by the resolved draw.
    templates: Vec<GraphTraceProgram>,
    draw: PermutationDraw,
    /// Run-global sampler cursor for a full pass. Its offset rotates within the
    /// current epoch so warmed roots move to the end without entering the next epoch.
    full_pass_start: Option<u64>,
    /// Zero-based execution phase index, matched against
    /// [`ControllerWorkCommand::PhaseComplete`].
    phase_index: u32,
    profiling: bool,
    /// Whether this phase has announced itself on the lane yet. Deferred to the
    /// first `next_trace` so announcing is ordered with this phase's first
    /// receive rather than with its construction, which happens for every phase
    /// up front.
    announced: Cell<bool>,
    /// Latched once the phase's boundary, a shutdown, or lane closure was seen,
    /// so a second `next_trace` cannot consume a later phase's command.
    finished: Cell<bool>,
    /// A remote phase boundary, shutdown, or EOF was consumed, not a local stop.
    boundary: Cell<bool>,
    left: Cell<bool>,
    lane_closed: Cell<bool>,
}

impl ControllerGraphTraceSource {
    /// Announce this phase on the lane: the process-wide `Connected` (first
    /// phase only — it names the *lane* coming up, which happens once) and this
    /// phase's entry into the dispatchable set.
    fn announce(&self) {
        self.control.announce_phase(self.phase_index, true);
    }

    /// Leave the dispatchable set so a controller still placing stops choosing
    /// this group while its phase drains. Best effort: on the lane-closed path
    /// the transport that would carry it is the very thing that ended.
    fn leave_dispatchable(&self) {
        if !self.left.replace(true) {
            self.control
                .queue_report(WorkerCreditEvent::Dispatchable(false));
        }
    }

    /// Turn one credit into the trace it names and record its binding.
    fn plan_for(
        &self,
        phase_credit_index: u64,
        credit: CreditId,
    ) -> Result<GraphTraceProgram, GraphWorkloadError> {
        if phase_credit_index > MAX_GRAPH_PHASE_CREDIT_INDEX {
            return Err(GraphWorkloadError(format!(
                "controller credit lane named a phase_credit_index of {phase_credit_index}, which \
                 exceeds this worker group's sanity bound of {MAX_GRAPH_PHASE_CREDIT_INDEX}; \
                 refusing rather than materializing a draw of that size"
            )));
        }
        let draw_ordinal = match self.full_pass_start {
            Some(start) => {
                if start > MAX_GRAPH_PHASE_CREDIT_INDEX {
                    return Err(GraphWorkloadError(format!(
                        "controller graph full-pass start ordinal {start} exceeds the lane sanity \
                         bound of {MAX_GRAPH_PHASE_CREDIT_INDEX}"
                    )));
                }
                let total = u64::try_from(self.templates.len()).map_err(|_| {
                    GraphWorkloadError("graph full-pass template count exceeds u64".into())
                })?;
                let epoch_start = start - start % total;
                let draw_ordinal = epoch_start + (start % total + phase_credit_index) % total;
                if draw_ordinal > MAX_GRAPH_PHASE_CREDIT_INDEX {
                    return Err(GraphWorkloadError(format!(
                        "controller graph full-pass draw ordinal {draw_ordinal} exceeds the lane \
                         sanity bound of {MAX_GRAPH_PHASE_CREDIT_INDEX}"
                    )));
                }
                draw_ordinal
            }
            None => phase_credit_index,
        };
        let index = self.draw.index(draw_ordinal, self.templates.len());
        let mut plan = self.templates[index].clone();
        plan.profiling.trace.id = aiperf_core::model::graph::model::graph_trace_instance_id(
            &plan.profiling.trace.id,
            Some(self.phase_index as usize),
            phase_credit_index,
        );
        plan.report_session_num = Some(phase_credit_index);
        self.control
            .ledger
            .bind(plan.profiling.trace.id.clone(), credit)?;
        Ok(plan)
    }
}

#[async_trait(?Send)]
impl GraphTraceSource for ControllerGraphTraceSource {
    fn trace_cancellation(
        &self,
        trace_id: &str,
    ) -> Option<crate::graph::execution::TraceCancellation> {
        self.control.ledger.cancellation(trace_id)
    }

    async fn next_trace(&self) -> Result<Option<GraphTraceProgram>, GraphWorkloadError> {
        self.drive(true).await
    }

    async fn finish(&self) -> Result<(), GraphWorkloadError> {
        self.drive(false).await.map(|_| ())
    }

    fn on_trace_abandoned(&self, trace_id: &str) {
        self.control
            .ledger
            .terminal(trace_id, CreditReturnKind::Cancelled);
    }
}

impl ControllerGraphTraceSource {
    async fn drive(&self, admit: bool) -> Result<Option<GraphTraceProgram>, GraphWorkloadError> {
        if admit && self.finished.get() {
            return Ok(None);
        }
        if !admit {
            self.finished.set(true);
            self.leave_dispatchable();
        }
        let mut final_window_taken = false;
        if !self.announced.get() {
            self.control
                .lane
                .enter_phase(self.phase_index)
                .map_err(|error| {
                    GraphWorkloadError(format!("entering controller-owned graph phase: {error:#}"))
                })?;
            if admit {
                self.announce();
            } else {
                self.control.announce_phase(self.phase_index, false);
            }
            if let Some(adaptive) = self.control.adaptive.borrow().get(&self.phase_index) {
                // Preparation can precede this phase by a complete warmup. Its
                // measurement window starts only when this source begins issuing.
                let _ = adaptive.feed.take(adaptive.clock.now_ns());
            }
            self.announced.set(true);
        }
        loop {
            self.control.prepare_report().map_err(|error| {
                GraphWorkloadError(format!("preparing graph report: {error:#}"))
            })?;
            if !admit
                && self.boundary.get()
                && self.control.ledger.outstanding() == 0
                && self.control.reports.borrow().is_empty()
            {
                if !final_window_taken {
                    self.control.retain_window(self.phase_index);
                    final_window_taken = true;
                    continue;
                }
                self.control.adaptive.borrow_mut().remove(&self.phase_index);
                return Ok(None);
            }
            let receive_enabled = !self.lane_closed.get()
                && self.control.deferred.borrow().is_none()
                && (!self.boundary.get() || !self.control.ledger.traces.borrow().is_empty());
            let window_enabled = !self.boundary.get() && {
                let reports = self.control.reports.borrow();
                reports.adaptive.is_none()
                    && reports.flush.is_none()
                    && reports.finalized != Some(self.phase_index)
            };
            let receive = async {
                if receive_enabled {
                    self.control.recv().await
                } else {
                    std::future::pending::<anyhow::Result<Option<ControllerWorkCommand>>>().await
                }
            };
            let adaptive = self
                .control
                .adaptive
                .borrow()
                .get(&self.phase_index)
                .cloned();
            let clock = self
                .control
                .phase_clocks
                .borrow()
                .get(&self.phase_index)
                .cloned();
            let window = async {
                match adaptive.as_ref() {
                    Some(adaptive) if window_enabled => {
                        adaptive.feed.wait_until_due(&adaptive.clock).await
                    }
                    _ => std::future::pending::<()>().await,
                }
            };
            let heartbeat = async {
                if let Some(clock) = clock.as_ref() {
                    let deadline = self
                        .next_heartbeat_ns
                        .get()
                        .unwrap_or_else(|| clock.now_ns().saturating_add(5_000_000_000));
                    self.next_heartbeat_ns.set(Some(deadline));
                    clock
                        .clone()
                        .sleep(deadline.saturating_sub(clock.now_ns()).max(0))
                        .await;
                } else {
                    std::future::pending::<()>().await;
                }
            };
            let received = tokio::select! {
                command = receive => command,
                result = self.control.service_report() => {
                    result.map_err(|error| GraphWorkloadError(format!("submitting graph report: {error:#}")))?;
                    continue;
                }
                () = self.control.ledger.changed.notified() => continue,
                () = window => {
                    self.control.retain_window(self.phase_index);
                    continue;
                }
                () = heartbeat => {
                    self.control.queue_report(WorkerCreditEvent::GraphPhaseReady { phase: self.phase_index });
                    if let Some(clock) = clock.as_ref() {
                        self.next_heartbeat_ns.set(Some(clock.now_ns().saturating_add(5_000_000_000)));
                    }
                    continue;
                }
            };
            let command = received.map_err(|error| {
                GraphWorkloadError(format!(
                    "reading the controller credit lane for graph phase {}: {error:#}",
                    self.phase_index
                ))
            })?;
            let Some(command) = command else {
                // The lane closed under this phase. This is the backstop for a
                // controller that died without sending a boundary: without it
                // the admission loop would park here forever.
                self.finished.set(true);
                self.boundary.set(true);
                self.lane_closed.set(true);
                tracing::debug!(
                    component = "graph_credit_work",
                    phase = self.phase_index,
                    "controller credit lane closed; ending this graph phase"
                );
                if admit {
                    return Ok(None);
                }
                continue;
            };
            let next_phase = match &command {
                ControllerWorkCommand::Credit(_) => true,
                ControllerWorkCommand::BeginGraphPhase { phase }
                | ControllerWorkCommand::FlushGraphWindow { phase }
                | ControllerWorkCommand::GraphPrefillTarget { phase, .. }
                | ControllerWorkCommand::FinishGraphLoop { phase }
                | ControllerWorkCommand::PhaseComplete { phase } => *phase > self.phase_index,
                _ => false,
            };
            if self.boundary.get() && next_phase {
                *self.control.deferred.borrow_mut() = Some(command);
                continue;
            }
            match command {
                ControllerWorkCommand::Credit(credit) => {
                    if credit.execution_phase != self.phase_index
                        || credit.profiling != self.profiling
                    {
                        return Err(GraphWorkloadError(format!(
                            "controller graph credit execution phase/role ({}, {}) does not match active ({}, {})",
                            credit.execution_phase,
                            credit.profiling,
                            self.phase_index,
                            self.profiling,
                        )));
                    }
                    // A graph credit is one whole authored trace. An agentic
                    // replay node is a single turn of a controller-driven tree
                    // instance; executing it as a whole trace would run a
                    // different workload under the node's identity.
                    if let Some(node) = &credit.agentic {
                        return Err(GraphWorkloadError(format!(
                            "a graph phase executes whole-trace credits only; refusing the \
                             agentic replay node credit for template {} turn {}",
                            node.template_id, node.turn_index
                        )));
                    }
                    // A loop phase executes only the loop's lane instances,
                    // and a loop instance is meaningless to any other phase.
                    match (&self.graph_loop, &credit.graph_loop) {
                        (Some(_), Some(_)) | (None, None) => {}
                        (Some(_), None) => {
                            return Err(GraphWorkloadError(
                                "a graph loop phase executes loop lane instances only; refusing \
                                 a credit that names no loop lane"
                                    .into(),
                            ));
                        }
                        (None, Some(instance)) => {
                            return Err(GraphWorkloadError(format!(
                                "graph phase {} runs no loop; refusing the loop lane {} instance",
                                self.phase_index, instance.lane
                            )));
                        }
                    }
                    if !admit {
                        let mut signals = self.control.ledger.signals.borrow_mut();
                        if signals.contains(credit.credit) {
                            return Err(GraphWorkloadError(
                                "controller reused an unsettled graph credit".into(),
                            ));
                        }
                        signals.terminal(credit.credit, CreditReturnKind::Cancelled);
                        self.control.ledger.changed.notify_one();
                        continue;
                    }
                    if self.full_pass_start.is_none()
                        && let Some(resumed) = &self.resumed
                    {
                        if credit.phase_credit_index > MAX_GRAPH_PHASE_CREDIT_INDEX {
                            return Err(GraphWorkloadError(
                                "resumed graph credit ordinal exceeds the lane bound".into(),
                            ));
                        }
                        // Numeric and duration resumes consume their saved frontier and
                        // request identity in admission order. Only full passes replace
                        // that source with the controller's globally authored root mapping.
                        let mut plan = resumed.next_trace().await?.ok_or_else(|| {
                            GraphWorkloadError(
                                "controller graph frontier exhausted before its credit budget"
                                    .into(),
                            )
                        })?;
                        plan.report_session_num = Some(credit.phase_credit_index);
                        self.control
                            .ledger
                            .bind(plan.profiling.trace.id.clone(), credit.credit)?;
                        return Ok(Some(plan));
                    }
                    if let (Some(graph_loop), Some(instance)) =
                        (&self.graph_loop, &credit.graph_loop)
                    {
                        if credit.phase_credit_index > MAX_GRAPH_PHASE_CREDIT_INDEX {
                            return Err(GraphWorkloadError(
                                "graph loop credit ordinal exceeds the lane bound".into(),
                            ));
                        }
                        let plan = graph_loop.build(instance, credit.phase_credit_index)?;
                        self.control
                            .ledger
                            .bind(plan.profiling.trace.id.clone(), credit.credit)?;
                        return Ok(Some(plan));
                    }
                    return self
                        .plan_for(credit.phase_credit_index, credit.credit)
                        .map(Some);
                }
                ControllerWorkCommand::FlushGraphWindow { phase } => {
                    if phase < self.phase_index {
                        continue;
                    }
                    if phase != self.phase_index {
                        return Err(GraphWorkloadError(
                            "graph window flush names another phase".into(),
                        ));
                    }
                    // A normal full report window delays the fence; it is not
                    // a protocol failure and cannot prevent named cancellation.
                    self.control
                        .reports
                        .borrow_mut()
                        .flush
                        .get_or_insert((phase, false));
                }
                ControllerWorkCommand::GraphPrefillTarget {
                    phase,
                    generation,
                    limit,
                } => {
                    if phase < self.phase_index {
                        continue;
                    }
                    if phase != self.phase_index {
                        return Err(GraphWorkloadError(
                            "graph node target arrived ahead of its phase".into(),
                        ));
                    }
                    self.control
                        .apply_node_target(phase, generation, limit)
                        .map_err(|error| {
                            GraphWorkloadError(format!("graph node target: {error:#}"))
                        })?;
                }
                ControllerWorkCommand::FinishGraphLoop { phase } => {
                    if phase < self.phase_index {
                        continue;
                    }
                    let Some(graph_loop) = self
                        .graph_loop
                        .as_ref()
                        .filter(|_| phase == self.phase_index)
                    else {
                        return Err(GraphWorkloadError(format!(
                            "the controller finished a graph loop in phase {phase}, which this \
                             worker group's phase {} does not run",
                            self.phase_index
                        )));
                    };
                    graph_loop.finish();
                }
                ControllerWorkCommand::BeginGraphPhase { phase } => {
                    if phase > self.phase_index {
                        return Err(GraphWorkloadError(
                            "graph phase start arrived ahead of the active phase".into(),
                        ));
                    }
                    // Setup consumed the start; an identical retransmission is harmless.
                }
                ControllerWorkCommand::PhaseComplete { phase } => {
                    if phase < self.phase_index {
                        // A boundary for a phase this workload already
                        // succeeded: the lane is shared, so a late-built
                        // workload can legitimately observe one.
                        tracing::debug!(
                            component = "graph_credit_work",
                            phase,
                            current = self.phase_index,
                            "ignoring a graph phase boundary older than this phase"
                        );
                        continue;
                    }
                    if phase > self.phase_index {
                        // This phase's own boundary was lost, so it has been
                        // consuming a later phase's credits; the mis-attributed
                        // records are already written, and returning `None`
                        // here would additionally consume the later phase's
                        // boundary and hang it forever. Fail the run loudly.
                        self.finished.set(true);
                        return Err(GraphWorkloadError(format!(
                            "received a graph phase boundary ahead of this phase ({phase} > {}) \
                             -- this phase's boundary was lost, its records may include a later \
                             phase's traces, and the next phase would otherwise wait forever for \
                             a boundary that was just consumed",
                            self.phase_index
                        )));
                    }
                    self.finished.set(true);
                    self.boundary.set(true);
                    self.leave_dispatchable();
                    if admit {
                        return Ok(None);
                    }
                }
                ControllerWorkCommand::Shutdown => {
                    self.finished.set(true);
                    self.boundary.set(true);
                    self.leave_dispatchable();
                    if admit {
                        return Ok(None);
                    }
                }
                ControllerWorkCommand::Ping { at } => {
                    self.control
                        .queue_report(WorkerCreditEvent::Pong { ping_at: at });
                }
                ControllerWorkCommand::TimePong { .. } => {
                    // A graph workload runs no clock-offset tracker: the
                    // cross-host correction is a scheduled-credit-workload
                    // concern, and this group never sends a `TimePing`. An echo
                    // arriving here is the reply to a probe this workload did not
                    // issue, so there is nothing to measure.
                }
                ControllerWorkCommand::Cancel { credits } => {
                    self.control.ledger.cancel(&credits);
                }
                ControllerWorkCommand::AdaptiveSustain { phase } => {
                    if phase == self.phase_index
                        && let Some(adaptive) = adaptive.as_ref()
                    {
                        adaptive
                            .feed
                            .ignore_records_started_before(adaptive.clock.now_ns());
                    }
                }
            }
        }
    }
}

fn graph_credit_return_kind(
    result: &Result<crate::graph::execution::TraceCompletion, TraceError>,
) -> CreditReturnKind {
    match result {
        Ok(_) => CreditReturnKind::Normal,
        Err(TraceError::Cancelled(_)) => CreditReturnKind::Cancelled,
        Err(_) => CreditReturnKind::Failed,
    }
}

/// Execution-only fallback for workloads not wrapped by the event observer.
struct ControllerGraphCreditReporter {
    ledger: Rc<GraphCreditLedger>,
}

#[async_trait(?Send)]
impl GraphTraceCompletionReporter for ControllerGraphCreditReporter {
    async fn report_trace_complete(&self, result: &GraphTraceRunResult) {
        // The owned TraceFinished event may already have settled this identity.
        // Both paths consume the same binding, so at most one return is queued.
        self.ledger
            .terminal(&result.trace_id, graph_credit_return_kind(&result.result));
    }
}

#[cfg(test)]
mod tests;
