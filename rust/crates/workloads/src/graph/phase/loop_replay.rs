// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The AgentPerf v2 loop lane driver: which loop instance each lane sends next.
//!
//! [`LoopReplay`] drives the loop's separate WARMUP and PROFILING phases over
//! shared lane state. WARMUP yields every lane's priming instance (one-token
//! requests, warmup metric phase, spread over the ramp by their `START`
//! delays), then ends after every primer instance has settled. PROFILING
//! resumes each lane's root chopped at its loop entry, and every time a
//! lane's instance settles (root and subagents) the lane takes the next root
//! of the loop from its own cursor, counting laps (oracle `next_loop_root`).
//!
//! Each lane instance is stamped with slice membership when it is built
//! ([`GraphLoopPlan::stamp_instance`]). A non-cancelled return of a node
//! recorded past its lane's slice retires the lane (oracle
//! `_finish_lane_past_its_slice`); once every lane is retired the source
//! yields no more roots and the phase execution truncates every in-flight
//! trace's pending turns and children, waiting only for requests already on
//! the wire — no grace period (oracle `finish_loop`).
//!
//! The driver decides only; the engine binds it through
//! `graph_phase_runtime::LoopDriver` and executes the instances it yields.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::rc::Rc;
use std::sync::Arc;

use tokio::sync::Notify;

use aiperf_core::model::graph::model::{GraphTracePlan, GraphTraceProgram};

use crate::graph::loop_plan::GraphLoopPlan;
use crate::graph::workload::{GraphTraceInstanceSequence, GraphTraceSource, GraphWorkloadError};

/// One admitted instance of the loop source.
struct LoopInstance {
    lane: usize,
    is_primer: bool,
    /// Nodes recorded past the lane's slice; empty for a primer.
    past_slice_nodes: BTreeSet<String>,
    /// Execution released the lane, but the independent drain may still hold
    /// node returns that must retire it.
    is_released: bool,
    /// The ordered execution drain observed this instance's terminal.
    drain_finished: bool,
}

#[derive(Default)]
struct LoopState {
    /// Priming instances not yet yielded, in lane order.
    pending_primers: std::collections::VecDeque<(usize, GraphTracePlan)>,
    /// Priming instances yielded but not yet settled.
    primers_in_flight: usize,
    /// Each primed lane's primer instance id, continued by its first replay so
    /// the replay carries the primer's cache-bust marker and session identity.
    primer_identity: HashMap<usize, String>,
    /// Lanes ready for their next instance, in the order they freed.
    free_lanes: std::collections::VecDeque<usize>,
    /// Each lane's loop advances so far: the next instance's cursor position.
    advances: Vec<u64>,
    instances: HashMap<String, LoopInstance>,
    /// Lanes that have not yet returned a request past their slice.
    lanes_in_slice: BTreeSet<usize>,
    finished: bool,
    /// Source nodes `(trace template, node)` already reported as having no
    /// loop place: the warning fires once per source node, not on every lap.
    unplaced_warned: BTreeSet<(String, String)>,
}

/// Lane state and notifications shared by the warmup and profiling drivers.
struct LoopShared {
    state: RefCell<LoopState>,
    /// Wakes a parked [`GraphTraceSource::next_trace`] when a lane frees, the
    /// last primer settles, or the loop finishes.
    lane_ready: Notify,
    /// Wakes the profiling phase execution once every lane has passed its slice.
    loop_finished: Notify,
}

impl LoopShared {
    fn new(plan: &GraphLoopPlan) -> Self {
        let lanes = plan.lanes().len();
        let state = LoopState {
            pending_primers: plan
                .lanes()
                .iter()
                .enumerate()
                .filter_map(|(lane, work)| work.primer.clone().map(|primer| (lane, primer)))
                .collect(),
            free_lanes: (0..lanes).collect(),
            advances: vec![0; lanes],
            lanes_in_slice: (0..lanes).collect(),
            ..LoopState::default()
        };
        Self {
            state: RefCell::new(state),
            lane_ready: Notify::new(),
            loop_finished: Notify::new(),
        }
    }
}

/// Phase-scoped loop lane driver; see the module documentation.
pub struct LoopReplay {
    plan: Arc<GraphLoopPlan>,
    trace_instances: GraphTraceInstanceSequence,
    shared: Rc<LoopShared>,
    is_warmup: bool,
    /// Production grants this only to WARMUP; the focused combined-driver
    /// constructor used by tests also admits primers before replay.
    accepts_pending_primers: bool,
}

impl LoopReplay {
    /// Build a profiling driver with its own state that admits primers before
    /// replay. Test-only: production uses [`Self::new_warmup`] followed by
    /// [`Self::for_profiling`], whose PROFILING half never adopts a primer;
    /// this constructor keeps the focused single-driver tests small.
    #[cfg(any(test, feature = "test-util"))]
    pub fn new(plan: Arc<GraphLoopPlan>, trace_instances: GraphTraceInstanceSequence) -> Self {
        Self {
            shared: Rc::new(LoopShared::new(&plan)),
            plan,
            trace_instances,
            is_warmup: false,
            accepts_pending_primers: true,
        }
    }

    /// Build the primer-only WARMUP half of a loop's shared lane state.
    pub fn new_warmup(
        plan: Arc<GraphLoopPlan>,
        trace_instances: GraphTraceInstanceSequence,
    ) -> Self {
        Self {
            shared: Rc::new(LoopShared::new(&plan)),
            plan,
            trace_instances,
            is_warmup: true,
            accepts_pending_primers: true,
        }
    }

    /// Reopen the warmed lanes for PROFILING, retaining primer identities and
    /// every lane's cursor while using the profiling phase's identity sequence.
    ///
    /// Every phase is prepared before WARMUP runs, so this only shares the
    /// lane state; the WARMUP barrier is enforced when PROFILING first draws
    /// (see `take_ready`).
    pub fn for_profiling(
        &self,
        plan: Arc<GraphLoopPlan>,
        trace_instances: GraphTraceInstanceSequence,
    ) -> Self {
        Self {
            plan,
            trace_instances,
            shared: self.shared.clone(),
            is_warmup: false,
            accepts_pending_primers: false,
        }
    }

    /// Whether this is the loop's primer-only WARMUP driver.
    pub fn is_warmup(&self) -> bool {
        self.is_warmup
    }

    /// Number of loop lanes.
    pub fn lane_count(&self) -> usize {
        self.plan.lanes().len()
    }

    /// Lanes that have not yet passed their slice.
    pub fn unfinished_slices(&self) -> usize {
        self.shared.state.borrow().lanes_in_slice.len()
    }

    /// Whether every lane has passed its slice.
    pub fn is_finished(&self) -> bool {
        self.shared.state.borrow().finished
    }

    /// Resolve once every lane has passed its slice.
    pub async fn wait_finished(&self) {
        loop {
            let notified = self.shared.loop_finished.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.is_finished() {
                return;
            }
            notified.await;
        }
    }

    /// Observe one non-cancelled node return (oracle `observe_credit_return`
    /// -> `_finish_lane_past_its_slice`).
    pub fn observe_return(&self, trace_id: &str, node_id: &str) {
        let mut state = self.shared.state.borrow_mut();
        let Some(instance) = state.instances.get(trace_id) else {
            return;
        };
        if instance.is_primer || !instance.past_slice_nodes.contains(node_id) {
            return;
        }
        let lane = instance.lane;
        if !state.lanes_in_slice.remove(&lane) {
            return;
        }
        let left = state.lanes_in_slice.len();
        tracing::info!(
            lane,
            left,
            "Loop: lane {lane} passed its slice, {left} left"
        );
        if left == 0 {
            state.finished = true;
            drop(state);
            self.shared.loop_finished.notify_waiters();
            self.shared.lane_ready.notify_waiters();
        }
    }

    /// Observe the ordered execution drain's terminal for this instance.
    ///
    /// Local execution capacity is released independently of this drain. Retain
    /// a released instance until both sides finish so queued node returns can
    /// still retire its lane; `TraceFinished` follows every node return on the
    /// same ordered event stream.
    pub fn trace_finished(&self, trace_id: &str) {
        let mut state = self.shared.state.borrow_mut();
        let Some(instance) = state.instances.get_mut(trace_id) else {
            return;
        };
        instance.drain_finished = true;
        if instance.is_released {
            state.instances.remove(trace_id);
        }
    }

    /// Release the lane or primer an instance held.
    fn release(&self, trace_id: &str, is_abandoned: bool) {
        let mut state = self.shared.state.borrow_mut();
        let Some(instance) = state.instances.get_mut(trace_id) else {
            return;
        };
        if instance.is_released {
            return;
        }
        instance.is_released = true;
        let lane = instance.lane;
        let is_primer = instance.is_primer;
        if is_abandoned || instance.drain_finished {
            // An abandoned selection has no execution events to retain. A
            // completed instance whose drain already finished is also safe to
            // forget immediately.
            state.instances.remove(trace_id);
        }
        if is_primer {
            state.primers_in_flight = state.primers_in_flight.saturating_sub(1);
        } else {
            state.free_lanes.push_back(lane);
        }
        drop(state);
        self.shared.lane_ready.notify_waiters();
    }

    /// Take the next ready instance, or `None` when nothing is ready yet.
    fn take_ready(&self) -> Result<Option<GraphTraceProgram>, GraphWorkloadError> {
        let mut state = self.shared.state.borrow_mut();
        // Primers belong exclusively to WARMUP. PROFILING resumes only after
        // that phase has drained them; it must never adopt a pending primer.
        if self.accepts_pending_primers {
            if let Some((lane, mut primer)) = state.pending_primers.pop_front() {
                let trace_id = self.mint(&primer.trace.id)?;
                primer.trace.id = trace_id.clone();
                state.primers_in_flight += 1;
                state.primer_identity.insert(lane, trace_id.clone());
                state.instances.insert(
                    trace_id,
                    LoopInstance {
                        lane,
                        is_primer: true,
                        past_slice_nodes: BTreeSet::new(),
                        is_released: false,
                        drain_finished: false,
                    },
                );
                return Ok(Some(GraphTraceProgram::static_graph(primer)));
            }
            if self.is_warmup {
                return Ok(None);
            }
        } else if !state.pending_primers.is_empty() {
            // PROFILING runs only after WARMUP's source ended, which it does
            // once every primer was yielded. A primer still pending here means
            // WARMUP stopped short of its barrier: replaying now would start a
            // lane without the primer its first replay continues.
            return Err(GraphWorkloadError(format!(
                "the agentperf-v2 loop's PROFILING phase started before its WARMUP barrier: \
                 {} primer(s) never issued",
                state.pending_primers.len()
            )));
        }
        // The oracle starts profiling only after every priming request returned.
        if state.primers_in_flight > 0 {
            return Ok(None);
        }
        let Some(lane) = state.free_lanes.pop_front() else {
            return Ok(None);
        };
        // The lane's cursor moves one root per recycle; its first replay is
        // advance 0 and continues the lane's primer identity.
        let advances = state.advances[lane];
        state.advances[lane] += 1;
        let request_identity = if advances == 0 {
            state.primer_identity.remove(&lane)
        } else {
            None
        };
        let (mut plan, stamp) = self
            .plan
            .replay_instance(lane, advances)
            .map_err(|error| GraphWorkloadError(format!("{error:#}")))?;
        for node_id in stamp.untimed_nodes {
            let key = (plan.trace.id.clone(), node_id);
            if !state.unplaced_warned.contains(&key) {
                tracing::warn!(
                    trace = %key.0,
                    node = %key.1,
                    "No loop place for {:?}; not measuring it.",
                    key.0
                );
                state.unplaced_warned.insert(key);
            }
        }
        let trace_id = self.mint(&plan.trace.id)?;
        plan.trace.id = trace_id.clone();
        state.instances.insert(
            trace_id,
            LoopInstance {
                lane,
                is_primer: false,
                past_slice_nodes: stamp.past_slice_nodes,
                is_released: false,
                drain_finished: false,
            },
        );
        let mut program = GraphTraceProgram::static_graph(plan);
        program.request_identity = request_identity;
        Ok(Some(program))
    }

    fn mint(&self, template: &str) -> Result<String, GraphWorkloadError> {
        let ordinal = self.trace_instances.take()?;
        Ok(self.trace_instances.instance_id(template, ordinal))
    }
}

#[async_trait::async_trait(?Send)]
impl GraphTraceSource for LoopReplay {
    async fn next_trace(&self) -> Result<Option<GraphTraceProgram>, GraphWorkloadError> {
        loop {
            let notified = self.shared.lane_ready.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.is_warmup {
                let state = self.shared.state.borrow();
                if state.pending_primers.is_empty() && state.primers_in_flight == 0 {
                    return Ok(None);
                }
            } else if self.is_finished() {
                return Ok(None);
            }
            if let Some(program) = self.take_ready()? {
                return Ok(Some(program));
            }
            notified.await;
        }
    }

    fn on_trace_complete(&self, trace_id: &str) {
        self.release(trace_id, false);
    }

    fn on_trace_abandoned(&self, trace_id: &str) {
        self.release(trace_id, true);
    }

    /// Every wait is on lane availability; nothing is taken before it ends.
    fn is_wait_cancel_safe(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests;
