// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A worker group's half of the controller-driven graph loop.
//!
//! The controller runs the loop's lane driver (lane placement, the separate
//! primer phase, lane recycling, slice retirement and the finish) and names
//! each lane instance it issues with a
//! [`GraphLoopInstance`](crate::scheduling::credit_work::graph_loop::GraphLoopInstance).
//! [`ControllerGraphLoop`] rebuilds that instance from this group's own
//! lowering of the same loop through
//! [`GraphLoopPlan::replay_instance`], the function the single-process driver
//! uses, so the same nodes carry the same slice marks. It then reports the
//! first non-cancelled return of a node recorded past a lane's slice
//! ([`WorkerCreditEvent::GraphLoopSlicePassed`]) and resolves
//! [`ControllerGraphLoop::wait_finished`] when the controller finishes the
//! loop, which the phase execution answers exactly as it answers the local
//! driver's finish: stop issuing, truncate in-flight traces, drain the wire.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use crate::graph::loop_plan::GraphLoopPlan;
use crate::graph::workload::GraphWorkloadError;
use crate::scheduling::credit_work::WorkerCreditEvent;
use crate::scheduling::credit_work::graph_loop::{GraphLoopInstance, GraphLoopInstanceKind};
use aiperf_core::model::graph::model::{GraphTraceProgram, graph_trace_instance_id};

use super::ControllerGraphLane;

/// One live lane instance on this group.
struct LiveInstance {
    lane: u32,
    /// Nodes recorded past the lane's slice; empty for a primer.
    past_slice_nodes: BTreeSet<String>,
}

/// A worker group's controller-driven loop for one phase; see the module
/// documentation.
pub struct ControllerGraphLoop {
    plan: Arc<GraphLoopPlan>,
    digest: [u8; 32],
    phase: u32,
    is_warmup: bool,
    control: ControllerGraphLane,
    instances: RefCell<HashMap<String, LiveInstance>>,
    /// Lanes this group already reported as past their slice; a retired lane
    /// stays retired, so it is reported at most once per group.
    reported: RefCell<BTreeSet<u32>>,
    finished: Cell<bool>,
    finish: tokio::sync::Notify,
}

impl ControllerGraphLoop {
    /// Bind phase `phase`'s loop plan to the controller lane.
    pub fn new(
        plan: Arc<GraphLoopPlan>,
        phase: u32,
        is_warmup: bool,
        control: ControllerGraphLane,
    ) -> anyhow::Result<Self> {
        let digest = plan.digest()?;
        Ok(Self {
            plan,
            digest,
            phase,
            is_warmup,
            control,
            instances: RefCell::new(HashMap::new()),
            reported: RefCell::new(BTreeSet::new()),
            finished: Cell::new(false),
            finish: tokio::sync::Notify::new(),
        })
    }

    /// Number of loop lanes.
    #[must_use]
    pub fn lane_count(&self) -> usize {
        self.plan.lanes().len()
    }

    /// Rebuild the lane instance a credit names, failing closed on any
    /// instance this group's loop cannot reproduce exactly.
    pub(crate) fn build(
        &self,
        instance: &GraphLoopInstance,
        phase_credit_index: u64,
    ) -> Result<GraphTraceProgram, GraphWorkloadError> {
        let refuse = |reason: String| {
            GraphWorkloadError(format!(
                "refusing graph loop instance of lane {} ({:?}): {reason}",
                instance.lane, instance.kind
            ))
        };
        instance
            .validate()
            .map_err(|error| refuse(format!("{error:#}")))?;
        if instance.loop_digest != self.digest {
            return Err(refuse(
                "the controller's loop differs from this worker group's lowering of the same \
                 source (layout or priming lanes); every worker group must lower the identical \
                 authored dataset, scenario and concurrency"
                    .into(),
            ));
        }
        let lane = usize::try_from(instance.lane)
            .ok()
            .filter(|lane| *lane < self.plan.lanes().len())
            .ok_or_else(|| refuse(format!("the loop has {} lane(s)", self.plan.lanes().len())))?;
        match (self.is_warmup, instance.kind) {
            (true, GraphLoopInstanceKind::Primer)
            | (false, GraphLoopInstanceKind::Replay { .. }) => {}
            (true, GraphLoopInstanceKind::Replay { .. }) => {
                return Err(refuse("a replay belongs to the profiling phase".into()));
            }
            (false, GraphLoopInstanceKind::Primer) => {
                return Err(refuse("a primer belongs to the warmup phase".into()));
            }
        }
        let phase = Some(self.phase as usize);
        let primer = self.plan.lanes()[lane].primer.as_ref();
        let (mut plan, past_slice_nodes, request_identity) = match instance.kind {
            GraphLoopInstanceKind::Primer => {
                let primer = primer
                    .cloned()
                    .ok_or_else(|| refuse("the lane primes nothing".into()))?;
                (primer, BTreeSet::new(), None)
            }
            GraphLoopInstanceKind::Replay {
                advances,
                continues_primer,
            } => {
                let primes_first = advances == 0 && primer.is_some();
                if continues_primer.is_some() != primes_first {
                    return Err(refuse(
                        "only a primed lane's first replay continues its primer, and it always \
                         does"
                            .into(),
                    ));
                }
                let request_identity = match (continues_primer, primer) {
                    // The primer was minted by the synthesized WARMUP phase,
                    // which is always PROFILING's immediate predecessor.
                    (Some(ordinal), Some(primer)) => {
                        let warmup_phase = self.phase.checked_sub(1).ok_or_else(|| {
                            refuse(
                                "a replay continues its primer, but no WARMUP phase precedes \
                                 this one"
                                    .into(),
                            )
                        })?;
                        Some(graph_trace_instance_id(
                            &primer.trace.id,
                            Some(warmup_phase as usize),
                            ordinal,
                        ))
                    }
                    _ => None,
                };
                let (plan, stamp) = self
                    .plan
                    .replay_instance(lane, advances)
                    .map_err(|error| refuse(format!("{error:#}")))?;
                (plan, stamp.past_slice_nodes, request_identity)
            }
        };
        plan.trace.id = graph_trace_instance_id(&plan.trace.id, phase, phase_credit_index);
        self.instances.borrow_mut().insert(
            plan.trace.id.clone(),
            LiveInstance {
                lane: instance.lane,
                past_slice_nodes,
            },
        );
        let mut program = GraphTraceProgram::static_graph(plan);
        program.report_session_num = Some(phase_credit_index);
        program.request_identity = request_identity;
        Ok(program)
    }

    /// Observe one non-cancelled node return: the first return of a node
    /// recorded past its lane's slice reports the lane to the controller.
    pub fn observe_return(&self, trace_id: &str, node_id: &str) {
        let lane = {
            let instances = self.instances.borrow();
            match instances.get(trace_id) {
                Some(live) if live.past_slice_nodes.contains(node_id) => live.lane,
                _ => return,
            }
        };
        if !self.reported.borrow_mut().insert(lane) {
            return;
        }
        tracing::debug!(
            component = "graph_credit_work",
            phase = self.phase,
            lane,
            "Loop: lane {lane} passed its slice on this worker group"
        );
        self.control
            .queue_report(WorkerCreditEvent::GraphLoopSlicePassed {
                phase: self.phase,
                lane,
            });
    }

    /// Forget a settled trace's instance.
    pub fn trace_finished(&self, trace_id: &str) {
        self.instances.borrow_mut().remove(trace_id);
    }

    /// The controller finished the loop.
    pub(crate) fn finish(&self) {
        if !self.finished.replace(true) {
            self.finish.notify_waiters();
        }
    }

    /// Whether the controller finished the loop.
    #[must_use]
    pub fn is_finished(&self) -> bool {
        self.finished.get()
    }

    /// Resolve once the controller finishes the loop.
    pub async fn wait_finished(&self) {
        loop {
            let notified = self.finish.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.is_finished() {
                return;
            }
            notified.await;
        }
    }
}
