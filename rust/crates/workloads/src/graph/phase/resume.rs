// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Graph phase trace sourcing: corpus recycling, warmup handoff resumes, the
//! wire-request cap and the closed-loop stream source.
//!
//! A source decides which whole trace to send next; it never dispatches. The
//! engine binds it to a placement and runs it.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use anyhow::{Context, Result, anyhow, ensure};
use tokio::sync::Notify;

use aiperf_core::clock::Clock;
use aiperf_core::model::distributed::{ModuloWorkerGroupPartition, WorkerGroupPartition};
use aiperf_core::model::graph::driver::StreamStart;
use aiperf_core::model::graph::input::GraphInputBundle;
use aiperf_core::model::graph::model::{GraphTracePlan, GraphTraceProgram};
use aiperf_core::protocol::protocol_dto::PhaseSpec;

use crate::graph::execution::TraceCancellation;
use crate::graph::phase::plan::{apply_tstar_split, single_trace_parsed};
use crate::graph::phase::pressure::{
    PressureDraw, pressure_resolve_lane_count, profiling_plan_for_lane,
};
use crate::graph::policy::GraphRequestBudget;
use crate::graph::snapshot::chop_trie_at_frontier;
use crate::graph::stream_source::{
    StreamAnchorBoard, StreamPacedGraphTraceSource, StreamPacing, StreamRoot,
};
use crate::graph::tstar::TStarWindow;
use crate::graph::warmup_handoff::GraphWarmupHandoff;
use crate::graph::workload::{
    CyclingGraphTraceSource, GraphTraceInstanceSequence, GraphTraceSource, GraphWorkloadError,
    PartitionedGraphTraceSource,
};

/// One profiling resume prefix and its lane identity.
pub struct LaneResumePlan {
    pub lane: u64,
    pub plan: GraphTracePlan,
    /// Pressure instance id retained for cache-bust marker and KV continuity.
    pub resume_instance_id: Option<String>,
    /// Wire identity of the session the pressure instance itself continued;
    /// only set alongside `resume_instance_id`.
    pub resume_request_identity: Option<String>,
}

/// Build ordered per-lane profiling resumes from a warmup handoff.
///
/// Existing lane entries resume from their frontier, empty bounded lanes start
/// from the shared cursor, and other lanes use pass-zero assignment. Re-root
/// timing retains the full next-turn offset from each instance's replay origin.
pub fn build_profiling_resume_lane_plans(
    original_plans: &[GraphTracePlan],
    phase: &PhaseSpec,
    t_star: TStarWindow,
    handoff: &GraphWarmupHandoff,
    session_limit: Option<u64>,
    recycle_bounded: bool,
) -> (Vec<LaneResumePlan>, u64) {
    let n = original_plans.len();
    if n == 0 {
        return (Vec::new(), 0);
    }

    // Pass-zero profiling plans provide lane and wrap-around fallbacks.
    let split = apply_tstar_split(original_plans, phase, t_star);

    // Share one corpus draw across pass-zero and fresh-start selection.
    let draw = PressureDraw::from_window(t_star);

    // Share lane chops between spawnability checks and assignment.
    let chop_cache: RefCell<HashMap<(usize, u64), GraphTracePlan>> = RefCell::new(HashMap::new());

    // Include every resolved pass-zero lane and drained pressure lane.
    let concurrency = phase.concurrency().unwrap_or(n);
    let lane_target = pressure_resolve_lane_count(concurrency, n, session_limit, recycle_bounded);
    let (pass0, pass0_cursor) = profiling_resolve_pass0_lanes(
        original_plans,
        &split,
        lane_target,
        &draw,
        t_star,
        &chop_cache,
    );
    let lanes = pass0
        .len()
        .max(usize::try_from(handoff.pressure_lane_count).unwrap_or(usize::MAX));

    // Bounded resume continues from the pressure cursor.
    let mut next_index = if recycle_bounded {
        handoff.corpus_cursor
    } else {
        pass0_cursor
    };
    let fresh_start_base = next_index;

    let mut lane_plans = Vec::with_capacity(lanes);
    for lane in 0..lanes {
        let lane_u64 = u64::try_from(lane).unwrap_or(u64::MAX);
        // Lanes beyond pass zero use a wrap-around template.
        let base_index = pass0
            .get(lane)
            .copied()
            .unwrap_or_else(|| draw.index(lane_u64, n));

        // Only a resolved handoff template retains the pressure instance id and,
        // when that instance continued a primed session, the session's wire
        // identity across the phase boundary.
        let (plan, resume_instance_id, resume_request_identity) =
            if let Some(entry) = handoff.lanes.get(&lane_u64) {
                // Chop the exact full-corpus occurrence at this lane's frontier.
                // The occurrence was assigned before empty warmup snapshots were
                // filtered, so a later duplicate cannot select its same-id sibling.
                match original_plans
                    .iter()
                    .filter(|plan| plan.trace.id == entry.template_trace_id)
                    .nth(usize::try_from(entry.template_occurrence).unwrap_or(usize::MAX))
                {
                    Some(original) => {
                        let parsed = single_trace_parsed(original);
                        let executed: HashSet<String> =
                            entry.executed_node_ids.iter().cloned().collect();
                        let rewritten = chop_trie_at_frontier(&parsed, entry.t_star_us, &executed);
                        let plan = GraphTracePlan {
                            graph: rewritten.graph,
                            trace: original.trace.clone(),
                            arrival_offset_ns: original.arrival_offset_ns,
                        };
                        (
                            plan,
                            Some(entry.instance_id.clone()),
                            entry.request_identity.clone(),
                        )
                    }
                    // Missing handoff templates use the lane's pass-zero plan and id.
                    None => (
                        profiling_plan_for_lane(
                            original_plans,
                            &split,
                            base_index,
                            lane_u64,
                            t_star,
                            &chop_cache,
                        ),
                        None,
                        None,
                    ),
                }
            } else if recycle_bounded && lane_u64 < handoff.pressure_lane_count {
                // Empty pressure lanes start at `t*=0` from the shared cursor.
                let draw_index = draw.index(next_index, n);
                next_index = next_index.saturating_add(1);
                (original_plans[draw_index].clone(), None, None)
            } else {
                // Pass-zero lanes chop the full graph at their own salted `t*`.
                (
                    profiling_plan_for_lane(
                        original_plans,
                        &split,
                        base_index,
                        lane_u64,
                        t_star,
                        &chop_cache,
                    ),
                    None,
                    None,
                )
            };
        // A drained instance can finish its last node exactly at the warmup
        // boundary while its identity remains in the lane ledger. Treat that
        // spent frontier as an absent lane, never as an empty runnable graph.
        let (plan, resume_instance_id, resume_request_identity) =
            if plan.graph.nodes.is_empty() && resume_instance_id.is_some() {
                if recycle_bounded && lane_u64 < handoff.pressure_lane_count {
                    let draw_index = draw.index(next_index, n);
                    next_index = next_index.saturating_add(1);
                    (original_plans[draw_index].clone(), None, None)
                } else {
                    (
                        profiling_plan_for_lane(
                            original_plans,
                            &split,
                            base_index,
                            lane_u64,
                            t_star,
                            &chop_cache,
                        ),
                        None,
                        None,
                    )
                }
            } else {
                (plan, resume_instance_id, resume_request_identity)
            };
        if plan.graph.nodes.is_empty() {
            continue;
        }
        lane_plans.push(LaneResumePlan {
            lane: lane_u64,
            plan,
            resume_instance_id,
            resume_request_identity,
        });
    }

    (lane_plans, next_index - fresh_start_base)
}

/// Resolve spawnable pass-zero corpus indices and the next cursor.
pub fn profiling_resolve_pass0_lanes(
    original_plans: &[GraphTracePlan],
    split: &[GraphTracePlan],
    lanes: usize,
    draw: &PressureDraw,
    t_star: TStarWindow,
    cache: &RefCell<HashMap<(usize, u64), GraphTracePlan>>,
) -> (Vec<usize>, u64) {
    let n = split.len();
    if n == 0 {
        return (Vec::new(), 0);
    }
    let mut pass0 = Vec::new();
    let mut cursor: u64 = 0;
    let max_cursor = lanes as u64 + n as u64;
    while pass0.len() < lanes && cursor < max_cursor {
        let idx = draw.index(cursor, n);
        cursor = cursor.saturating_add(1);
        // Judge spawnability at the target lane's dispatch `t*`.
        let rank = u64::try_from(pass0.len()).unwrap_or(u64::MAX);
        let plan = profiling_plan_for_lane(original_plans, split, idx, rank, t_star, cache);
        if !plan.graph.nodes.is_empty() {
            pass0.push(idx);
        }
    }
    (pass0, cursor)
}

/// Profiling source that dispatches lane resumes before corpus recycling.
///
/// Resumed lanes retain pressure ids for marker and KV continuity. Fresh
/// fallback lanes keep a worker group/lane-unique id stamped with the
/// phase-local instance ordinal, and recycled traces use the same phase's id space.
pub struct LaneResumeGraphTraceSource {
    prefix: Vec<LaneResumePlan>,
    next_prefix: Cell<usize>,
    fallback_worker_group_id: Option<u32>,
    /// Phase-scoped fresh-instance identity. Explicit resumed identities bypass
    /// it; fallback and recycle draws share it within this phase only.
    trace_instances: GraphTraceInstanceSequence,
    recycle: Option<Rc<dyn GraphTraceSource>>,
    /// A full pass substitutes resumed roots into the rotated recycle order
    /// instead of emitting them before that order or discarding them.
    full_pass: bool,
    full_pass_used: RefCell<Vec<bool>>,
    /// Number of ordered roots not yet drawn. A request cap may stop before it
    /// reaches zero; session coverage errors are reserved for true exhaustion.
    recycle_remaining: Cell<u64>,
    request_bounded: bool,
}

impl LaneResumeGraphTraceSource {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        mut prefix: Vec<LaneResumePlan>,
        recycle_plans: Vec<GraphTracePlan>,
        session_limit: Option<u64>,
        request_limit: Option<u64>,
        trace_instances: GraphTraceInstanceSequence,
        local_start_ordinal: u64,
        t_star: TStarWindow,
        partition: Option<ModuloWorkerGroupPartition>,
        full_pass: bool,
    ) -> Result<Self> {
        // Request-bounded sources are not worker-group-partitioned. Match the recycle
        // selection below when assigning prefix ordinals to the global session
        // budget. Each local prefix entry consumes one complete worker-group-count-wide
        // ownership round before this worker group's next recyclable ordinal.
        let session_partition = partition
            .filter(|partition| partition.worker_group_count() > 1 && request_limit.is_none())
            .unwrap_or_else(ModuloWorkerGroupPartition::direct);
        // Fallback identities remain worker-group-scoped even when a request budget
        // selects the non-partitioned recycle source.
        let fallback_worker_group_id = partition
            .filter(|partition| partition.worker_group_count() > 1)
            .map(|partition| partition.worker_group_id());
        let worker_group_id = u64::from(session_partition.worker_group_id());
        let worker_group_count = u64::from(session_partition.worker_group_count());
        let global_start_ordinal = local_start_ordinal
            .checked_mul(worker_group_count)
            .ok_or_else(|| anyhow!("graph resume global recycle cursor exceeds u64"))?;
        if full_pass {
            ensure!(
                session_limit.is_some(),
                "graph sessions: all requires a resolved root count"
            );
            let mut resume_templates = HashSet::new();
            ensure!(
                prefix
                    .iter()
                    .all(|entry| resume_templates.insert(entry.plan.trace.id.clone())),
                "graph sessions: all cannot resume duplicate warmup roots without exceeding \
                 the full-pass admission budget"
            );
            // Continue the shared sampler at the post-warmup cursor. Materialize
            // this group's owned rotated roots explicitly so the ordinary cycler
            // cannot mistake an identity offset for a corpus offset.
            let total = recycle_plans.len();
            let session_limit = session_limit.context("full-pass root count was checked above")?;
            let partition = partition
                .filter(|partition| partition.worker_group_count() > 1 && request_limit.is_none());
            let worker_group_id = partition
                .as_ref()
                .map_or(0, |partition| u64::from(partition.worker_group_id()));
            let worker_group_count = partition
                .as_ref()
                .map_or(1, |partition| u64::from(partition.worker_group_count()));
            ensure!(
                session_limit == total as u64,
                "graph sessions: all must resolve exactly one pass over the loaded corpus"
            );
            let draw = t_star.recycle_draw();
            let mut original_owners = vec![u64::MAX; total];
            for original in 0..session_limit {
                let index = draw.index(original, total);
                if original_owners[index] == u64::MAX {
                    original_owners[index] = original;
                }
            }
            let epoch_start = global_start_ordinal
                .checked_sub(global_start_ordinal % session_limit)
                .ok_or_else(|| anyhow!("graph full-pass epoch start exceeds u64"))?;
            let pass_cursor = global_start_ordinal % session_limit;
            let mut ordered = Vec::new();
            for relative in 0..session_limit {
                // Rotate within the current epoch. Crossing into the next epoch
                // would omit the warmed prefix instead of placing it last.
                let draw_ordinal = epoch_start + (pass_cursor + relative) % session_limit;
                // Resume ownership follows the root's first draw position, not
                // its new position in the rotated admission order.
                let index = draw.index(draw_ordinal, total);
                if original_owners[index] % worker_group_count != worker_group_id {
                    continue;
                }
                ordered.push(GraphTraceProgram::static_graph(
                    recycle_plans[index].clone(),
                ));
            }
            let ordered_len = u64::try_from(ordered.len())
                .context("graph full-pass owned root count exceeds u64")?;
            let recycle = Rc::new(CyclingGraphTraceSource::with_budgets_and_sequence(
                ordered,
                Some(ordered_len),
                request_limit,
                trace_instances.clone(),
            )?);
            // A resume prefix replaces its matching root when that root is drawn
            // again at the end of the rotated pass, completing the started
            // conversation without duplicating or reordering the pass budget.
            let full_pass_used = RefCell::new(vec![false; prefix.len()]);
            return Ok(Self {
                prefix,
                next_prefix: Cell::new(0),
                fallback_worker_group_id,
                trace_instances,
                recycle: Some(recycle),
                full_pass: true,
                full_pass_used,
                recycle_remaining: Cell::new(ordered_len),
                request_bounded: request_limit.is_some(),
            });
        }
        let mut accepted = 0usize;
        let mut admitted_requests = 0u64;
        let mut prefix_exhausted_budget = false;
        for (index, entry) in prefix.iter().enumerate() {
            let local_ordinal = u64::try_from(index).context("resume prefix exceeds u64")?;
            let global_ordinal = local_ordinal
                .checked_mul(worker_group_count)
                .and_then(|ordinal| ordinal.checked_add(worker_group_id))
                .ok_or_else(|| anyhow!("resume prefix global ordinal exceeds u64"))?;
            if session_limit.is_some_and(|limit| global_ordinal >= limit) {
                prefix_exhausted_budget = true;
                break;
            }
            let requests = u64::try_from(entry.plan.graph.llm_node_count())
                .context("resume prefix static node count exceeds u64")?;
            let next_requests = admitted_requests
                .checked_add(requests)
                .ok_or_else(|| anyhow!("resume prefix admitted static node count exceeds u64"))?;
            if request_limit.is_some_and(|limit| next_requests > limit) {
                prefix_exhausted_budget = true;
                break;
            }
            admitted_requests = next_requests;
            accepted += 1;
        }
        prefix.truncate(accepted);

        let prefix_global_span = u64::try_from(prefix.len())
            .context("resume prefix count exceeds u64")?
            .checked_mul(worker_group_count)
            .ok_or_else(|| anyhow!("resume prefix global span exceeds u64"))?;
        let remaining_sessions =
            session_limit.map(|limit| limit.saturating_sub(prefix_global_span));
        let remaining_requests = request_limit.map(|limit| limit.saturating_sub(admitted_requests));
        let has_recycle_budget = !prefix_exhausted_budget
            && remaining_sessions != Some(0)
            && remaining_requests != Some(0);
        let recycle = has_recycle_budget
            .then(|| {
                build_graph_trace_source_for_partition(
                    recycle_plans,
                    remaining_sessions,
                    remaining_requests,
                    trace_instances.clone(),
                    global_start_ordinal,
                    t_star,
                    partition,
                )
            })
            .transpose()?;
        Ok(Self {
            prefix,
            next_prefix: Cell::new(0),
            fallback_worker_group_id,
            trace_instances,
            recycle,
            full_pass: false,
            full_pass_used: RefCell::new(Vec::new()),
            recycle_remaining: Cell::new(0),
            request_bounded: false,
        })
    }

    fn resume_program(
        &self,
        index: usize,
    ) -> Result<(GraphTraceProgram, String), GraphWorkloadError> {
        let entry = &self.prefix[index];
        let mut plan = entry.plan.clone();
        let template_id = plan.trace.id.clone();
        // Resume lanes reuse the pressure instance's id as their trace
        // (bookkeeping) id. Their wire identity (correlation id, cache-bust
        // marker, routing ordinal) is that same id unless the instance
        // continued a primed session, in which case `request_identity`
        // carries the primer's identity instead. A fallback lane receives a
        // fresh source ordinal with its worker-group/lane identity; neither
        // selects report numbering.
        plan.trace.id = match &entry.resume_instance_id {
            Some(instance_id) => instance_id.clone(),
            None => {
                let instance_ordinal = self.trace_instances.take()?;
                let template = match self.fallback_worker_group_id {
                    Some(worker_group_id) => format!(
                        "{}::resume-worker-group-{worker_group_id}-lane-{}",
                        plan.trace.id, entry.lane
                    ),
                    None => format!("{}::resume-lane-{}", plan.trace.id, entry.lane),
                };
                self.trace_instances
                    .instance_id(&template, instance_ordinal)
            }
        };
        let mut program = GraphTraceProgram::static_graph(plan);
        program.request_identity = entry.resume_request_identity.clone();
        Ok((program, template_id))
    }
}

#[async_trait::async_trait(?Send)]
impl GraphTraceSource for LaneResumeGraphTraceSource {
    fn trace_cancellation(
        &self,
        trace_id: &str,
    ) -> Option<crate::graph::execution::TraceCancellation> {
        self.recycle
            .as_ref()
            .and_then(|recycle| recycle.trace_cancellation(trace_id))
    }

    async fn finish(&self) -> Result<(), GraphWorkloadError> {
        match &self.recycle {
            Some(recycle) => recycle.finish().await,
            None => Ok(()),
        }
    }

    fn reachable_template_ids(&self) -> Option<Vec<String>> {
        let mut ids = self
            .prefix
            .iter()
            .map(|entry| entry.plan.trace.id.clone())
            .collect::<Vec<_>>();
        if let Some(recycle) = &self.recycle {
            ids.extend(recycle.reachable_template_ids()?);
        }
        Some(ids)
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
        if self.full_pass {
            let next = match &self.recycle {
                Some(recycle) => recycle.next_trace_with_template().await?,
                None => None,
            };
            if let Some((program, template_id)) = next {
                self.recycle_remaining
                    .set(self.recycle_remaining.get().saturating_sub(1));
                let resumed = self.prefix.iter().enumerate().find_map(|(index, entry)| {
                    (!self.full_pass_used.borrow()[index] && entry.plan.trace.id == template_id)
                        .then_some(index)
                });
                if let Some(index) = resumed {
                    self.full_pass_used.borrow_mut()[index] = true;
                    return self.resume_program(index).map(Some);
                }
                return Ok(Some((program, template_id)));
            }
            if self.recycle_remaining.get() > 0 {
                if self.request_bounded {
                    // First-reached stop semantics: the authored request cap
                    // ends the pass before later rotated roots, including any
                    // unmatched resume prefixes, without inventing an error.
                    return Ok(None);
                }
                return Err(GraphWorkloadError(format!(
                    "graph full-pass recycle ended with {} ordered roots undrawn",
                    self.recycle_remaining.get()
                )));
            }
            let unmatched = self
                .prefix
                .iter()
                .enumerate()
                .filter(|(index, _)| !self.full_pass_used.borrow()[*index])
                .map(|(_, entry)| entry.plan.trace.id.clone())
                .collect::<Vec<_>>();
            if !unmatched.is_empty() {
                return Err(GraphWorkloadError(format!(
                    "graph full pass could not place warmup resume roots {unmatched:?} within \
                     the resolved admission budget"
                )));
            }
            return Ok(None);
        }
        if self.next_prefix.get() < self.prefix.len() {
            let index = self.next_prefix.get();
            self.next_prefix.set(index + 1);
            return self.resume_program(index).map(Some);
        }
        match &self.recycle {
            Some(recycle) => recycle.next_trace_with_template().await,
            None => Ok(None),
        }
    }
}

/// Resample local graph roots until the actual dispatched-wire cap is reached.
/// At most the authored request count of traces can be in flight ahead of the
/// worker counter. A zero-wire corpus stops only after every template this
/// source can reach (its worker-group partition when the inner source reports
/// one, otherwise every authored template) has completed at least once and all
/// admitted traces have settled. Any wire issued by any template disables this
/// all-zero-corpus guard.
pub struct WireCappedGraphTraceSource {
    pub inner: Rc<dyn GraphTraceSource>,
    pub budget: GraphRequestBudget,
    pub max_in_flight: u64,
    pub in_flight: Cell<u64>,
    pub template_indices: HashMap<String, usize>,
    pub unseen_templates: Cell<usize>,
    pub seen_templates: RefCell<Vec<bool>>,
    pub in_flight_templates: RefCell<HashMap<String, usize>>,
    pub completed: Notify,
}

impl WireCappedGraphTraceSource {
    pub fn new(
        inner: Rc<dyn GraphTraceSource>,
        budget: GraphRequestBudget,
        template_ids: Vec<String>,
    ) -> Self {
        let mut template_indices = HashMap::new();
        for template_id in template_ids {
            let index = template_indices.len();
            template_indices.entry(template_id).or_insert(index);
        }
        // Templates outside the source's reachable set (another worker group's
        // residue class) can never complete here, so they start out seen.
        let mut seen_templates = vec![false; template_indices.len()];
        if let Some(reachable) = inner.reachable_template_ids() {
            seen_templates.fill(true);
            for template_id in reachable {
                if let Some(&index) = template_indices.get(&template_id) {
                    seen_templates[index] = false;
                }
            }
        }
        let unseen_templates = seen_templates.iter().filter(|seen| !**seen).count();
        Self {
            inner,
            max_in_flight: budget.limit(),
            budget,
            in_flight: Cell::new(0),
            template_indices,
            unseen_templates: Cell::new(unseen_templates),
            seen_templates: RefCell::new(seen_templates),
            in_flight_templates: RefCell::new(HashMap::new()),
            completed: Notify::new(),
        }
    }
}

#[async_trait::async_trait(?Send)]
impl GraphTraceSource for WireCappedGraphTraceSource {
    fn trace_cancellation(&self, trace_id: &str) -> Option<TraceCancellation> {
        self.inner.trace_cancellation(trace_id)
    }

    async fn finish(&self) -> Result<(), GraphWorkloadError> {
        self.inner.finish().await
    }

    /// Forwarded, not defaulted: the wrapper adds no wait of its own that a
    /// drop could lose.
    ///
    /// It waits on `inner.next_trace_with_template()` and on its own
    /// `completed` `Notify`, and both are lossless to drop. The inner wait is
    /// the inner's own contract. The `Notify` wait is cancel-safe because
    /// `notify_one` re-delivers an unreceived notification to the next waiter
    /// (a dropped `Notified` forwards a permit it was handed but never
    /// consumed), and every counter the
    /// wrapper mutates is written synchronously before it returns a plan, with
    /// no await in between.
    ///
    /// Keeping the default `false` here would silently withdraw the wrapped
    /// source's declared cancel-safety whenever the wrapper is installed. The
    /// wrapper is installed by a DAG child request budget — `request_budget` is
    /// `Some` and no controller lane is bound — and a lazily planned stream
    /// phase is refused under such a budget, so a capped run would wait out a
    /// slot, startup offset, restart delay or anchor past its stop deadline and
    /// past `cancel()`.
    fn is_wait_cancel_safe(&self) -> bool {
        self.inner.is_wait_cancel_safe()
    }

    async fn next_trace(&self) -> Result<Option<GraphTraceProgram>, GraphWorkloadError> {
        loop {
            let notified = self.completed.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.budget.issued() >= self.budget.limit() {
                return Ok(None);
            }
            if self.unseen_templates.get() == 0 && self.budget.issued() == 0 {
                if self.in_flight.get() == 0 {
                    return Ok(None);
                }
                notified.await;
                continue;
            }
            if self.in_flight.get() < self.max_in_flight {
                let next = self.inner.next_trace_with_template().await?;
                if let Some((plan, template_id)) = next {
                    let Some(&index) = self.template_indices.get(&template_id) else {
                        return Err(GraphWorkloadError(
                            "graph source returned an unknown root template".into(),
                        ));
                    };
                    let mut active = self.in_flight_templates.borrow_mut();
                    if active.contains_key(&plan.profiling.trace.id) {
                        return Err(GraphWorkloadError(
                            "graph source reused an active trace identity".into(),
                        ));
                    }
                    active.insert(plan.profiling.trace.id.clone(), index);
                    drop(active);
                    self.in_flight.set(self.in_flight.get().saturating_add(1));
                    return Ok(Some(plan));
                }
                return Ok(None);
            }
            notified.await;
        }
    }

    fn on_trace_complete(&self, trace_id: &str) {
        self.inner.on_trace_complete(trace_id);
        let index = self.in_flight_templates.borrow_mut().remove(trace_id);
        if let Some(index) = index {
            self.in_flight.set(self.in_flight.get().saturating_sub(1));
            if self.budget.issued() == 0 {
                let mut seen = self.seen_templates.borrow_mut();
                if !seen[index] {
                    seen[index] = true;
                    self.unseen_templates.set(self.unseen_templates.get() - 1);
                }
            }
        } else {
            debug_assert!(
                false,
                "completed graph trace was not admitted by its source"
            );
        }
        self.completed.notify_one();
    }

    fn on_trace_abandoned(&self, trace_id: &str) {
        self.inner.on_trace_abandoned(trace_id);
        // An unspawned trace frees its in-flight slot but proves nothing about
        // its template, so it does not count toward the all-zero guard.
        if self
            .in_flight_templates
            .borrow_mut()
            .remove(trace_id)
            .is_some()
        {
            self.in_flight.set(self.in_flight.get().saturating_sub(1));
        }
        self.completed.notify_one();
    }
}

pub fn build_graph_program_source_for_partition(
    programs: Vec<GraphTraceProgram>,
    session_limit: Option<u64>,
    request_limit: Option<u64>,
    trace_instances: GraphTraceInstanceSequence,
    start_ordinal: u64,
    t_star: TStarWindow,
    partition: Option<ModuloWorkerGroupPartition>,
) -> Result<Rc<dyn GraphTraceSource>> {
    // Pressure and profiling resolve template order from the same sampling draw.
    Ok(match partition {
        Some(partition) if partition.worker_group_count() > 1 && request_limit.is_none() => {
            tracing::debug!(
                worker_group_id = partition.worker_group_id(),
                worker_group_count = partition.worker_group_count(),
                "graph phase using partitioned trace source for worker group"
            );
            // Keep the resumed cursor in the partitioned global ordinal space.
            Rc::new(
                PartitionedGraphTraceSource::new(
                    programs,
                    session_limit,
                    partition.worker_group_id(),
                    partition.worker_group_count(),
                )?
                .starting_at(start_ordinal)
                .with_instance_sequence(trace_instances)?
                .with_sampling(t_star.recycle_draw()),
            )
        }
        _ => Rc::new(
            CyclingGraphTraceSource::with_budgets_and_sequence(
                programs,
                session_limit,
                request_limit,
                trace_instances,
            )?
            .starting_at(start_ordinal)
            .with_sampling(t_star.recycle_draw()),
        ),
    })
}

/// Build the closed-loop stream source from each root's driver stream facts.
///
/// What this bounds is *root-session starts per slot*: a slot starts its next
/// root only after its current root's anchor (root-session final node)
/// settles. Neither requests nor traces in flight are bounded by it: a tree's
/// subagent fan-out adds concurrent requests, and background subagents may
/// outlive the anchor, so a slot's previous tree can still be running when
/// its successor starts.
pub fn build_stream_paced_source(
    clock: Rc<dyn Clock>,
    input: &GraphInputBundle,
    plans: Vec<GraphTracePlan>,
    board: StreamAnchorBoard,
    session_limit: Option<u64>,
    request_limit: Option<u64>,
    trace_instances: GraphTraceInstanceSequence,
) -> Result<Rc<dyn GraphTraceSource>> {
    let starts: HashMap<&str, &StreamStart> = input
        .programs
        .iter()
        .filter_map(|program| {
            program
                .driver
                .stream_start()
                .map(|start| (program.profiling.trace.id.as_str(), start))
        })
        .collect();
    let mut pacing: Option<StreamPacing> = None;
    let mut roots = Vec::with_capacity(plans.len());
    for plan in plans {
        let start = *starts.get(plan.trace.id.as_str()).ok_or_else(|| {
            anyhow!(
                "source_paced stream root {:?} carries no stream facts",
                plan.trace.id
            )
        })?;
        let shape = StreamPacing {
            concurrent_streams: usize::try_from(start.concurrent_streams)
                .context("concurrent stream count exceeds usize")?,
            startup_interval_ms: start.startup_interval_ms,
            start_deadline_ms: start.start_deadline_ms,
        };
        match pacing {
            None => pacing = Some(shape),
            Some(existing) => ensure!(
                existing == shape,
                "source_paced stream roots disagree on the phase stream shape"
            ),
        }
        roots.push(StreamRoot {
            tree_index: start.tree_index,
            restart_delay_ms: start.restart_delay_ms,
            anchor_node_id: start.anchor_node_id.clone(),
            program: RefCell::new(Some(GraphTraceProgram::static_graph(plan))),
        });
    }
    let pacing = pacing.ok_or_else(|| anyhow!("a source_paced stream phase has no roots"))?;
    let source = StreamPacedGraphTraceSource::new(clock, roots, pacing, board, trace_instances)
        .map_err(|error| anyhow!(error.0))?
        .with_limits(session_limit, request_limit);
    Ok(Rc::new(source))
}

pub fn build_graph_trace_source_for_partition(
    plans: Vec<GraphTracePlan>,
    session_limit: Option<u64>,
    request_limit: Option<u64>,
    trace_instances: GraphTraceInstanceSequence,
    start_ordinal: u64,
    t_star: TStarWindow,
    partition: Option<ModuloWorkerGroupPartition>,
) -> Result<Rc<dyn GraphTraceSource>> {
    build_graph_program_source_for_partition(
        plans
            .into_iter()
            .map(GraphTraceProgram::static_graph)
            .collect(),
        session_limit,
        request_limit,
        trace_instances,
        start_ordinal,
        t_star,
        partition,
    )
}

/// Resolve one phase's fresh trace instance sequence for this process.
///
/// A worker-group process in a distributed run (`worker_group_count > 1`)
/// strides the ordinal space — start `worker_group_id`, step
/// `worker_group_count` — so every take()-based arm (warmup pressure lanes,
/// resume fallbacks, request-bounded cyclers) mints group-disjoint phase-local
/// ordinals whose union across groups is the dense single-process space,
/// mirroring `PartitionedGraphTraceSource`'s interleave and the resume path's
/// `local * worker_group_count + worker_group_id` global ordinals. The
/// single-process or absent-partition case keeps the dense (start 0, step 1)
/// ordinal space. The backend authority resolves the partition once;
/// numbering, autonomous sources and warmup resumes share that same selection.
/// Only native-environment authority consults process identity.
pub fn trace_instance_sequence_for_partition(
    partition: Option<ModuloWorkerGroupPartition>,
) -> Result<GraphTraceInstanceSequence> {
    match partition.filter(|partition| partition.worker_group_count() > 1) {
        Some(partition) => Ok(GraphTraceInstanceSequence::with_stride(
            u64::from(partition.worker_group_id()),
            u64::from(partition.worker_group_count()),
        )?),
        None => Ok(GraphTraceInstanceSequence::default()),
    }
}
