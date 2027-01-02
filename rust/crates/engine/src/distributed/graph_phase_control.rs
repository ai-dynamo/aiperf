// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded controller bookkeeping for graph lifecycle and node-target directives.
//! Each registered worker group owns one readiness/ack slot; phase identifiers
//! from the wire never create map entries. Node caps use the same modulo-residue
//! partition and one-slot floor as autonomous worker-group envelopes.

use aiperf_core::model::distributed::{owned_positions, owned_slot_cap};
use serde::Serialize;

use super::credit::protocol::WorkerGroupCreditEvent;

/// The graph phase's work authority, independent of its semantic warmup/profiling label.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphPhaseMode {
    /// Worker groups execute and finalize their own warmup loops, without credits.
    WarmupDirective,
    /// The controller issues one ticket per complete graph trace session.
    TraceCredits,
}

#[derive(Debug, thiserror::Error)]
#[error("graph phase control: {0}")]
pub(super) struct GraphControlError(pub(super) String);

#[derive(Clone, Debug, Serialize)]
pub(super) struct NodeTargetBatch {
    pub(super) phase: u32,
    pub(super) generation: u64,
    pub(super) authored_target: u32,
    pub(super) worker_group_limits: Vec<u32>,
    pub(super) effective_configured_capacity: u64,
    pub(super) floor_applied: bool,
}

#[derive(Clone, Debug, Serialize)]
pub(super) struct GraphPrefillStatus {
    pub(super) policy: &'static str,
    pub(super) exact_fleet_admission: bool,
    pub(super) capacity_scope: &'static str,
    pub(super) evicted_worker_group_ids: Vec<u32>,
    #[serde(flatten)]
    pub(super) latest: NodeTargetBatch,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) floor_witness: Option<NodeTargetBatch>,
}

pub(super) enum GraphBarrier {
    Ready,
    Warmup,
    NodeTargets,
    Windows,
}

pub(super) struct GraphPhaseCoordinator {
    phase: u32,
    mode: GraphPhaseMode,
    ready: Vec<Option<u32>>,
    completed: Vec<Option<bool>>,
    applied: Vec<bool>,
    flushed: Vec<bool>,
    flush_requested: bool,
    /// Run-lifetime liveness evictions. Graph directives are not replayable, so
    /// the issuer also fences the router against reconnecting evicted members.
    evicted: Vec<bool>,
    generation: u64,
    pending: Option<NodeTargetBatch>,
    latest_target: Option<u32>,
    floor_witness: Option<NodeTargetBatch>,
}

impl GraphPhaseCoordinator {
    pub(super) fn new(groups: u32) -> Result<Self, GraphControlError> {
        if groups == 0 {
            return Err(GraphControlError("empty worker-group topology".into()));
        }
        let groups = groups as usize;
        Ok(Self {
            phase: 0,
            mode: GraphPhaseMode::TraceCredits,
            ready: vec![None; groups],
            completed: vec![None; groups],
            applied: vec![false; groups],
            flushed: vec![false; groups],
            flush_requested: false,
            evicted: vec![false; groups],
            generation: 0,
            pending: None,
            latest_target: None,
            floor_witness: None,
        })
    }

    pub(super) fn begin(&mut self, phase: u32, mode: GraphPhaseMode) {
        self.phase = phase;
        self.mode = mode;
        self.completed.fill(None);
        self.applied.fill(false);
        self.flushed.fill(false);
        self.flush_requested = false;
        self.pending = None;
        self.latest_target = None;
        self.floor_witness = None;
    }

    pub(super) fn observe(
        &mut self,
        group: u32,
        event: &WorkerGroupCreditEvent,
    ) -> Result<(), GraphControlError> {
        let group = group as usize;
        if group >= self.ready.len() {
            return Err(GraphControlError("foreign worker group".into()));
        }
        match event {
            WorkerGroupCreditEvent::GraphPhaseReady { phase, .. } => {
                if *phase > self.phase.saturating_add(1) {
                    return Err(GraphControlError(
                        "readiness skipped a phase boundary".into(),
                    ));
                }
                if self.ready[group].is_none_or(|previous| *phase >= previous) {
                    self.ready[group] = Some(*phase);
                }
            }
            WorkerGroupCreditEvent::GraphWarmupCompleted {
                phase, successful, ..
            } => {
                if *phase < self.phase {
                    return Ok(());
                }
                if *phase != self.phase || self.mode != GraphPhaseMode::WarmupDirective {
                    return Err(GraphControlError(
                        "warmup completion names the wrong phase authority".into(),
                    ));
                }
                if self.completed[group].is_some_and(|previous| previous != *successful) {
                    return Err(GraphControlError(
                        "warmup completion changed its result".into(),
                    ));
                }
                self.completed[group] = Some(*successful);
            }
            WorkerGroupCreditEvent::GraphPrefillApplied {
                phase,
                generation,
                limit,
                ..
            } => {
                if *phase < self.phase {
                    return Ok(());
                }
                let Some(pending) = self.pending.as_ref() else {
                    if *phase == self.phase
                        && self.latest_target.is_some()
                        && *generation <= self.generation
                    {
                        return Ok(()); // Already completed target; never advances a later barrier.
                    }
                    return Err(GraphControlError(
                        "unsolicited node-target acknowledgement".into(),
                    ));
                };
                if *generation < pending.generation {
                    return Ok(());
                }
                if *phase != self.phase
                    || *generation != pending.generation
                    || *limit != pending.worker_group_limits[group]
                {
                    return Err(GraphControlError(
                        "node-target acknowledgement differs from the emitted directive".into(),
                    ));
                }
                self.applied[group] = true;
            }
            WorkerGroupCreditEvent::GraphWindowFlushed { phase, .. } => {
                if *phase < self.phase {
                    return Ok(());
                }
                if *phase != self.phase || self.mode != GraphPhaseMode::TraceCredits {
                    return Err(GraphControlError(
                        "window flush names the wrong graph phase".into(),
                    ));
                }
                if !self.flush_requested {
                    return Err(GraphControlError(
                        "unsolicited final-window flush acknowledgement".into(),
                    ));
                }
                self.flushed[group] = true;
            }
            _ => {}
        }
        Ok(())
    }

    pub(super) fn satisfied(&self, barrier: &GraphBarrier) -> Result<bool, GraphControlError> {
        match barrier {
            GraphBarrier::Ready => {
                if self.ready.iter().flatten().any(|phase| *phase > self.phase) {
                    return Err(GraphControlError(
                        "worker group advanced before the active phase was ready".into(),
                    ));
                }
                Ok(self.ready())
            }
            GraphBarrier::Warmup => self.completed(),
            GraphBarrier::NodeTargets => Ok(self.applied()),
            GraphBarrier::Windows => Ok(self.flushed()),
        }
    }

    /// Exclude one liveness-evicted member from graph acknowledgement barriers.
    /// Its records remain missing and are reported by the issuer outcome;
    /// awaiting another directive from the evicted incarnation cannot succeed.
    /// When every member is evicted, the issuer's no-routable-group guard still
    /// fails the phase: a vacuously satisfied barrier is not a successful run.
    pub(super) fn evict(&mut self, group: u32) -> Result<(), GraphControlError> {
        let group = group as usize;
        let Some(evicted) = self.evicted.get_mut(group) else {
            return Err(GraphControlError("foreign worker group".into()));
        };
        *evicted = true;
        Ok(())
    }

    pub(super) fn is_evicted(&self, group: u32) -> bool {
        self.evicted.get(group as usize).copied().unwrap_or(false)
    }

    /// Number of groups whose graph directives and acknowledgements remain
    /// authoritative. Unlike registration, this includes an unexcused loss so
    /// directive validation cannot silently omit it.
    pub(super) fn unevicted_group_count(&self) -> usize {
        self.evicted.iter().filter(|evicted| !**evicted).count()
    }

    pub(super) fn ready(&self) -> bool {
        self.ready
            .iter()
            .zip(&self.evicted)
            .all(|(phase, evicted)| *evicted || *phase == Some(self.phase))
    }
    pub(super) fn completed(&self) -> Result<bool, GraphControlError> {
        // Eviction excuses an absent acknowledgement, never a failure the
        // member already reported before its eviction.
        if self.completed.contains(&Some(false)) {
            return Err(GraphControlError(
                "a worker group failed warmup finalization".into(),
            ));
        }
        Ok(self
            .completed
            .iter()
            .zip(&self.evicted)
            .all(|(result, evicted)| *evicted || *result == Some(true)))
    }
    pub(super) fn applied(&self) -> bool {
        self.applied
            .iter()
            .zip(&self.evicted)
            .all(|(value, evicted)| *evicted || *value)
    }
    pub(super) fn request_window_flush(&mut self) -> Result<(), GraphControlError> {
        if self.mode != GraphPhaseMode::TraceCredits || self.flush_requested {
            return Err(GraphControlError(
                "final-window flush requires an unflushed credit phase".into(),
            ));
        }
        self.flushed.fill(false);
        self.flush_requested = true;
        Ok(())
    }

    pub(super) fn flushed(&self) -> bool {
        self.flush_requested
            && self
                .flushed
                .iter()
                .zip(&self.evicted)
                .all(|(value, evicted)| *evicted || *value)
    }
    pub(super) fn target_changed(&self, target: u32) -> bool {
        self.latest_target != Some(target)
    }

    /// Sum only caps that non-evicted groups can enforce. The vector retains
    /// the original topology for wire compatibility; its computed status does
    /// not count capacity that can no longer receive a directive.
    pub(super) fn effective_capacity(&self, limits: &[u32]) -> u64 {
        limits
            .iter()
            .enumerate()
            .filter(|(group, _)| !self.is_evicted(*group as u32))
            .map(|(_, limit)| u64::from(*limit))
            .sum()
    }

    /// Whether the one-slot floor changed the effective target on a surviving
    /// group. Floors on evicted groups are not enforceable either.
    pub(super) fn has_floored_active_slots(&self, target: u32) -> bool {
        let groups = self.ready.len() as u32;
        (0..groups)
            .filter(|group| !self.is_evicted(*group))
            .any(|group| owned_positions(u64::from(target), group, groups) == 0)
    }

    pub(super) fn prepare_target(
        &mut self,
        target: u32,
    ) -> Result<NodeTargetBatch, GraphControlError> {
        if target == 0 || self.mode != GraphPhaseMode::TraceCredits {
            return Err(GraphControlError(
                "node target requires a positive credit-phase target".into(),
            ));
        }
        self.generation = self
            .generation
            .checked_add(1)
            .ok_or_else(|| GraphControlError("node-target generation exhausted".into()))?;
        let groups = self.ready.len() as u32;
        let limits: Vec<u32> = (0..groups)
            .map(|group| owned_slot_cap(target, group, groups))
            .collect();
        let batch = NodeTargetBatch {
            phase: self.phase,
            generation: self.generation,
            authored_target: target,
            // Only registered survivors receive this batch, so capacity on an
            // evicted member is not enforceable and must not inflate status.
            effective_configured_capacity: self.effective_capacity(&limits),
            floor_applied: self.has_floored_active_slots(target),
            worker_group_limits: limits,
        };
        self.pending = Some(batch.clone());
        self.applied.fill(false);
        Ok(batch)
    }

    /// Bring a pending target's survivor-dependent status up to its final
    /// acknowledgement frontier. Eviction can happen after preparation but
    /// before every surviving acknowledgement arrives.
    fn refresh_pending_capacity(&mut self) {
        let Some(pending) = self.pending.as_ref() else {
            return;
        };
        let capacity = self.effective_capacity(&pending.worker_group_limits);
        let floor_applied = self.has_floored_active_slots(pending.authored_target);
        if let Some(pending) = self.pending.as_mut() {
            pending.effective_configured_capacity = capacity;
            pending.floor_applied = floor_applied;
        }
    }

    pub(super) fn evicted_worker_group_ids(&self) -> Vec<u32> {
        self.evicted
            .iter()
            .enumerate()
            .filter_map(|(group, evicted)| evicted.then_some(group as u32))
            .collect()
    }

    /// The phase summary is finalized once; immutable generation snapshots keep
    /// their acknowledgement-time capacities and explicitly name that scope.
    pub(super) fn finalize_status(&self, status: &mut GraphPrefillStatus) {
        status.capacity_scope = "surviving_worker_groups_at_phase_finalization";
        status.evicted_worker_group_ids = self.evicted_worker_group_ids();
        status.latest.effective_configured_capacity =
            self.effective_capacity(&status.latest.worker_group_limits);
        status.latest.floor_applied = self.has_floored_active_slots(status.latest.authored_target);
    }

    pub(super) fn finish_target(&mut self) -> Result<GraphPrefillStatus, GraphControlError> {
        self.refresh_pending_capacity();
        if !self.applied() {
            return Err(GraphControlError(
                "node-target acknowledgement is incomplete".into(),
            ));
        }
        let latest = self
            .pending
            .take()
            .ok_or_else(|| GraphControlError("no node-target directive is pending".into()))?;
        self.latest_target = Some(latest.authored_target);
        if latest.floor_applied {
            self.floor_witness = Some(latest.clone());
        }
        Ok(GraphPrefillStatus {
            policy: "partitioned_worker_group_node_caps",
            exact_fleet_admission: false,
            capacity_scope: "surviving_worker_groups_at_generation_acknowledgement",
            evicted_worker_group_ids: self.evicted_worker_group_ids(),
            latest,
            floor_witness: self.floor_witness.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::credit::protocol::worker_group_worker_id;
    use super::*;
    use aiperf_workloads::routing::ids::Tick;

    fn applied(group: u32, batch: &NodeTargetBatch, limit: u32) -> WorkerGroupCreditEvent {
        WorkerGroupCreditEvent::GraphPrefillApplied {
            worker: worker_group_worker_id(group),
            phase: batch.phase,
            generation: batch.generation,
            limit,
            at: Tick(0),
        }
    }

    #[test]
    fn phase_final_capacity_does_not_reuse_a_pre_eviction_generation_snapshot() {
        let mut state = GraphPhaseCoordinator::new(2).unwrap();
        state.begin(0, GraphPhaseMode::TraceCredits);
        let batch = state.prepare_target(1).unwrap();
        for group in 0..2 {
            state
                .observe(
                    group,
                    &applied(group, &batch, batch.worker_group_limits[group as usize]),
                )
                .unwrap();
        }
        let mut status = state.finish_target().unwrap();
        let generation = serde_json::to_value(&status).unwrap();
        assert_eq!(generation["effective_configured_capacity"], 2);
        assert_eq!(generation["floor_applied"], true);
        state.evict(1).unwrap();
        state.finalize_status(&mut status);
        let final_status = serde_json::to_value(&status).unwrap();
        assert_eq!(final_status["effective_configured_capacity"], 1);
        assert_eq!(final_status["floor_applied"], false);
        assert_eq!(
            final_status["evicted_worker_group_ids"],
            serde_json::json!([1])
        );
        assert_eq!(
            final_status["capacity_scope"],
            "surviving_worker_groups_at_phase_finalization"
        );
        assert_eq!(
            generation["capacity_scope"],
            "surviving_worker_groups_at_generation_acknowledgement"
        );
        assert_eq!(
            generation["effective_configured_capacity"], 2,
            "immutable history remains explicitly generation-scoped"
        );
    }

    #[test]
    fn graph_final_window_early_ack_does_not_satisfy_the_barrier() {
        let mut state = GraphPhaseCoordinator::new(2).unwrap();
        state.begin(0, GraphPhaseMode::TraceCredits);
        for group in 0..2 {
            let _ = state.observe(
                group,
                &WorkerGroupCreditEvent::GraphWindowFlushed {
                    worker: worker_group_worker_id(group),
                    phase: 0,
                    at: Tick(0),
                },
            );
        }
        assert!(!state.satisfied(&GraphBarrier::Windows).unwrap());
        state.request_window_flush().unwrap();
        for group in 0..2 {
            assert!(!state.satisfied(&GraphBarrier::Windows).unwrap());
            state
                .observe(
                    group,
                    &WorkerGroupCreditEvent::GraphWindowFlushed {
                        worker: worker_group_worker_id(group),
                        phase: 0,
                        at: Tick(0),
                    },
                )
                .unwrap();
        }
        assert!(state.satisfied(&GraphBarrier::Windows).unwrap());
        state.begin(1, GraphPhaseMode::TraceCredits);
        assert!(!state.satisfied(&GraphBarrier::Windows).unwrap());
        let early = WorkerGroupCreditEvent::GraphWindowFlushed {
            worker: worker_group_worker_id(0),
            phase: 1,
            at: Tick(0),
        };
        assert!(state.observe(0, &early).is_err());
        assert!(!state.satisfied(&GraphBarrier::Windows).unwrap());
    }

    #[test]
    fn graph_node_vectors_match_residue_partition_and_expose_floor() {
        for (target, groups, expected, sum, floor) in
            [(1, 3, vec![1, 1, 1], 3, true), (5, 2, vec![3, 2], 5, false)]
        {
            let mut state = GraphPhaseCoordinator::new(groups).unwrap();
            state.begin(0, GraphPhaseMode::TraceCredits);
            let batch = state.prepare_target(target).unwrap();
            assert_eq!(batch.worker_group_limits, expected);
            assert_eq!(batch.effective_configured_capacity, sum);
            assert_eq!(batch.floor_applied, floor);
            assert!(
                state.finish_target().is_err(),
                "emission alone is not application"
            );
            for group in 0..groups {
                state
                    .observe(group, &applied(group, &batch, expected[group as usize]))
                    .unwrap();
            }
            let status = state.finish_target().unwrap();
            assert!(!status.exact_fleet_admission);
            assert_eq!(status.floor_witness.is_some(), floor);
        }
    }

    #[test]
    fn graph_node_ack_wrong_limit_never_advances_the_barrier() {
        let mut state = GraphPhaseCoordinator::new(2).unwrap();
        state.begin(0, GraphPhaseMode::TraceCredits);
        let batch = state.prepare_target(5).unwrap();
        assert!(state.observe(0, &applied(0, &batch, 5)).is_err());
        assert!(!state.applied());
    }

    #[test]
    fn graph_warmup_requires_successful_finalization_from_every_group() {
        let mut state = GraphPhaseCoordinator::new(2).unwrap();
        state.begin(0, GraphPhaseMode::WarmupDirective);
        state
            .observe(
                0,
                &WorkerGroupCreditEvent::GraphWarmupCompleted {
                    worker: worker_group_worker_id(0),
                    phase: 0,
                    successful: true,
                    at: Tick(0),
                },
            )
            .unwrap();
        assert!(!state.completed().unwrap());
        state
            .observe(
                1,
                &WorkerGroupCreditEvent::GraphWarmupCompleted {
                    worker: worker_group_worker_id(1),
                    phase: 0,
                    successful: false,
                    at: Tick(0),
                },
            )
            .unwrap();
        assert!(state.completed().is_err());
        assert!(state.prepare_target(1).is_err());
    }

    #[test]
    fn graph_readiness_cannot_allocate_or_skip_arbitrary_phase_ids() {
        let mut state = GraphPhaseCoordinator::new(2).unwrap();
        assert!(
            state
                .observe(
                    0,
                    &WorkerGroupCreditEvent::GraphPhaseReady {
                        worker: worker_group_worker_id(0),
                        phase: u32::MAX,
                        at: Tick(0),
                    }
                )
                .is_err()
        );
        assert_eq!(state.ready.len(), 2);
        assert!(!state.ready());
    }

    #[test]
    fn graph_duplicate_and_stale_acks_never_grow_or_regress_member_state() {
        let mut state = GraphPhaseCoordinator::new(2).unwrap();
        state.begin(0, GraphPhaseMode::TraceCredits);

        // An acknowledgement before any directive is emitted is rejected.
        let mut early = GraphPhaseCoordinator::new(2).unwrap();
        early.begin(0, GraphPhaseMode::TraceCredits);
        let unsolicited = WorkerGroupCreditEvent::GraphPrefillApplied {
            worker: worker_group_worker_id(0),
            phase: 0,
            generation: 1,
            limit: 2,
            at: Tick(0),
        };
        assert!(early.observe(0, &unsolicited).is_err());

        let batch = state.prepare_target(4).unwrap();
        let limit0 = batch.worker_group_limits[0];
        let limit1 = batch.worker_group_limits[1];
        // A duplicate exact ack is idempotent: the barrier still waits for the
        // other member, and no new state is created.
        state.observe(0, &applied(0, &batch, limit0)).unwrap();
        state.observe(0, &applied(0, &batch, limit0)).unwrap();
        assert!(!state.applied());
        // A foreign member is rejected without touching the map (the per-group
        // slots were allocated once at construction).
        assert!(state.observe(9, &applied(9, &batch, limit0)).is_err());
        assert!(!state.applied());
        state.observe(1, &applied(1, &batch, limit1)).unwrap();
        assert!(state.applied());
        let status = state.finish_target().unwrap();
        // A late duplicate of the completed directive is ignored (stale
        // generation), never an error and never re-opens the barrier.
        state.observe(0, &applied(0, &batch, limit0)).unwrap();
        assert_eq!(status.latest.authored_target, 4);

        // A new directive supersedes: the old generation can no longer satisfy
        // the barrier, and at most one directive is ever pending.
        let next = state.prepare_target(2).unwrap();
        assert!(next.generation > batch.generation);
        state.observe(0, &applied(0, &batch, limit0)).unwrap();
        assert!(!state.applied(), "stale generation cannot apply");
        let next_limit0 = next.worker_group_limits[0];
        let next_limit1 = next.worker_group_limits[1];
        state.observe(0, &applied(0, &next, next_limit0)).unwrap();
        state.observe(1, &applied(1, &next, next_limit1)).unwrap();
        assert!(state.applied());
        state.finish_target().unwrap();
    }

    #[test]
    fn graph_flush_is_once_per_phase_and_stale_flush_acks_are_ignored() {
        let mut state = GraphPhaseCoordinator::new(1).unwrap();
        state.begin(0, GraphPhaseMode::TraceCredits);
        state.request_window_flush().unwrap();
        // The request is once per phase: a second one is rejected outright.
        assert!(state.request_window_flush().is_err());
        let flush = |phase| WorkerGroupCreditEvent::GraphWindowFlushed {
            worker: worker_group_worker_id(0),
            phase,
            at: Tick(0),
        };
        // A duplicate ack for the requested flush is idempotent.
        state.observe(0, &flush(0)).unwrap();
        state.observe(0, &flush(0)).unwrap();
        assert!(state.satisfied(&GraphBarrier::Windows).unwrap());

        // The next phase resets the barrier; a stale flush from the previous
        // phase is ignored, and nothing is satisfied until a new request.
        state.begin(1, GraphPhaseMode::TraceCredits);
        assert!(!state.satisfied(&GraphBarrier::Windows).unwrap());
        state.observe(0, &flush(0)).unwrap();
        assert!(!state.satisfied(&GraphBarrier::Windows).unwrap());
    }

    #[test]
    fn graph_readiness_duplicates_and_stale_phases_are_idempotent() {
        let mut state = GraphPhaseCoordinator::new(1).unwrap();
        let ready = |phase| WorkerGroupCreditEvent::GraphPhaseReady {
            worker: worker_group_worker_id(0),
            phase,
            at: Tick(0),
        };
        // A duplicate readiness announcement for the current phase is a no-op.
        state.observe(0, &ready(0)).unwrap();
        state.observe(0, &ready(0)).unwrap();
        assert!(state.ready());
        // After the phase advances, the stale readiness is ignored (no error,
        // no regression): the barrier demands the new phase's announcement.
        state.begin(1, GraphPhaseMode::TraceCredits);
        assert!(!state.ready());
        state.observe(0, &ready(0)).unwrap();
        assert!(!state.ready());
        state.observe(0, &ready(1)).unwrap();
        assert!(state.ready());
    }

    #[test]
    fn an_evicted_group_is_excused_from_every_graph_barrier_across_phases() {
        let mut state = GraphPhaseCoordinator::new(2).unwrap();
        state.begin(0, GraphPhaseMode::WarmupDirective);
        state
            .observe(
                0,
                &WorkerGroupCreditEvent::GraphWarmupCompleted {
                    worker: worker_group_worker_id(0),
                    phase: 0,
                    successful: true,
                    at: Tick(0),
                },
            )
            .unwrap();
        assert!(!state.completed().unwrap());

        state.evict(1).unwrap();
        assert!(state.is_evicted(1));
        assert!(!state.is_evicted(0));
        assert_eq!(state.unevicted_group_count(), 1);
        assert!(state.completed().unwrap());
        assert!(state.evict(9).is_err());

        state.begin(1, GraphPhaseMode::TraceCredits);
        state
            .observe(
                0,
                &WorkerGroupCreditEvent::GraphPhaseReady {
                    worker: worker_group_worker_id(0),
                    phase: 1,
                    at: Tick(0),
                },
            )
            .unwrap();
        assert!(state.ready());

        let batch = state.prepare_target(4).unwrap();
        assert_eq!(
            batch.effective_configured_capacity,
            u64::from(batch.worker_group_limits[0]),
            "an evicted member's cap is not enforceable fleet capacity"
        );
        state
            .observe(0, &applied(0, &batch, batch.worker_group_limits[0]))
            .unwrap();
        assert!(state.applied());
        state.finish_target().unwrap();

        state.request_window_flush().unwrap();
        state
            .observe(
                0,
                &WorkerGroupCreditEvent::GraphWindowFlushed {
                    worker: worker_group_worker_id(0),
                    phase: 1,
                    at: Tick(0),
                },
            )
            .unwrap();
        assert!(state.flushed());
    }

    #[test]
    fn capacity_is_recomputed_when_eviction_races_a_pending_target() {
        let mut state = GraphPhaseCoordinator::new(2).unwrap();
        state.begin(0, GraphPhaseMode::TraceCredits);
        let batch = state.prepare_target(4).unwrap();
        assert_eq!(batch.effective_configured_capacity, 4);

        state.evict(1).unwrap();
        state
            .observe(0, &applied(0, &batch, batch.worker_group_limits[0]))
            .unwrap();
        let status = state.finish_target().unwrap();
        assert_eq!(status.latest.effective_configured_capacity, 2);

        let mut floored = GraphPhaseCoordinator::new(2).unwrap();
        floored.begin(0, GraphPhaseMode::TraceCredits);
        let batch = floored.prepare_target(1).unwrap();
        assert!(batch.floor_applied);
        floored.evict(1).unwrap();
        floored
            .observe(0, &applied(0, &batch, batch.worker_group_limits[0]))
            .unwrap();
        let status = floored.finish_target().unwrap();
        assert_eq!(status.latest.effective_configured_capacity, 1);
        assert!(!status.latest.floor_applied);
    }
}
