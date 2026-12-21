// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The controller's lane driver for the graph engine's AgentPerf v2 loop.
//!
//! # Shape
//!
//! ```text
//! GraphLoopCursor ── lane instance (credit) ──▶ worker group (rebuilds, stamps, records)
//!      ▲  ▲                                          │
//!      │  └──── Return (trace terminal: lane free) ◀─┤
//!      └────── GraphLoopSlicePassed (lane retired) ◀─┘
//! ```
//!
//! The single-process driver (`aiperf_workloads::graph::phase::loop_replay`'s
//! `LoopReplay`) and this cursor make the same decisions in the same order:
//! WARMUP yields every lane's primer in lane order and ends after every primer
//! settles; PROFILING reopens the shared lanes and each free lane takes its
//! next instance, the
//! lane's chopped first replay (continuing its primer's identity) and after
//! it the next root of its loop, one cursor advance per recycle. A lane is
//! retired on the first report that a node recorded past its slice returned;
//! once every lane is retired the cursor yields nothing more and the issuer
//! tells every worker group to finish the loop (truncate in-flight traces and
//! drain what is on the wire, with no grace).
//!
//! What crosses the wire is only the lane instance's identity
//! ([`GraphLoopInstance`]); each worker group rebuilds and stamps the instance
//! from its own lowering of the same source, refusing an instance of a
//! different loop by its digest.
//!
//! # Residual difference from one process
//!
//! A single process retires a lane synchronously with the node return. Here
//! the report crosses the credit lane, so a lane freed in that window can be
//! issued one more instance before the controller learns the loop finished.
//! Such an instance belongs to a lane already past its slice, so its nodes are
//! stamped outside every slice: it adds unmeasured load at the finish, never a
//! measured request, and the finish truncates it.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::rc::Rc;

use crate::kernel::distributed_hooks::DistributedGraphLoopFacts;
use aiperf_workloads::routing::events::CreditReturnKind;
use aiperf_workloads::routing::ids::CorrelationId;
use aiperf_workloads::scheduling::credit_work::graph_loop::{
    GraphLoopInstance, GraphLoopInstanceKind,
};

use super::credit::issuer::{
    ConversationCursor, CreditIssuerError, CursorAdmission, PlannedCredit,
};

/// The lane driver's state, shared by the phase's cursor and the issuer that
/// feeds it slice reports.
#[derive(Debug)]
pub(crate) struct GraphLoopLanes {
    loop_digest: [u8; 32],
    lane_count: usize,
    /// Lanes whose primer is not yet yielded, in lane order.
    pending_primers: VecDeque<u32>,
    /// Primers yielded but not yet settled.
    primers_in_flight: usize,
    /// Each primed lane's primer credit index, continued by its first replay.
    primer_credit_index: HashMap<u32, u64>,
    /// Lanes ready for their next instance, in the order they freed.
    free_lanes: VecDeque<u32>,
    /// Each lane's loop advances so far: its next replay's cursor position.
    advances: Vec<u64>,
    /// Lanes that have not yet passed their slice.
    lanes_in_slice: BTreeSet<u32>,
    /// A drawn credit the issuer could not place, returned first.
    returned: Option<PlannedCredit>,
    /// The worker groups each lane's replay instances were placed on: only
    /// one of them can report the lane past its slice.
    lane_groups: HashMap<u32, BTreeSet<u32>>,
}

impl GraphLoopLanes {
    /// Every lane starts free at its entry and in its slice.
    pub(crate) fn new(facts: &DistributedGraphLoopFacts) -> Result<Self, CreditIssuerError> {
        let lane_count = facts.primed_lanes.len();
        let lanes = u32::try_from(lane_count)
            .ok()
            .filter(|lanes| {
                *lanes > 0
                    && *lanes <= aiperf_workloads::scheduling::credit_work::graph_loop::MAX_GRAPH_LOOP_LANES
            })
            .ok_or_else(|| {
                CreditIssuerError::Actuator(format!(
                    "the graph loop lays out {lane_count} lane(s); it needs between one and {}",
                    aiperf_workloads::scheduling::credit_work::graph_loop::MAX_GRAPH_LOOP_LANES
                ))
            })?;
        Ok(Self {
            loop_digest: facts.loop_digest,
            lane_count,
            pending_primers: (0..lanes)
                .filter(|lane| facts.primed_lanes[*lane as usize])
                .collect(),
            primers_in_flight: 0,
            primer_credit_index: HashMap::new(),
            free_lanes: (0..lanes).collect(),
            advances: vec![0; lane_count],
            lanes_in_slice: (0..lanes).collect(),
            returned: None,
            lane_groups: HashMap::new(),
        })
    }

    /// Number of loop lanes.
    pub(crate) fn lane_count(&self) -> usize {
        self.lane_count
    }

    /// Lanes that have not yet passed their slice.
    pub(crate) fn unfinished_slices(&self) -> usize {
        self.lanes_in_slice.len()
    }

    /// Whether every lane passed its slice.
    pub(crate) fn is_finished(&self) -> bool {
        self.lanes_in_slice.is_empty()
    }

    /// Worker group `worker_group_id` reported that `lane` passed its slice
    /// (oracle `_finish_lane_past_its_slice`). Returns whether this retired
    /// the lane. A report for a lane the group never ran a replay of is an
    /// integrity fault: no node of that lane executed there.
    pub(crate) fn slice_passed(
        &mut self,
        lane: u32,
        worker_group_id: u32,
    ) -> Result<bool, CreditIssuerError> {
        if !self
            .lane_groups
            .get(&lane)
            .is_some_and(|groups| groups.contains(&worker_group_id))
        {
            return Err(CreditIssuerError::Actuator(format!(
                "worker group {worker_group_id} reported graph loop lane {lane} past its slice, \
                 but no replay of that lane was placed on it (the loop has {} lane(s))",
                self.lane_count
            )));
        }
        if !self.lanes_in_slice.remove(&lane) {
            return Ok(false);
        }
        let left = self.lanes_in_slice.len();
        tracing::info!(
            lane,
            left,
            "Loop: lane {lane} passed its slice, {left} left"
        );
        Ok(true)
    }

    fn planned(&self, lane: u32, kind: GraphLoopInstanceKind) -> PlannedCredit {
        let name = match kind {
            GraphLoopInstanceKind::Primer => format!("graph-loop-lane-{lane}-primer"),
            GraphLoopInstanceKind::Replay { advances, .. } => {
                format!("graph-loop-lane-{lane}-replay-{advances}")
            }
        };
        PlannedCredit {
            cache_bust: None,
            // A fresh routing key per instance and a final turn: placement is
            // per lane instance and no sticky binding outlives it.
            x_correlation_id: CorrelationId::from(name),
            conversation_index: u64::from(lane),
            turn_index: 0,
            is_final_turn: true,
            agentic: None,
            graph_loop: Some(GraphLoopInstance {
                lane,
                kind,
                loop_digest: self.loop_digest,
            }),
        }
    }

    /// PROFILING reopens the lanes only past the WARMUP barrier: every primer
    /// issued and settled (a primer drawn but handed back unplaced is still
    /// counted in flight, from its draw). A profiling phase that opened
    /// earlier would either issue a primer under PROFILING (which every worker
    /// group refuses) or replay a lane before its primer settled, so it fails
    /// here instead. The issuer opens PROFILING only once WARMUP ended with
    /// nothing in flight or ready, so a healthy run always passes.
    pub(crate) fn reopen_for_profiling(&self) -> Result<(), CreditIssuerError> {
        if self.pending_primers.is_empty() && self.primers_in_flight == 0 {
            return Ok(());
        }
        Err(CreditIssuerError::Actuator(format!(
            "the agentperf-v2 graph loop's PROFILING phase opened before its WARMUP barrier: \
             {} primer(s) never issued, {} still in flight",
            self.pending_primers.len(),
            self.primers_in_flight,
        )))
    }

    fn next(&mut self, is_warmup: bool) -> Option<PlannedCredit> {
        if let Some(returned) = self.returned.take() {
            return Some(returned);
        }
        // Primers belong exclusively to WARMUP; PROFILING never adopts one
        // ([`Self::reopen_for_profiling`] refuses a phase that would).
        if is_warmup {
            let lane = self.pending_primers.pop_front()?;
            self.primers_in_flight += 1;
            return Some(self.planned(lane, GraphLoopInstanceKind::Primer));
        }
        // The oracle starts profiling only after every priming request returned.
        if self.primers_in_flight > 0 || self.is_finished() {
            return None;
        }
        let lane = self.free_lanes.pop_front()?;
        let slot = &mut self.advances[lane as usize];
        let advances = *slot;
        *slot += 1;
        let continues_primer = if advances == 0 {
            self.primer_credit_index.get(&lane).copied()
        } else {
            None
        };
        Some(self.planned(
            lane,
            GraphLoopInstanceKind::Replay {
                advances,
                continues_primer,
            },
        ))
    }
}

/// The phase's [`ConversationCursor`] over the shared [`GraphLoopLanes`].
pub(crate) struct GraphLoopCursor {
    lanes: Rc<RefCell<GraphLoopLanes>>,
    is_warmup: bool,
}

impl GraphLoopCursor {
    /// Drive `lanes` as this phase's cursor.
    pub(crate) fn new(lanes: Rc<RefCell<GraphLoopLanes>>, is_warmup: bool) -> Self {
        Self { lanes, is_warmup }
    }
}

impl ConversationCursor for GraphLoopCursor {
    fn next_credit(
        &mut self,
        _admission: CursorAdmission,
    ) -> Result<Option<PlannedCredit>, CreditIssuerError> {
        Ok(self.lanes.borrow_mut().next(self.is_warmup))
    }

    fn return_unplaced(&mut self, credit: PlannedCredit) {
        self.lanes.borrow_mut().returned = Some(credit);
    }

    fn on_issued(&mut self, issued: &PlannedCredit, phase_credit_index: u64, worker_group_id: u32) {
        let Some(instance) = issued.graph_loop else {
            return;
        };
        let mut lanes = self.lanes.borrow_mut();
        match instance.kind {
            GraphLoopInstanceKind::Primer => {
                lanes
                    .primer_credit_index
                    .insert(instance.lane, phase_credit_index);
            }
            GraphLoopInstanceKind::Replay { .. } => {
                lanes
                    .lane_groups
                    .entry(instance.lane)
                    .or_default()
                    .insert(worker_group_id);
            }
        }
    }

    /// Every terminal releases what the instance held, as the single-process
    /// driver releases a lane on completion and on abandonment alike.
    fn on_settled(&mut self, settled: &PlannedCredit, _kind: CreditReturnKind) {
        let Some(instance) = settled.graph_loop else {
            return;
        };
        let mut lanes = self.lanes.borrow_mut();
        match instance.kind {
            GraphLoopInstanceKind::Primer => {
                lanes.primers_in_flight = lanes.primers_in_flight.saturating_sub(1);
            }
            GraphLoopInstanceKind::Replay { .. } => lanes.free_lanes.push_back(instance.lane),
        }
    }

    /// The loop's instances are released by settlements. WARMUP ends once
    /// every primer settled; PROFILING ends only when its lanes pass their
    /// slices. The issuer ends either phase once nothing is in flight and
    /// nothing is ready.
    fn may_yield_after_a_settlement(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lanes(primed: &[bool]) -> Rc<RefCell<GraphLoopLanes>> {
        Rc::new(RefCell::new(
            GraphLoopLanes::new(&DistributedGraphLoopFacts {
                primed_lanes: primed.to_vec(),
                loop_digest: [9; 32],
            })
            .unwrap(),
        ))
    }

    fn admission() -> CursorAdmission {
        CursorAdmission { new_sessions: true }
    }

    fn kind(credit: &PlannedCredit) -> (u32, GraphLoopInstanceKind) {
        let instance = credit.graph_loop.expect("a loop credit");
        assert_eq!(instance.loop_digest, [9; 32]);
        (instance.lane, instance.kind)
    }

    /// The single-process order: primers in lane order, the WARMUP barrier,
    /// each lane's first replay continuing its primer, then recycling one
    /// advance per settlement, until every lane passed its slice.
    #[test]
    fn primes_then_replays_each_lane_along_its_loop_until_every_slice_passed() {
        let state = lanes(&[true, false, true]);
        let mut cursor = GraphLoopCursor::new(state.clone(), true);
        let primer0 = cursor.next_credit(admission()).unwrap().unwrap();
        assert_eq!(kind(&primer0), (0, GraphLoopInstanceKind::Primer));
        cursor.on_issued(&primer0, 0, 0);
        let primer2 = cursor.next_credit(admission()).unwrap().unwrap();
        assert_eq!(kind(&primer2), (2, GraphLoopInstanceKind::Primer));
        cursor.on_issued(&primer2, 1, 1);
        // The barrier: no replay while a primer is in flight.
        assert!(cursor.next_credit(admission()).unwrap().is_none());
        cursor.on_settled(&primer0, CreditReturnKind::Normal);
        assert!(cursor.next_credit(admission()).unwrap().is_none());
        cursor.on_settled(&primer2, CreditReturnKind::Normal);
        assert!(cursor.next_credit(admission()).unwrap().is_none());
        cursor = GraphLoopCursor::new(state.clone(), false);

        let first: Vec<_> = (0..3)
            .map(|index| {
                let credit = cursor.next_credit(admission()).unwrap().unwrap();
                cursor.on_issued(&credit, 2 + index, index as u32 % 2);
                credit
            })
            .collect();
        assert_eq!(
            first.iter().map(kind).collect::<Vec<_>>(),
            vec![
                (
                    0,
                    GraphLoopInstanceKind::Replay {
                        advances: 0,
                        continues_primer: Some(0)
                    }
                ),
                (
                    1,
                    GraphLoopInstanceKind::Replay {
                        advances: 0,
                        continues_primer: None
                    }
                ),
                (
                    2,
                    GraphLoopInstanceKind::Replay {
                        advances: 0,
                        continues_primer: Some(1)
                    }
                ),
            ]
        );
        // Every lane is busy.
        assert!(cursor.next_credit(admission()).unwrap().is_none());
        // Lane 1 frees first, then advances along its loop.
        cursor.on_settled(&first[1], CreditReturnKind::Normal);
        let next = cursor.next_credit(admission()).unwrap().unwrap();
        assert_eq!(
            kind(&next),
            (
                1,
                GraphLoopInstanceKind::Replay {
                    advances: 1,
                    continues_primer: None
                }
            )
        );
        // An unplaced draw comes back unchanged and keeps its advance.
        cursor.return_unplaced(next.clone());
        assert_eq!(cursor.next_credit(admission()).unwrap(), Some(next));

        // Slice reports retire lanes once, only from a group that ran the
        // lane (lanes 0 and 2 on group 0, lane 1 on group 1); the last one
        // ends issuance.
        let mut state_ref = state.borrow_mut();
        assert!(
            state_ref.slice_passed(2, 1).is_err(),
            "group 1 never ran lane 2"
        );
        assert!(state_ref.slice_passed(2, 0).unwrap());
        assert!(!state_ref.slice_passed(2, 0).unwrap());
        assert!(state_ref.slice_passed(0, 0).unwrap());
        assert!(!state_ref.is_finished());
        assert!(state_ref.slice_passed(1, 1).unwrap());
        assert!(state_ref.is_finished());
        assert!(state_ref.slice_passed(3, 0).is_err());
        drop(state_ref);
        cursor.on_settled(&first[0], CreditReturnKind::Cancelled);
        assert!(cursor.next_credit(admission()).unwrap().is_none());
        assert!(cursor.may_yield_after_a_settlement());
    }

    /// PROFILING opens only past the WARMUP barrier, and never draws a primer.
    #[test]
    fn profiling_refuses_to_open_before_the_warmup_barrier() {
        // A primer WARMUP never issued.
        let state = lanes(&[true, false]);
        assert!(state.borrow().reopen_for_profiling().is_err());

        // A primer drawn but handed back unplaced counts as in flight.
        let mut warmup = GraphLoopCursor::new(state.clone(), true);
        let primer = warmup.next_credit(admission()).unwrap().unwrap();
        warmup.return_unplaced(primer.clone());
        assert!(state.borrow().reopen_for_profiling().is_err());

        // A primer issued and still in flight.
        assert_eq!(
            warmup.next_credit(admission()).unwrap(),
            Some(primer.clone())
        );
        warmup.on_issued(&primer, 0, 0);
        assert!(state.borrow().reopen_for_profiling().is_err());
        warmup.on_settled(&primer, CreditReturnKind::Normal);

        // Drained: PROFILING opens and draws only replays.
        state.borrow().reopen_for_profiling().unwrap();
        let mut profiling = GraphLoopCursor::new(state.clone(), false);
        for lane in 0..2 {
            let credit = profiling.next_credit(admission()).unwrap().unwrap();
            assert!(
                matches!(kind(&credit), (l, GraphLoopInstanceKind::Replay { .. }) if l == lane),
                "{credit:?}"
            );
        }
    }

    /// A loop with no lane to prime has an empty WARMUP: it issues nothing,
    /// and PROFILING opens at once on every lane with no continued primer.
    #[test]
    fn an_all_unprimed_loop_opens_profiling_on_every_lane() {
        let state = lanes(&[false, false]);
        let mut warmup = GraphLoopCursor::new(state.clone(), true);
        assert!(warmup.next_credit(admission()).unwrap().is_none());
        state.borrow().reopen_for_profiling().unwrap();
        let mut profiling = GraphLoopCursor::new(state, false);
        for lane in 0..2 {
            let credit = profiling.next_credit(admission()).unwrap().unwrap();
            assert_eq!(
                kind(&credit),
                (
                    lane,
                    GraphLoopInstanceKind::Replay {
                        advances: 0,
                        continues_primer: None
                    }
                )
            );
        }
        assert!(profiling.next_credit(admission()).unwrap().is_none());
    }

    #[test]
    fn refuses_a_loop_without_lanes() {
        assert!(
            GraphLoopLanes::new(&DistributedGraphLoopFacts {
                primed_lanes: Vec::new(),
                loop_digest: [0; 32],
            })
            .is_err()
        );
    }
}
