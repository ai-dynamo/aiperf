// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Worker-local warmup admission-to-send pacing. Queue time is not credit time.

use std::collections::{BTreeMap, VecDeque};

use super::*;

#[derive(Clone, Copy)]
pub(super) struct PressureAdmission {
    first: bool,
}

struct QueuedPressureTurn {
    lane: usize,
    occurrence: usize,
    turn: TurnToSend,
    scheduled_ns: i64,
    kind: DispatchKind,
    admission: PressureAdmission,
}

struct LanePressure {
    capacity: usize,
    active: usize,
    queued: VecDeque<QueuedPressureTurn>,
}

#[derive(Default)]
pub(super) struct PressurePacer {
    lanes: BTreeMap<usize, LanePressure>,
    in_flight: HashMap<uuid::Uuid, usize>,
}

impl Driver {
    /// Freeze each non-priming lane's pressure capacity at the live primed frontier.
    pub(in crate::phase_decision::agentic_replay) fn activate_pressure_pacing(&self) {
        if self.cfg.phase != AgenticPhase::Warmup
            || self.cfg.priming
            || !self.cfg.zero_idle
            || self.plan.loop_layout.is_some()
        {
            return;
        }
        let book = self.book.borrow();
        let mut pacer = self.pressure.borrow_mut();
        for (lane, instance) in book.lanes.iter().enumerate() {
            let Some(instance) = instance else { continue };
            let shape = &self.shapes[instance.shape_index];
            let primed_live = instance
                .members
                .iter()
                .filter(|member| {
                    member.state == MemberState::Live
                        && member.primer_done
                        && instance.waiting_join(shape, member.occurrence).is_none()
                })
                .count();
            pacer.lanes.insert(
                lane,
                LanePressure {
                    capacity: primed_live.max(1),
                    active: 0,
                    queued: VecDeque::new(),
                },
            );
        }
    }

    pub(super) fn pressure_paces_lane(&self, lane: usize) -> bool {
        self.pressure.borrow().lanes.contains_key(&lane)
    }

    pub(super) fn admit_pressure_turn(
        self: &Rc<Self>,
        lane: usize,
        occurrence: usize,
        turn: TurnToSend,
        scheduled_ns: i64,
        kind: DispatchKind,
    ) -> bool {
        let allowed = {
            let book = self.book.borrow();
            book.lanes
                .get(lane)
                .and_then(Option::as_ref)
                .and_then(|instance| instance.lease.as_ref())
                .is_some_and(|lease| self.runtime.can_admit_tree_turn(lease, &turn))
        };
        if !allowed {
            if kind != DispatchKind::Join {
                self.settle_member_refusal(lane, occurrence, false);
            }
            return false;
        }
        let first = {
            let mut book = self.book.borrow_mut();
            let Some(instance) = book.lanes.get_mut(lane).and_then(Option::as_mut) else {
                return false;
            };
            let member = &mut instance.members[occurrence];
            let first = member.first_disposition == FirstDisposition::Pending;
            if first {
                member.first_disposition = FirstDisposition::Issued;
            }
            member.pending_dispatch = true;
            first
        };
        // Admission order owns quota; the FIFO only controls when admitted work sends.
        if let Some(limit) = self.cfg.quota_per_lane {
            self.charge_quota(lane, limit);
        }
        {
            let mut pacer = self.pressure.borrow_mut();
            let Some(state) = pacer.lanes.get_mut(&lane) else {
                return false;
            };
            state.queued.push_back(QueuedPressureTurn {
                lane,
                occurrence,
                turn,
                scheduled_ns,
                kind,
                admission: PressureAdmission { first },
            });
            tracing::debug!(
                lane,
                pressure_capacity = state.capacity,
                pressure_active = state.active,
                pressure_queued = state.queued.len(),
                "agentic warmup pressure admission queued before send"
            );
        }
        self.pump_pressure_lane(lane);
        // As in the oracle's paced admission, final-credit status is not known yet.
        true
    }

    fn pump_pressure_lane(self: &Rc<Self>, lane: usize) {
        loop {
            if self.draining.get()
                || self.phase_complete.get()
                || self.runtime.has_fatal_error()
                || self.runtime.is_run_cancelled()
            {
                self.defer_queued_pressure();
                return;
            }
            let next = {
                let mut pacer = self.pressure.borrow_mut();
                let Some(state) = pacer.lanes.get_mut(&lane) else {
                    return;
                };
                if state.active >= state.capacity {
                    return;
                }
                let Some(next) = state.queued.pop_front() else {
                    return;
                };
                state.active += 1;
                pacer.in_flight.insert(next.turn.uuid, lane);
                next
            };
            let can_send = {
                let book = self.book.borrow();
                book.lanes
                    .get(next.lane)
                    .and_then(Option::as_ref)
                    .and_then(|instance| instance.lease.as_ref())
                    .is_some_and(|lease| self.runtime.can_admit_tree_turn(lease, &next.turn))
            };
            if !can_send {
                self.retain_unsent_pressure(
                    next.lane,
                    next.occurrence,
                    next.turn.uuid,
                    next.admission,
                );
                continue;
            }
            self.clear_pending_dispatch(next.lane, next.occurrence);
            self.commit_issue(
                next.lane,
                next.occurrence,
                next.turn,
                next.scheduled_ns,
                next.kind,
                Some(next.admission),
            );
        }
    }

    pub(super) fn retain_unsent_pressure(
        &self,
        lane: usize,
        occurrence: usize,
        uuid: uuid::Uuid,
        admission: PressureAdmission,
    ) {
        {
            let mut pacer = self.pressure.borrow_mut();
            if pacer.in_flight.remove(&uuid).is_some()
                && let Some(state) = pacer.lanes.get_mut(&lane)
            {
                state.active = state.active.saturating_sub(1);
            }
        }
        self.defer_pressure_member(lane, occurrence, admission);
    }

    fn defer_pressure_member(&self, lane: usize, occurrence: usize, admission: PressureAdmission) {
        let mut book = self.book.borrow_mut();
        if let Some(instance) = book.lanes.get_mut(lane).and_then(Option::as_mut)
            && let Some(member) = instance.members.get_mut(occurrence)
        {
            member.pending_dispatch = false;
            if admission.first {
                member.first_disposition = FirstDisposition::Deferred;
            }
        }
    }

    pub(super) fn finish_pressure_turn(self: &Rc<Self>, uuid: uuid::Uuid) {
        let lane = {
            let mut pacer = self.pressure.borrow_mut();
            let lane = pacer.in_flight.remove(&uuid);
            if let Some(state) = lane.and_then(|lane| pacer.lanes.get_mut(&lane)) {
                state.active = state.active.saturating_sub(1);
            }
            lane
        };
        if let Some(lane) = lane {
            // Still inside the counted terminal callback: no false idle gap.
            self.pump_pressure_lane(lane);
        }
    }

    pub(in crate::phase_decision::agentic_replay) fn defer_queued_pressure(&self) {
        let queued = {
            let mut pacer = self.pressure.borrow_mut();
            pacer
                .lanes
                .values_mut()
                .flat_map(|state| state.queued.drain(..))
                .collect::<Vec<_>>()
        };
        for queued in queued {
            self.defer_pressure_member(queued.lane, queued.occurrence, queued.admission);
        }
    }
}
