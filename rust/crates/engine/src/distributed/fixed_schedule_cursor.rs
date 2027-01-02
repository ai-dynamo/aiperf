// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The controller-owned replay of one `fixed_schedule` phase.
//!
//! The local fixed-schedule workload (`crate::runtime::fixed_schedule`)
//! schedules every conversation's first turn at its offset from the phase
//! anchor and chains each continuation on its predecessor's completion: at the
//! continuation's own absolute offset, `delay` after the completion, or at the
//! completion. Under controller-owned routing the controller's issuer owns
//! that timing for every worker group, so the phase anchors once — at the
//! issuer's phase start — and no cross-group origin rendezvous is needed.
//!
//! The cursor names each conversation by its index in the phase's filtered
//! corpus, which the worker group resolves over the same filtered view, and
//! keys the session `fixed-schedule-{conversation_id}` exactly as the local
//! workload does. A failed or cancelled return still schedules its
//! conversation's next turn: the authored timeline, not the previous model
//! reply, defines each turn, and the oracle's
//! `fixed_schedule.handle_credit_return` ignores the return error. Only the
//! final turn (or a truncation retirement it reports) ends the conversation.
//!
//! Continuation delays are measured from the controller's observation of the
//! completion, which trails the worker's own end timestamp by the credit
//! lane's return latency.

use std::cell::Cell;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet, VecDeque};
use std::rc::Rc;
use std::sync::Arc;

use crate::kernel::distributed_hooks::{FixedSchedulePhaseFacts, FixedScheduleTurnTiming};
use aiperf_core::clock::Clock;
use aiperf_workloads::routing::events::CreditReturnKind;
use aiperf_workloads::routing::ids::CorrelationId;

use super::credit::issuer::{
    ConversationCursor, CreditIssuerError, CursorAdmission, PlannedCredit,
};

/// One scheduled turn: due instant, then registration order as the tie-break
/// (equal timestamps keep dataset order, like the local stable sort).
type Due = Reverse<(i64, u64, u64, u32)>;

/// Replays one `fixed_schedule` phase's schedule from the issuer's phase start.
pub struct FixedScheduleCursor {
    schedule: Arc<FixedSchedulePhaseFacts>,
    markers: Option<aiperf_workloads::multiturn::cache_bust::RunScopedMarkers>,
    resolved_markers: Vec<Option<aiperf_core::model::exchange::cache_bust::CacheBustMarker>>,
    clock: Rc<dyn Clock>,
    anchor_ns: i64,
    due: BinaryHeap<Due>,
    firsts: BinaryHeap<Due>,
    session_limit: Option<Rc<Cell<Option<usize>>>>,
    sessions: HashSet<u64>,
    next_seq: u64,
    unplaced: VecDeque<PlannedCredit>,
    /// Issued non-final turns not yet settled: each may still release a
    /// continuation.
    open_continuations: usize,
}

impl FixedScheduleCursor {
    /// Bind roots in corpus order, then schedule first turns from `anchor_ns`.
    pub fn new(
        schedule: Arc<FixedSchedulePhaseFacts>,
        clock: Rc<dyn Clock>,
        anchor_ns: i64,
        markers: Option<aiperf_workloads::multiturn::cache_bust::RunScopedMarkers>,
    ) -> Result<Self, CreditIssuerError> {
        let mut cursor = Self {
            schedule,
            markers,
            resolved_markers: Vec::new(),
            clock,
            anchor_ns,
            due: BinaryHeap::new(),
            firsts: BinaryHeap::new(),
            session_limit: None,
            sessions: HashSet::new(),
            next_seq: 0,
            unplaced: VecDeque::new(),
            open_continuations: 0,
        };
        if let Some(markers) = &cursor.markers {
            cursor
                .resolved_markers
                .reserve(cursor.schedule.conversations.len());
            let mut newly_bound: Vec<usize> = Vec::new();
            for (index, conversation) in cursor.schedule.conversations.iter().enumerate() {
                let correlation = format!("fixed-schedule-{}", conversation.conversation_id);
                let retained = markers.has_retained_marker(&correlation);
                let marker =
                    match markers.mint(&conversation.conversation_id, Some(&correlation), None) {
                        Ok(marker) => marker,
                        Err(error) => {
                            for bound in newly_bound {
                                let conversation = &cursor.schedule.conversations[bound];
                                markers.release(&format!(
                                    "fixed-schedule-{}",
                                    conversation.conversation_id
                                ));
                            }
                            return Err(CreditIssuerError::CursorSource(error));
                        }
                    };
                if !retained && marker.is_some() {
                    newly_bound.push(index);
                }
                cursor.resolved_markers.push(marker);
            }
        }
        let firsts: Vec<(i64, u64)> = cursor
            .schedule
            .conversations
            .iter()
            .enumerate()
            .map(|(index, conversation)| (conversation.first_offset_ns, index as u64))
            .collect();
        for (offset_ns, index) in firsts {
            cursor.push(anchor_ns.saturating_add(offset_ns), index, 0);
        }
        Ok(cursor)
    }

    /// Bind the session pool to the phase's live concurrency actuator. A slot
    /// remains held between turns, including authored continuation delays.
    #[must_use]
    pub fn with_session_limit(mut self, limit: Rc<Cell<Option<usize>>>) -> Self {
        self.session_limit = Some(limit);
        self
    }

    fn admits_session(&self) -> bool {
        self.session_limit
            .as_ref()
            .and_then(|limit| limit.get())
            .is_none_or(|limit| self.sessions.len() < limit)
    }

    fn next_due(&self, admission: CursorAdmission) -> Option<(Due, bool)> {
        let first = (admission.new_sessions && self.admits_session())
            .then(|| self.firsts.peek().copied())
            .flatten();
        match (first, self.due.peek().copied()) {
            (Some(first), Some(next)) if first.0 < next.0 => Some((first, true)),
            (_, Some(next)) => Some((next, false)),
            (Some(first), None) => Some((first, true)),
            (None, None) => None,
        }
    }

    fn push(&mut self, due_ns: i64, conversation_index: u64, turn_index: u32) {
        let seq = self.next_seq;
        self.next_seq += 1;
        let heap = if turn_index == 0 {
            &mut self.firsts
        } else {
            &mut self.due
        };
        heap.push(Reverse((due_ns, seq, conversation_index, turn_index)));
    }

    fn turns_of(&self, conversation_index: u64) -> u32 {
        usize::try_from(conversation_index)
            .ok()
            .and_then(|index| self.schedule.conversations.get(index))
            .map_or(1, |conversation| {
                u32::try_from(conversation.continuations.len() + 1).unwrap_or(u32::MAX)
            })
    }

    fn planned(&self, conversation_index: u64, turn_index: u32) -> PlannedCredit {
        let conversation_id = usize::try_from(conversation_index)
            .ok()
            .and_then(|index| self.schedule.conversations.get(index))
            .map_or("", |conversation| conversation.conversation_id.as_str());
        PlannedCredit {
            cache_bust: usize::try_from(conversation_index)
                .ok()
                .and_then(|index| self.resolved_markers.get(index))
                .cloned()
                .flatten(),
            x_correlation_id: CorrelationId::from(format!("fixed-schedule-{conversation_id}")),
            conversation_index,
            turn_index,
            is_final_turn: turn_index + 1 >= self.turns_of(conversation_index),
            agentic: None,
            graph_loop: None,
        }
    }

    /// A phase past its session bound starts no new conversation, so its
    /// pending first turns can never fire.
    fn drop_new_sessions_if_refused(&mut self, admission: CursorAdmission) {
        if !admission.new_sessions {
            self.firsts.clear();
        }
    }
}

impl ConversationCursor for FixedScheduleCursor {
    fn next_credit(
        &mut self,
        admission: CursorAdmission,
    ) -> Result<Option<PlannedCredit>, CreditIssuerError> {
        if let Some(unplaced) = self.unplaced.pop_front() {
            return Ok(Some(unplaced));
        }
        self.drop_new_sessions_if_refused(admission);
        let Some((Reverse((due_ns, _, _, _)), is_first)) = self.next_due(admission) else {
            return Ok(None);
        };
        if due_ns > self.clock.now_ns() {
            return Ok(None);
        }
        let heap = if is_first {
            &mut self.firsts
        } else {
            &mut self.due
        };
        let Some(Reverse((_, _, conversation_index, turn_index))) = heap.pop() else {
            return Ok(None);
        };
        if is_first {
            self.sessions.insert(conversation_index);
        }
        let planned = self.planned(conversation_index, turn_index);
        if !planned.is_final_turn {
            self.open_continuations += 1;
        }
        Ok(Some(planned))
    }

    fn return_unplaced(&mut self, credit: PlannedCredit) {
        self.unplaced.push_front(credit);
    }

    fn on_settled(&mut self, settled: &PlannedCredit, kind: CreditReturnKind) {
        // A worker loss strands the continuation in the fenced incarnation and
        // the router evicts the session's sticky root, so the conversation ends
        // here instead of being scheduled onto a group holding nothing to
        // continue. Every other kind schedules the next turn: Python's
        // `FixedScheduleStrategy.handle_credit_return` ignores the error it is
        // handed, and the worker parks the continuation from authored content.
        if settled.is_final_turn || kind == CreditReturnKind::WorkerLoss {
            self.sessions.remove(&settled.conversation_index);
            if !settled.is_final_turn {
                self.open_continuations = self.open_continuations.saturating_sub(1);
            }
            return;
        }
        self.open_continuations = self.open_continuations.saturating_sub(1);
        let next_turn = settled.turn_index + 1;
        let timing = usize::try_from(settled.conversation_index)
            .ok()
            .and_then(|index| self.schedule.conversations.get(index))
            .and_then(|conversation| {
                conversation
                    .continuations
                    .get(settled.turn_index as usize)
                    .copied()
            });
        let Some(timing) = timing else {
            return;
        };
        let now_ns = self.clock.now_ns();
        let due_ns = match timing {
            FixedScheduleTurnTiming::AtOffset(offset_ns) => {
                self.anchor_ns.saturating_add(offset_ns)
            }
            FixedScheduleTurnTiming::AfterDelay(delay_ns) => now_ns.saturating_add(delay_ns),
            FixedScheduleTurnTiming::OnCompletion => now_ns,
        };
        self.push(due_ns, settled.conversation_index, next_turn);
    }

    /// Retire a conversation the executing side ended on truncation.
    ///
    /// The measured return still counts as `Normal`; only the planner ends the
    /// chain. A failed or cancelled turn schedules its continuation, so the
    /// generic settlement path cannot express this early end.
    fn on_settled_with_detail(
        &mut self,
        settled: &PlannedCredit,
        kind: CreditReturnKind,
        detail: aiperf_workloads::routing::events::ReturnDetail,
    ) {
        if !detail.end_conversation_on_truncation {
            self.on_settled(settled, kind);
            return;
        }
        self.sessions.remove(&settled.conversation_index);
        if !settled.is_final_turn {
            self.open_continuations = self.open_continuations.saturating_sub(1);
        }
    }

    fn turns_skipped_on_truncation(&self, settled: &PlannedCredit) -> u64 {
        u64::from(
            self.turns_of(settled.conversation_index)
                .saturating_sub(settled.turn_index + 1),
        )
    }

    fn may_yield_after_a_settlement(&self) -> bool {
        !self.due.is_empty()
            || !self.firsts.is_empty()
            || !self.unplaced.is_empty()
            || self.open_continuations > 0
    }

    fn ready_at_ns(&self, admission: CursorAdmission) -> Option<i64> {
        self.next_due(admission)
            .map(|(Reverse((due_ns, _, _, _)), _)| due_ns)
    }
}

#[cfg(test)]
mod tests {
    use crate::kernel::distributed_hooks::FixedScheduleConversationFacts;
    use aiperf_core::clock::SimClock;

    use super::*;

    fn schedule() -> Arc<FixedSchedulePhaseFacts> {
        Arc::new(FixedSchedulePhaseFacts {
            phase_index: 0,
            conversations: vec![
                FixedScheduleConversationFacts {
                    conversation_id: "late".to_owned(),
                    first_offset_ns: 2_000,
                    continuations: vec![],
                },
                FixedScheduleConversationFacts {
                    conversation_id: "early".to_owned(),
                    first_offset_ns: 0,
                    continuations: vec![
                        FixedScheduleTurnTiming::AfterDelay(500),
                        FixedScheduleTurnTiming::AtOffset(10_000),
                    ],
                },
            ],
            requests: 4,
            sessions: 2,
        })
    }

    fn cursor() -> (FixedScheduleCursor, Rc<SimClock>) {
        let clock = Rc::new(SimClock::new());
        let anchor = clock.now_ns();
        (
            FixedScheduleCursor::new(schedule(), clock.clone() as Rc<dyn Clock>, anchor, None)
                .unwrap(),
            clock,
        )
    }

    #[test]
    fn real_run_corpus_facts_suppress_only_relative_delays_before_cursor_admission() {
        let files = tempfile::tempdir().unwrap();
        let path = files.path().join("timing.jsonl");
        std::fs::write(&path, concat!(
            "{\"session_id\":\"a\",\"timestamp\":100,\"input_length\":4,\"output_length\":1}\n",
            "{\"session_id\":\"a\",\"delay\":400,\"input_length\":4,\"output_length\":1}\n",
            "{\"session_id\":\"a\",\"timestamp\":1900,\"delay\":400,\"input_length\":4,\"output_length\":1}\n",
        )).unwrap();
        let application =
            crate::runtime::application::Application::stock(format!("blake3:{}", "1".repeat(64)))
                .unwrap();
        for ignore in [false, true] {
            let endpoint = aiperf_core::config::model::endpoint::Endpoint::materialized(
                "chat",
                vec!["http://dry-run.invalid:8000/v1".into()],
            );
            let run = serde_json::from_value(serde_json::json!({
                "benchmark_id":"fixed-schedule-facts", "artifact_dir":files.path().join("artifacts"),
                "cfg":{
                    "models":{"strategy":"round_robin","items":[{"name":"mock"}]},
                    "endpoint":endpoint,
                    "tokenizer":{"name":"builtin","revision":"main",
                        "trust_remote_code":false,"apply_chat_template":false},
                    "transport":{"type":"dry_run","clock":"sim","ttft_ms":0,"itl_ms":0},
                    "datasets":[{"type":"file","format":"mooncake_trace","path":path,
                        "sampling":"sequential","options":{}}],
                    "ignore_trace_delays":ignore,
                    "phases":[{"name":"profiling","kind":"profiling","type":"fixed_schedule",
                        "auto_offset":true,"exclude_from_results":false,"seamless":false,"concurrency":1}]
                },
                "cli_command":null,"label":"","random_seed":7,"planned_replay_traces":[],
                "sweep_id":null,"trial":0,"variation":null,"variables":{}
            })).unwrap();
            let facts = application.distributed_corpus_facts(&run).unwrap().unwrap();
            assert_eq!(facts.sampleable_capacity, 1);
            let phase = facts.fixed_schedules.into_iter().next().unwrap();
            assert_eq!((phase.sessions, phase.requests), (1, 3));
            assert_eq!(phase.conversations[0].first_offset_ns, 0);
            assert_eq!(
                phase.conversations[0].continuations,
                vec![
                    if ignore {
                        FixedScheduleTurnTiming::OnCompletion
                    } else {
                        FixedScheduleTurnTiming::AfterDelay(400_000_000)
                    },
                    FixedScheduleTurnTiming::AtOffset(1_800_000_000),
                ]
            );
            let clock = Rc::new(SimClock::new());
            let mut cursor =
                FixedScheduleCursor::new(Arc::new(phase), clock.clone(), 0, None).unwrap();
            let first = cursor.next_credit(CursorAdmission::ANY).unwrap().unwrap();
            clock.advance_to(20_000_000);
            cursor.on_settled(&first, CreditReturnKind::Normal);
            assert_eq!(
                cursor.ready_at_ns(CursorAdmission::ANY),
                Some(if ignore { 20_000_000 } else { 420_000_000 })
            );
            if !ignore {
                assert!(cursor.next_credit(CursorAdmission::ANY).unwrap().is_none());
                clock.advance_to(420_000_000);
            }
            let second = cursor.next_credit(CursorAdmission::ANY).unwrap().unwrap();
            cursor.on_settled(&second, CreditReturnKind::Normal);
            assert_eq!(
                cursor.ready_at_ns(CursorAdmission::ANY),
                Some(1_800_000_000)
            );
            assert!(cursor.next_credit(CursorAdmission::ANY).unwrap().is_none());
            clock.advance_to(1_800_000_000);
            let last = cursor.next_credit(CursorAdmission::ANY).unwrap().unwrap();
            assert!(last.is_final_turn);
            cursor.on_settled(&last, CreditReturnKind::Normal);
            assert!(!cursor.may_yield_after_a_settlement());
        }
    }

    #[test]
    fn first_turns_fire_at_their_offsets_in_timestamp_order() {
        let (mut cursor, clock) = cursor();
        let start = clock.now_ns();
        let first = cursor
            .next_credit(CursorAdmission::ANY)
            .unwrap()
            .expect("due at the anchor");
        assert_eq!(first.conversation_index, 1);
        assert_eq!(first.x_correlation_id.as_str(), "fixed-schedule-early");
        assert!(!first.is_final_turn);
        assert!(
            cursor.next_credit(CursorAdmission::ANY).unwrap().is_none(),
            "late is not due"
        );
        assert_eq!(
            cursor.ready_at_ns(CursorAdmission::ANY),
            Some(start + 2_000)
        );
        clock.advance_to(start + 2_000);
        let late = cursor
            .next_credit(CursorAdmission::ANY)
            .unwrap()
            .expect("late is due");
        assert_eq!(late.conversation_index, 0);
        assert!(late.is_final_turn);
    }

    #[test]
    fn continuations_follow_delay_then_absolute_offset() {
        let (mut cursor, clock) = cursor();
        let start = clock.now_ns();
        let first = cursor.next_credit(CursorAdmission::ANY).unwrap().unwrap();
        clock.advance_to(start + 100);
        cursor.on_settled(&first, CreditReturnKind::Normal);
        assert_eq!(cursor.ready_at_ns(CursorAdmission::ANY), Some(start + 600));
        clock.advance_to(start + 2_000);
        // Both are due; the earlier-due continuation (600) fires before the
        // late conversation's first turn (2000).
        let second = cursor.next_credit(CursorAdmission::ANY).unwrap().unwrap();
        assert_eq!((second.conversation_index, second.turn_index), (1, 1));
        let late = cursor.next_credit(CursorAdmission::ANY).unwrap().unwrap();
        assert_eq!(late.conversation_index, 0);
        assert_eq!(second.x_correlation_id, first.x_correlation_id);
        cursor.on_settled(&second, CreditReturnKind::Normal);
        assert_eq!(
            cursor.ready_at_ns(CursorAdmission::ANY),
            Some(start + 10_000)
        );
        clock.advance_to(start + 10_000);
        let third = cursor.next_credit(CursorAdmission::ANY).unwrap().unwrap();
        assert_eq!(third.turn_index, 2);
        assert!(third.is_final_turn);
        cursor.on_settled(&third, CreditReturnKind::Normal);
        cursor.on_settled(&late, CreditReturnKind::Normal);
        assert!(!cursor.may_yield_after_a_settlement());
    }

    #[test]
    fn failed_and_cancelled_turns_still_schedule_their_continuation() {
        for kind in [CreditReturnKind::Failed, CreditReturnKind::Cancelled] {
            let (mut cursor, clock) = cursor();
            let start = clock.now_ns();
            let first = cursor.next_credit(CursorAdmission::ANY).unwrap().unwrap();
            assert_eq!((first.conversation_index, first.turn_index), (1, 0));
            clock.advance_to(start + 100);
            // The oracle's `fixed_schedule.handle_credit_return` ignores the
            // return error: the authored `delay` continuation still fires.
            cursor.on_settled(&first, kind);
            assert_eq!(
                cursor.ready_at_ns(CursorAdmission::ANY),
                Some(start + 600),
                "{kind:?}"
            );
            assert!(cursor.sessions.contains(&first.conversation_index));
            clock.advance_to(start + 600);
            let second = cursor.next_credit(CursorAdmission::ANY).unwrap().unwrap();
            assert_eq!((second.conversation_index, second.turn_index), (1, 1));
            cursor.on_settled(&second, kind);
            // The authored absolute offset is the next target for this
            // conversation, but the other conversation's first turn is earlier.
            assert_eq!(
                cursor.ready_at_ns(CursorAdmission::ANY),
                Some(start + 2_000),
                "{kind:?}"
            );
            clock.advance_to(start + 2_000);
            let other = cursor.next_credit(CursorAdmission::ANY).unwrap().unwrap();
            assert_eq!((other.conversation_index, other.turn_index), (0, 0));
            assert!(other.is_final_turn);
            cursor.on_settled(&other, kind);
            assert_eq!(
                cursor.ready_at_ns(CursorAdmission::ANY),
                Some(start + 10_000),
                "{kind:?}: the failed turn's absolute-offset continuation still fires"
            );
            clock.advance_to(start + 10_000);
            let last = cursor.next_credit(CursorAdmission::ANY).unwrap().unwrap();
            assert_eq!((last.conversation_index, last.turn_index), (1, 2));
            assert!(last.is_final_turn);
            cursor.on_settled(&last, kind);
            assert!(
                !cursor.sessions.contains(&first.conversation_index),
                "only the final turn releases the conversation's session"
            );
        }
    }

    #[test]
    fn a_session_slot_survives_turn_completion_and_delayed_continuations() {
        let (cursor, clock) = cursor();
        let mut cursor = cursor.with_session_limit(Rc::new(Cell::new(Some(1))));
        let start = clock.now_ns();
        let first = cursor.next_credit(CursorAdmission::ANY).unwrap().unwrap();
        cursor.on_settled(&first, CreditReturnKind::Normal);
        clock.advance_to(start + 2_000);
        let second = cursor.next_credit(CursorAdmission::ANY).unwrap().unwrap();
        assert_eq!((second.conversation_index, second.turn_index), (1, 1));
        assert!(cursor.next_credit(CursorAdmission::ANY).unwrap().is_none());
        cursor.on_settled(&second, CreditReturnKind::Normal);
        assert_eq!(
            cursor.ready_at_ns(CursorAdmission::ANY),
            Some(start + 10_000)
        );
        clock.advance_to(start + 10_000);
        let last = cursor.next_credit(CursorAdmission::ANY).unwrap().unwrap();
        assert!(last.is_final_turn);
        assert!(cursor.next_credit(CursorAdmission::ANY).unwrap().is_none());
        cursor.on_settled(&last, CreditReturnKind::Normal);
        let waiting = cursor.next_credit(CursorAdmission::ANY).unwrap().unwrap();
        assert_eq!(waiting.conversation_index, 0);
        cursor.on_settled(&waiting, CreditReturnKind::Normal);
        assert!(!cursor.may_yield_after_a_settlement());
    }

    #[test]
    fn failed_and_cancelled_turns_do_not_shrink_the_scheduled_request_count() {
        for kind in [CreditReturnKind::Failed, CreditReturnKind::Cancelled] {
            let (mut cursor, clock) = cursor();
            let mut issued = 0;
            loop {
                match cursor.next_credit(CursorAdmission::ANY).unwrap() {
                    Some(credit) => {
                        issued += 1;
                        cursor.on_settled(&credit, kind);
                    }
                    None => match cursor.ready_at_ns(CursorAdmission::ANY) {
                        Some(at) => clock.advance_to(at),
                        None => break,
                    },
                }
            }
            assert_eq!(
                issued, 4,
                "every authored turn of the two conversations stays scheduled after {kind:?}"
            );
            assert!(!cursor.may_yield_after_a_settlement());
        }
    }

    #[test]
    fn a_failed_turn_holds_its_session_until_the_final_turn() {
        let (cursor, clock) = cursor();
        let limit = Rc::new(Cell::new(Some(1)));
        let mut cursor = cursor.with_session_limit(limit.clone());
        let start = clock.now_ns();
        let first = cursor.next_credit(CursorAdmission::ANY).unwrap().unwrap();
        clock.advance_to(start + 2_000);
        assert!(
            cursor.next_credit(CursorAdmission::ANY).unwrap().is_none(),
            "the other conversation waits for this session's slot"
        );
        cursor.on_settled(&first, CreditReturnKind::Failed);
        assert!(
            cursor.next_credit(CursorAdmission::ANY).unwrap().is_none(),
            "a failed turn keeps its session; only the final turn releases it"
        );
        clock.advance_to(start + 2_500);
        let continuation = cursor.next_credit(CursorAdmission::ANY).unwrap().unwrap();
        assert_eq!(
            (continuation.conversation_index, continuation.turn_index),
            (1, 1)
        );
        cursor.on_settled(&continuation, CreditReturnKind::Normal);
        clock.advance_to(start + 10_000);
        let last = cursor.next_credit(CursorAdmission::ANY).unwrap().unwrap();
        assert!(last.is_final_turn);
        cursor.on_settled(&last, CreditReturnKind::Normal);
        let waiting = cursor.next_credit(CursorAdmission::ANY).unwrap().unwrap();
        assert_eq!(waiting.conversation_index, 0);
        assert_eq!(limit.get(), Some(1));
    }

    #[test]
    fn truncation_releases_the_session_without_scheduling_a_continuation() {
        let (cursor, clock) = cursor();
        let mut cursor = cursor.with_session_limit(Rc::new(Cell::new(Some(1))));
        let start = clock.now_ns();
        let first = cursor.next_credit(CursorAdmission::ANY).unwrap().unwrap();
        assert_eq!(first.conversation_index, 1);
        assert!(!first.is_final_turn);
        assert_eq!(cursor.turns_skipped_on_truncation(&first), 2);
        clock.advance_to(start + 2_000);
        assert!(
            cursor.next_credit(CursorAdmission::ANY).unwrap().is_none(),
            "the second conversation waits for the truncated session's slot"
        );

        cursor.on_settled_with_detail(
            &first,
            CreditReturnKind::Normal,
            aiperf_workloads::routing::events::ReturnDetail {
                end_conversation_on_truncation: true,
                ..Default::default()
            },
        );

        assert_eq!(cursor.open_continuations, 0);
        assert!(cursor.due.is_empty());
        assert!(!cursor.sessions.contains(&first.conversation_index));
        let late = cursor.next_credit(CursorAdmission::ANY).unwrap().unwrap();
        assert_eq!(late.conversation_index, 0);
        assert!(late.is_final_turn);
        cursor.on_settled(&late, CreditReturnKind::Normal);
        assert!(!cursor.may_yield_after_a_settlement());
    }

    /// A worker loss ends the conversation instead of scheduling its next turn:
    /// the continuation was parked in the fenced incarnation's memory.
    #[test]
    fn a_worker_loss_releases_the_session_without_scheduling_a_continuation() {
        let (cursor, clock) = cursor();
        let mut cursor = cursor.with_session_limit(Rc::new(Cell::new(Some(1))));
        let start = clock.now_ns();
        let first = cursor.next_credit(CursorAdmission::ANY).unwrap().unwrap();
        assert!(!first.is_final_turn);
        cursor.on_settled(&first, CreditReturnKind::WorkerLoss);
        assert_eq!(cursor.open_continuations, 0);
        assert!(cursor.due.is_empty());
        assert!(!cursor.sessions.contains(&first.conversation_index));
        clock.advance_to(start + 10_000);
        let next = cursor.next_credit(CursorAdmission::ANY).unwrap().unwrap();
        assert_eq!(
            (next.conversation_index, next.turn_index),
            (0, 0),
            "the lost conversation is not continued"
        );
    }
}
