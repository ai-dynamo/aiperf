// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Genuine completion-driven replay-gate re-entry while causal ready work queues.

use super::*;
use crate::agentx::replay_dependencies::ReplayTurnKey;
use crate::phase_decision::agentic_replay::instance::ParkedTurn;
use {
    crate::phase_decision::agentic_replay::drive::DispatchKind,
    crate::phase_decision::agentic_replay::drive::GateReleaseEvent,
    crate::phase_decision::agentic_replay::drive::GateReleaseProbe,
};

const ROOT: &str = "R";
const S: &str = "R::sa:S";
const T: &str = "R::sa:T";
const C: &str = "R::aux:000";

type Key = (String, usize);

struct Recorder {
    clock: Rc<dyn Clock>,
    pending: RefCell<std::collections::BTreeMap<Key, tokio::sync::oneshot::Sender<()>>>,
    issued: RefCell<Vec<Key>>,
    changed: tokio::sync::Notify,
}

impl Recorder {
    async fn wait_for(&self, expected: &[(&str, usize)]) {
        loop {
            let notified = self.changed.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if expected
                .iter()
                .all(|(id, turn)| self.pending.borrow().contains_key(&(id.to_string(), *turn)))
            {
                return;
            }
            notified.await;
        }
    }

    fn release(&self, id: &str, turn: usize) {
        self.pending
            .borrow_mut()
            .remove(&(id.to_string(), turn))
            .unwrap()
            .send(())
            .unwrap();
    }
}

#[async_trait(?Send)]
impl TurnDispatcher for Recorder {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        _: &dyn RequestObserver,
        _: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        let key = (turn.conversation_id.clone(), turn.turn_index);
        let (release, wait) = tokio::sync::oneshot::channel();
        assert!(
            self.pending
                .borrow_mut()
                .insert(key.clone(), release)
                .is_none()
        );
        self.issued.borrow_mut().push(key);
        self.changed.notify_waiters();
        let start_ns = self.clock.now_ns();
        wait.await?;
        Ok(TurnDispatchOutcome {
            completion_error: CompletionError::Absent,
            start_ns,
            end_ns: self.clock.now_ns(),
            last_content_ns: None,
            terminal: ReplayTerminalStatus::Completed,
            response_text: String::new(),
            model_response: ModelResponseMetadata::default(),
            chat_capture: None,
            prompt_tokens: None,
            completion_tokens: Some(1),
            http: Default::default(),
        })
    }
}

async fn wait_for_child_poll(probe: &GateReleaseProbe) {
    loop {
        let notified = probe.changed.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if probe
            .events
            .borrow()
            .iter()
            .any(|event| matches!(event, GateReleaseEvent::Polled(id) if id == C))
        {
            return;
        }
        notified.await;
    }
}

fn reentry_case(open: bool, reverse: bool) {
    let retained_child = !open && reverse;
    eprintln!("REENTRY_BEGIN open={open} reverse={reverse}");
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let recorder = Rc::new(Recorder {
            clock: runtime_clock.clone(),
            pending: RefCell::new(std::collections::BTreeMap::new()),
            issued: RefCell::new(Vec::new()),
            changed: tokio::sync::Notify::new(),
        });
        let runtime = build_runtime(
            runtime_clock,
            recorder.clone(),
            crate::timing::Phase::Warmup,
        );
        let mut root = conversation(ROOT, ROOT, None, &[0.0, 2.0]);
        for (source_order, child, start) in [(0, S, 1.0), (1, T, 1.0), (2, C, 3.0)] {
            root.turns[0].spawn_branch.push(SpawnBranch {
                branch_id: format!("spawn-{source_order}"),
                source_order,
                child_session_ids: vec![child.into()],
                background: true,
                mode_fork: false,
                start_timestamp_ms: Some(start),
                overlaps_parent_issue: false,
            });
        }
        let mut s = conversation(ROOT, S, Some(ROOT), &[1.0, 2.0, 3.0]);
        s.replay_scope_id = S.into();
        let mut t = conversation(ROOT, T, Some(ROOT), &[1.0]);
        t.replay_scope_id = T.into();
        let rows = vec![
            root,
            s,
            t,
            conversation(ROOT, C, Some(ROOT), &[3.0]),
            conversation("POOL", "POOL", None, &[0.0]),
        ];
        let driver = pressure_driver(&runtime, &rows, &[ROOT], Some(if open { 7 } else { 5 }));
        let probe = Rc::new(GateReleaseProbe::default());
        *driver.gate_release_probe.borrow_mut() = Some(probe.clone());
        eprintln!("REENTRY_STAGE open={open} reverse={reverse} stage=schedule_root");
        driver.schedule_member(0, 0, runtime.now_ns());
        eprintln!("REENTRY_STAGE open={open} reverse={reverse} stage=wait_root0");
        recorder.wait_for(&[(ROOT, 0)]).await;
        eprintln!("REENTRY_STAGE open={open} reverse={reverse} stage=release_root0");
        recorder.release(ROOT, 0);
        eprintln!("REENTRY_STAGE open={open} reverse={reverse} stage=wait_root1_s0_t0");
        recorder.wait_for(&[(ROOT, 1), (S, 0), (T, 0)]).await;
        eprintln!("REENTRY_STAGE open={open} reverse={reverse} stage=initial_gate_assertions");
        // This is the actual inferred replay gate, not an injected parked key.
        assert_eq!(
            driver.book().borrow().lanes[0]
                .as_ref()
                .unwrap()
                .gate_pending,
            1
        );
        assert!(
            driver
                .parked
                .borrow()
                .values()
                .any(|parked| parked.turn.conversation_id() == C)
        );
        let accepted_child_identity = {
            let book = driver.book().borrow();
            book.lanes[0]
                .as_ref()
                .unwrap()
                .members
                .iter()
                .find(|member| member.template_id == C)
                .unwrap()
                .session_id
                .clone()
                .unwrap()
        };
        // A third actual callback follows the pair. R1-first queues C before
        // quota closes; S0-first closes quota while C remains accepted/parked.
        // Every callback is released once; no drain/on_return call is fabricated.
        eprintln!("REENTRY_STAGE open={open} reverse={reverse} stage=release_callback_pair");
        if reverse {
            recorder.release(S, 0);
            recorder.release(ROOT, 1);
        } else {
            recorder.release(ROOT, 1);
            recorder.release(S, 0);
        }
        eprintln!("REENTRY_STAGE open={open} reverse={reverse} stage=release_t0");
        recorder.release(T, 0);
        // Actual pinned order-2 retains C0 without a ready task: S1 takes the
        // fifth admission before R1 returns (replay_gate.rs:370-380). Waiting
        // for C to poll in that state would prevent the real S1 from draining.
        if !retained_child {
            eprintln!("REENTRY_STAGE open={open} reverse={reverse} stage=wait_child_poll");
            wait_for_child_poll(&probe).await;
        }
        eprintln!("REENTRY_STAGE open={open} reverse={reverse} stage=wait_s1");
        recorder.wait_for(&[(S, 1)]).await;
        if open {
            eprintln!("REENTRY_STAGE open={open} reverse={reverse} stage=wait_c0");
            recorder.wait_for(&[(C, 0)]).await;
            eprintln!("REENTRY_STAGE open={open} reverse={reverse} stage=release_c0");
            recorder.release(C, 0);
        }
        eprintln!("REENTRY_STAGE open={open} reverse={reverse} stage=release_s1");
        recorder.release(S, 1);
        if open {
            eprintln!("REENTRY_STAGE open={open} reverse={reverse} stage=wait_s2");
            recorder.wait_for(&[(S, 2)]).await;
            eprintln!("REENTRY_STAGE open={open} reverse={reverse} stage=release_s2");
            recorder.release(S, 2);
        }
        eprintln!("REENTRY_STAGE open={open} reverse={reverse} stage=wait_idle");
        runtime.scheduler().wait_idle().await;
        eprintln!("REENTRY_STAGE open={open} reverse={reverse} stage=complete_phase");
        driver.complete_phase();
        eprintln!("REENTRY_STAGE open={open} reverse={reverse} stage=close_leases");
        driver.close_leases();
        eprintln!("REENTRY_STAGE open={open} reverse={reverse} stage=final_assertions");
        let events = probe.events.borrow();
        eprintln!(
            "open={open} reverse={reverse} gate_events={events:?} issued={:?} ledger={:?}",
            recorder.issued.borrow(),
            driver.ledger.borrow().snapshot()
        );
        let queued = events
            .iter()
            .enumerate()
            .filter_map(|(index, event)| {
                matches!(event, GateReleaseEvent::Queued(id) if id == C).then_some(index)
            })
            .collect::<Vec<_>>();
        let polled = events
            .iter()
            .enumerate()
            .filter_map(|(index, event)| {
                matches!(event, GateReleaseEvent::Polled(id) if id == C).then_some(index)
            })
            .collect::<Vec<_>>();
        let dequeued = events
            .iter()
            .filter_map(|event| match event {
                GateReleaseEvent::Dequeued {
                    conversation,
                    before,
                    after,
                } if conversation == C => Some((*before, *after)),
                _ => None,
            })
            .collect::<Vec<_>>();
        if retained_child {
            assert!(dequeued.is_empty(), "C0 never left the paused gate");
            assert!(queued.is_empty(), "no C0 ready task was created");
            assert!(polled.is_empty(), "no C0 ready task could poll");
        } else {
            assert_eq!(
                dequeued,
                [(1, 0)],
                "one real parked-key removal and decrement"
            );
            assert_eq!(queued.len(), 1);
            assert_eq!(polled.len(), 1);
            assert!(queued[0] < polled[0]);
            let reentries = events[queued[0] + 1..polled[0]]
                .iter()
                .filter_map(|event| match event {
                    GateReleaseEvent::Enter {
                        cursor,
                        released,
                        parked,
                        gate_pending,
                    } => Some((*cursor, *released, *parked, *gate_pending)),
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert!(
                !reentries.is_empty(),
                "fixture did not attain actual drain re-entry before ready poll"
            );
            for (cursor, released, parked, gate_pending) in reentries {
                assert_eq!(cursor, released);
                assert_eq!(parked, 0);
                assert_eq!(
                    gate_pending, 0,
                    "the same causal key is not decremented twice"
                );
            }
        }
        let mut previous = 0;
        for event in events.iter() {
            if let GateReleaseEvent::Enter { cursor, .. } = event {
                assert!(*cursor >= previous);
                previous = *cursor;
            }
        }
        assert_eq!(
            recorder
                .issued
                .borrow()
                .iter()
                .filter(|(id, turn)| id == C && *turn == 0)
                .count(),
            usize::from(open)
        );
        assert!(recorder.pending.borrow().is_empty());
        assert_eq!(runtime.scheduler().task_count(), 0);
        assert_eq!(runtime.admission_state().open_owner_sessions, 0);
        assert_eq!(runtime.session_retire_errors(), 0);
        assert!(!runtime.has_fatal_error());
        {
            // Observe the final frontier without changing any assertion or gate.
            let book = driver.book().borrow();
            let lane = book.lanes[0].as_ref().unwrap();
            let shape = &driver.shapes[lane.shape_index];
            let mut parked = driver
                .parked
                .borrow()
                .iter()
                .map(|((root, key), dispatch)| {
                    let ParkedTurn::Built(turn) = &dispatch.turn else {
                        panic!("warmup must retain its already-built body");
                    };
                    (
                        *root,
                        key.clone(),
                        dispatch.lane,
                        dispatch.occurrence,
                        turn.conversation_id.clone(),
                        turn.turn_index,
                        turn.uuid,
                        matches!(dispatch.kind, DispatchKind::Member),
                    )
                })
                .collect::<Vec<_>>();
            parked.sort();
            let members = lane
                .members
                .iter()
                .map(|member| {
                    (
                        member.template_id.clone(),
                        member.occurrence,
                        member.next_index,
                        shape.turn_count(&member.template_id),
                        member.state,
                        member.session_id.clone(),
                        member.pending_dispatch,
                        member.session_id.is_some()
                            && member.next_index < shape.turn_count(&member.template_id),
                    )
                })
                .collect::<Vec<_>>();
            let gate = driver.gate.borrow();
            let pending = gate
                .pending_turns(&lane.root_id())
                .into_iter()
                .map(|turn| (turn.root_id, turn.key))
                .collect::<Vec<_>>();
            let prefixes = gate.completed_prefixes(&lane.root_id());
            eprintln!(
                "FINAL_FRONTIER_DIAGNOSTIC open={open} reverse={reverse} root_uuid={} gate_pending={} parked={parked:?} pending={pending:?} members=(template,occurrence,next,total,state,identity,pending_dispatch,handoff_eligible){members:?} prefixes={prefixes:?} released_cursor={} released={:?} quota_used={:?} quota_latched={}",
                lane.root_uuid(),
                lane.gate_pending,
                driver.released_cursor.get(),
                gate.released(),
                driver.quota_used.borrow(),
                driver.quota_budget_latched.get()
            );
        }
        let book = driver.book().borrow();
        let lane = book.lanes[0].as_ref().unwrap();
        let peer = lane
            .members
            .iter()
            .find(|member| member.template_id == S)
            .unwrap();
        let parked = driver.parked.borrow();
        let pending = driver.gate.borrow().pending_turns(&lane.root_id());
        let retained_count = usize::from(!open) + usize::from(retained_child);
        assert_eq!(lane.gate_pending, retained_count);
        if open {
            assert!(parked.is_empty());
            assert!(pending.is_empty());
        } else {
            // S1's fifth admission pauses releases; its return retains S2.
            // Only S0-first also retains the never-released C0 key.
            let key = ReplayTurnKey {
                conversation_id: S.into(),
                turn_index: 2,
            };
            assert_eq!(parked.len(), retained_count);
            let dispatch = parked.get(&(lane.root_uuid(), key.clone())).unwrap();
            assert_eq!(dispatch.lane, 0);
            assert_eq!(dispatch.occurrence, peer.occurrence);
            assert_eq!(dispatch.turn.conversation_id(), S);
            assert_eq!(dispatch.turn.turn_index(), 2);
            assert!(matches!(dispatch.kind, DispatchKind::Member));
            assert_eq!(pending.len(), retained_count);
            let retained_peer = pending.iter().find(|turn| turn.key == key).unwrap();
            assert_eq!(retained_peer.root_id, lane.root_id().to_string());
            if retained_child {
                let child_key = ReplayTurnKey {
                    conversation_id: C.into(),
                    turn_index: 0,
                };
                let dispatch = parked.get(&(lane.root_uuid(), child_key.clone())).unwrap();
                let child = lane
                    .members
                    .iter()
                    .find(|member| member.template_id == C)
                    .unwrap();
                assert_eq!(dispatch.lane, 0);
                assert_eq!(dispatch.occurrence, child.occurrence);
                assert_eq!(dispatch.turn.conversation_id(), C);
                assert_eq!(dispatch.turn.turn_index(), 0);
                assert!(matches!(dispatch.kind, DispatchKind::Member));
                let retained = pending.iter().find(|turn| turn.key == child_key).unwrap();
                assert_eq!(retained.root_id, lane.root_id().to_string());
                assert_eq!(child.state, super::super::MemberState::Live);
                assert!(!child.pending_dispatch);
                assert_eq!(
                    child.session_id.as_deref(),
                    Some(accepted_child_identity.as_str())
                );
            }
            assert_eq!(peer.state, super::super::MemberState::Live);
            assert!(!peer.pending_dispatch);
            assert_eq!(driver.quota_used.borrow().get(&0), Some(&5));
            assert!(driver.quota_budget_latched.get());
            let released_count = if retained_child { 5 } else { 6 };
            assert_eq!(driver.released_cursor.get(), released_count);
            assert_eq!(driver.gate.borrow().released().len(), released_count);
            assert_eq!(book.recycle_draws, 0, "no additional root sampler draw");
        }
        let prefixes = driver
            .gate
            .borrow()
            .completed_prefixes(&lane.root_id())
            .unwrap()
            .into_iter()
            .map(|boundary| {
                (
                    boundary.conversation_id,
                    usize::try_from(boundary.next_turn_index).unwrap(),
                )
            })
            .collect();
        let handoff = lane.to_handoff(&driver.shapes[lane.shape_index], prefixes);
        assert_eq!(handoff.members.len(), retained_count);
        if !open {
            let retained = handoff
                .members
                .iter()
                .find(|member| member.template_id == S)
                .unwrap();
            assert_eq!(retained.template_id, S);
            assert_eq!(retained.occurrence, peer.occurrence);
            assert_eq!(retained.next_turn_index, 2);
            assert_eq!(
                Some(retained.session_uuid.as_str()),
                peer.session_id.as_deref()
            );
            assert!(!retained.waiting_on_children);
            if retained_child {
                let child = lane
                    .members
                    .iter()
                    .find(|member| member.template_id == C)
                    .unwrap();
                let retained = handoff
                    .members
                    .iter()
                    .find(|member| member.template_id == C)
                    .unwrap();
                assert_eq!(retained.occurrence, child.occurrence);
                assert_eq!(retained.next_turn_index, 0);
                // Native identity continuity, not UUID equality with the oracle.
                assert_eq!(retained.session_uuid, accepted_child_identity);
                assert!(!retained.waiting_on_children);
            }
        }
        drop(parked);
        drop(book);
        let ledger = driver.ledger.borrow().snapshot();
        assert_eq!(ledger.children_spawned, 3);
        assert_eq!(ledger.children_completed, if open { 3 } else { 1 });
        assert_eq!(ledger.children_errored, 0);
        assert_eq!(
            ledger.children_truncated,
            u64::from(!open && !retained_child)
        );
        if !open {
            let book = driver.book().borrow();
            let lane = book.lanes[0].as_ref().unwrap();
            let child = lane
                .members
                .iter()
                .find(|member| member.template_id == C)
                .unwrap();
            assert_eq!(child.next_index, 0);
            if retained_child {
                assert_eq!(child.state, super::super::MemberState::Live);
                assert_eq!(
                    child.session_id.as_deref(),
                    Some(accepted_child_identity.as_str())
                );
            } else {
                assert_eq!(child.state, super::super::MemberState::Terminal);
                assert!(child.session_id.is_none());
            }
            let peer = lane
                .members
                .iter()
                .find(|member| member.template_id == S)
                .unwrap();
            assert_eq!(peer.next_index, 2);
        }
        eprintln!("REENTRY_STAGE open={open} reverse={reverse} stage=case_body_complete");
    });
    eprintln!(
        "REENTRY_SIM_DONE open={open} reverse={reverse} deadlocked={}",
        outcome.deadlocked
    );
    assert!(!outcome.deadlocked);
    eprintln!("REENTRY_END open={open} reverse={reverse}");
}

#[test]
fn genuine_gate_release_reentry_issues_open_quota_child_once() {
    for reverse in [false, true] {
        reentry_case(true, reverse);
    }
}

#[test]
fn genuine_gate_release_reentry_refuses_closing_quota_child_once() {
    reentry_case(false, false);
}

#[test]
fn closing_quota_before_child_ready_retains_accepted_child_for_handoff() {
    reentry_case(false, true);
}
