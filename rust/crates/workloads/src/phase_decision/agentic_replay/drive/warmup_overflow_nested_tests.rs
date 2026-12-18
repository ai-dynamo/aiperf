// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Nested dynamic joins remain distinct from recorded dependencies across phases.

use super::*;

const CHILD: &str = "R::sa:C";
const GRANDCHILD: &str = "R::sa:G";

struct NestedRecorder {
    inner: BarrierRecorder,
    issues: RefCell<Vec<Issue>>,
    returned: RefCell<Vec<(String, usize)>>,
    classify_overflow: bool,
}

#[async_trait(?Send)]
impl TurnDispatcher for NestedRecorder {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        sleeper: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        let key = (turn.conversation_id.clone(), turn.turn_index);
        let failed = turn.credit_phase == CreditPhase::Warmup && key == (CHILD.to_owned(), 1);
        self.issues.borrow_mut().push(Issue {
            conversation: turn.conversation_id.clone(),
            index: turn.turn_index,
            session: turn.x_correlation_id.clone(),
            phase: turn.credit_phase,
        });
        let mut outcome = self.inner.dispatch_turn(turn, observer, sleeper).await?;
        if failed {
            outcome.completion_error = CompletionError::Present;
            outcome.terminal = ReplayTerminalStatus::Failed;
            outcome.model_response.context_overflow = self.classify_overflow;
        }
        self.returned.borrow_mut().push(key);
        Ok(outcome)
    }
}

fn nested_rows(grandchild: &str) -> Vec<ReconstructedConversation> {
    let mut root = conversation("R", "R", None, &[0.0, 100.0]);
    let mut child = conversation("R", CHILD, Some("R"), &[1.0, 10.0, 30.0, 40.0]);
    for (parent, child_id, branch_id, start) in [
        (&mut root, CHILD, "root-child", 0.0),
        (&mut child, grandchild, "child-grandchild", 1.0),
    ] {
        parent.turns[0].spawn_branch.push(SpawnBranch {
            branch_id: branch_id.into(),
            source_order: 0,
            child_session_ids: vec![child_id.into()],
            background: false,
            mode_fork: false,
            start_timestamp_ms: Some(start),
            overlaps_parent_issue: true,
        });
    }
    root.turns[1].join_prerequisite.push(JoinPrerequisite {
        branch_id: "root-child".into(),
        child_session_ids: vec![CHILD.into()],
    });
    for index in [2, 3] {
        child.turns[index].join_prerequisite.push(JoinPrerequisite {
            branch_id: "child-grandchild".into(),
            child_session_ids: vec![grandchild.into()],
        });
    }
    let mut rows = vec![
        root,
        child,
        conversation("R", grandchild, Some(CHILD), &[2.0, 35.0]),
    ];
    // Overlaps C1 but precedes C2 in the recorded interval graph.
    rows[2].turns[0].api_time_ms = Some(20.0);
    for row in &mut rows {
        row.replay_scope_id =
            crate::agentx::replay_dependencies::weka_replay_dependency_scope(&row.session_id, "R");
    }
    rows
}

#[test]
fn overflow_join_bypass_still_waits_for_recorded_predecessor() {
    const WORKER: &str = "R::sa:C:wg:G";
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let mut rows = nested_rows(WORKER);
        // G1 overlaps C2: only G0 is C2's completed recorded predecessor,
        // and neither continuation waits for the other's held response.
        rows[2].turns[1].timestamp_ms = Some(28.0);
        rows[2].turns[1].api_time_ms = Some(20.0);
        let seed = add_primed_pressure_seed(&mut rows, "R");
        let mut cfg = config(
            &rows,
            &["R"],
            "R",
            AgenticPhase::Warmup,
            Some(7),
            new_warmup_handoff_carrier(),
        );
        use_two_primed_pressure_streams(&mut cfg, &rows, "R");
        let (shapes, _) =
            crate::phase_decision::agentic_replay::phase::build_shapes(&cfg.trees).unwrap();
        let predecessors =
            crate::phase_decision::agentic_replay::drive::prepare_predecessors(&shapes);
        let child_key = crate::agentx::replay_dependencies::ReplayTurnKey {
            conversation_id: CHILD.into(),
            turn_index: 2,
        };
        let worker_key = crate::agentx::replay_dependencies::ReplayTurnKey {
            conversation_id: WORKER.into(),
            turn_index: 0,
        };
        assert!(predecessors[&child_key].contains(&worker_key));
        let worker_next = crate::agentx::replay_dependencies::ReplayTurnKey {
            conversation_id: WORKER.into(),
            turn_index: 1,
        };
        assert!(
            !predecessors
                .get(&worker_next)
                .is_some_and(|keys| keys.contains(&child_key))
        );
        let prior_key = crate::agentx::replay_dependencies::ReplayTurnKey {
            conversation_id: CHILD.into(),
            turn_index: 1,
        };
        assert!(
            !predecessors
                .get(&prior_key)
                .is_some_and(|keys| keys.contains(&worker_key))
        );
        let dispatcher = Rc::new(NestedRecorder {
            inner: BarrierRecorder {
                clock: runtime_clock.clone(),
                pending: RefCell::new(Default::default()),
                issued: RefCell::new(Vec::new()),
            },
            issues: RefCell::new(Vec::new()),
            returned: RefCell::new(Vec::new()),
            classify_overflow: true,
        });
        let runtime = build_runtime(
            runtime_clock,
            dispatcher.clone(),
            crate::timing::Phase::Warmup,
        );
        let task_runtime = runtime.clone();
        let ledger = Rc::new(RefCell::new(None));
        let task_ledger = ledger.clone();
        let task = tokio::task::spawn_local(async move {
            crate::phase_decision::agentic_replay::phase::execute_warmup(
                task_runtime,
                Rc::new(RefCell::new(build_source(&rows))),
                &cfg,
                None,
                &task_ledger,
                false,
            )
            .await
        });
        nested_ready(&dispatcher, line!(), || {
            dispatcher.inner.has("R", 0) && dispatcher.inner.has(&seed, 0)
        })
        .await;
        dispatcher.inner.release("R", 0);
        dispatcher.inner.release(&seed, 0);
        nested_ready(&dispatcher, line!(), || {
            dispatcher.inner.has("R", 1) && dispatcher.inner.has(&seed, 1)
        })
        .await;
        dispatcher.inner.release(&seed, 1);
        nested_ready(&dispatcher, line!(), || {
            dispatcher.inner.has("R", 1) && dispatcher.inner.has(CHILD, 0)
        })
        .await;
        dispatcher.inner.release("R", 1);
        // G0 itself has a recorded predecessor on C0; release it first.
        dispatcher.inner.release(CHILD, 0);
        nested_ready(&dispatcher, line!(), || {
            dispatcher.inner.has(CHILD, 1) && dispatcher.inner.has(WORKER, 0)
        })
        .await;
        dispatcher.inner.release(CHILD, 1);
        nested_ready(&dispatcher, line!(), || {
            dispatcher.returned.borrow().contains(&(CHILD.into(), 1))
        })
        .await;
        assert!(!dispatcher.inner.has(CHILD, 2));
        assert!(dispatcher.inner.has(WORKER, 0));
        dispatcher.inner.release(WORKER, 0);
        nested_ready(&dispatcher, line!(), || {
            dispatcher.inner.has(CHILD, 2) && dispatcher.inner.has(WORKER, 1)
        })
        .await;
        // The recorded predecessor returned, but this dynamic join's child is
        // still live: bypass did not mean skipping the replay gate or quota.
        dispatcher.inner.release(CHILD, 2);
        dispatcher.inner.release(WORKER, 1);
        task.await.unwrap().unwrap();
        assert!(!runtime.has_fatal_error());
        assert_eq!(runtime.admission_state().open_owner_sessions, 0);
        assert_eq!(runtime.session_retire_errors(), 0);
        assert_eq!(dispatcher.issues.borrow().len(), 9);
        assert!(dispatcher.returned.borrow().contains(&(seed.clone(), 0)));
        assert!(dispatcher.returned.borrow().contains(&(seed.clone(), 1)));
        assert!(
            !dispatcher
                .issues
                .borrow()
                .iter()
                .any(|issue| issue.conversation == CHILD && issue.index == 3)
        );
        assert_eq!(
            ledger
                .borrow()
                .as_ref()
                .unwrap()
                .borrow()
                .snapshot()
                .children_truncated,
            0
        );
    });
    assert!(!result.deadlocked);
}

async fn nested_ready(recorder: &NestedRecorder, at_line: u32, predicate: impl Fn() -> bool) {
    for _ in 0..1000 {
        if predicate() {
            return;
        }
        // This control also awaits future replay deadlines, not only ready
        // callbacks. Yield to the injected clock rather than pinning time at zero.
        recorder.inner.clock.clone().sleep(MS).await;
    }
    panic!(
        "nested frontier at line {at_line}, clock={}, issues={:?}, returned={:?}",
        recorder.inner.clock.now_ns(),
        recorder.issues.borrow(),
        recorder.returned.borrow(),
    );
}

#[test]
fn overflow_bypass_survives_quota_handoff_but_not_later_join() {
    for classify_overflow in [false, true] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let result = drive_sim(clock, move |_| async move {
            let rows = nested_rows(GRANDCHILD);
            let mut cfg = config(
                &rows,
                &["R"],
                "R",
                AgenticPhase::Warmup,
                Some(4),
                new_warmup_handoff_carrier(),
            );
            let (shapes, _) =
                crate::phase_decision::agentic_replay::phase::build_shapes(&cfg.trees).unwrap();
            let predecessors =
                crate::phase_decision::agentic_replay::drive::prepare_predecessors(&shapes);
            let key = crate::agentx::replay_dependencies::ReplayTurnKey {
                conversation_id: CHILD.into(),
                turn_index: 2,
            };
            assert!(
                predecessors.get(&key).is_none_or(Vec::is_empty),
                "C2 has no recorded cross-agent predecessor; keep the gate enabled"
            );
            let dispatcher = Rc::new(NestedRecorder {
                inner: BarrierRecorder {
                    clock: runtime_clock.clone(),
                    pending: RefCell::new(Default::default()),
                    issued: RefCell::new(Vec::new()),
                },
                issues: RefCell::new(Vec::new()),
                returned: RefCell::new(Vec::new()),
                classify_overflow,
            });
            let runtime = build_runtime(
                runtime_clock.clone(),
                dispatcher.clone(),
                crate::timing::Phase::Warmup,
            );
            let source = Rc::new(RefCell::new(build_source(&rows)));
            let task_runtime = runtime.clone();
            let warmup_cfg = cfg.clone();
            let ledger = Rc::new(RefCell::new(None));
            let task_ledger = ledger.clone();
            let warmup = tokio::task::spawn_local(async move {
                crate::phase_decision::agentic_replay::phase::execute_warmup(
                    task_runtime,
                    source,
                    &warmup_cfg,
                    None,
                    &task_ledger,
                    false,
                )
                .await
            });
            // Overlap descendants coexist with the held parent. Preserve the
            // original completion sequence so C1 reaches quota while G0 is
            // still active; the overflow decision must survive that handoff.
            let warmup_order = [("R", 0), (CHILD, 0), (GRANDCHILD, 0), (CHILD, 1)];
            nested_ready(&dispatcher, line!(), || {
                dispatcher.inner.has("R", 0)
                    && dispatcher.inner.has(CHILD, 0)
                    && dispatcher.inner.has(GRANDCHILD, 0)
            })
            .await;
            assert_eq!(dispatcher.inner.pending.borrow().len(), 3);
            dispatcher.inner.release("R", 0);
            dispatcher.inner.release(CHILD, 0);
            nested_ready(&dispatcher, line!(), || dispatcher.inner.has(CHILD, 1)).await;
            dispatcher.inner.release(CHILD, 1);
            nested_ready(&dispatcher, line!(), || {
                dispatcher.returned.borrow().contains(&(CHILD.into(), 1))
            })
            .await;
            assert!(dispatcher.inner.has(GRANDCHILD, 0));
            dispatcher.inner.release(GRANDCHILD, 0);
            assert_eq!(
                dispatcher
                    .issues
                    .borrow()
                    .iter()
                    .map(|issue| (issue.conversation.clone(), issue.index))
                    .collect::<Vec<_>>(),
                warmup_order.map(|(conversation, index)| (conversation.to_owned(), index)),
            );
            warmup.await.unwrap().unwrap();
            assert!(!runtime.has_fatal_error());
            assert_eq!(runtime.admission_state().open_owner_sessions, 0);
            assert_eq!(runtime.session_retire_errors(), 0);
            let handoff = cfg.warmup_handoff.lock().unwrap().clone().unwrap();
            let tree = &handoff.lanes[&0];
            let child = tree
                .members
                .iter()
                .find(|member| member.template_id == CHILD)
                .unwrap();
            let grandchild = tree
                .members
                .iter()
                .find(|member| member.template_id == GRANDCHILD)
                .unwrap();
            let root = tree
                .members
                .iter()
                .find(|member| member.template_id == "R")
                .unwrap();
            assert_eq!(child.next_turn_index, 2);
            assert_eq!(child.waiting_on_children, !classify_overflow);
            assert_eq!(grandchild.next_turn_index, 1);
            assert!(root.waiting_on_children);
            let child_session = child.session_uuid.clone();
            let stats = ledger.borrow().as_ref().unwrap().borrow().snapshot();
            assert_eq!(
                (
                    stats.children_completed,
                    stats.children_errored,
                    stats.children_truncated
                ),
                (0, 0, 0)
            );
            assert!(
                !dispatcher
                    .issues
                    .borrow()
                    .iter()
                    .any(|issue| issue.conversation == CHILD && issue.index == 2)
            );

            cfg.phase = AgenticPhase::Profiling;
            let profile = crate::scheduling::test_util::scheduled_runtime(
                runtime_clock.clone(),
                runtime_clock.now_ns(),
                dispatcher.clone(),
                StopConfig {
                    expected_duration_ns: Some(50 * MS),
                    ..Default::default()
                },
                true,
                crate::timing::Phase::Profiling,
            );
            let profile_runtime = profile.clone();
            let driver_slot = Rc::new(RefCell::new(None));
            let task_driver = driver_slot.clone();
            let profile_task = tokio::task::spawn_local(async move {
                crate::phase_decision::agentic_replay::phase::execute_profiling(
                    profile_runtime,
                    Rc::new(RefCell::new(build_source(&rows))),
                    &cfg,
                    None,
                    &Rc::new(RefCell::new(None)),
                    &task_driver,
                    crate::phase_decision::agentic_replay::phase::prepare_profiling(
                        &cfg,
                        aiperf_core::dispatch::identity::IdentityScope::local_declared(
                            "agentic-local",
                        ),
                    )
                    .unwrap(),
                    false,
                )
                .await
            });
            nested_ready(&dispatcher, line!(), || dispatcher.inner.has(GRANDCHILD, 1)).await;
            let early_child = dispatcher.inner.has(CHILD, 2);
            if early_child {
                dispatcher.inner.release(CHILD, 2);
                nested_ready(&dispatcher, line!(), || {
                    driver_slot.borrow().as_ref().is_some_and(|driver| {
                        let book = driver.book.borrow();
                        let instance = book.lanes[0].as_ref().unwrap();
                        instance
                            .members
                            .iter()
                            .find(|member| member.template_id == CHILD)
                            .unwrap()
                            .next_index
                            == 3
                    })
                })
                .await;
                {
                    let slot = driver_slot.borrow();
                    let driver = slot.as_ref().unwrap();
                    let book = driver.book.borrow();
                    let instance = book.lanes[0].as_ref().unwrap();
                    let occurrence = instance
                        .members
                        .iter()
                        .position(|member| member.template_id == CHILD)
                        .unwrap();
                    assert!(
                        instance
                            .waiting_join(&driver.shapes[instance.shape_index], occurrence)
                            .is_some()
                    );
                    assert_eq!(instance.members[occurrence].skip_join_at, None);
                }
                assert!(
                    !dispatcher.inner.has(CHILD, 3),
                    "the later join still waits for the live grandchild"
                );
            }
            dispatcher.inner.release(GRANDCHILD, 1);
            nested_ready(&dispatcher, line!(), || {
                let pending = dispatcher
                    .inner
                    .pending
                    .borrow()
                    .keys()
                    .cloned()
                    .collect::<Vec<_>>();
                for (conversation, index) in pending {
                    dispatcher.inner.release(&conversation, index);
                }
                profile_task.is_finished()
            })
            .await;
            profile_task.await.unwrap().unwrap();
            assert!(!profile.has_fatal_error());
            assert_eq!(profile.admission_state().open_owner_sessions, 0);
            assert_eq!(profile.session_retire_errors(), 0);
            assert_eq!(
                early_child, classify_overflow,
                "only overflow bypasses the carried dynamic join"
            );
            let issues = dispatcher.issues.borrow();
            let resumed = issues
                .iter()
                .find(|issue| {
                    issue.conversation == CHILD
                        && issue.index == 2
                        && issue.phase == CreditPhase::Profiling
                })
                .unwrap();
            assert_eq!(resumed.session, child_session);
        });
        assert!(!result.deadlocked);
    }
}
