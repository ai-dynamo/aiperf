// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual prepared-source warmup, quota drain, handoff and profiling resume.

#[path = "warmup_overflow_nested_tests.rs"]
mod nested;

use super::*;
use aiperf_core::model::exchange::credit::CreditPhase;

#[derive(Clone, Debug)]
struct Issue {
    conversation: String,
    index: usize,
    session: String,
    phase: CreditPhase,
}

struct OverflowRecorder {
    clock: Rc<dyn Clock>,
    log: RefCell<Vec<Issue>>,
    root_failure: bool,
    classify_overflow: bool,
}

#[async_trait(?Send)]
impl TurnDispatcher for OverflowRecorder {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        _: &dyn RequestObserver,
        _: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        self.log.borrow_mut().push(Issue {
            conversation: turn.conversation_id.clone(),
            index: turn.turn_index,
            session: turn.x_correlation_id.clone(),
            phase: turn.credit_phase,
        });
        let failed = turn.credit_phase == CreditPhase::Warmup
            && turn.conversation_id == if self.root_failure { "R" } else { "C" };
        let start_ns = self.clock.now_ns();
        self.clock.clone().sleep(MS).await;
        Ok(TurnDispatchOutcome {
            completion_error: if failed {
                CompletionError::Present
            } else {
                CompletionError::Absent
            },
            start_ns,
            end_ns: self.clock.now_ns(),
            last_content_ns: None,
            terminal: if failed {
                ReplayTerminalStatus::Failed
            } else {
                ReplayTerminalStatus::Completed
            },
            response_text: String::new(),
            model_response: ModelResponseMetadata {
                context_overflow: failed && self.classify_overflow,
                ..Default::default()
            },
            chat_capture: None,
            prompt_tokens: None,
            completion_tokens: Some(0),
            http: Default::default(),
        })
    }
}

fn source_and_config(quota: Option<u32>) -> (Vec<ReconstructedConversation>, AgenticReplayConfig) {
    let mut root = conversation("R", "R", None, &[0.0, 100.0, 200.0]);
    root.turns[0].spawn_branch.push(SpawnBranch {
        branch_id: "R:child".into(),
        source_order: 0,
        child_session_ids: vec!["C".into()],
        background: false,
        mode_fork: false,
        start_timestamp_ms: Some(0.0),
        overlaps_parent_issue: true,
    });
    root.turns[1].join_prerequisite.push(JoinPrerequisite {
        branch_id: "R:child".into(),
        child_session_ids: vec!["C".into()],
    });
    let rows = vec![root, conversation("R", "C", Some("R"), &[0.0, 20.0, 40.0])];
    let mut cfg = config(
        &rows,
        &["R"],
        "R",
        AgenticPhase::Warmup,
        quota,
        new_warmup_handoff_carrier(),
    );
    let mut lanes = (*cfg.lanes).clone();
    lanes.lanes[0] = CanonicalTraceIndex::build(&rows)
        .unwrap()
        .snapshot_at("R", 5.0)
        .unwrap()
        .unwrap();
    cfg.lanes = Arc::new(lanes);
    (rows, cfg)
}

#[test]
fn warmup_overflow_survives_primers_quota_and_profiling_resume() {
    for quota in [None, Some(1)] {
        for classify_overflow in [false, true] {
            let clock = Rc::new(SimClock::new());
            let runtime_clock: Rc<dyn Clock> = clock.clone();
            let result = drive_sim(clock, move |_| async move {
                let dispatcher = Rc::new(OverflowRecorder {
                    clock: runtime_clock.clone(),
                    log: RefCell::new(Vec::new()),
                    root_failure: false,
                    classify_overflow,
                });
                let runtime = build_runtime(
                    runtime_clock.clone(),
                    dispatcher.clone(),
                    crate::timing::Phase::Warmup,
                );
                let (rows, mut cfg) = source_and_config(quota);
                let ledger = Rc::new(RefCell::new(None));
                crate::phase_decision::agentic_replay::phase::execute_warmup(
                    runtime.clone(),
                    Rc::new(RefCell::new(build_source(&rows))),
                    &cfg,
                    None,
                    &ledger,
                    false,
                )
                .await
                .unwrap();
                assert!(!runtime.has_fatal_error());
                assert_eq!(runtime.admission_state().open_owner_sessions, 0);
                assert_eq!(runtime.session_retire_errors(), 0);
                let handoff = cfg.warmup_handoff.lock().unwrap().clone().unwrap();
                let child = handoff.lanes[&0]
                    .members
                    .iter()
                    .find(|member| member.template_id == "C")
                    .unwrap();
                let expected_index = if quota.is_some() { 2 } else { 1 };
                assert_eq!(child.next_turn_index, expected_index);
                let session = child.session_uuid.clone();
                let warmup = dispatcher.log.borrow().clone();
                let child_calls = warmup
                    .iter()
                    .filter(|issue| issue.conversation == "C")
                    .collect::<Vec<_>>();
                assert_eq!(
                    child_calls
                        .iter()
                        .map(|issue| issue.index)
                        .collect::<Vec<_>>(),
                    if quota.is_some() { vec![0, 1] } else { vec![0] }
                );
                assert!(child_calls.iter().all(|issue| issue.session == session));
                assert!(
                    warmup
                        .iter()
                        .filter(|issue| issue.conversation == "R")
                        .all(|issue| issue.index == 0),
                    "child overflow cannot release the parent's join"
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
                let slot = Rc::new(RefCell::new(None));
                let driver_slot = Rc::new(RefCell::new(None));
                crate::phase_decision::agentic_replay::phase::execute_profiling(
                    profile.clone(),
                    Rc::new(RefCell::new(build_source(&rows))),
                    &cfg,
                    None,
                    &slot,
                    &driver_slot,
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
                .unwrap();
                assert!(!profile.has_fatal_error());
                assert_eq!(profile.admission_state().open_owner_sessions, 0);
                assert_eq!(profile.session_retire_errors(), 0);
                let log = dispatcher.log.borrow();
                let resumed = log
                    .iter()
                    .find(|issue| {
                        issue.phase == CreditPhase::Profiling && issue.conversation == "C"
                    })
                    .unwrap();
                assert_eq!(resumed.index, expected_index);
                assert_eq!(resumed.session, session);
            });
            assert!(!result.deadlocked);
        }
    }
}

#[test]
fn timestamp_less_resume_does_not_replay_pre_cursor_children_or_hold_join() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let dispatcher = Rc::new(OverflowRecorder {
            clock: runtime_clock.clone(),
            log: RefCell::new(Vec::new()),
            root_failure: false,
            classify_overflow: false,
        });
        let runtime = build_runtime(
            runtime_clock.clone(),
            dispatcher.clone(),
            crate::timing::Phase::Warmup,
        );
        let (mut rows, _) = source_and_config(None);
        let join = rows[0].turns[1].join_prerequisite.remove(0);
        rows[0].turns[2].join_prerequisite.push(join);
        let mut cfg = config(
            &rows,
            &["R"],
            "R",
            AgenticPhase::Warmup,
            None,
            new_warmup_handoff_carrier(),
        );
        for conversation in &mut rows {
            for turn in &mut conversation.turns {
                turn.timestamp_ms = None;
                turn.delay_ms = None;
                turn.api_time_ms = None;
            }
        }
        for tree in Rc::get_mut(&mut cfg.trees)
            .expect("fresh fixture owns its tree specs")
            .iter_mut()
        {
            for interval in &mut tree.recorded_intervals {
                interval.timestamp_ms = None;
                interval.delay_ms = None;
                interval.api_time_ms = None;
            }
        }
        let mut lanes = (*cfg.lanes).clone();
        lanes.lanes[0] = CanonicalTraceIndex::build(&rows)
            .unwrap()
            .snapshot_without_timestamps("R", 1)
            .unwrap()
            .unwrap();
        lanes.recycle_roots.clear();
        cfg.lanes = Arc::new(lanes);
        let ledger = Rc::new(RefCell::new(None));
        crate::phase_decision::agentic_replay::phase::execute_warmup(
            runtime.clone(),
            Rc::new(RefCell::new(build_source(&rows))),
            &cfg,
            None,
            &ledger,
            false,
        )
        .await
        .unwrap();
        assert!(!runtime.has_fatal_error());
        assert_eq!(runtime.admission_state().open_owner_sessions, 0);
        assert_eq!(runtime.session_retire_errors(), 0);
        let warmup: Vec<_> = dispatcher
            .log
            .borrow()
            .iter()
            .filter(|issue| issue.phase == CreditPhase::Warmup)
            .map(|issue| (issue.conversation.clone(), issue.index))
            .collect();
        assert_eq!(warmup, [("R".to_owned(), 0)]);

        cfg.phase = AgenticPhase::Profiling;
        let profile = crate::scheduling::test_util::scheduled_runtime(
            runtime_clock.clone(),
            runtime_clock.now_ns(),
            dispatcher.clone(),
            StopConfig::default(),
            true,
            crate::timing::Phase::Profiling,
        );
        let slot = Rc::new(RefCell::new(None));
        let driver_slot = Rc::new(RefCell::new(None));
        crate::phase_decision::agentic_replay::phase::execute_profiling(
            profile.clone(),
            Rc::new(RefCell::new(build_source(&rows))),
            &cfg,
            None,
            &slot,
            &driver_slot,
            crate::phase_decision::agentic_replay::phase::prepare_profiling(
                &cfg,
                aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
            )
            .unwrap(),
            false,
        )
        .await
        .unwrap();
        assert!(!profile.has_fatal_error());
        assert_eq!(profile.admission_state().open_owner_sessions, 0);
        assert_eq!(profile.session_retire_errors(), 0);
        let log = dispatcher.log.borrow();
        let profiling: Vec<_> = log
            .iter()
            .filter(|issue| issue.phase == CreditPhase::Profiling)
            .collect();
        let turns = |conversation: &str| {
            profiling
                .iter()
                .filter(|issue| issue.conversation == conversation)
                .map(|issue| issue.index)
                .collect::<Vec<_>>()
        };
        assert_eq!(turns("C"), Vec::<usize>::new());
        assert_eq!(turns("R"), [1, 2]);
        assert_eq!(profiling.len(), 2, "only the remaining root turns run");
        assert!(
            profiling
                .iter()
                .any(|issue| issue.conversation == "R" && issue.index == 2),
            "the unspawned join must not hold the parent"
        );
    });
    assert!(!result.deadlocked);
}

#[test]
fn warmup_root_overflow_aborts_before_pressure_and_publishes_no_handoff() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let dispatcher = Rc::new(OverflowRecorder {
            clock: runtime_clock.clone(),
            log: RefCell::new(Vec::new()),
            root_failure: true,
            classify_overflow: true,
        });
        let runtime = build_runtime(
            runtime_clock,
            dispatcher.clone(),
            crate::timing::Phase::Warmup,
        );
        let (rows, cfg) = source_and_config(Some(1));
        let ledger = Rc::new(RefCell::new(None));
        crate::phase_decision::agentic_replay::phase::execute_warmup(
            runtime.clone(),
            Rc::new(RefCell::new(build_source(&rows))),
            &cfg,
            None,
            &ledger,
            false,
        )
        .await
        .unwrap();
        assert!(runtime.has_fatal_error());
        assert!(cfg.warmup_handoff.lock().unwrap().is_none());
        assert!(dispatcher.log.borrow().iter().all(|issue| issue.index == 0));
        assert_eq!(runtime.admission_state().open_owner_sessions, 0);
        assert_eq!(runtime.session_retire_errors(), 0);
    });
    assert!(!result.deadlocked);
}
