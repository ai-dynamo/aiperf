// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Oracle-generated admission checkpoints, before any child backend response.
//!
//! These component controls match e4bb BranchOrchestrator.intercept, not its
//! callback handler, real issuer, HTTP bodies, timing or performance. The oracle
//! scripts the external issuer; native admission is real and its backend holds
//! every child response. Rejected trials have different observation seams:
//! native refusal counters versus the oracle issuer call, not an event rewrite.

use super::*;
use crate::scheduling::scheduled::TurnLifecycleObserver;
use serde_json::{Value, json};
use std::rc::Weak;

struct HoldingChildren {
    clock: Rc<dyn Clock>,
    child_dispatches: Cell<usize>,
    child_responses: Cell<usize>,
}

#[async_trait(?Send)]
impl TurnDispatcher for HoldingChildren {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        _: &dyn RequestObserver,
        _: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        if turn.agent_depth > 0 {
            self.child_dispatches.set(self.child_dispatches.get() + 1);
            std::future::pending::<()>().await;
            self.child_responses.set(self.child_responses.get() + 1);
        }
        Ok(TurnDispatchOutcome {
            completion_error: CompletionError::Absent,
            start_ns: self.clock.now_ns(),
            end_ns: self.clock.now_ns(),
            last_content_ns: None,
            terminal: ReplayTerminalStatus::Completed,
            response_text: String::new(),
            model_response: ModelResponseMetadata::default(),
            chat_capture: None,
            prompt_tokens: None,
            completion_tokens: None,
            http: Default::default(),
        })
    }
}

struct AdmissionEvents {
    driver: Weak<Driver>,
    ready_peer: bool,
    peer_ran: Rc<Cell<bool>>,
    events: Rc<RefCell<Vec<Value>>>,
}

impl TurnLifecycleObserver for AdmissionEvents {
    fn on_issue(&self, turn: &TurnToSend) -> bool {
        if turn.agent_depth > 0 {
            let driver = self.driver.upgrade().unwrap();
            let stats = driver.ledger.borrow().snapshot();
            self.events.borrow_mut().push(json!({
                "event": "dispatch_first_turn",
                "conversation_id": turn.conversation_id,
                "parents_suspended": stats.parents_suspended,
                "children_spawned": stats.children_spawned,
                "peer_ran": self.peer_ran.get(),
            }));
        }
        true
    }

    fn on_first_token(&self, _: uuid::Uuid) {}

    fn on_terminal(&self, credit: &IssuedCredit, _: &TurnDispatchOutcome) {
        if self.ready_peer && credit.agent_depth == 0 && credit.turn_index == 0 {
            let ran = self.peer_ran.clone();
            let events = self.events.clone();
            self.driver
                .upgrade()
                .unwrap()
                .runtime
                .scheduler()
                .execute_async(Box::pin(async move {
                    ran.set(true);
                    events.borrow_mut().push(json!({"event": "ready_peer"}));
                }));
        }
    }
}

fn probe_rows(children: &[String]) -> Vec<ReconstructedConversation> {
    let mut root = conversation("p", "p", None, &[0.0, 10.0]);
    root.turns[0].api_time_ms = Some(1.0);
    root.turns[0].spawn_branch.push(SpawnBranch {
        branch_id: "p:0".into(),
        source_order: 0,
        child_session_ids: children.to_vec(),
        background: false,
        mode_fork: true,
        start_timestamp_ms: Some(1.0),
        overlaps_parent_issue: false,
    });
    root.turns[1].join_prerequisite.push(JoinPrerequisite {
        branch_id: "p:0".into(),
        child_session_ids: children.to_vec(),
    });
    let mut rows = vec![root];
    rows.extend(
        children
            .iter()
            .map(|id| conversation("p", id, Some("p"), &[1.0])),
    );
    rows
}

fn probe_driver(
    clock: Rc<dyn Clock>,
    rows: &[ReconstructedConversation],
    dispatcher: Rc<HoldingChildren>,
    admitted: bool,
) -> Rc<Driver> {
    let runtime = crate::scheduling::test_util::scheduled_runtime(
        clock,
        0,
        dispatcher,
        StopConfig {
            total_expected_requests: Some(if admitted { 100 } else { 1 }),
            ..Default::default()
        },
        true,
        crate::timing::Phase::Profiling,
    );
    let trees = build_tree_specs(rows).unwrap();
    let snapshot = CanonicalTraceIndex::build(rows)
        .unwrap()
        .snapshot_at("p", 0.0)
        .unwrap()
        .unwrap();
    let lanes = Arc::new(AgenticLanePlan {
        lanes: vec![snapshot],
        recycle_roots: vec!["p".into()],
        sampler_draws: 1,
        loop_layout: None,
    });
    let (shapes, roots) =
        crate::phase_decision::agentic_replay::phase::build_shapes(&trees).unwrap();
    let book = Rc::new(RefCell::new(
        InstanceBook::realize_plan(
            &lanes,
            &shapes,
            &roots,
            "probe".into(),
            CacheBustTarget::None,
            aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
        )
        .unwrap(),
    ));
    let ledger = Rc::new(RefCell::new(AgenticBranchLedger::default()));
    crate::phase_decision::agentic_replay::phase::register_phase_members(&book, &shapes, &ledger);
    let gate = super::super::prepare_replay_gate(
        &book.borrow(),
        super::super::prepare_predecessors(&shapes),
        None,
        false,
    )
    .unwrap();
    let driver = Driver::new(
        runtime,
        Rc::new(RefCell::new(source(rows))),
        book,
        Rc::new(shapes),
        lanes,
        None,
        DriveConfig {
            phase: AgenticPhase::Profiling,
            priming: false,
            chain: true,
            zero_idle: false,
            build_options: TurnBuildOptions::default(),
            quota_per_lane: None,
            recycle_on_drain: false,
            gate_active: false,
            fail_fast: false,
        },
        ledger,
        gate,
    );
    driver.open_leases();
    driver
}

#[test]
fn return_child_admission_checkpoints_match_executed_oracle() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../../tests/phase_decision/fixtures/agentx_return_child_gather_oracle.json"
    ))
    .unwrap();
    assert_eq!(
        fixture["oracle_revision"],
        "e4bb2f835ffedbbe6b76252ea5c93caec68c5faf"
    );
    let cases = fixture["cases"].as_object().unwrap();
    assert_eq!(cases.len(), 4);
    for (name, expected) in cases {
        assert_eq!(expected["fixture"]["mode"], "fork");
        assert_eq!(expected["fixture"]["branch_start_ms"].as_f64(), Some(1.0));
        assert_eq!(
            expected["fixture"]["child_timestamp_ms"].as_f64(),
            Some(1.0)
        );
        assert_eq!(expected["backend_responses_delivered"].as_u64(), Some(0));
        let children: Vec<String> =
            serde_json::from_value(expected["fixture"]["children"].clone()).unwrap();
        let admitted = expected["fixture"]["scripted_admission"].as_bool().unwrap();
        let ready_peer = expected["fixture"]["ready_peer"].as_bool().unwrap();
        let expected = expected.clone();
        let name = name.clone();
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let result = drive_sim(clock, move |_| async move {
            let dispatcher = Rc::new(HoldingChildren {
                clock: runtime_clock.clone(),
                child_dispatches: Cell::new(0),
                child_responses: Cell::new(0),
            });
            let driver = probe_driver(
                runtime_clock,
                &probe_rows(&children),
                dispatcher.clone(),
                admitted,
            );
            assert!(
                driver.book.borrow().lanes[0]
                    .as_ref()
                    .unwrap()
                    .members
                    .iter()
                    .skip(1)
                    .all(|member| member.state == MemberState::Dormant)
            );
            let observer = Rc::new(AdmissionEvents {
                driver: Rc::downgrade(&driver),
                ready_peer,
                peer_ran: Rc::new(Cell::new(false)),
                events: Rc::new(RefCell::new(Vec::new())),
            });
            driver.runtime.set_turn_lifecycle_observer(observer.clone());
            driver.schedule_member(0, 0, 0);
            let mut reached = false;
            for _ in 0..128 {
                tokio::task::yield_now().await;
                reached = if admitted {
                    driver.ledger.borrow().snapshot().parents_suspended == 1
                        && dispatcher.child_dispatches.get() == children.len()
                } else {
                    driver.first_dispatch_refusals.get() == 1
                        && driver.runtime.scheduler().task_count() == 0
                };
                if reached {
                    break;
                }
            }
            assert!(reached, "checkpoint not reached: {name}");
            let parent_parked = driver.book.borrow().lanes[0]
                .as_ref()
                .is_some_and(|instance| instance.parked_joins.iter().any(|join| join.member == 0));
            assert_eq!(
                parent_parked,
                expected["intercept_return"].as_bool().unwrap(),
                "parent continuation interception: {name}"
            );
            let stats = driver.ledger.borrow().snapshot();
            let mut observed = serde_json::to_value(stats).unwrap();
            let expected_stats = expected["stats_at_intercept_return"].as_object().unwrap();
            assert_eq!(expected_stats.len(), 9);
            observed
                .as_object_mut()
                .unwrap()
                .retain(|key, _| expected_stats.contains_key(key));
            assert_eq!(
                &observed, &expected["stats_at_intercept_return"],
                "nine counters: {name}"
            );
            assert_eq!(
                dispatcher.child_responses.get(),
                0,
                "no child response: {name}"
            );
            assert_eq!(
                driver.runtime.admission_state().requests_sent,
                1 + if admitted { children.len() as u64 } else { 0 }
            );
            if admitted {
                assert_eq!(
                    &*observer.events.borrow(),
                    expected["events"].as_array().unwrap(),
                    "admission order: {name}"
                );
                assert_eq!(driver.first_dispatch_refusals.get(), 0);
            } else {
                assert!(observer.events.borrow().is_empty());
                assert_eq!(
                    expected["events"].as_array().unwrap().len(),
                    driver.first_dispatch_refusals.get()
                );
            }
            println!(
                "NATIVE-GATHER-CHECKPOINT {}",
                json!({"case": name, "stats": observed, "accepted_events": &*observer.events.borrow()})
            );
            driver.complete_phase();
            driver.runtime.scheduler().cancel_all();
            driver.runtime.scheduler().wait_idle().await;
            driver.close_leases();
            assert_eq!(driver.runtime.scheduler().task_count(), 0);
            assert_eq!(driver.runtime.admission_state().open_owner_sessions, 0);
            assert_eq!(driver.runtime.session_retire_errors(), 0);
        });
        assert!(!result.deadlocked);
    }
}
