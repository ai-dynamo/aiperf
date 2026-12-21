// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Phase-specific overflow lifecycle, independent of error-record classification.

use super::*;

fn overflow(start_ns: i64, end_ns: i64) -> TurnDispatchOutcome {
    let mut result = outcome(start_ns, end_ns, CompletionError::Present);
    result.terminal = ReplayTerminalStatus::Failed;
    result.model_response.context_overflow = true;
    result
}

fn nonfinal_rows() -> Vec<ReconstructedConversation> {
    let mut result = rows();
    result[0].turns.push(turn(150.0, Some(10.0), "root q2"));
    result[1].turns.push(turn(200.0, Some(10.0), "child q2"));
    result
}

#[test]
fn nonfinal_child_overflow_remains_live_only_in_warmup() {
    for phase in [AgenticPhase::Warmup, AgenticPhase::Profiling] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let result = drive_sim(clock, move |_| async move {
            let driver = setup(runtime_clock, &nonfinal_rows(), 5.0, phase, false, None);
            let returned = credit(&driver, 1, false);
            assert!(!returned.is_final_turn());
            assert_eq!(returned.turn_index, 1);
            let session = returned.x_correlation_id.clone();
            driver.book.borrow_mut().lanes[0].as_mut().unwrap().members[1].first_disposition =
                FirstDisposition::Issued;
            driver.on_return(0, 1, &returned, &overflow(0, MS)).await;
            let book = driver.book.borrow();
            let child = &book.lanes[0].as_ref().unwrap().members[1];
            assert_eq!(child.next_index, 2);
            assert_eq!(child.session_id.as_deref(), Some(session.as_str()));
            assert_eq!(
                child.state,
                if phase == AgenticPhase::Warmup {
                    MemberState::Live
                } else {
                    MemberState::Terminal
                }
            );
            drop(book);
            let ledger = driver.ledger.borrow().snapshot();
            assert_eq!(
                ledger.children_truncated,
                u64::from(phase == AgenticPhase::Profiling)
            );
            assert_eq!((ledger.children_completed, ledger.children_errored), (0, 0));
            assert!(!driver.runtime.has_fatal_error());
            driver.close_leases();
        });
        assert!(!result.deadlocked);
    }
}

#[test]
fn warmup_nonfinal_root_overflow_still_aborts() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let driver = setup(
            runtime_clock,
            &nonfinal_rows(),
            5.0,
            AgenticPhase::Warmup,
            false,
            None,
        );
        let returned = credit(&driver, 0, false);
        assert!(!returned.is_final_turn());
        driver.on_return(0, 0, &returned, &overflow(0, MS)).await;
        assert!(driver.runtime.has_fatal_error());
        assert_eq!(driver.runtime.admission_state().requests_sent, 0);
        driver.close_leases();
    });
    assert!(!result.deadlocked);
}

#[test]
fn warmup_overflow_does_not_fire_return_children() {
    for is_overflow in [false, true] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let result = drive_sim(clock, move |_| async move {
            let mut rows = nonfinal_rows();
            rows[1].turns[1].spawn_branch.push(SpawnBranch {
                branch_id: "nested".into(),
                source_order: 0,
                child_session_ids: vec!["grandchild".into()],
                background: true,
                mode_fork: false,
                start_timestamp_ms: Some(100.0),
                overlaps_parent_issue: false,
            });
            rows.push(conversation("root", "grandchild", Some("child"), &[1000.0]));
            let driver = setup(runtime_clock, &rows, 5.0, AgenticPhase::Warmup, false, None);
            let returned = credit(&driver, 1, false);
            assert!(!returned.is_final_turn());
            let mut response = overflow(0, MS);
            response.model_response.context_overflow = is_overflow;
            driver.on_return(0, 1, &returned, &response).await;
            let state = driver.book.borrow().lanes[0].as_ref().unwrap().members[2].state;
            driver.runtime.scheduler().wait_idle().await;
            assert_eq!(state == MemberState::Dormant, is_overflow);
            assert!(!driver.runtime.has_fatal_error());
            driver.close_leases();
        });
        assert!(!result.deadlocked);
    }
}

#[test]
fn warmup_overflow_skips_join_interception_with_live_grandchild() {
    for is_overflow in [false, true] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let result = drive_sim(clock, move |_| async move {
            let mut rows = nonfinal_rows();
            spawn_overlap(&mut rows[1].turns[0], "nested", "grandchild", 0.0);
            join_on(&mut rows[1].turns[2], "nested", "grandchild");
            rows.push(conversation(
                "root",
                "grandchild",
                Some("child"),
                &[0.0, 1000.0],
            ));
            let driver = setup_policy(
                runtime_clock,
                &rows,
                5.0,
                AgenticPhase::Warmup,
                true,
                StopConfig::default(),
                CompletionError::Absent,
                true,
                true,
                false,
            );
            // Initial snapshots seed direct children, not this nested branch.
            // Activate it through the actual causal registration/dispatch seam.
            driver.fire_branches_at_issue(0, 1, 0, uuid::Uuid::new_v4());
            assert_eq!(
                driver.book.borrow().lanes[0].as_ref().unwrap().members[2].state,
                MemberState::Live,
            );
            let returned = credit(&driver, 1, false);
            assert!(!returned.is_final_turn());
            driver.book.borrow_mut().lanes[0].as_mut().unwrap().members[1].first_disposition =
                FirstDisposition::Issued;
            let mut response = overflow(0, MS);
            response.model_response.context_overflow = is_overflow;
            driver.on_return(0, 1, &returned, &response).await;
            let (intercepted, next_index, grandchild_live) = {
                let book = driver.book.borrow();
                let instance = book.lanes[0].as_ref().unwrap();
                (
                    instance.parked_joins.iter().any(|join| join.member == 1),
                    instance.members[1].next_index,
                    instance.members[2].state == MemberState::Live,
                )
            };
            driver.runtime.scheduler().wait_idle().await;
            assert!(!driver.runtime.has_fatal_error());
            driver.close_leases();
            assert_eq!(next_index, 2);
            assert!(grandchild_live);
            assert_eq!(
                intercepted, !is_overflow,
                "only generic returns intercept the next join; overflow still uses ordinary replay admission"
            );
        });
        assert!(!result.deadlocked);
    }
}

#[test]
fn baseline_primer_overflow_preserves_existing_child_join() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let mut rows = nonfinal_rows();
        spawn_overlap(&mut rows[1].turns[0], "nested", "grandchild", 0.0);
        join_on(&mut rows[1].turns[1], "nested", "grandchild");
        rows.push(conversation(
            "root",
            "grandchild",
            Some("child"),
            &[0.0, 1000.0],
        ));
        let driver = setup(runtime_clock, &rows, 5.0, AgenticPhase::Warmup, false, None);
        driver.fire_branches_at_issue(0, 1, 0, uuid::Uuid::new_v4());
        let gate = crate::phase_decision::agentic_replay::drive::prepare_replay_gate(
            &driver.book.borrow(),
            crate::phase_decision::agentic_replay::drive::prepare_predecessors(&driver.shapes),
            None,
            false,
        )
        .unwrap();
        let primer = Driver::new(
            driver.runtime.clone(),
            driver.source.clone(),
            driver.book.clone(),
            driver.shapes.clone(),
            fixture_config(&rows, 5.0, AgenticPhase::Warmup).lanes,
            None,
            DriveConfig {
                phase: AgenticPhase::Warmup,
                priming: true,
                chain: false,
                zero_idle: false,
                build_options: TurnBuildOptions {
                    phase: aiperf_core::model::exchange::credit::CreditPhase::Warmup,
                    output_token_limit: std::num::NonZeroU32::new(1),
                    ..Default::default()
                },
                quota_per_lane: None,
                recycle_on_drain: false,
                gate_active: false,
                fail_fast: false,
            },
            driver.ledger.clone(),
            gate,
        );
        let turn = primer.prepare_primer(0, 1, 0).unwrap();
        let returned = turn.to_issued_credit(1, 0, None);
        assert_eq!(returned.turn_index, 0);
        assert!(!returned.is_final_turn());
        primer.on_return(0, 1, &returned, &overflow(0, MS)).await;
        {
            let book = driver.book.borrow();
            let instance = book.lanes[0].as_ref().unwrap();
            assert_eq!(instance.members[1].next_index, 1);
            assert_eq!(instance.members[1].skip_join_at, None);
            assert!(
                instance
                    .waiting_join(&driver.shapes[instance.shape_index], 1)
                    .is_some()
            );
        }
        driver.runtime.scheduler().cancel_pending();
        driver.runtime.scheduler().wait_idle().await;
        assert!(!driver.runtime.has_fatal_error());
        driver.close_leases();
    });
    assert!(!result.deadlocked);
}

#[test]
fn final_child_overflow_is_error_not_truncation_in_both_phases() {
    for phase in [AgenticPhase::Warmup, AgenticPhase::Profiling] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let result = drive_sim(clock, move |_| async move {
            let driver = setup(runtime_clock, &rows(), 5.0, phase, false, None);
            let returned = credit(&driver, 1, true);
            assert!(returned.is_final_turn());
            driver.book.borrow_mut().lanes[0].as_mut().unwrap().members[1].first_disposition =
                FirstDisposition::Issued;
            driver.on_return(0, 1, &returned, &overflow(0, MS)).await;
            let ledger = driver.ledger.borrow().snapshot();
            assert_eq!(ledger.children_errored, 1);
            assert_eq!(ledger.children_truncated, 0);
            assert!(!driver.runtime.has_fatal_error());
            driver.close_leases();
        });
        assert!(!result.deadlocked);
    }
}
