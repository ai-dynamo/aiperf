// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Return-child dispatch refusal must settle before deciding to suspend a parent.

use super::*;

#[path = "return_child_gather_order_tests.rs"]
mod order_tests;

fn return_fork_rows() -> Vec<ReconstructedConversation> {
    let mut rows = rows();
    rows[0].turns[0].api_time_ms = Some(1.0);
    rows[1].turns[0].timestamp_ms = Some(1.0);
    let branch = &mut rows[0].turns[0].spawn_branch[0];
    branch.mode_fork = true;
    branch.overlaps_parent_issue = false;
    // A future recorded start keeps the child unborn at the initial cut;
    // FORK still dispatches immediately at the actual parent return.
    branch.start_timestamp_ms = Some(1.0);
    rows
}

#[test]
fn profiling_refused_return_child_does_not_suspend_its_parent() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let rows = return_fork_rows();
        let driver = setup_policy(
            runtime_clock,
            &rows,
            0.0,
            AgenticPhase::Profiling,
            false,
            StopConfig {
                total_expected_requests: Some(1),
                expected_duration_ns: Some(1000 * MS),
                ..Default::default()
            },
            CompletionError::Absent,
            true,
            false,
            false,
        );
        {
            let book = driver.book.borrow();
            let instance = book.lanes[0].as_ref().unwrap();
            assert_eq!(
                instance.members[0].next_index, 0,
                "root starts at turn zero"
            );
            assert_eq!(instance.members[1].state, MemberState::Dormant);
        }
        driver.schedule_member(0, 0, 0);
        driver.runtime.scheduler().wait_idle().await;
        let stats = driver.ledger.borrow().snapshot();
        driver.close_leases();
        assert_eq!(driver.runtime.admission_state().requests_sent, 1);
        assert_eq!(
            driver.first_dispatch_refusals.get(),
            1,
            "the child reached refusal settlement, not cutoff cancellation"
        );
        assert_eq!(
            stats.children_truncated,
            1,
            "the request-capped child stopped: spawned={}, suspended={}, resumed={}, suppressed={}",
            stats.children_spawned,
            stats.parents_suspended,
            stats.parents_resumed,
            stats.joins_suppressed
        );
        assert_eq!(
            stats.children_spawned, 0,
            "the causal registration rolled back"
        );
        // This standalone driver has no phase observer, so has_phase_ended is
        // false and the stopped late-parent guard is not exercised. The pinned
        // oracle dispatches and rolls back immediate children before
        // `_maybe_suspend_parent` counts a suspension.
        assert_eq!(stats.parents_suspended, 0);
        assert_eq!(stats.parents_resumed, 0);
        assert_eq!(stats.joins_suppressed, 0);
        assert!(!driver.runtime.has_fatal_error());
    });
    assert!(!result.deadlocked);
}

#[test]
fn profiling_admitted_return_child_still_suspends_its_parent() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let rows = return_fork_rows();
        let driver = setup_policy(
            runtime_clock,
            &rows,
            0.0,
            AgenticPhase::Profiling,
            false,
            StopConfig {
                total_expected_requests: Some(2),
                expected_duration_ns: Some(1000 * MS),
                ..Default::default()
            },
            CompletionError::Absent,
            true,
            false,
            false,
        );
        assert_eq!(
            driver.book.borrow().lanes[0].as_ref().unwrap().members[1].state,
            MemberState::Dormant
        );
        driver.schedule_member(0, 0, 0);
        driver.runtime.scheduler().wait_idle().await;
        let stats = driver.ledger.borrow().snapshot();
        driver.close_leases();
        assert_eq!(driver.runtime.admission_state().requests_sent, 2);
        assert_eq!(driver.first_dispatch_refusals.get(), 0);
        assert_eq!(
            stats.children_spawned, 1,
            "the first child issue was accepted"
        );
        assert_eq!(stats.children_truncated, 1, "its later turn hit the cap");
        assert_eq!(
            stats.parents_suspended, 1,
            "an admitted live child still gates"
        );
        assert!(!driver.runtime.has_fatal_error());
    });
    assert!(!result.deadlocked);
}
