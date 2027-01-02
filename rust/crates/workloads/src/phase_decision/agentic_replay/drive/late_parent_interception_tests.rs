// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Late-parent interception after scheduling stops, with split root/child gates.

use super::*;
use crate::scheduling::scheduled::TurnLifecycleObserver;

struct StoppedPhase {
    child_dispatch_open: bool,
}

impl TurnLifecycleObserver for StoppedPhase {
    fn on_issue(&self, turn: &TurnToSend) -> bool {
        turn.agent_depth > 0 || turn.turn_index == 0
    }

    fn has_phase_ended(&self) -> bool {
        true
    }

    fn can_send_child_turn(&self) -> bool {
        self.child_dispatch_open
    }

    fn on_first_token(&self, _: uuid::Uuid) {}
    fn on_terminal(&self, _: &IssuedCredit, _: &TurnDispatchOutcome) {}
}

fn return_only_rows(final_parent: bool) -> Vec<ReconstructedConversation> {
    let mut root = conversation("root", "root", None, &[0.0, 50.0]);
    root.turns[0].spawn_branch.push(SpawnBranch {
        branch_id: "late".into(),
        source_order: 0,
        child_session_ids: vec!["child".into()],
        background: false,
        mode_fork: false,
        start_timestamp_ms: Some(100.0),
        overlaps_parent_issue: false,
    });
    join_on(&mut root.turns[1], "late", "child");
    if final_parent {
        root.turns.truncate(1);
        root.turns[0].spawn_branch[0].background = true;
    }
    vec![root, conversation("root", "child", Some("root"), &[100.0])]
}

fn setup_stopped(
    clock: Rc<dyn Clock>,
    rows: &[ReconstructedConversation],
    child_dispatch_open: bool,
) -> Rc<Driver> {
    let driver = setup_policy(
        clock,
        rows,
        0.0,
        AgenticPhase::Profiling,
        true,
        StopConfig::default(),
        CompletionError::Absent,
        true,
        false,
        false,
    );
    driver
        .runtime
        .set_turn_lifecycle_observer(Rc::new(StoppedPhase {
            child_dispatch_open,
        }));
    driver
}

#[test]
fn stopped_late_parent_does_not_spawn_or_recreate_join_ledger_events() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let rows = return_only_rows(false);
        let driver = setup_stopped(runtime_clock, &rows, false);
        driver.schedule_member(0, 0, 0);
        driver.runtime.scheduler().wait_idle().await;
        let stats = driver.ledger.borrow().snapshot();
        assert_eq!(driver.runtime.admission_state().requests_sent, 1);
        assert_eq!(
            (
                stats.children_spawned,
                stats.children_completed,
                stats.children_errored,
                stats.children_truncated,
                stats.children_delayed,
            ),
            (0, 0, 0, 0, 0)
        );
        assert_eq!(
            (
                stats.parents_suspended,
                stats.parents_resumed,
                stats.joins_suppressed,
            ),
            (0, 0, 0)
        );
        assert!(driver.parked.borrow().is_empty());
        assert!(!driver.runtime.has_fatal_error());
        driver.close_leases();
    });
    assert!(!outcome.deadlocked);
}

#[test]
fn stopped_root_join_closed_with_child_open_prevents_late_branch_events() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let rows = return_only_rows(false);
        let driver = setup_stopped(runtime_clock, &rows, true);
        assert!(driver.runtime.has_phase_ended());
        assert!(driver.runtime.can_send_child_turn());
        driver.schedule_member(0, 0, 0);
        driver.runtime.scheduler().wait_idle().await;
        let stats = driver.ledger.borrow().snapshot();
        assert_eq!(driver.runtime.admission_state().requests_sent, 1);
        assert_eq!(
            (
                stats.children_spawned,
                stats.children_completed,
                stats.children_errored,
                stats.children_truncated,
                stats.children_delayed,
                stats.parents_suspended,
                stats.parents_resumed,
                stats.joins_suppressed,
            ),
            (0, 0, 0, 0, 0, 0, 0, 0)
        );
        assert!(driver.parked.borrow().is_empty());
        assert!(!driver.runtime.has_fatal_error());
        assert!(
            driver.lanes_drained(),
            "ordinary continuation refusal must drain the root before cleanup"
        );
        driver.close_leases();
    });
    assert!(!outcome.deadlocked);
}

#[test]
fn stopped_final_parent_fans_out_while_child_dispatch_remains_open() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let rows = return_only_rows(true);
        let driver = setup_stopped(runtime_clock, &rows, true);
        driver.schedule_member(0, 0, 0);
        driver.runtime.scheduler().wait_idle().await;
        let stats = driver.ledger.borrow().snapshot();
        assert_eq!(driver.runtime.admission_state().requests_sent, 2);
        assert_eq!(
            (
                stats.children_spawned,
                stats.children_completed,
                stats.children_truncated,
            ),
            (1, 1, 0)
        );
        assert_eq!(stats.parents_suspended, 0);
        assert!(!driver.runtime.has_fatal_error());
        driver.close_leases();
    });
    assert!(!outcome.deadlocked);
}

#[test]
fn stopped_nested_parent_keeps_dispatchable_join_and_think_time() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let mut root = conversation("root", "root", None, &[0.0]);
        spawn_overlap(&mut root.turns[0], "early", "child", 0.0);
        root.turns[0].spawn_branch[0].background = true;
        let mut child = conversation("root", "child", Some("root"), &[0.0, 100.0]);
        child.turns[0].spawn_branch.push(SpawnBranch {
            branch_id: "nested".into(),
            source_order: 0,
            child_session_ids: vec!["grandchild".into()],
            background: false,
            mode_fork: false,
            start_timestamp_ms: Some(100.0),
            overlaps_parent_issue: false,
        });
        child.turns[1].delay_ms = Some(50.0);
        join_on(&mut child.turns[1], "nested", "grandchild");
        let rows = vec![
            root,
            child,
            conversation("root", "grandchild", Some("child"), &[100.0]),
        ];
        let driver = setup_stopped(runtime_clock, &rows, true);
        driver.schedule_member(0, 0, 0);
        // The background direct child is initial-live rather than causally
        // activated, so this fixture arms it explicitly like dispatch_all_live.
        driver.schedule_member(0, 1, 0);
        driver.runtime.scheduler().wait_idle().await;
        let stats = driver.ledger.borrow().snapshot();
        assert_eq!(driver.runtime.admission_state().requests_sent, 4);
        assert_eq!(
            (
                stats.children_spawned,
                stats.children_completed,
                stats.children_truncated,
            ),
            (2, 2, 0)
        );
        assert_eq!(
            (
                stats.parents_suspended,
                stats.parents_resumed,
                stats.joins_suppressed,
            ),
            (1, 1, 0)
        );
        assert!(
            driver.runtime.now_ns() >= 50 * MS,
            "the nested join must retain its recorded 50ms think-time"
        );
        assert!(!driver.runtime.has_fatal_error());
        driver.close_leases();
    });
    assert!(!outcome.deadlocked);
}
