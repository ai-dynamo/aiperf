// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The DAG-scoped fail-fast opt-in (`AIPERF_DAG_FAIL_FAST`).
//!
//! Driver-level cases for the cascade; the default-false path and the
//! environment wiring are covered end to end in the runtime integration suite
//! (`agentx_branch_ledger_e2e::dag_fail_fast_*`).

use super::*;

/// One overlap-SPAWN branch at recorded start 0 on a parent turn.
fn spawn(turn: &mut ReconstructedTurn, branch_id: &str, source_order: usize, children: &[&str]) {
    turn.spawn_branch.push(SpawnBranch {
        branch_id: branch_id.into(),
        source_order,
        child_session_ids: children.iter().map(|child| (*child).into()).collect(),
        background: false,
        mode_fork: false,
        start_timestamp_ms: Some(0.0),
        overlaps_parent_issue: true,
    });
}

/// A join on a parent turn requiring every listed child of `branch_id`.
fn join(turn: &mut ReconstructedTurn, branch_id: &str, children: &[&str]) {
    turn.join_prerequisite.push(JoinPrerequisite {
        branch_id: branch_id.into(),
        child_session_ids: children.iter().map(|child| (*child).into()).collect(),
    });
}

/// Parent R with one overlap-SPAWN branch carrying two children (A and B) and
/// one join gate on R's turn 1 requiring both. B replays `b_timestamps`.
fn two_child_rows(b_timestamps: &[f64]) -> Vec<ReconstructedConversation> {
    let mut root = conversation("root", "root", None, &[0.0, 50.0]);
    root.turns[1].delay_ms = Some(50.0);
    spawn(&mut root.turns[0], "b", 0, &["a", "b"]);
    join(&mut root.turns[1], "b", &["a", "b"]);
    vec![
        root,
        conversation("root", "a", Some("root"), &[0.0]),
        conversation("root", "b", Some("root"), b_timestamps),
    ]
}

/// R/A/B plus a LATER branch: R's turn 2 spawns C, which stays dormant until
/// R reaches turn 2.
fn later_branch_rows() -> Vec<ReconstructedConversation> {
    let mut root = conversation("root", "root", None, &[0.0, 50.0, 100.0]);
    root.turns[1].delay_ms = Some(50.0);
    spawn(&mut root.turns[0], "b", 0, &["a", "b"]);
    join(&mut root.turns[1], "b", &["a", "b"]);
    root.turns[2].spawn_branch.push(SpawnBranch {
        branch_id: "late".into(),
        // Source order is parent-wide: turn 0's branch holds 0.
        source_order: 1,
        child_session_ids: vec!["c".into()],
        background: false,
        mode_fork: false,
        start_timestamp_ms: Some(100.0),
        overlaps_parent_issue: true,
    });
    vec![
        root,
        conversation("root", "a", Some("root"), &[0.0]),
        conversation("root", "b", Some("root"), &[0.0]),
        conversation("root", "c", Some("root"), &[100.0]),
    ]
}

/// R with two active branches on turn 0 — b1=[A,B] and b2=[C] — and a join
/// on R's turn 1 requiring b1's children.
fn two_branch_rows() -> Vec<ReconstructedConversation> {
    let mut root = conversation("root", "root", None, &[0.0, 50.0]);
    root.turns[1].delay_ms = Some(50.0);
    spawn(&mut root.turns[0], "b1", 0, &["a", "b"]);
    spawn(&mut root.turns[0], "b2", 1, &["c"]);
    join(&mut root.turns[1], "b1", &["a", "b"]);
    vec![
        root,
        conversation("root", "a", Some("root"), &[0.0]),
        conversation("root", "b", Some("root"), &[0.0]),
        conversation("root", "c", Some("root"), &[0.0]),
    ]
}

/// The single occurrence index whose member replays `template`.
fn occurrence_of(driver: &Rc<Driver>, template: &str) -> usize {
    let book = driver.book.borrow();
    let instance = book.lanes[0].as_ref().unwrap();
    let matches: Vec<usize> = instance
        .members
        .iter()
        .filter(|member| member.template_id == template)
        .map(|member| member.occurrence)
        .collect();
    assert_eq!(matches.len(), 1, "one occurrence replays {template}");
    matches[0]
}

/// Drive R to its join park: R's turn 0 returns at 100ms and parks its turn 1
/// on the join (deadline 170ms) while every turn-0 child is still live. With
/// `past_deadline` the clock then advances past the deadline, so only the
/// children hold the join.
async fn park_parent(
    clock: Rc<dyn Clock>,
    rows: &[ReconstructedConversation],
    fail_fast: bool,
    past_deadline: bool,
) -> Rc<Driver> {
    let driver = setup_policy(
        clock.clone(),
        rows,
        0.0,
        AgenticPhase::Profiling,
        false,
        StopConfig::default(),
        CompletionError::Absent,
        true,
        false,
        fail_fast,
    );
    let parent_credit = credit(&driver, 0, false);
    let mut returned = outcome(0, 100 * MS, CompletionError::Absent);
    returned.terminal = ReplayTerminalStatus::Completed;
    clock.clone().sleep(120 * MS).await;
    driver.on_return(0, 0, &parent_credit, &returned).await;
    {
        let book = driver.book.borrow();
        let instance = book.lanes[0].as_ref().unwrap();
        assert_eq!(instance.members[0].next_index, 1);
        assert_eq!(instance.parked_joins.len(), 1, "R suspends on the join");
        assert_eq!(instance.parked_joins[0].member, 0);
        assert_eq!(instance.parked_joins[0].target_ns, 170 * MS);
        assert!(
            !instance.parked_joins[0].deadline_elapsed.get(),
            "the join deadline is still pending at suspension"
        );
    }
    if past_deadline {
        // Past the 170ms join deadline: the deadline timer fires and marks the
        // parked join releasable, but the children are still live.
        clock.clone().sleep(80 * MS).await;
        let book = driver.book.borrow();
        let instance = book.lanes[0].as_ref().unwrap();
        assert_eq!(instance.parked_joins.len(), 1);
        assert!(instance.parked_joins[0].deadline_elapsed.get());
    }
    driver
}

/// Deliver `occurrence`'s current turn — final or not — with the given
/// completion state, as the actual dispatch callback would.
async fn return_turn(
    driver: &Rc<Driver>,
    occurrence: usize,
    final_turn: bool,
    end_ms: i64,
    state: CompletionError,
) {
    let credit = credit(driver, occurrence, final_turn);
    driver.book.borrow_mut().lanes[0].as_mut().unwrap().members[occurrence].first_disposition =
        FirstDisposition::Issued;
    driver
        .on_return(0, occurrence, &credit, &outcome(0, end_ms * MS, state))
        .await;
}

/// Whether the lane's tree drained: the drain path closed its owner lease and
/// nothing can still produce work.
fn drained(driver: &Rc<Driver>) -> bool {
    let book = driver.book.borrow();
    let instance = book.lanes[0].as_ref().unwrap();
    instance.lease.is_none() && !instance.has_pending_work(&driver.shapes[instance.shape_index])
}

#[test]
fn final_child_error_abandons_the_parent_and_orphan_sibling_under_fail_fast() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let rows = two_child_rows(&[0.0]);
        let driver = park_parent(runtime_clock.clone(), &rows, true, true).await;
        let a = occurrence_of(&driver, "a");
        let b = occurrence_of(&driver, "b");
        return_turn(&driver, a, true, 200, CompletionError::Present).await;
        {
            let book = driver.book.borrow();
            let instance = book.lanes[0].as_ref().unwrap();
            assert!(
                instance.parked_joins.is_empty(),
                "R's join is dropped, so R can never resume"
            );
            assert_eq!(instance.fail_fast_cascade_count(0), 1);
            assert!(
                instance.is_fail_fast_abandoned(0),
                "the parked parent is abandoned"
            );
            assert_eq!(
                instance.members[0].state,
                MemberState::Live,
                "an abandoned parent is not marked terminal (its own parent's join is untouched)"
            );
            assert!(
                instance.is_fail_fast_detached(b),
                "the held orphan sibling is detached"
            );
            assert!(
                !instance.is_fail_fast_detached(a),
                "the errored child keeps its ordinary terminal accounting"
            );
            assert!(
                instance.has_pending_work(&driver.shapes[instance.shape_index]),
                "the detached orphan is still replaying and holds the tree open"
            );
        }
        // The errored child's own accounting is unchanged by the cascade.
        let stats = driver.ledger.borrow().snapshot();
        assert_eq!(stats.children_errored, 1);
        assert_eq!(stats.parents_failed_due_to_child_error, 1);
        assert_eq!(stats.parents_resumed, 0);
        assert_eq!(stats.parents_suspended, 1);
        // B's late return is detached: no accounting, and R still never resumes.
        return_turn(&driver, b, true, 300, CompletionError::Absent).await;
        let stats = driver.ledger.borrow().snapshot();
        assert_eq!(stats.children_completed, 0, "B's return is detached");
        assert_eq!(stats.parents_resumed, 0, "R never resumes");
        assert_eq!(stats.joins_suppressed, 0);
        assert_eq!(stats.parents_failed_due_to_child_error, 1);
        driver.runtime.scheduler().wait_idle().await;
        assert!(drained(&driver), "the abandoned tree drains once B settles");
        assert_eq!(
            driver.runtime.admission_state().requests_sent,
            0,
            "R's abandoned join turn is never issued"
        );
        driver.close_leases();
        assert!(!driver.runtime.has_fatal_error());
    });
    assert!(!result.deadlocked);
}

#[test]
fn detached_multi_turn_sibling_keeps_replaying_its_trajectory() {
    // B1: detaching an orphan drops only its join/terminal accounting. A
    // NONFINAL return from the detached multi-turn sibling B still advances
    // its cursor and dispatches B's next turn, exactly as the oracle's
    // child path does whether or not the
    // orchestrator still tracks the child.
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let rows = two_child_rows(&[0.0, 210.0]);
        let driver = park_parent(runtime_clock.clone(), &rows, true, true).await;
        let a = occurrence_of(&driver, "a");
        let b = occurrence_of(&driver, "b");
        return_turn(&driver, a, true, 200, CompletionError::Present).await;
        assert!(
            driver.book.borrow().lanes[0]
                .as_ref()
                .unwrap()
                .is_fail_fast_detached(b)
        );
        // B's turn 0 is NOT its final turn.
        return_turn(&driver, b, false, 220, CompletionError::Absent).await;
        {
            let book = driver.book.borrow();
            let instance = book.lanes[0].as_ref().unwrap();
            assert_eq!(
                instance.members[b].next_index, 1,
                "the detached sibling's cursor advances"
            );
            assert_eq!(instance.members[b].state, MemberState::Live);
        }
        // The scheduled continuation issues B1; its final return settles B.
        driver.runtime.scheduler().wait_idle().await;
        assert_eq!(
            driver.runtime.admission_state().requests_sent,
            1,
            "B's next turn is dispatched (R's abandoned join turn is not)"
        );
        {
            let book = driver.book.borrow();
            let instance = book.lanes[0].as_ref().unwrap();
            assert_eq!(instance.members[b].next_index, 2, "B played B1");
            assert_eq!(instance.members[b].state, MemberState::Terminal);
        }
        let stats = driver.ledger.borrow().snapshot();
        assert_eq!(
            stats.children_completed, 0,
            "B's final return stays detached from child accounting"
        );
        assert_eq!(stats.children_errored, 1);
        assert_eq!(stats.parents_resumed, 0);
        assert_eq!(stats.parents_failed_due_to_child_error, 1);
        assert!(drained(&driver), "the tree drains once B's trajectory ends");
        driver.close_leases();
        assert!(!driver.runtime.has_fatal_error());
    });
    assert!(!result.deadlocked);
}

#[test]
fn abandoned_parent_with_a_later_branch_still_drains() {
    // B2: R's turn-2 branch (child C) can never fire once R's parked join is
    // abandoned, so dormant C must not hold the tree open. The error also
    // lands BEFORE the join deadline, so drain is re-checked when the
    // still-armed deadline timer settles.
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let rows = later_branch_rows();
        let driver = park_parent(runtime_clock.clone(), &rows, true, false).await;
        let a = occurrence_of(&driver, "a");
        let b = occurrence_of(&driver, "b");
        let c = occurrence_of(&driver, "c");
        assert_eq!(
            driver.book.borrow().lanes[0].as_ref().unwrap().members[c].state,
            MemberState::Dormant,
            "C's branch is on R's unreached turn 2"
        );
        return_turn(&driver, a, true, 150, CompletionError::Present).await;
        return_turn(&driver, b, true, 160, CompletionError::Absent).await;
        {
            let book = driver.book.borrow();
            let instance = book.lanes[0].as_ref().unwrap();
            assert!(instance.is_fail_fast_abandoned(0));
            assert_eq!(instance.members[c].state, MemberState::Dormant);
            assert!(
                instance.armed_timers > 0,
                "R's join deadline timer is still armed"
            );
            assert!(instance.lease.is_some(), "not drained before the timer");
        }
        // The deadline timer settles at 170ms; drain is then re-checked.
        driver.runtime.scheduler().wait_idle().await;
        assert!(
            drained(&driver),
            "dormant C under the abandoned parent does not block drain"
        );
        assert_eq!(
            driver.book.borrow().lanes[0].as_ref().unwrap().members[c].state,
            MemberState::Dormant,
            "C never fires"
        );
        assert_eq!(driver.runtime.admission_state().requests_sent, 0);
        let stats = driver.ledger.borrow().snapshot();
        assert_eq!(stats.parents_failed_due_to_child_error, 1);
        assert_eq!(stats.children_completed, 0);
        driver.close_leases();
        assert!(!driver.runtime.has_fatal_error());
    });
    assert!(!result.deadlocked);
}

#[test]
fn seeded_waiting_parent_abandoned_before_its_deadline_drains_when_the_timer_settles() {
    // Profiling starts from a snapshot at 5ms: R already issued turn 0 and
    // waits on A and B (both mid-trajectory) before its turn 1, so R's join is
    // parked by `prepare_initial_profiling_member` and its deadline timer is
    // armed by `arm_initial_profiling_member` — not by `park_join`. A errors
    // and B finishes BEFORE the 50ms deadline, so the drain check at B's
    // return still sees R's armed timer. The deadline settling must re-check
    // drain, or the lane idles until the phase cutoff. With fail-fast off the
    // same sequence releases R's join turn at the deadline.
    for fail_fast in [true, false] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let result = drive_sim(clock, move |_| async move {
            let mut root = conversation("root", "root", None, &[0.0, 50.0]);
            spawn(&mut root.turns[0], "b", 0, &["a", "b"]);
            join(&mut root.turns[1], "b", &["a", "b"]);
            let rows = vec![
                root,
                conversation("root", "a", Some("root"), &[0.0, 20.0]),
                conversation("root", "b", Some("root"), &[0.0, 30.0]),
            ];
            let driver = setup_policy(
                runtime_clock.clone(),
                &rows,
                5.0,
                AgenticPhase::Profiling,
                false,
                StopConfig::default(),
                CompletionError::Absent,
                true,
                false,
                fail_fast,
            );
            let a = occurrence_of(&driver, "a");
            let b = occurrence_of(&driver, "b");
            let prepared = driver
                .prepare_initial_profiling_member(0, 0, 50 * MS, false)
                .expect("R is a live seeded member");
            driver.arm_initial_profiling_member(prepared);
            {
                let book = driver.book.borrow();
                let instance = book.lanes[0].as_ref().unwrap();
                assert_eq!(instance.parked_joins.len(), 1, "R waits on its join");
                assert!(matches!(
                    instance.parked_joins[0].turn,
                    ParkedTurn::Unbuilt { .. }
                ));
                assert_eq!(instance.armed_timers, 1, "R's join deadline is armed");
                assert_eq!(instance.members[a].next_index, 1);
                assert_eq!(instance.members[b].next_index, 1);
            }
            runtime_clock.clone().sleep(10 * MS).await;
            return_turn(&driver, a, true, 10, CompletionError::Present).await;
            runtime_clock.clone().sleep(10 * MS).await;
            return_turn(&driver, b, true, 20, CompletionError::Absent).await;
            {
                let book = driver.book.borrow();
                let instance = book.lanes[0].as_ref().unwrap();
                assert_eq!(instance.is_fail_fast_abandoned(0), fail_fast);
                assert_eq!(
                    instance.armed_timers, 1,
                    "fail_fast={fail_fast}: R's deadline is still armed"
                );
                assert!(
                    instance.lease.is_some(),
                    "fail_fast={fail_fast}: not drained before the deadline settles"
                );
            }
            driver.runtime.scheduler().wait_idle().await;
            assert!(
                drained(&driver),
                "fail_fast={fail_fast}: the tree drains once R's deadline settles"
            );
            let stats = driver.ledger.borrow().snapshot();
            assert_eq!(stats.children_errored, 1);
            if fail_fast {
                assert_eq!(stats.parents_failed_due_to_child_error, 1);
                assert_eq!(stats.children_completed, 0, "B is detached");
                assert_eq!(stats.parents_resumed, 0);
                assert_eq!(
                    driver.runtime.admission_state().requests_sent,
                    0,
                    "R's abandoned join turn is never issued"
                );
            } else {
                assert_eq!(stats.parents_failed_due_to_child_error, 0);
                assert_eq!(stats.children_completed, 1);
                assert_eq!(stats.parents_resumed, 1);
                assert_eq!(
                    driver.runtime.admission_state().requests_sent,
                    1,
                    "the default path issues R's join turn at the deadline"
                );
            }
            driver.close_leases();
            assert!(!driver.runtime.has_fatal_error());
        });
        assert!(!result.deadlocked, "fail_fast={fail_fast}");
    }
}

#[test]
fn fail_fast_sweeps_every_tracked_child_of_the_parent_once() {
    // B3: the oracle's orphan scan is PARENT-WIDE,
    // not the errored child's branch.
    // A's error in b1=[A,B] detaches B AND b2's C, so C's later final error
    // finds no tracked entry: the parent failure is counted exactly once.
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let rows = two_branch_rows();
        let driver = park_parent(runtime_clock.clone(), &rows, true, true).await;
        let a = occurrence_of(&driver, "a");
        let b = occurrence_of(&driver, "b");
        let c = occurrence_of(&driver, "c");
        return_turn(&driver, a, true, 200, CompletionError::Present).await;
        {
            let book = driver.book.borrow();
            let instance = book.lanes[0].as_ref().unwrap();
            assert!(instance.is_fail_fast_detached(b), "b1's sibling is swept");
            assert!(instance.is_fail_fast_detached(c), "b2's child is swept");
        }
        let stats = driver.ledger.borrow().snapshot();
        assert_eq!(stats.parents_failed_due_to_child_error, 1);
        assert_eq!(stats.children_errored, 1);
        // C's own final error is detached: no second parent failure and no
        // second child error.
        return_turn(&driver, c, true, 210, CompletionError::Present).await;
        return_turn(&driver, b, true, 220, CompletionError::Absent).await;
        let stats = driver.ledger.borrow().snapshot();
        assert_eq!(
            stats.parents_failed_due_to_child_error, 1,
            "one parent failure for R"
        );
        assert_eq!(stats.children_errored, 1);
        assert_eq!(stats.children_completed, 0);
        assert_eq!(stats.parents_resumed, 0);
        driver.runtime.scheduler().wait_idle().await;
        assert!(drained(&driver));
        driver.close_leases();
        assert!(!driver.runtime.has_fatal_error());
    });
    assert!(!result.deadlocked);
}

#[test]
fn cutoff_never_truncates_a_detached_orphan() {
    // A registered child the cascade detached counts no outcome — truncation
    // included — when the phase cutoff settles it: the oracle popped its
    // `_child_to_join` entry, so `on_child_stopped` returns early.
    // Covers both cutoff sites: a member with
    // a pending continuation (`settle_cutoff_inner`) and a member still live
    // with no pending dispatch (`finalize_cutoff`).
    for pending_continuation in [false, true] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let result = drive_sim(clock, move |_| async move {
            let rows = two_child_rows(&[0.0, 210.0]);
            let driver = park_parent(runtime_clock.clone(), &rows, true, true).await;
            let a = occurrence_of(&driver, "a");
            let b = occurrence_of(&driver, "b");
            driver.book.borrow_mut().lanes[0].as_mut().unwrap().members[b].first_disposition =
                FirstDisposition::Issued;
            return_turn(&driver, a, true, 200, CompletionError::Present).await;
            if pending_continuation {
                return_turn(&driver, b, false, 220, CompletionError::Absent).await;
                assert!(
                    driver.book.borrow().lanes[0].as_ref().unwrap().members[b].pending_dispatch,
                    "B's next turn is scheduled but not yet issued"
                );
            }
            assert!(
                driver.book.borrow().lanes[0]
                    .as_ref()
                    .unwrap()
                    .is_fail_fast_detached(b)
            );
            driver.finalize_cutoff();
            {
                let book = driver.book.borrow();
                let instance = book.lanes[0].as_ref().unwrap();
                assert_eq!(instance.members[b].state, MemberState::Terminal);
            }
            let stats = driver.ledger.borrow().snapshot();
            assert_eq!(
                stats.children_truncated, 0,
                "pending_continuation={pending_continuation}: the detached orphan is not truncated"
            );
            assert_eq!(stats.children_errored, 1);
            assert_eq!(stats.children_completed, 0);
            assert_eq!(stats.parents_failed_due_to_child_error, 1);
            assert_eq!(driver.runtime.admission_state().requests_sent, 0);
            driver.close_leases();
        });
        assert!(!result.deadlocked, "{pending_continuation}");
    }
}

#[test]
fn a_parent_in_flight_at_the_cascade_still_waits_on_a_branch_it_fires_later() {
    // The cascade drops the joins that exist at that moment (oracle
    // 1784-1785); a branch the parent fires later rebuilds its gated turn's
    // join at spawn (`_ensure_future_join`, 1329-1379), seeded with every
    // prereq key THAT turn declares. R's turn-0 branch [A] joins at turn 3
    // and R's turn-2 branch [C] joins at turn 4, so turn 4's only key is C's
    // branch. A errors while R is NOT parked (its turn 1 is next), so R keeps
    // replaying: the turn-3 join is gone, but R must still suspend on C
    // before its turn 4. When both branches join the SAME turn, see
    // `a_turn_joining_a_pre_cascade_branch_and_a_later_branch_never_issues`.
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let mut root = conversation("root", "root", None, &[0.0, 10.0, 20.0, 30.0, 40.0]);
        spawn(&mut root.turns[0], "b0", 0, &["a"]);
        root.turns[2].spawn_branch.push(SpawnBranch {
            branch_id: "b2".into(),
            source_order: 1,
            child_session_ids: vec!["c".into()],
            background: false,
            mode_fork: false,
            start_timestamp_ms: Some(20.0),
            overlaps_parent_issue: true,
        });
        join(&mut root.turns[3], "b0", &["a"]);
        join(&mut root.turns[4], "b2", &["c"]);
        let mut c = conversation("root", "c", Some("root"), &[20.0, 600.0]);
        c.turns[1].delay_ms = Some(500.0);
        let rows = vec![root, conversation("root", "a", Some("root"), &[0.0]), c];
        let driver = setup_policy(
            runtime_clock.clone(),
            &rows,
            0.0,
            AgenticPhase::Profiling,
            false,
            StopConfig::default(),
            CompletionError::Absent,
            true,
            false,
            true,
        );
        let a = occurrence_of(&driver, "a");
        let c = occurrence_of(&driver, "c");
        assert_eq!(
            driver.book.borrow().lanes[0].as_ref().unwrap().members[c].state,
            MemberState::Dormant
        );
        let parent_credit = credit(&driver, 0, false);
        let mut returned = outcome(0, 100 * MS, CompletionError::Absent);
        returned.terminal = ReplayTerminalStatus::Completed;
        runtime_clock.clone().sleep(100 * MS).await;
        driver.on_return(0, 0, &parent_credit, &returned).await;
        // R is not parked: its turn 1 is ungated and scheduled.
        assert!(
            driver.book.borrow().lanes[0]
                .as_ref()
                .unwrap()
                .parked_joins
                .is_empty()
        );
        return_turn(&driver, a, true, 100, CompletionError::Present).await;
        {
            let book = driver.book.borrow();
            let instance = book.lanes[0].as_ref().unwrap();
            assert_eq!(instance.fail_fast_cascade_count(0), 1);
            assert!(!instance.is_fail_fast_abandoned(0), "R was not parked");
            assert!(!instance.is_fail_fast_detached(c), "C has not fired yet");
        }
        // R replays turns 1-3, fires C at turn 2, then suspends on C.
        driver.runtime.scheduler().wait_idle().await;
        let stats = driver.ledger.borrow().snapshot();
        assert_eq!(stats.parents_failed_due_to_child_error, 1);
        assert_eq!(stats.children_errored, 1);
        assert_eq!(
            stats.parents_suspended, 1,
            "R suspends on the turn-4 join of the branch it fired after the cascade"
        );
        assert_eq!(stats.parents_resumed, 1, "C's completion releases R");
        assert_eq!(stats.children_completed, 1, "C is not detached");
        assert_eq!(stats.children_truncated, 0);
        {
            let book = driver.book.borrow();
            let instance = book.lanes[0].as_ref().unwrap();
            assert_eq!(instance.members[0].state, MemberState::Terminal);
            assert_eq!(instance.members[c].state, MemberState::Terminal);
        }
        // Turns 1-4 of R and both turns of C were issued.
        assert_eq!(driver.runtime.admission_state().requests_sent, 6);
        assert!(drained(&driver));
        driver.close_leases();
        assert!(!driver.runtime.has_fatal_error());
    });
    assert!(!result.deadlocked);
}

#[test]
fn terminal_cutoff_reports_a_drained_nested_join_without_issuing_it() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::terminal_cutoff_reports_a_drained_nested_join_without_issuing_it"
        ),
        &[],
    ) {
        return;
    }
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let mut root = conversation("root", "root", None, &[0.0]);
        spawn(&mut root.turns[0], "outer", 0, &["p"]);
        let mut p = conversation("root", "p", Some("root"), &[0.0, 10.0, 20.0]);
        spawn(&mut p.turns[0], "early", 0, &["a"]);
        spawn_overlap(&mut p.turns[1], "late", "c", 10.0);
        p.turns[1].spawn_branch[0].source_order = 1;
        join(&mut p.turns[2], "early", &["a"]);
        join(&mut p.turns[2], "late", &["c"]);
        let rows = vec![
            root,
            p,
            conversation("root", "a", Some("p"), &[0.0]),
            conversation("root", "c", Some("p"), &[10.0]),
        ];
        let driver = setup_policy(
            runtime_clock,
            &rows,
            0.0,
            AgenticPhase::Profiling,
            false,
            StopConfig::default(),
            CompletionError::Absent,
            true,
            false,
            true,
        );
        let parent = occurrence_of(&driver, "p");
        let a = occurrence_of(&driver, "a");
        let c = occurrence_of(&driver, "c");
        // Rebuild p's gate after the cascade. Only the late branch registers.
        let parent_id = {
            let mut book = driver.book.borrow_mut();
            let tree = book.lanes[0].as_mut().unwrap();
            let shape = &driver.shapes[tree.shape_index];
            tree.mark_terminal(a);
            tree.fail_fast_abort_parent(shape, parent);
            let late = shape.members[c].incoming_branch.unwrap();
            assert_eq!(tree.fire_branch(shape, late).unwrap(), [c]);
            tree.members[c].first_disposition = FirstDisposition::Issued;
            tree.members[parent].next_index = 2;
            tree.members[parent].session_id.clone().unwrap()
        };
        driver.park_join(
            0,
            parent,
            ParkedTurn::Unbuilt {
                conversation_id: "p".into(),
                turn_index: 2,
            },
            20 * MS,
        );
        assert_eq!(driver.ledger.borrow().snapshot().joins_abandoned, 0);
        let (_, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            driver.finalize_cutoff();
            driver.finalize_cutoff();
        });
        assert_eq!(driver.ledger.borrow().snapshot().joins_abandoned, 1);
        assert_eq!(driver.runtime.admission_state().requests_sent, 0);
        assert_eq!(
            logs.matches("Blocked join cannot release").count(),
            1,
            "{logs}"
        );
        assert!(logs.contains(&parent_id), "{logs}");
        assert!(logs.contains("turn=2"), "{logs}");
        assert!(logs.contains("SPAWN_JOIN:early"), "{logs}");
        assert!(!logs.contains("SPAWN_JOIN:late"), "{logs}");
        driver.close_leases();
        assert!(!driver.runtime.has_fatal_error());
    });
    assert!(!result.deadlocked);
}

#[test]
fn a_turn_joining_a_pre_cascade_branch_and_a_later_branch_never_issues() {
    // R's turn-0 branch b0=[A] and turn-2 branch b2=[C] BOTH join at turn 4.
    // A errors before R reaches turn 2. The oracle's cascade pops R's joins;
    // b2 firing afterwards rebuilds turn 4's join through
    // `_ensure_future_join` seeded with both prereq keys (`0ed3616cc`)
    // unregistered, and only b2's
    // key registers again (1066-1073). b0's key never does, so
    // `PrereqState.is_done` (163-170) never holds: R suspends at turn 4 and
    // never issues it, while C's
    // completion still counts. Native mirrors that and abandons R at the
    // suspension. Without fail-fast the error is an ordinary child-done and
    // R issues turn 4 once C completes.
    for fail_fast in [true, false] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let result = drive_sim(clock, move |_| async move {
            let mut root = conversation("root", "root", None, &[0.0, 10.0, 20.0, 30.0, 40.0]);
            spawn(&mut root.turns[0], "b0", 0, &["a"]);
            root.turns[2].spawn_branch.push(SpawnBranch {
                branch_id: "b2".into(),
                source_order: 1,
                child_session_ids: vec!["c".into()],
                background: false,
                mode_fork: false,
                start_timestamp_ms: Some(20.0),
                overlaps_parent_issue: true,
            });
            join(&mut root.turns[4], "b0", &["a"]);
            join(&mut root.turns[4], "b2", &["c"]);
            let rows = vec![
                root,
                conversation("root", "a", Some("root"), &[0.0]),
                conversation("root", "c", Some("root"), &[20.0]),
            ];
            let driver = setup_policy(
                runtime_clock.clone(),
                &rows,
                0.0,
                AgenticPhase::Profiling,
                false,
                StopConfig::default(),
                CompletionError::Absent,
                true,
                false,
                fail_fast,
            );
            let a = occurrence_of(&driver, "a");
            let c = occurrence_of(&driver, "c");
            let parent_credit = credit(&driver, 0, false);
            let mut returned = outcome(0, 100 * MS, CompletionError::Absent);
            returned.terminal = ReplayTerminalStatus::Completed;
            runtime_clock.clone().sleep(100 * MS).await;
            driver.on_return(0, 0, &parent_credit, &returned).await;
            return_turn(&driver, a, true, 100, CompletionError::Present).await;
            {
                let book = driver.book.borrow();
                let instance = book.lanes[0].as_ref().unwrap();
                assert_eq!(
                    instance.members[0].next_index, 1,
                    "R has not reached turn 2"
                );
                assert_eq!(instance.members[c].state, MemberState::Dormant);
                assert_eq!(instance.fail_fast_cascade_count(0), usize::from(fail_fast));
                assert!(
                    !instance.is_fail_fast_abandoned(0),
                    "R was not join-blocked"
                );
            }
            // R replays turns 1-3 and fires b2 at turn 2; C completes.
            driver.runtime.scheduler().wait_idle().await;
            let stats = driver.ledger.borrow().snapshot();
            assert_eq!(stats.children_errored, 1);
            assert_eq!(stats.children_completed, 1, "C is not detached");
            assert_eq!(stats.joins_abandoned, u64::from(fail_fast));
            driver.release_ready_joins(0);
            assert_eq!(
                driver.ledger.borrow().snapshot().joins_abandoned,
                u64::from(fail_fast)
            );
            {
                let book = driver.book.borrow();
                let instance = book.lanes[0].as_ref().unwrap();
                assert_eq!(instance.members[c].state, MemberState::Terminal);
                if fail_fast {
                    assert_eq!(instance.members[0].next_index, 4, "R stops at turn 4");
                    assert_eq!(instance.members[0].state, MemberState::Live);
                } else {
                    assert_eq!(instance.members[0].state, MemberState::Terminal);
                }
                assert_eq!(instance.is_fail_fast_abandoned(0), fail_fast);
                assert!(instance.parked_joins.is_empty());
            }
            if fail_fast {
                assert_eq!(stats.parents_failed_due_to_child_error, 1);
                assert_eq!(stats.parents_suspended, 1, "R suspends at turn 4");
                assert_eq!(stats.parents_resumed, 0, "R never resumes");
                assert_eq!(
                    driver.runtime.admission_state().requests_sent,
                    4,
                    "R's turns 1-3 and C issue; R's turn 4 never does"
                );
            } else {
                assert_eq!(stats.parents_failed_due_to_child_error, 0);
                assert_eq!(
                    driver.runtime.admission_state().requests_sent,
                    5,
                    "R's turns 1-4 and C issue"
                );
            }
            assert!(drained(&driver), "fail_fast={fail_fast}: the tree drains");
            driver.close_leases();
            assert!(!driver.runtime.has_fatal_error());
        });
        assert!(!result.deadlocked, "fail_fast={fail_fast}");
    }
}

/// When the cascade runs relative to the parent's blocked return.
#[derive(Clone, Copy, Debug)]
enum CascadeTiming {
    /// The parent already parked on its join.
    AfterPark,
    /// The parent's return already decided its next turn is join-blocked but
    /// is still yielding in reply preparation.
    DuringReplyPreparation,
}

#[test]
fn cascade_abandons_a_join_blocked_parent_whether_parked_or_preparing_its_reply() {
    // Native decides a parent's next turn is join-blocked when its return
    // arrives, BEFORE reply preparation yields — the oracle's synchronous
    // `_maybe_suspend_parent`, reached
    // from `intercept` on the return path with no reply-capture await before
    // it. A cascade during that yield therefore lands on an already-suspended
    // parent, whose active join the oracle pops (1784): the parent never
    // resumes. Both orderings must end identically: suspended once, never
    // parked after the abort, never resumed, never issued, and drained once
    // the detached sibling settles.
    for timing in [
        CascadeTiming::AfterPark,
        CascadeTiming::DuringReplyPreparation,
    ] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let result = drive_sim(clock, move |_| async move {
            let rows = two_child_rows(&[0.0]);
            let driver = setup_policy(
                runtime_clock.clone(),
                &rows,
                0.0,
                AgenticPhase::Profiling,
                false,
                StopConfig::default(),
                CompletionError::Absent,
                true,
                false,
                true,
            );
            let a = occurrence_of(&driver, "a");
            let b = occurrence_of(&driver, "b");
            let parent_credit = credit(&driver, 0, false);
            let builds = Rc::new(Cell::new(0));
            let captures = {
                let mut book = driver.book.borrow_mut();
                let session = book.lanes[0].as_mut().unwrap().members[0]
                    .session
                    .as_mut()
                    .unwrap();
                let mut backend = FaultBackend::new(session.backend.clone(), builds.clone());
                backend.clock = Some(runtime_clock.clone());
                backend.capture_delay_ns = match timing {
                    CascadeTiming::AfterPark => 0,
                    CascadeTiming::DuringReplyPreparation => 60 * MS,
                };
                let captures = backend.captures.clone();
                session.backend = Rc::new(backend);
                captures
            };
            runtime_clock.clone().sleep(120 * MS).await;
            let mut parent_outcome = outcome(0, 100 * MS, CompletionError::Absent);
            parent_outcome.terminal = ReplayTerminalStatus::Completed;
            match timing {
                CascadeTiming::AfterPark => {
                    driver
                        .on_return(0, 0, &parent_credit, &parent_outcome)
                        .await;
                    assert_eq!(
                        driver.book.borrow().lanes[0]
                            .as_ref()
                            .unwrap()
                            .parked_joins
                            .len(),
                        1,
                        "R parked before the cascade"
                    );
                    return_turn(&driver, a, true, 140, CompletionError::Present).await;
                }
                CascadeTiming::DuringReplyPreparation => {
                    let parent_return = driver.on_return(0, 0, &parent_credit, &parent_outcome);
                    let control = async {
                        runtime_clock.clone().sleep(20 * MS).await;
                        {
                            let book = driver.book.borrow();
                            let instance = book.lanes[0].as_ref().unwrap();
                            assert!(
                                instance.parked_joins.is_empty(),
                                "R is still preparing its reply"
                            );
                            assert_eq!(instance.members[0].next_index, 1);
                        }
                        assert_eq!(captures.get(), 1);
                        return_turn(&driver, a, true, 140, CompletionError::Present).await;
                        assert_eq!(
                            driver.book.borrow().lanes[0]
                                .as_ref()
                                .unwrap()
                                .fail_fast_cascade_count(0),
                            1
                        );
                    };
                    tokio::join!(parent_return, control);
                }
            }
            {
                let book = driver.book.borrow();
                let instance = book.lanes[0].as_ref().unwrap();
                assert!(
                    instance.parked_joins.is_empty(),
                    "{timing:?}: no join is parked after the abort"
                );
                assert!(
                    instance.is_fail_fast_abandoned(0),
                    "{timing:?}: the join-blocked parent is abandoned"
                );
                assert!(instance.is_fail_fast_detached(b));
            }
            let stats = driver.ledger.borrow().snapshot();
            assert_eq!(stats.parents_suspended, 1, "{timing:?}");
            assert_eq!(stats.parents_failed_due_to_child_error, 1, "{timing:?}");
            // The detached sibling settles; the abandoned parent stays down.
            return_turn(&driver, b, true, 200, CompletionError::Absent).await;
            driver.runtime.scheduler().wait_idle().await;
            let stats = driver.ledger.borrow().snapshot();
            assert_eq!(stats.parents_resumed, 0, "{timing:?}: R never resumes");
            assert_eq!(stats.children_completed, 0, "{timing:?}");
            assert_eq!(stats.joins_suppressed, 0, "{timing:?}");
            assert_eq!(
                driver.runtime.admission_state().requests_sent,
                0,
                "{timing:?}: R's join turn is never issued"
            );
            assert_eq!(builds.get(), 0, "{timing:?}: R's join turn is never built");
            assert_eq!(captures.get(), 1, "{timing:?}");
            assert!(drained(&driver), "{timing:?}: the tree drains");
            driver.close_leases();
            assert!(!driver.runtime.has_fatal_error());
        });
        assert!(!result.deadlocked, "{timing:?}");
    }
}

#[test]
fn dag_fail_fast_value_uses_the_oracle_boolean_grammar_and_rejects_the_rest() {
    // Unset is the oracle's default false; anything outside Pydantic's twelve
    // spellings is an error (the oracle's settings validation rejects it), so
    // a typo cannot silently run the strict policy off.
    for (value, expected) in [
        (None, Some(false)),
        (Some("1"), Some(true)),
        (Some("true"), Some(true)),
        (Some("TRUE"), Some(true)),
        (Some("yes"), Some(true)),
        (Some("on"), Some(true)),
        (Some("0"), Some(false)),
        (Some("false"), Some(false)),
        (Some("off"), Some(false)),
        (Some(""), None),
        (Some(" true"), None),
        (Some("enabled"), None),
    ] {
        let parsed = crate::phase_decision::agentic_replay::drive::dag_fail_fast_from_value(value);
        assert_eq!(parsed.as_ref().ok().copied(), expected, "value {value:?}");
        if let Err(error) = parsed {
            assert_eq!(error.var(), "AIPERF_DAG_FAIL_FAST");
        }
    }
}
