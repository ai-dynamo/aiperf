// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Ready-peer order and cancellation while a return callback waits for children.

use super::*;
use crate::scheduling::scheduled::TurnLifecycleObserver;

struct ReadyPeer {
    runtime: std::rc::Weak<ScheduledRuntime>,
    ran: Rc<Cell<bool>>,
    child_saw_peer: Cell<Option<bool>>,
}

impl TurnLifecycleObserver for ReadyPeer {
    fn on_issue(&self, turn: &TurnToSend) -> bool {
        if turn.agent_depth > 0 {
            self.child_saw_peer.set(Some(self.ran.get()));
        }
        true
    }

    fn on_first_token(&self, _: uuid::Uuid) {}

    fn on_terminal(&self, credit: &IssuedCredit, _: &TurnDispatchOutcome) {
        if credit.agent_depth == 0 && credit.turn_index == 0 {
            let ran = self.ran.clone();
            self.runtime
                .upgrade()
                .unwrap()
                .scheduler()
                .execute_async(Box::pin(async move { ran.set(true) }));
        }
    }
}

#[test]
fn profiling_return_child_follows_a_peer_queued_before_its_callback() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let driver = setup_policy(
            runtime_clock,
            &return_fork_rows(),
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
        let peer = Rc::new(ReadyPeer {
            runtime: Rc::downgrade(&driver.runtime),
            ran: Rc::new(Cell::new(false)),
            child_saw_peer: Cell::new(None),
        });
        driver.runtime.set_turn_lifecycle_observer(peer.clone());
        driver.schedule_member(0, 0, 0);
        driver.runtime.scheduler().wait_idle().await;
        driver.close_leases();
        assert_eq!(driver.runtime.admission_state().requests_sent, 2);
        assert_eq!(peer.child_saw_peer.get(), Some(true));
        assert!(!driver.runtime.has_fatal_error());
    });
    assert!(!result.deadlocked);
}

struct AbortBeforeChildAdmission {
    driver: std::rc::Weak<Driver>,
    trials: Cell<usize>,
}

impl TurnLifecycleObserver for AbortBeforeChildAdmission {
    fn on_issue(&self, turn: &TurnToSend) -> bool {
        if turn.agent_depth == 0 {
            return true;
        }
        self.trials.set(self.trials.get() + 1);
        let driver = self.driver.upgrade().unwrap();
        driver.complete_phase();
        driver.runtime.scheduler().cancel_all();
        false
    }

    fn on_first_token(&self, _: uuid::Uuid) {}
    fn on_terminal(&self, _: &IssuedCredit, _: &TurnDispatchOutcome) {}
}

#[test]
fn canceled_child_batch_cannot_resume_a_parent_after_phase_completion() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let driver = setup_policy(
            runtime_clock,
            &return_fork_rows(),
            0.0,
            AgenticPhase::Profiling,
            false,
            StopConfig::default(),
            CompletionError::Absent,
            true,
            false,
            false,
        );
        let abort = Rc::new(AbortBeforeChildAdmission {
            driver: Rc::downgrade(&driver),
            trials: Cell::new(0),
        });
        driver.runtime.set_turn_lifecycle_observer(abort.clone());
        driver.schedule_member(0, 0, 0);
        driver.runtime.scheduler().wait_idle().await;
        let stats = driver.ledger.borrow().snapshot();
        driver.close_leases();
        assert_eq!(abort.trials.get(), 1);
        assert!(driver.phase_complete.get());
        assert_eq!(driver.runtime.admission_state().requests_sent, 1);
        assert_eq!(stats.parents_suspended, 0);
        assert_eq!(stats.parents_resumed, 0);
        assert_eq!(stats.joins_suppressed, 0);
        assert_eq!(driver.runtime.scheduler().task_count(), 0);
        assert_eq!(driver.runtime.admission_state().open_owner_sessions, 0);
        assert_eq!(driver.runtime.session_retire_errors(), 0);
    });
    assert!(!result.deadlocked);
}
