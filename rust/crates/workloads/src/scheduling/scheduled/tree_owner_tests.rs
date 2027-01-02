// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Checked owner admission and last-side settlement without authored turns.

use super::*;
use crate::scheduling::scheduled::{TurnDispatcher, TurnLifecycleObserver};
use crate::timing::StopConfig;
use crate::timing::phase::PhaseProgress;
use aiperf_core::clock::SimClock;
use aiperf_core::model::exchange::credit::IssuedCredit;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;

struct NoDispatch;

#[async_trait::async_trait(?Send)]
impl TurnDispatcher for NoDispatch {
    async fn dispatch_turn(
        &self,
        _: TurnToSend,
        _: &dyn RequestObserver,
        _: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        anyhow::bail!("owner bookkeeping test must not manufacture a request")
    }
}

fn runtime() -> Rc<ScheduledRuntime> {
    crate::scheduling::test_util::scheduled_runtime(
        Rc::new(SimClock::new()),
        0,
        Rc::new(NoDispatch),
        StopConfig {
            expected_num_sessions: Some(1),
            ..Default::default()
        },
        true,
        crate::timing::Phase::Profiling,
    )
}

struct RejectAdmission;

impl TurnLifecycleObserver for RejectAdmission {
    fn on_issue(&self, _: &TurnToSend) -> bool {
        true
    }
    fn on_first_token(&self, _: Uuid) {}
    fn on_terminal(&self, _: &IssuedCredit, _: &TurnDispatchOutcome) {}
    fn on_tree_owner_admitted(&self, _: u64) -> Result<(), PhaseProgressError> {
        Err(PhaseProgressError::TreeAdmissionClosed)
    }
}

struct Mirror(PhaseProgress);

impl TurnLifecycleObserver for Mirror {
    fn on_issue(&self, _: &TurnToSend) -> bool {
        true
    }
    fn on_first_token(&self, _: Uuid) {}
    fn on_terminal(&self, _: &IssuedCredit, _: &TurnDispatchOutcome) {}
    fn on_tree_owner_admitted(&self, remaining: u64) -> Result<(), PhaseProgressError> {
        self.0.admit_tree_owner(remaining)?;
        self.0.begin_branch_work();
        Ok(())
    }
    fn on_tree_owner_retired(
        &self,
        retirement: &SessionRetirement<'_>,
    ) -> Result<RetireOutcome, RetireError> {
        let result = self.0.retire_tree_owner(retirement);
        self.0.finish_branch_work().unwrap();
        result
    }
}

#[test]
fn refused_phase_mirror_rolls_back_worker_admission_atomically() {
    let runtime = runtime();
    runtime.set_turn_lifecycle_observer(Rc::new(RejectAdmission));
    assert!(matches!(
        runtime.try_open_tree_owner(Uuid::from_u128(1), 7),
        Err(TreeOwnerAdmissionError::Refused(
            TurnIssueRefusal::StopCondition
        ))
    ));
    let state = runtime.admission_state();
    assert_eq!(
        (
            state.requests_sent,
            state.root_requests_sent,
            state.sent_sessions
        ),
        (0, 0, 0)
    );
    assert_eq!(
        (state.total_session_turns, state.open_owner_sessions),
        (0, 0)
    );
    assert!(runtime.tree_owners.borrow().is_empty());
}

#[test]
fn duplicate_owner_and_session_cap_do_not_count_phantom_admissions() {
    let runtime = runtime();
    let root = Uuid::from_u128(1);
    let lease = runtime.try_open_tree_owner(root, 0).unwrap();
    assert!(matches!(
        runtime.try_open_tree_owner(root, 0),
        Err(TreeOwnerAdmissionError::DuplicateRoot)
    ));
    assert!(matches!(
        runtime.try_open_tree_owner(Uuid::from_u128(2), 0),
        Err(TreeOwnerAdmissionError::Refused(_))
    ));
    let state = runtime.admission_state();
    assert_eq!(
        (
            state.sent_sessions,
            state.open_owner_sessions,
            state.requests_sent
        ),
        (1, 1, 0)
    );
    assert_eq!(
        lease.close(SessionEnd::Finished),
        TreeOwnerCloseStatus::Retired(Ok(RetireOutcome {
            is_sending_complete: true
        }))
    );
    assert_eq!(runtime.admission_state().open_owner_sessions, 0);
}

#[test]
fn closed_worker_admission_is_a_refusal_without_runtime_stop_enforcement() {
    let runtime = crate::scheduling::test_util::scheduled_runtime(
        Rc::new(SimClock::new()),
        0,
        Rc::new(NoDispatch),
        StopConfig {
            expected_num_sessions: Some(1),
            ..Default::default()
        },
        false,
        crate::timing::Phase::Profiling,
    );
    let lease = runtime.try_open_tree_owner(Uuid::from_u128(1), 0).unwrap();
    assert!(matches!(
        runtime.try_open_tree_owner(Uuid::from_u128(2), 0),
        Err(TreeOwnerAdmissionError::Refused(
            TurnIssueRefusal::StopCondition
        ))
    ));
    let state = runtime.admission_state();
    assert_eq!((state.sent_sessions, state.open_owner_sessions), (1, 1));
    assert!(!runtime.has_fatal_error());
    lease.close(SessionEnd::Finished);
}

#[test]
fn invalid_counter_progress_is_not_reclassified_as_a_stop_refusal() {
    assert!(matches!(
        TreeOwnerAdmissionError::from(PhaseProgressError::SessionCountOverflow),
        TreeOwnerAdmissionError::Progress(PhaseProgressError::SessionCountOverflow)
    ));
}

#[test]
fn accepted_callback_abort_retires_pending_close_once_on_last_side() {
    let runtime = runtime();
    let progress = PhaseProgress::new(StopConfig {
        expected_num_sessions: Some(1),
        ..Default::default()
    });
    runtime.set_turn_lifecycle_observer(Rc::new(Mirror(progress.clone())));
    let lease = runtime.try_open_tree_owner(Uuid::from_u128(1), 0).unwrap();
    let state = lease.state.clone();
    state.in_flight.set(1);
    let hold = TreeInFlight {
        runtime: Rc::downgrade(&runtime),
        state: state.clone(),
        accepted: Rc::new(Cell::new(true)),
        settled: false,
    };
    assert_eq!(
        lease.close(SessionEnd::Finished),
        TreeOwnerCloseStatus::Pending
    );
    assert_eq!(runtime.admission_state().open_owner_sessions, 1);
    drop(hold);
    assert_eq!(state.end.get(), Some(SessionEnd::Aborted));
    assert!(state.retired.get());
    assert_eq!(runtime.admission_state().open_owner_sessions, 0);
    let counters = progress.snapshot();
    assert_eq!(
        (
            counters.sent_sessions,
            counters.completed_sessions,
            counters.cancelled_sessions
        ),
        (1, 0, 1)
    );
    assert_eq!(
        (counters.pending_branch_work, counters.open_owner_sessions),
        (0, 0)
    );
    state.try_retire(&Rc::downgrade(&runtime));
    assert_eq!(progress.snapshot().cancelled_sessions, 1);
    assert_eq!(runtime.session_retire_errors(), 0);
}

#[test]
fn unaccepted_callback_drop_does_not_abort_an_admitted_owner() {
    let runtime = runtime();
    let lease = runtime.try_open_tree_owner(Uuid::from_u128(1), 2).unwrap();
    let state = lease.state.clone();
    state.in_flight.set(1);
    drop(TreeInFlight {
        runtime: Rc::downgrade(&runtime),
        state: state.clone(),
        accepted: Rc::new(Cell::new(false)),
        settled: false,
    });
    assert_eq!(state.end.get(), None);
    assert_eq!(runtime.admission_state().open_owner_sessions, 1);
    assert!(matches!(
        lease.close(SessionEnd::Cancelled),
        TreeOwnerCloseStatus::Retired(Ok(_))
    ));
    assert_eq!(runtime.admission_state().total_session_turns, 0);
}
