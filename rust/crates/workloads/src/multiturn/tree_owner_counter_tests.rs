// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit tree admission versus native wire counting and mirrored phase progress.

use super::CreditCounter;
use crate::timing::StopConfig;
use crate::timing::phase::{
    PhaseProgress, PhaseProgressError, PhaseReturn, PhaseSend, RetireError, SessionEnd,
    SessionRetirement,
};

fn counts(counter: &CreditCounter) -> [u64; 5] {
    [
        counter.requests_sent,
        counter.root_requests_sent,
        counter.sent_sessions,
        counter.total_session_turns,
        counter.open_owner_sessions,
    ]
}

fn retirement(planned: u64, issued: u64, end: SessionEnd) -> SessionRetirement<'static> {
    SessionRetirement {
        session_id: "tree-uuid",
        planned,
        issued,
        end,
    }
}

#[test]
fn resumed_tree_counts_once_and_only_owner_close_completes_its_session() {
    let stop = StopConfig {
        expected_num_sessions: Some(1),
        ..Default::default()
    };
    let mut counter = CreditCounter::default();
    let progress = PhaseProgress::new(stop);
    counter.admit_tree_owner(2, &stop).unwrap();
    progress.admit_tree_owner(2).unwrap();
    progress.begin_branch_work();
    assert_eq!(counts(&counter), [0, 0, 1, 2, 1]);
    for expected_id in 0..2 {
        assert_eq!(
            counter.increment_sent_owned_root(&stop).unwrap(),
            (expected_id, false)
        );
        let sent = progress
            .record_sent(PhaseSend::root_continuation())
            .unwrap();
        assert!(!sent.is_final_request);
        progress.record_returned(PhaseReturn::default());
    }
    for _ in 0..2 {
        assert!(!counter.increment_sent_dag_child(&stop).1);
        progress.record_dag_child_sent();
        progress.record_returned(PhaseReturn::default());
    }
    assert_eq!(counts(&counter), [4, 2, 1, 2, 1]);
    assert_eq!(progress.snapshot().completed_sessions, 0);
    assert!(!progress.all_sent());
    assert!(!counter.is_sending_complete(&stop));
    assert!(
        counter
            .retire_tree_owner(2, 2, &stop)
            .unwrap()
            .is_sending_complete
    );
    assert!(
        progress
            .retire_tree_owner(&retirement(2, 2, SessionEnd::Finished))
            .unwrap()
            .is_sending_complete
    );
    assert_eq!(progress.snapshot().completed_sessions, 1);
    assert!(!progress.all_returned());
    assert!(progress.finish_branch_work().unwrap());
    assert!(progress.all_returned());
    assert_eq!(counts(&counter), [4, 2, 1, 2, 0]);
    assert_eq!(progress.snapshot().sent_sessions, 1);
    assert_eq!(progress.snapshot().root_requests_sent, 2);
    assert_eq!(
        counter.retire_tree_owner(2, 2, &stop),
        Err(RetireError::OwnerSessionUnderflow)
    );
    assert_eq!(
        progress.retire_tree_owner(&retirement(2, 2, SessionEnd::Finished)),
        Err(RetireError::OwnerSessionUnderflow)
    );
}

#[test]
fn rootless_tree_has_one_session_and_no_fabricated_root_request() {
    let stop = StopConfig {
        expected_num_sessions: Some(1),
        ..Default::default()
    };
    let mut counter = CreditCounter::default();
    let progress = PhaseProgress::new(stop);
    counter.admit_tree_owner(0, &stop).unwrap();
    progress.admit_tree_owner(0).unwrap();
    progress.begin_branch_work();
    for _ in 0..2 {
        counter.increment_sent_dag_child(&stop);
        progress.record_dag_child_sent();
        progress.record_returned(PhaseReturn::default());
    }
    assert_eq!(counts(&counter), [2, 0, 1, 0, 1]);
    assert!(!counter.is_sending_complete(&stop));
    assert_eq!(
        counter.admit_tree_owner(0, &stop),
        Err(PhaseProgressError::TreeAdmissionClosed)
    );
    assert_eq!(
        progress.admit_tree_owner(0),
        Err(PhaseProgressError::TreeAdmissionClosed)
    );
    counter.retire_tree_owner(0, 0, &stop).unwrap();
    progress
        .retire_tree_owner(&retirement(0, 0, SessionEnd::Finished))
        .unwrap();
    progress.finish_branch_work().unwrap();
    assert_eq!(counts(&counter), [2, 0, 1, 0, 0]);
    assert_eq!(progress.snapshot().completed_sessions, 1);
    assert_eq!(progress.snapshot().root_requests_sent, 0);
    assert!(progress.all_returned());
}

#[test]
fn zero_wire_cancellation_releases_the_entire_admitted_reservation() {
    let stop = StopConfig {
        expected_num_sessions: Some(1),
        ..Default::default()
    };
    let mut counter = CreditCounter::default();
    let progress = PhaseProgress::new(stop);
    counter.admit_tree_owner(9, &stop).unwrap();
    progress.admit_tree_owner(9).unwrap();
    counter.retire_tree_owner(9, 0, &stop).unwrap();
    progress
        .retire_tree_owner(&retirement(9, 0, SessionEnd::Cancelled))
        .unwrap();
    assert_eq!(counts(&counter), [0, 0, 1, 0, 0]);
    assert_eq!(progress.snapshot().cancelled_sessions, 1);
    assert_eq!(progress.snapshot().total_session_turns, 0);
    assert!(counter.is_sending_complete(&stop));
    assert!(progress.all_returned());
}

#[test]
fn refused_mirror_acquisition_rolls_back_only_the_unissued_admission() {
    let stop = StopConfig::default();
    let mut counter = CreditCounter::default();
    let progress = PhaseProgress::new(stop);
    progress.mark_sending_complete();
    counter.admit_tree_owner(3, &stop).unwrap();
    assert_eq!(
        progress.admit_tree_owner(3),
        Err(PhaseProgressError::TreeAdmissionClosed)
    );
    counter.rollback_tree_owner(3).unwrap();
    assert_eq!(counts(&counter), [0; 5]);
    assert_eq!(progress.snapshot().sent_sessions, 0);
    let progress = PhaseProgress::new(stop);
    progress.admit_tree_owner(3).unwrap();
    progress.rollback_tree_owner(3).unwrap();
    assert_eq!(progress.snapshot().sent_sessions, 0);
    assert_eq!(progress.snapshot().total_session_turns, 0);
    assert_eq!(progress.snapshot().open_owner_sessions, 0);
}

#[test]
fn admission_and_retirement_arithmetic_fail_without_partial_mutation() {
    let stop = StopConfig::default();
    for mut counter in [
        CreditCounter {
            sent_sessions: u64::MAX,
            ..Default::default()
        },
        CreditCounter {
            total_session_turns: u64::MAX,
            ..Default::default()
        },
        CreditCounter {
            open_owner_sessions: u64::MAX,
            ..Default::default()
        },
    ] {
        let before = counts(&counter);
        assert!(counter.admit_tree_owner(1, &stop).is_err());
        assert_eq!(counts(&counter), before);
    }
    let mut counter = CreditCounter::default();
    assert_eq!(
        counter.increment_sent_owned_root(&stop),
        Err(PhaseProgressError::OwnerSessionUnderflow)
    );
    counter.admit_tree_owner(2, &stop).unwrap();
    let before = counts(&counter);
    assert!(counter.rollback_tree_owner(3).is_err());
    assert_eq!(counts(&counter), before);
    assert!(counter.retire_tree_owner(1, 2, &stop).is_err());
    assert_eq!(counts(&counter), before);
    assert!(counter.retire_tree_owner(3, 0, &stop).is_err());
    assert_eq!(counts(&counter), before);
    let progress = PhaseProgress::new(stop);
    progress.admit_tree_owner(2).unwrap();
    let before = progress.snapshot();
    assert!(progress.rollback_tree_owner(3).is_err());
    assert_eq!(progress.snapshot(), before);
    assert!(
        progress
            .retire_tree_owner(&retirement(3, 0, SessionEnd::Finished))
            .is_err()
    );
    assert_eq!(progress.snapshot(), before);
}

#[test]
fn request_cap_still_stops_owned_root_sends_before_tree_retirement() {
    let stop = StopConfig {
        total_expected_requests: Some(2),
        ..Default::default()
    };
    let mut counter = CreditCounter::default();
    let progress = PhaseProgress::new(stop);
    counter.admit_tree_owner(3, &stop).unwrap();
    progress.admit_tree_owner(3).unwrap();
    assert!(!counter.increment_sent_owned_root(&stop).unwrap().1);
    assert!(counter.increment_sent_owned_root(&stop).unwrap().1);
    progress
        .record_sent(PhaseSend::root_continuation())
        .unwrap();
    assert!(
        progress
            .record_sent(PhaseSend::root_continuation())
            .unwrap()
            .is_final_request
    );
    assert_eq!(
        counter.admit_tree_owner(0, &stop),
        Err(PhaseProgressError::TreeAdmissionClosed)
    );
    assert_eq!(
        progress.admit_tree_owner(0),
        Err(PhaseProgressError::TreeAdmissionClosed)
    );
    counter.retire_tree_owner(3, 2, &stop).unwrap();
    progress
        .retire_tree_owner(&retirement(3, 2, SessionEnd::Cancelled))
        .unwrap();
    assert_eq!(counts(&counter), [2, 2, 1, 2, 0]);
}

#[test]
fn owned_root_wire_overflow_or_missing_reservation_keeps_counters_unchanged() {
    let stop = StopConfig::default();
    for mut counter in [
        CreditCounter {
            requests_sent: u64::MAX,
            total_session_turns: 1,
            open_owner_sessions: 1,
            ..Default::default()
        },
        CreditCounter {
            root_requests_sent: u64::MAX,
            total_session_turns: u64::MAX,
            open_owner_sessions: 1,
            ..Default::default()
        },
        CreditCounter {
            open_owner_sessions: 1,
            ..Default::default()
        },
    ] {
        let before = counts(&counter);
        assert!(counter.increment_sent_owned_root(&stop).is_err());
        assert_eq!(counts(&counter), before);
    }
}

#[test]
fn forced_terminal_freeze_allows_liveness_cleanup_without_rewriting_results() {
    let progress = PhaseProgress::new(StopConfig::default());
    progress.admit_tree_owner(4).unwrap();
    progress.begin_branch_work();
    progress.freeze_sent_counts();
    progress.freeze_completed_counts();
    let frozen = progress.snapshot();
    progress
        .retire_tree_owner(&retirement(4, 0, SessionEnd::Aborted))
        .unwrap();
    progress.finish_branch_work().unwrap();
    let after = progress.snapshot();
    assert_eq!(after.completed_sessions, frozen.completed_sessions);
    assert_eq!(after.cancelled_sessions, frozen.cancelled_sessions);
    assert_eq!(after.open_owner_sessions, 0);
    assert_eq!(after.total_session_turns, 0);
    assert_eq!(after.pending_branch_work, 0);
}
