// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Run-cancellation integration coverage: waiters are woken whether they
//! arrive before or after the cancel, and a repeat cancel reports
//! `AlreadyApplied`.

use aiperf_core::clock::cancellation::RunCancellation;

#[tokio::test]
async fn cancellation_notifies_waiters_even_when_requested_first() {
    let cancellation = RunCancellation::new();
    cancellation.cancel();

    cancellation.cancelled().await;

    assert!(cancellation.is_cancelled());
}

#[tokio::test]
async fn cancellation_wakes_an_already_waiting_listener() {
    let cancellation = RunCancellation::new();
    let waiter = {
        let cancellation = cancellation.clone();
        tokio::spawn(async move {
            cancellation.cancelled().await;
        })
    };

    tokio::task::yield_now().await;
    cancellation.cancel();
    waiter.await.expect("cancellation waiter completes");
}

#[test]
fn cancel_with_outcome_distinguishes_first_and_repeat_calls() {
    let cancellation = RunCancellation::new();
    assert!(matches!(
        cancellation.cancel_with_outcome(),
        aiperf_core::clock::cancellation::CancelOutcome::Accepted
    ));
    assert!(matches!(
        cancellation.cancel_with_outcome(),
        aiperf_core::clock::cancellation::CancelOutcome::AlreadyApplied
    ));
    assert!(cancellation.is_cancelled());
}
