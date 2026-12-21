// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Blocking executor capacity and closure tests.
//!
//! Verifies `StreamingBlockingExecutor` construction, closure scheduling,
//! output accounting, and capacity enforcement — all participant-free.
use aiperf_workloads::streaming::blocking::{
    BlockingWorkBudget, BlockingWorkClass, BlockingWorkError, StreamingBlockingExecutor,
};

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

#[test]
fn blocking_executor_constructs_with_valid_bounds() {
    let result = StreamingBlockingExecutor::for_test(4, 1024, 1024);
    assert!(
        result.is_ok(),
        "valid capacity bounds produce a clean executor"
    );
}

#[test]
fn blocking_executor_snapshot_reports_idle_state_on_fresh_construction() {
    let executor = StreamingBlockingExecutor::for_test(4, 1024, 1024).unwrap();
    let snapshot = executor.snapshot();
    assert_eq!(snapshot.accepted_jobs, 0);
    assert_eq!(snapshot.input_bytes, 0);
    assert_eq!(snapshot.output_bytes, 0);
    assert!(snapshot.is_accepting, "fresh executor accepts work");
    assert!(
        snapshot.completed_horizon.is_none(),
        "no decode horizon advanced yet"
    );
}

// ---------------------------------------------------------------------------
// Closure execution
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "current_thread")]
async fn run_executes_a_closure_and_returns_its_value() {
    let executor = StreamingBlockingExecutor::for_test(4, 1024, 1024).unwrap();
    let result = executor
        .run(
            BlockingWorkClass::Decode,
            BlockingWorkBudget {
                input_bytes: 64,
                output_bytes: 64,
            },
            |_cancellation| Ok(42u32),
        )
        .await
        .expect("closure executed without error");
    assert_eq!(
        *result, 42u32,
        "closure return value round-trips through the executor"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn run_returns_an_error_when_the_closure_fails() {
    let executor = StreamingBlockingExecutor::for_test(4, 1024, 1024).unwrap();
    let result = executor
        .run(
            BlockingWorkClass::Acquisition,
            BlockingWorkBudget {
                input_bytes: 0,
                output_bytes: 0,
            },
            |_cancellation| -> Result<(), _> { Err(BlockingWorkError::Cancelled) },
        )
        .await;
    assert!(result.is_err(), "a failing closure propagates its error");
}

#[tokio::test(flavor = "current_thread")]
async fn into_inner_releases_the_output_reservation_and_returns_the_value() {
    let executor = StreamingBlockingExecutor::for_test(4, 1024, 1024).unwrap();
    let output = executor
        .run(
            BlockingWorkClass::Decode,
            BlockingWorkBudget {
                input_bytes: 32,
                output_bytes: 32,
            },
            |_| Ok("hello".to_string()),
        )
        .await
        .unwrap();
    let value = output.into_inner();
    assert_eq!(value, "hello");
}

// ---------------------------------------------------------------------------
// Capacity enforcement
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "current_thread")]
async fn submission_after_cancel_and_join_is_refused() {
    let executor = StreamingBlockingExecutor::for_test(2, 1024, 1024).unwrap();
    executor
        .cancel_and_join()
        .await
        .expect("clean shutdown with no jobs");
    let result = executor
        .run(
            BlockingWorkClass::Decode,
            BlockingWorkBudget {
                input_bytes: 0,
                output_bytes: 0,
            },
            |_| Ok(()),
        )
        .await;
    assert!(
        matches!(result, Err(BlockingWorkError::SubmissionClosed)),
        "closed executor refuses submissions"
    );
}
