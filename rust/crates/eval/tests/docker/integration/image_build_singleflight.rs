// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual OS-thread image singleflight wait and cancellation proof.

use crate::model::wire::execution_error::EvalExecutionError;
use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::clock::cancellation::RunCancellation;
use aiperf_eval::docker::process_probe::build_image_id_singleflight;
use std::{
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

const TEST_WAIT_ALLOWANCE: Duration = Duration::from_secs(30);

fn test_clock() -> Rc<dyn Clock> {
    RealClock::new()
}

#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn concurrent_same_tag_builds_collapse_onto_one_process() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(concurrent_same_tag_builds_collapse_onto_one_process)
        ),
        &[],
    ) {
        return;
    }
    let builds = Arc::new(AtomicUsize::new(0));
    let expected = format!("sha256:{}", "b".repeat(64));
    let results = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..8 {
            let builds = builds.clone();
            let expected = expected.clone();
            handles.push(scope.spawn(move || {
                build_image_id_singleflight(
                    &test_clock(),
                    "test-tag-singleflight-success",
                    TEST_WAIT_ALLOWANCE,
                    None,
                    || {
                        builds.fetch_add(1, Ordering::SeqCst);
                        // Overlap the followers behind the leader's build.
                        std::thread::sleep(Duration::from_millis(50));
                        Ok(expected)
                    },
                )
            }));
        }
        handles
            .into_iter()
            .map(|thread| thread.join().expect("builder thread"))
            .collect::<Vec<_>>()
    });
    assert_eq!(builds.load(Ordering::SeqCst), 1);
    assert!(
        results
            .iter()
            .all(|result| result.as_deref() == Ok(expected.as_str())),
        "every waiter adopted the leader's exact image ID: {results:?}"
    );
}

#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn a_waiter_beyond_its_own_build_allowance_times_out_instead_of_parking() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(a_waiter_beyond_its_own_build_allowance_times_out_instead_of_parking)
        ),
        &[],
    ) {
        return;
    }
    let registered = Arc::new(AtomicBool::new(false));
    let leader = std::thread::spawn({
        let registered = registered.clone();
        move || {
            build_image_id_singleflight(
                &test_clock(),
                "test-tag-singleflight-waiter-timeout",
                TEST_WAIT_ALLOWANCE,
                None,
                || {
                    registered.store(true, Ordering::SeqCst);
                    // Hold the flight well past the waiter's allowance.
                    std::thread::sleep(Duration::from_millis(400));
                    Ok(format!("sha256:{}", "c".repeat(64)))
                },
            )
        }
    });
    while !registered.load(Ordering::SeqCst) {
        std::thread::sleep(Duration::from_millis(5));
    }
    let waiter = build_image_id_singleflight(
        &test_clock(),
        "test-tag-singleflight-waiter-timeout",
        Duration::from_millis(50),
        None,
        || panic!("a waiter past its allowance never becomes a builder"),
    );
    assert!(
        matches!(
            waiter,
            Err(EvalExecutionError::Timeout { timeout, .. })
                if timeout == Duration::from_millis(50)
        ),
        "the follower fails its own caller's allowance: {waiter:?}"
    );
    let leader_result = leader.join().expect("leader thread");
    assert!(
        leader_result.is_ok(),
        "the leader's own build is unaffected: {leader_result:?}"
    );
}

#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn a_cancelled_waiter_leaves_the_flight_promptly() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(a_cancelled_waiter_leaves_the_flight_promptly)
        ),
        &[],
    ) {
        return;
    }
    let registered = Arc::new(AtomicBool::new(false));
    let cancel = RunCancellation::new();
    let leader = std::thread::spawn({
        let registered = registered.clone();
        move || {
            build_image_id_singleflight(
                &test_clock(),
                "test-tag-singleflight-waiter-cancelled",
                TEST_WAIT_ALLOWANCE,
                None,
                || {
                    registered.store(true, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(400));
                    Ok(format!("sha256:{}", "d".repeat(64)))
                },
            )
        }
    });
    while !registered.load(Ordering::SeqCst) {
        std::thread::sleep(Duration::from_millis(5));
    }
    let canceller = std::thread::spawn({
        let cancel = cancel.clone();
        move || {
            std::thread::sleep(Duration::from_millis(50));
            cancel.cancel();
        }
    });
    let started = std::time::Instant::now();
    let waiter = build_image_id_singleflight(
        &test_clock(),
        "test-tag-singleflight-waiter-cancelled",
        TEST_WAIT_ALLOWANCE,
        Some(&cancel),
        || panic!("a cancelled waiter never becomes a builder"),
    );
    canceller.join().expect("canceller thread");
    assert!(
        matches!(waiter, Err(EvalExecutionError::Cancelled)),
        "the cancelled follower stops waiting on its leader: {waiter:?}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "the cancelled waiter must not park for the leader's build: {:?}",
        started.elapsed()
    );
    leader
        .join()
        .expect("leader thread")
        .expect("the leader's own build is unaffected");
}
