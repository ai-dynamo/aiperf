// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The server-metrics virtual-clock driver over real blocking threads, and its
//! hang watchdog.

// The driver is test-only source shared with the engine unit tests, attached
// here by path rather than exported from the library.
#[path = "../../src/capture/server_metrics/sim_driver.rs"]
mod sim_driver;

use aiperf_core::clock::SimClock;
use sim_driver::{drive, drive_with_hang_watchdog};
use std::rc::Rc;
use std::time::Duration;

/// Completions from real `spawn_blocking` threads carry no virtual timer: the
/// driver must wait for their wake rather than advance virtual time or count
/// polls toward a false deadlock.
#[test]
fn driver_waits_for_blocking_completions_without_advancing_virtual_time() {
    let clock = Rc::new(SimClock::new());
    let body_clock = clock.clone();
    drive(clock, async move {
        for expected in 0..64 {
            let value = tokio::task::spawn_blocking(move || expected)
                .await
                .expect("blocking work completes");
            assert_eq!(value, expected);
            assert_eq!(body_clock.now_ns(), 0, "physical wakes do not advance time");
        }
    });
}

/// A body that can never wake, with no virtual timer pending, fails with the
/// watchdog's diagnostic instead of parking the test thread forever. The short
/// bound is this proof's duration, not an observed latency.
#[test]
#[should_panic(expected = "suspected deadlock")]
fn hang_watchdog_fails_a_body_that_never_wakes() {
    drive_with_hang_watchdog(
        Rc::new(SimClock::new()),
        std::future::pending::<()>(),
        Duration::from_millis(200),
    );
}

/// A blocking task that never returns must not keep the test hung once the
/// watchdog expires: dropping the runtime would wait for that started task, so
/// the driver releases it in the background and the failure still surfaces.
#[test]
#[should_panic(expected = "suspected deadlock")]
fn hang_watchdog_fails_a_body_stuck_on_a_blocking_task_that_never_returns() {
    drive_with_hang_watchdog(
        Rc::new(SimClock::new()),
        async {
            tokio::task::spawn_blocking(|| {
                // The sender outlives the receive, so this never returns.
                let (sender, receiver) = std::sync::mpsc::channel::<()>();
                let _ = receiver.recv();
                drop(sender);
            })
            .await
            .expect("never completes");
        },
        Duration::from_millis(200),
    );
}
