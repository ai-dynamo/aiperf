// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Object-safe driver dispatch keeps borrowed and worker-local futures.

use aiperf_core::clock::Clock;
use aiperf_core::clock::{RealClock, SimClock};
use std::cell::Cell;
use std::rc::Rc;

#[test]
fn real_trait_driver_accepts_a_borrowed_non_send_worker_body() {
    let completed = Cell::new(false);
    let worker_local = Rc::new(Cell::new(0));
    let clock: Rc<dyn Clock> = RealClock::new();
    let timer = clock.clone();
    let outcome = clock.drive(Box::pin(async {
        let worker = worker_local.clone();
        tokio::task::spawn_local(async move { worker.set(7) })
            .await
            .unwrap();
        timer.sleep(1).await;
        completed.set(true);
    }));
    assert!(!outcome.deadlocked);
    assert!(completed.get());
    assert_eq!(worker_local.get(), 7);
}

#[test]
fn virtual_trait_driver_retains_deterministic_advancement_and_borrowed_body() {
    let completed_at = Cell::new(None);
    let sim = Rc::new(SimClock::new());
    let clock: Rc<dyn Clock> = sim.clone();
    let timer = clock.clone();
    let outcome = clock.drive(Box::pin(async {
        timer.clone().sleep(17).await;
        completed_at.set(Some(timer.now_ns()));
    }));
    assert!(!outcome.deadlocked);
    assert_eq!(completed_at.get(), Some(17));
    assert_eq!(sim.now_ns(), 17);
}

#[test]
fn virtual_trait_driver_reports_a_body_with_no_wake_source_as_deadlocked() {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let outcome = clock.drive(Box::pin(std::future::pending()));
    assert!(outcome.deadlocked);
}
