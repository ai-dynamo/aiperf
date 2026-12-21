// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Simulated-clock test driver.
//!
//! The runtime is current-thread WITHOUT Tokio's time driver: any
//! `tokio::time` call inside the engine would panic here, which makes the
//! injected-clock discipline self-proving. The test body runs on a
//! `LocalSet` (the engine is single-threaded) and advances the
//! [`SimClock`] explicitly.

use std::future::Future;
use std::rc::Rc;

use aiperf_kube::operator::engine::clock::EngineClock;

/// A fixed epoch for deterministic timestamps (2026-10-26T00:00:00Z).
pub const EPOCH_NS: i64 = 1_792_972_800_000_000_000;

/// A simulated clock pair: the driver handle and the engine clock.
#[must_use]
pub fn sim_clock() -> (Rc<aiperf_core::clock::SimClock>, EngineClock) {
    let sim = Rc::new(aiperf_core::clock::SimClock::new());
    let clock = EngineClock::simulated(sim.clone(), EPOCH_NS).expect("sim clock anchors");
    (sim, clock)
}

/// Run a test body on a current-thread runtime with no Tokio time driver.
pub fn run_local(body: impl Future<Output = ()> + 'static) {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("current-thread runtime");
    tokio::task::LocalSet::new().block_on(&runtime, body);
}

/// Let parked tasks observe the latest clock advance.
pub async fn settle() {
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
}
