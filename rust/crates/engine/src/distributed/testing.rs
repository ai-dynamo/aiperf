// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Test-only helpers shared across this crate's test modules. Compiled only
//! under `cfg(test)`; nothing here is part of the crate's shipping surface.

use aiperf_core::clock::Clock;
use std::{future::Future, pin::Pin, rc::Rc, time::Duration};

/// Nonvirtual timestamp fixture: protocol stamping uses an exact positive tick.
pub(crate) struct StampedClock;

impl StampedClock {
    pub(crate) fn new() -> Rc<Self> {
        Rc::new(Self)
    }
}

impl Clock for StampedClock {
    fn now_ns(&self) -> i64 {
        17
    }

    fn sleep(self: Rc<Self>, _: i64) -> Pin<Box<dyn Future<Output = ()>>> {
        panic!("timestamp-only protocol fixture must not sleep")
    }

    fn drive(
        self: std::rc::Rc<Self>,
        body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
    ) -> aiperf_core::clock::RunOutcome {
        aiperf_core::clock::drive_local(body)
    }
}

/// Paused timeline retaining the real-clock dispatch classification.
pub(crate) struct NonvirtualPausedClock(Rc<crate::distributed::paused_clock::PausedClock>);

impl NonvirtualPausedClock {
    pub(crate) fn new() -> Rc<Self> {
        Rc::new(Self(crate::distributed::paused_clock::PausedClock::new()))
    }
}

impl Clock for NonvirtualPausedClock {
    fn now_ns(&self) -> i64 {
        self.0.now_ns()
    }

    fn sleep(self: Rc<Self>, duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
        self.0.clone().sleep(duration_ns)
    }

    fn drive(
        self: std::rc::Rc<Self>,
        body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
    ) -> aiperf_core::clock::RunOutcome {
        aiperf_core::clock::drive_local(body)
    }
}

/// Bound an in-memory fixture on its paused Tokio timeline, never host time.
pub(crate) async fn paused_timeout<T>(
    duration: Duration,
    future: impl Future<Output = T>,
) -> Result<T, aiperf_core::clock::TimeoutElapsed> {
    let clock: Rc<dyn Clock> = crate::distributed::paused_clock::PausedClock::new();
    aiperf_core::clock::timeout(
        &clock,
        i64::try_from(duration.as_nanos()).expect("fixture duration fits i64"),
        future,
    )
    .await
}

/// Bound a Send service fixture on the same paused queue as its caller.
pub(crate) async fn paused_send_timeout<T>(
    duration: Duration,
    future: impl Future<Output = T> + Send,
) -> Result<T, aiperf_core::clock::TimeoutElapsed> {
    tokio::pin!(future);
    tokio::select! {
        biased;
        result = &mut future => Ok(result),
        () = crate::distributed::paused_clock::PausedClock::sleep_for(duration) => {
            Err(aiperf_core::clock::TimeoutElapsed)
        }
    }
}
