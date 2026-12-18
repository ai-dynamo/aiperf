// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Virtual test clock driven by a paused current-thread Tokio runtime.
//!
//! Unlike an unpumped SimClock, sleeps and deadlines remain live. Tokio advances
//! to the next timer when idle while retaining its reactor and blocking-I/O tasks.
//! Construct and use this clock inside a runtime with `start_paused(true)`.
//! Send service fixtures use `sleep_for` on that same queue, never as a host-time fallback.

use crate::clock::Clock;
use crate::clock::RunOutcome;
use std::{future::Future, pin::Pin, rc::Rc, time::Duration};

/// Clock on the paused Tokio timeline, never elapsed host time.
pub struct PausedClock {
    epoch: tokio::time::Instant,
}

impl PausedClock {
    /// Bind the clock's origin to the current paused runtime.
    pub fn new() -> Rc<Self> {
        Rc::new(Self {
            epoch: tokio::time::Instant::now(),
        })
    }

    /// Reads the paused timeline's origin for Send service fixtures.
    pub fn epoch(&self) -> tokio::time::Instant {
        self.epoch
    }

    /// Reads elapsed virtual time without changing dispatch semantics.
    pub fn elapsed(&self) -> Duration {
        self.epoch.elapsed()
    }

    /// Constructs a Send timer on the caller's paused Tokio timeline.
    pub fn sleep_for(duration: Duration) -> impl Future<Output = ()> + Send {
        tokio::time::sleep(duration)
    }
}

impl Clock for PausedClock {
    fn now_ns(&self) -> i64 {
        i64::try_from(self.elapsed().as_nanos()).unwrap_or(i64::MAX)
    }

    fn sleep(self: Rc<Self>, duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
        Box::pin(async move {
            if duration_ns <= 0 {
                tokio::task::yield_now().await;
            } else {
                Self::sleep_for(Duration::from_nanos(duration_ns as u64)).await;
            }
        })
    }

    fn is_virtual(&self) -> bool {
        true
    }

    #[expect(
        clippy::unwrap_used,
        reason = "runtime construction failure is unrecoverable for this paused-time test harness"
    )]
    fn drive(self: Rc<Self>, body: Pin<Box<dyn Future<Output = ()> + '_>>) -> RunOutcome {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .start_paused(true)
            .build()
            .unwrap();
        tokio::task::LocalSet::new().block_on(&runtime, body);
        RunOutcome { deadlocked: false }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn sleeps_complete_and_pending_work_times_out() {
        let timeline = PausedClock::new();
        assert_eq!(timeline.epoch().elapsed(), Duration::ZERO);
        let clock: Rc<dyn Clock> = timeline;
        assert_eq!(clock.now_ns(), 0);
        clock.clone().sleep(10_000_000).await;
        assert!(clock.now_ns() >= 10_000_000);
        let deadline = clock.now_ns() + 20_000_000;
        let result = crate::clock::timeout_at(&clock, deadline, std::future::pending::<()>()).await;
        assert_eq!(result, Err(crate::clock::TimeoutElapsed));
        assert!(clock.now_ns() >= deadline);
    }
}
