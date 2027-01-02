// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Phase allowances excluding supervisor-confirmed whole-engine suspension.
//!
//! This clock is only for native phase budgets, never measurements, transport
//! timeouts, authored remote command lifetimes, or UTC evidence. The trusted
//! supervisor publishes the cumulative offset while all engine threads are
//! stopped, before continuing them. It must never exclude unobserved time.

use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;

use crate::clock::Clock;

/// Thread-safe observation of a trusted supervisor's cumulative stopped time.
///
/// Values must be nonnegative and monotonic. Each increment must be no greater
/// than the real elapsed time during which every consumer was stopped. The
/// source is shared across worker threads; clocks remain worker-local.
pub trait BudgetPauseSource: Send + Sync {
    /// Total confirmed suspension, in nanoseconds, for this engine incarnation.
    fn excluded_ns(&self) -> i64;
}

/// Worker-local allowance clock; real event time remains on the underlying clock.
pub struct BudgetClock {
    real: Rc<dyn Clock>,
    pauses: Arc<dyn BudgetPauseSource>,
    initial_excluded_ns: i64,
}

impl BudgetClock {
    /// Starts a logical allowance timeline without subtracting earlier suspensions.
    pub fn new(real: Rc<dyn Clock>, pauses: Arc<dyn BudgetPauseSource>) -> Rc<Self> {
        Rc::new(Self {
            initial_excluded_ns: pauses.excluded_ns(),
            real,
            pauses,
        })
    }
}

impl Clock for BudgetClock {
    fn now_ns(&self) -> i64 {
        self.real.now_ns().saturating_sub(
            self.pauses
                .excluded_ns()
                .saturating_sub(self.initial_excluded_ns),
        )
    }

    fn sleep(self: Rc<Self>, duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
        let deadline = self.now_ns().saturating_add(duration_ns);
        Box::pin(async move {
            if duration_ns <= 0 {
                self.real.clone().sleep(duration_ns).await;
                return;
            }
            loop {
                let remaining = deadline.saturating_sub(self.now_ns());
                if remaining <= 0 {
                    return;
                }
                // A real timer can expire while the process is frozen. Re-read
                // the published offset after waking and rearm the unused budget.
                self.real.clone().sleep(remaining).await;
            }
        })
    }

    /// Waits to the allowance deadline on the underlying real timeline.
    ///
    /// The excluded-offset conversion happens once per iteration, and each
    /// iteration arms the converted absolute deadline so the real timer stays
    /// pinned across a suspension.
    fn sleep_until(self: Rc<Self>, deadline_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
        Box::pin(async move {
            loop {
                let remaining = deadline_ns.saturating_sub(self.now_ns());
                if remaining <= 0 {
                    // The trait contract gives a past deadline one task yield,
                    // matching this clock's `sleep`.
                    self.real.clone().sleep(remaining).await;
                    return;
                }
                let real_deadline = self.real.now_ns().saturating_add(remaining);
                self.real.clone().sleep_until(real_deadline).await;
            }
        })
    }

    fn is_virtual(&self) -> bool {
        self.real.is_virtual()
    }

    fn drive(
        self: std::rc::Rc<Self>,
        body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
    ) -> crate::clock::RunOutcome {
        crate::clock::drive_local(body)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::SimClock;
    use std::sync::atomic::{AtomicI64, Ordering};
    use std::task::Poll;

    struct Pauses(AtomicI64);

    impl BudgetPauseSource for Pauses {
        fn excluded_ns(&self) -> i64 {
            self.0.load(Ordering::Acquire)
        }
    }

    #[test]
    fn confirmed_suspension_changes_allowances_not_real_event_time() {
        let real = Rc::new(SimClock::new());
        let pauses = Arc::new(Pauses(AtomicI64::new(0)));
        let budget = BudgetClock::new(real.clone(), pauses.clone());
        real.advance_to(10);
        assert_eq!(budget.now_ns(), 10);
        real.advance_to(110);
        pauses.0.store(100, Ordering::Release);
        assert_eq!(real.now_ns(), 110);
        assert_eq!(budget.now_ns(), 10);
        real.advance_to(120);
        assert_eq!(budget.now_ns(), 20);
    }

    #[test]
    fn a_new_worker_does_not_subtract_suspensions_before_its_clock() {
        let real = Rc::new(SimClock::new());
        let pauses = Arc::new(Pauses(AtomicI64::new(1_000)));
        let budget = BudgetClock::new(real.clone(), pauses.clone());
        assert_eq!(budget.now_ns(), real.now_ns());
        real.advance_to(50);
        pauses.0.store(1_020, Ordering::Release);
        assert_eq!(budget.now_ns(), 30);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn delayed_first_poll_does_not_restart_the_allowance() {
        let real = Rc::new(SimClock::new());
        let pauses = Arc::new(Pauses(AtomicI64::new(0)));
        let budget = BudgetClock::new(real.clone(), pauses);
        let mut timer = budget.sleep(50);
        real.advance_to(100);
        std::future::poll_fn(|cx| {
            assert!(timer.as_mut().poll(cx).is_ready());
            Poll::Ready(())
        })
        .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn expired_real_timer_rearms_the_remaining_logical_allowance() {
        let real = Rc::new(SimClock::new());
        let pauses = Arc::new(Pauses(AtomicI64::new(0)));
        let budget = BudgetClock::new(real.clone(), pauses.clone());
        let mut timer = budget.sleep(50);
        std::future::poll_fn(|cx| {
            assert!(timer.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        real.advance_to(100);
        pauses.0.store(80, Ordering::Release);
        std::future::poll_fn(|cx| {
            assert!(timer.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        real.advance_to(129);
        std::future::poll_fn(|cx| {
            assert!(timer.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        real.advance_to(130);
        timer.await;
        assert_eq!(real.now_ns(), 130);
    }

    /// An absolute allowance deadline converts to the underlying real timeline
    /// and arms there, so a suspension shifts the real wake instead of the
    /// allowance.
    #[tokio::test(flavor = "current_thread")]
    async fn sleep_until_arms_the_allowance_deadline_on_the_real_timeline() {
        let real = Rc::new(SimClock::new());
        let pauses = Arc::new(Pauses(AtomicI64::new(0)));
        let budget = BudgetClock::new(real.clone(), pauses.clone());
        real.advance_to(10);

        let mut timer = budget.clone().sleep_until(60);
        std::future::poll_fn(|cx| {
            assert!(timer.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        real.advance_to(60);
        timer.await;
        assert_eq!(budget.now_ns(), 60);
        assert_eq!(real.now_ns(), 60);

        // 20ns of confirmed suspension: allowance 80 is real 100, so allowance
        // 90 is real 110.
        pauses.0.store(20, Ordering::Release);
        real.advance_to(100);
        assert_eq!(budget.now_ns(), 80);
        let mut timer = budget.clone().sleep_until(90);
        std::future::poll_fn(|cx| {
            assert!(timer.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        real.advance_to(110);
        timer.await;
        assert_eq!(budget.now_ns(), 90);
        assert_eq!(real.now_ns(), 110);
    }
}
