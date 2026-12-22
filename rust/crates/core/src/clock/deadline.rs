// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runtime-only deadline paired with the exact clock that owns its timeline.

use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;

use crate::clock::Clock;

/// A live allowance, never an unqualified absolute timestamp or serialized handle.
/// Measurements and transport walls can retain a real clock while native phase
/// allowances use an injected suspension-aware clock. Consumers keep this pair
/// intact rather than converting its remaining budget to a fixed real expiry.
#[derive(Clone)]
pub struct ClockDeadline {
    clock: Rc<dyn Clock>,
    started_ns: i64,
    timeout_ns: u64,
}

impl ClockDeadline {
    /// Starts a budget of `timeout_ns` nanoseconds now, on `clock`.
    pub fn start(clock: Rc<dyn Clock>, timeout_ns: u64) -> Self {
        let started_ns = clock.now_ns();
        Self::from_started(clock, started_ns, timeout_ns)
    }

    /// Retains an already-observed start on this exact clock's timeline.
    pub fn from_started(clock: Rc<dyn Clock>, started_ns: i64, timeout_ns: u64) -> Self {
        Self {
            clock,
            started_ns,
            timeout_ns,
        }
    }

    /// The clock this allowance measures on, not necessarily the measurement clock.
    pub fn clock(&self) -> &Rc<dyn Clock> {
        &self.clock
    }

    /// When the allowance started, on its clock's timeline.
    pub fn started_ns(&self) -> i64 {
        self.started_ns
    }

    /// The full allowance in nanoseconds.
    pub fn timeout_ns(&self) -> u64 {
        self.timeout_ns
    }

    /// Nanoseconds remaining; None once exhausted.
    pub fn remaining_ns(&self) -> Option<u64> {
        let elapsed = self.clock.now_ns().saturating_sub(self.started_ns).max(0) as u64;
        self.timeout_ns
            .checked_sub(elapsed)
            .filter(|remaining| *remaining > 0)
    }

    /// Sleeps until this allowance expires, on its own timeline.
    pub fn timer(&self) -> Pin<Box<dyn Future<Output = ()>>> {
        let clock = self.clock.clone();
        let deadline_ns = self.started_ns.saturating_add_unsigned(self.timeout_ns);
        Box::pin(async move {
            // The default `sleep_until` samples `now` when it is constructed.
            // Construct it on first poll so pre-poll latency consumes the retained
            // allowance instead of being added to a fresh relative sleep.
            clock.sleep_until(deadline_ns).await;
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::SimClock;
    use std::task::{Context, Waker};

    /// Models a real relative sleep, whose async body arms on its first poll.
    struct DeferredRelativeClock {
        timeline: Rc<SimClock>,
    }

    impl Clock for DeferredRelativeClock {
        fn now_ns(&self) -> i64 {
            self.timeline.now_ns()
        }

        fn sleep(self: Rc<Self>, duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
            let timeline = self.timeline.clone();
            Box::pin(async move {
                timeline.sleep(duration_ns).await;
            })
        }

        fn drive(
            self: Rc<Self>,
            body: Pin<Box<dyn Future<Output = ()> + '_>>,
        ) -> crate::clock::RunOutcome {
            self.timeline.clone().drive(body)
        }
    }

    #[test]
    fn timer_does_not_restart_an_allowance_on_first_poll() {
        let timeline = Rc::new(SimClock::new());
        let clock = Rc::new(DeferredRelativeClock {
            timeline: timeline.clone(),
        });
        let deadline = ClockDeadline::start(clock, 50);
        let mut timer = deadline.timer();

        // Expire the allowance before the timer's first poll. It must perform
        // only the expired-deadline yield, not arm another 50 ns relative wait.
        timeline.advance_to(60);
        let mut context = Context::from_waker(Waker::noop());
        assert!(timer.as_mut().poll(&mut context).is_pending());
        assert!(timer.as_mut().poll(&mut context).is_ready());
        assert_eq!(timeline.next_event_time(), None);
    }

    #[test]
    fn retained_start_and_clones_preserve_the_clock_timeline() {
        let clock = Rc::new(SimClock::new());
        clock.advance_to(40);
        let deadline = ClockDeadline::from_started(clock.clone(), 20, 40);
        assert_eq!(deadline.remaining_ns(), Some(20));
        let cloned = deadline.clone();
        assert!(Rc::ptr_eq(deadline.clock(), cloned.clock()));
        clock.advance_to(60);
        assert_eq!(cloned.remaining_ns(), None);
        assert_eq!(ClockDeadline::start(clock, 0).remaining_ns(), None);
    }
}
