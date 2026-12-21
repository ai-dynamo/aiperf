// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Nonvirtual dispatch with parked simulated timers for event-driven fixtures.
//!
//! No idle pump advances this clock. Tests must complete through actual
//! acknowledgements, joins, or release signals, not by waiting for a deadline.
//! Timing-policy tests instead use a driven simulation or paused runtime.

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use std::{future::Future, pin::Pin, rc::Rc};

pub struct EventClock(Rc<SimClock>);

impl EventClock {
    pub fn new() -> Rc<Self> {
        Rc::new(Self(Rc::new(SimClock::new())))
    }
}

impl Clock for EventClock {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parked_timers_preserve_nonvirtual_dispatch() {
        let clock = EventClock::new();
        assert!(!clock.is_virtual());
        assert_eq!(clock.now_ns(), 0);
        let mut timer = clock.clone().sleep(1);
        let wake = std::task::Waker::noop();
        let mut context = std::task::Context::from_waker(wake);
        assert!(timer.as_mut().poll(&mut context).is_pending());
        assert_eq!(clock.now_ns(), 0);
    }
}
