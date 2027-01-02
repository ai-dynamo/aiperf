// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Static simulation timeline for event-complete fake task mechanisms.
//!
//! Unused deadline branches may park without consulting host time. This clock
//! deliberately keeps the nonvirtual classification used by live composition;
//! timing assertions use separately driven clocks rather than this fixture.

use crate::clock::Clock;
use crate::clock::SimClock;
use std::{future::Future, pin::Pin, rc::Rc};

/// Nonvirtual dispatch with a parked, explicitly undriven simulation timeline.
pub struct FixtureClock(Rc<SimClock>);

impl FixtureClock {
    pub fn new() -> Rc<Self> {
        Rc::new(Self(Rc::new(SimClock::new())))
    }
}

impl Clock for FixtureClock {
    fn now_ns(&self) -> i64 {
        self.0.now_ns()
    }

    fn sleep(self: Rc<Self>, duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
        self.0.clone().sleep(duration_ns)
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

    #[test]
    fn idle_deadlines_park_without_changing_live_dispatch_or_advancing_time() {
        let clock = FixtureClock::new();
        assert!(!clock.is_virtual());
        assert_eq!(clock.now_ns(), 0);
        let mut deadline = clock.clone().sleep(1);
        let mut context = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(deadline.as_mut().poll(&mut context).is_pending());
        assert_eq!(clock.now_ns(), 0);
    }
}
