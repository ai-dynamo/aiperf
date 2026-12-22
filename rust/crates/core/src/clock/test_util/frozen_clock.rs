// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fixed timestamps for tests of non-timing behavior and offloaded execution.
//!
//! This clock needs no idle pump, preserving the offload path selected by
//! `Clock::is_virtual() == false` without consulting elapsed host time. Any sleep
//! is a test failure: deadline and scheduling tests must use a driven SimClock
//! or the paused-runtime clock instead.

use std::{future::Future, pin::Pin, rc::Rc};

use crate::clock::Clock;

/// A fixed origin that rejects timing dependencies instead of hiding real waits.
pub struct FrozenClock;

impl FrozenClock {
    /// Construct a clock for a test that must not schedule timers.
    pub fn new() -> Rc<Self> {
        Rc::new(Self)
    }
}

impl Clock for FrozenClock {
    fn now_ns(&self) -> i64 {
        0
    }

    #[expect(
        clippy::panic,
        reason = "test-util clock: sleeping on a frozen clock is a test bug"
    )]
    fn sleep(self: Rc<Self>, _: i64) -> Pin<Box<dyn Future<Output = ()>>> {
        panic!("FrozenClock cannot sleep; use a driven virtual clock for timing tests")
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
    fn fixed_time_preserves_offloaded_execution_without_an_idle_pump() {
        let clock = FrozenClock::new();
        assert_eq!(clock.now_ns(), 0);
        assert!(!clock.is_virtual());
        assert_eq!(clock.now_ns(), 0);
    }

    #[test]
    #[should_panic(expected = "FrozenClock cannot sleep")]
    fn timing_dependencies_are_rejected() {
        drop(FrozenClock::new().sleep(1));
    }
}
