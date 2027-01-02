// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Paused fixture time retaining the nonvirtual provider dispatch classification.

use aiperf_core::clock::Clock;
use std::{future::Future, pin::Pin, rc::Rc};

pub(crate) struct FixtureClock(Rc<crate::execution::environment::paused_clock::PausedClock>);

impl FixtureClock {
    pub(crate) fn new() -> Rc<Self> {
        Rc::new(Self(
            crate::execution::environment::paused_clock::PausedClock::new(),
        ))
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
    ) -> aiperf_core::clock::RunOutcome {
        aiperf_core::clock::drive_local(body)
    }
}
