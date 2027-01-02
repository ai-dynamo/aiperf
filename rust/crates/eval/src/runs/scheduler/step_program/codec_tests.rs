// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual worker/reaper fixture for supervised held-custody codec controls.

use std::rc::Rc;

use crate::runs::scheduler::frozen_clock::FrozenClock;
use crate::runs::trial::fake::{FakeContainerState, FakeScript};
use crate::runs::trial::{HarborWorker, LocalProvider};
use aiperf_core::clock::Clock;

pub(super) fn worker() -> (Rc<dyn Clock>, HarborWorker) {
    let state = FakeContainerState::new(FakeScript::default());
    let clock: Rc<dyn Clock> = FrozenClock::new();
    let worker = HarborWorker::open_on(&LocalProvider::Fake(state), &clock, None).unwrap();
    (clock, worker)
}
