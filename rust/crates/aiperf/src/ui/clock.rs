// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The wall clock the eval serving edges stamp receipt time with.

use std::time::{SystemTime, UNIX_EPOCH};

use aiperf_eval::model::observe::reducer::ProjectorClock;

/// A [`ProjectorClock`] over the system wall clock, in nanoseconds since the
/// Unix epoch. The serving edge owns receipt time; snapshot `generated_at_ns`
/// and heartbeat `at_ns` values share this timeline with the browser's
/// freshness math (wall clock — never subtracted against producer monotonic
/// durations, per the contract's timing rule).
pub struct SystemWallClock;

impl SystemWallClock {
    /// A wall-clock projector clock.
    #[must_use]
    pub fn new() -> Self {
        Self
    }

    /// The current wall time in nanoseconds (saturating, never negative).
    fn now_ns(&self) -> i64 {
        wall_now_ns()
    }
}

impl Default for SystemWallClock {
    fn default() -> Self {
        Self::new()
    }
}

impl ProjectorClock for SystemWallClock {
    fn now_ns(&self) -> i64 {
        Self::now_ns(self)
    }
}

/// The current wall time in nanoseconds since the Unix epoch; 0 when the
/// system clock precedes the epoch (never negative — the contract treats 0 as
/// the unstamped sentinel, and a clamped 0 simply reads as unstamped).
fn wall_now_ns() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| i64::try_from(duration.as_nanos()).unwrap_or(i64::MAX))
        .unwrap_or(0)
}
