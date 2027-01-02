// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The engine's time source: the injected [`Clock`] plus its UTC anchor.
//!
//! Every sleep, deadline, and persisted timestamp in the engine routes
//! through [`EngineClock`] — never `tokio::time` — so tests drive a
//! [`SimClock`](aiperf_core::clock::SimClock) and production runs a
//! [`RealClock`]. Persisted timestamps derive
//! from the anchor captured once at construction, so a wall-clock step
//! mid-run cannot move them backward.

use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::time::Duration;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::clock::UtcMonotonicAnchor;

/// A clock paired with its captured UTC anchor.
#[derive(Clone)]
pub struct EngineClock {
    clock: Rc<dyn Clock>,
    anchor: UtcMonotonicAnchor,
}

impl EngineClock {
    /// Pair a clock with an already-captured anchor.
    #[must_use]
    pub fn new(clock: Rc<dyn Clock>, anchor: UtcMonotonicAnchor) -> Self {
        Self { clock, anchor }
    }

    /// A production clock: real monotonic time anchored to the wall clock.
    ///
    /// The uncertainty budget mirrors a scheduling-quantum bracket; a wider
    /// bracket fails anchoring rather than smearing persisted timestamps.
    ///
    /// # Errors
    ///
    /// Fails when the wall clock cannot be read within the budget.
    pub fn real() -> Result<Self, aiperf_core::clock::ClockAnchorError> {
        let clock = RealClock::new();
        let anchor = clock.capture_utc_anchor(None, 10_000_000)?;
        Ok(Self { clock, anchor })
    }

    /// A deterministic clock anchored at an authored epoch, for tests.
    pub fn simulated(
        clock: Rc<aiperf_core::clock::SimClock>,
        authored_utc_epoch_ns: i64,
    ) -> Result<Self, aiperf_core::clock::ClockAnchorError> {
        let anchor = clock.capture_utc_anchor(Some(authored_utc_epoch_ns), 0)?;
        Ok(Self { clock, anchor })
    }

    /// The underlying injected clock.
    #[must_use]
    pub fn inner(&self) -> Rc<dyn Clock> {
        self.clock.clone()
    }

    /// The UTC projection captured once for this engine incarnation.
    #[must_use]
    pub fn anchor(&self) -> UtcMonotonicAnchor {
        self.anchor
    }

    /// Current monotonic time in nanoseconds.
    #[must_use]
    pub fn now_ns(&self) -> i64 {
        self.clock.now_ns()
    }

    /// Current UTC instant in nanoseconds since the epoch, projected through
    /// the anchor (non-decreasing under wall-clock steps).
    #[must_use]
    pub fn now_utc_ns(&self) -> i64 {
        self.anchor
            .utc_ns_at(self.clock.now_ns())
            .unwrap_or(self.anchor.utc_ns)
    }

    /// Sleep for a duration on this clock's timeline.
    pub fn sleep(&self, duration: Duration) -> Pin<Box<dyn Future<Output = ()>>> {
        self.clock.clone().sleep(duration_ns(duration))
    }
}

/// Duration → nanoseconds, saturating (durations here are bounded
/// configuration/retry values, never near the i64 limit).
pub(crate) fn duration_ns(duration: Duration) -> i64 {
    i64::try_from(duration.as_nanos()).unwrap_or(i64::MAX)
}

/// Nanoseconds → Duration, clamping negatives to zero (kopf's
/// `max(0, delayed - now)` semantics).
pub(crate) fn ns_duration(ns: i64) -> Duration {
    Duration::from_nanos(u64::try_from(ns.max(0)).unwrap_or(u64::MAX))
}
