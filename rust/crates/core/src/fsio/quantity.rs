// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed monotonic time quantities: `Ts` (instant) and `Dur` (duration).
//!
//! These live beside `Clock`/`UtcMonotonicAnchor` in the boundary crate so
//! typed quantities exist between `RecordIngest` and the `ColumnStore` write,
//! and between a `ColumnStore` read and its immediate consumer. No generic
//! crosses the fold path — unit-erased `f64` in `NumericColumn` is the
//! contract.
//!
//! Do not name these `Instant` and `Duration` — those shadow both
//! `std::time::Instant`/`Duration` and `tokio::time::Instant`/`Duration` in a
//! tree that uses both.

/// A monotonic timestamp in nanoseconds.
///
/// `Ts - Ts -> Dur`. No `Ts + Ts` — that would be a timestamp plus a timestamp,
/// which has no physical meaning and is the exact class of bug this type guards against
/// (e.g. `BenchmarkDuration = max - min` where all three operands carry
/// `Unit::Nanosecond`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Ts(pub i64);

/// A monotonic time interval in nanoseconds.
///
/// `Dur ± Dur -> Dur`. Produced by `Ts - Ts`; consumed by operations on
/// `Ts + Dur -> Ts` and `Ts - Dur -> Ts`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Dur(pub i64);

impl Ts {
    #[inline]
    pub const fn from_ns(ns: i64) -> Self {
        Self(ns)
    }
}

impl Dur {
    #[inline]
    pub const fn from_ns(ns: i64) -> Self {
        Self(ns)
    }

    #[inline]
    pub const fn as_ns(self) -> i64 {
        self.0
    }
}

impl std::ops::Sub for Ts {
    type Output = Dur;
    #[inline]
    fn sub(self, rhs: Ts) -> Dur {
        Dur(self.0 - rhs.0)
    }
}

impl std::ops::Add<Dur> for Ts {
    type Output = Ts;
    #[inline]
    fn add(self, rhs: Dur) -> Ts {
        Ts(self.0 + rhs.0)
    }
}

impl std::ops::Sub<Dur> for Ts {
    type Output = Ts;
    #[inline]
    fn sub(self, rhs: Dur) -> Ts {
        Ts(self.0 - rhs.0)
    }
}

impl std::ops::Add for Dur {
    type Output = Dur;
    #[inline]
    fn add(self, rhs: Dur) -> Dur {
        Dur(self.0 + rhs.0)
    }
}

impl std::ops::Sub for Dur {
    type Output = Dur;
    #[inline]
    fn sub(self, rhs: Dur) -> Dur {
        Dur(self.0 - rhs.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The distinction the types exist for: differencing two instants yields an
    /// interval, and offsetting an instant by an interval stays an instant.
    #[test]
    fn instants_and_intervals_stay_distinct_under_arithmetic() {
        let start = Ts::from_ns(300);
        let end = Ts::from_ns(1000);
        let elapsed: Dur = end - start;
        assert_eq!(elapsed, Dur::from_ns(700));
        assert_eq!(start + elapsed, end);
        assert_eq!(end - elapsed, start);
    }

    /// Intervals compose with each other and unwrap back to nanoseconds.
    #[test]
    fn intervals_compose_and_unwrap() {
        assert_eq!((Dur(10) + Dur(5)) - Dur(3), Dur(12));
        assert_eq!(Dur::from_ns(99).as_ns(), 99);
    }
}
