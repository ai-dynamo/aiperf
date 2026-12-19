// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Clock abstraction for real and deterministic virtual execution, and the
//! runtime-backed clocks, drivers, timeouts and cancellation that implement it.
//!
//! Every measurement and firing gate in the product routes its time through
//! [`Clock`]. The trait has no runtime dependency, so a plugin can be authored,
//! and its determinism tested, against the trait alone; [`offset`] estimates
//! cross-host clock offsets.

use serde::{Deserialize, Serialize};
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;

/// Immutable pairing of one instant on a run's monotonic timeline with the UTC
/// instant it represents.
///
/// Captured exactly once per run incarnation through
/// [`Clock::capture_utc_anchor`] and never re-read: a wall clock can step
/// backward under NTP or a VM resume, while `Clock::now_ns` cannot, so every
/// UTC-labelled value in the product is derived from this pairing rather than
/// from a fresh `SystemTime` read. `Copy` and serializable so a controller can
/// ship the UTC fact to a worker group, and so a checkpoint can record which UTC
/// instant an incarnation was anchored to, without any peer reading a clock.
///
/// A restored anchor is valid only for the incarnation that captured it: its
/// `monotonic_ns` names a dead process's timeline origin. Event time is
/// durable; the monotonic pairing is per-incarnation and must be re-captured.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct UtcMonotonicAnchor {
    /// Nanoseconds since the Unix epoch at the anchored instant.
    pub utc_ns: i64,
    /// The same instant on this run's monotonic timeline.
    pub monotonic_ns: i64,
    /// Half-width of the read bracket that produced the pairing; zero for a
    /// virtual clock, whose authored epoch is exact by construction.
    pub uncertainty_ns: i64,
}

impl UtcMonotonicAnchor {
    /// Construct a validated anchor.
    ///
    /// Rejects a UTC instant before the Unix epoch and a negative uncertainty;
    /// a negative `monotonic_ns` is permitted because a virtual timeline may be
    /// anchored at an arbitrary integer coordinate.
    pub fn new(
        utc_ns: i64,
        monotonic_ns: i64,
        uncertainty_ns: i64,
    ) -> Result<Self, ClockAnchorError> {
        if utc_ns < 0 {
            return Err(ClockAnchorError::BeforeUnixEpoch(utc_ns));
        }
        if uncertainty_ns < 0 {
            return Err(ClockAnchorError::InvalidUncertainty(uncertainty_ns));
        }
        Ok(Self {
            utc_ns,
            monotonic_ns,
            uncertainty_ns,
        })
    }

    /// Project a monotonic instant onto UTC.
    ///
    /// The single derivation site for "what wall-clock instant is this?". The
    /// result is non-decreasing in `monotonic_ns` because the function is
    /// affine and increasing, so a sequence of [`Clock::now_ns`] readings always
    /// projects to a non-decreasing UTC sequence no matter what the system wall
    /// clock does mid-run.
    pub fn utc_ns_at(&self, monotonic_ns: i64) -> Result<i64, ClockAnchorError> {
        let elapsed_ns = monotonic_ns
            .checked_sub(self.monotonic_ns)
            .ok_or(ClockAnchorError::AnchorArithmeticOverflow)?;
        let utc_ns = self
            .utc_ns
            .checked_add(elapsed_ns)
            .ok_or(ClockAnchorError::AnchorArithmeticOverflow)?;
        if utc_ns < 0 {
            return Err(ClockAnchorError::BeforeUnixEpoch(utc_ns));
        }
        Ok(utc_ns)
    }
}

/// Why a run could not be anchored to UTC.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum ClockAnchorError {
    /// The caller's uncertainty budget, or a computed uncertainty, is negative.
    #[error("clock anchor uncertainty {0}ns is negative")]
    InvalidUncertainty(i64),
    /// This clock can neither read a wall clock nor accept an authored epoch.
    #[error("this clock cannot anchor a run to UTC")]
    Unsupported,
    /// A virtual clock has no wall clock, so an authored epoch is mandatory.
    #[error("a virtual clock requires an authored UTC epoch")]
    AuthoredEpochRequired,
    /// A real clock reads its own UTC and refuses a conflicting authored epoch.
    #[error("a real clock reads UTC and rejects an authored epoch")]
    AuthoredEpochUnsupported,
    /// The resolved UTC instant precedes the Unix epoch.
    #[error("anchored UTC {0}ns is before the Unix epoch")]
    BeforeUnixEpoch(i64),
    /// The resolved UTC nanosecond count does not fit a signed 64-bit integer.
    #[error("anchored UTC {0}ns does not fit i64 nanoseconds")]
    EpochOutOfRange(u128),
    /// The monotonic bracket around the wall-clock read was wider than allowed.
    #[error("clock anchor uncertainty {observed_ns}ns exceeds the {max_ns}ns budget")]
    UncertaintyExceeded {
        /// Half-width of the observed bracket.
        observed_ns: i64,
        /// Half-width the caller was willing to accept.
        max_ns: i64,
    },
    /// The two monotonic readings bracketing the wall-clock read regressed.
    ///
    /// Unreachable on `CLOCK_MONOTONIC`; checked because the alternative is a
    /// negative `uncertainty_ns` silently poisoning every later comparison.
    #[error("monotonic clock regressed from {first_ns}ns to {second_ns}ns while anchoring")]
    MonotonicRegression {
        /// Reading taken before the wall-clock read.
        first_ns: i64,
        /// Reading taken after the wall-clock read.
        second_ns: i64,
    },
    /// Checked arithmetic overflowed while anchoring or projecting.
    #[error("clock anchor arithmetic overflowed")]
    AnchorArithmeticOverflow,
}

/// One instant on a run's logical timeline, in signed integer nanoseconds.
///
/// The coordinate is the one [`Clock::now_ns`] reports: virtual time for a
/// [`SimClock`], the process-monotonic reading for a [`RealClock`]. It is never
/// a wall-clock value; [`UtcMonotonicAnchor`] projects it onto UTC. Negative
/// values are legal because a virtual timeline may start at any integer
/// coordinate (`SimClock::new_at`).
///
/// Virtual-time step targets, deadlines and observation stamps and the replay
/// trace's origin ([`crate::replay`]) are all expressed in this type, so an
/// instant cannot be confused with a duration or with a millisecond offset.
/// Serialized as the bare signed nanosecond count.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize, Serialize)]
#[serde(transparent)]
pub struct LogicalInstant(i64);

impl LogicalInstant {
    /// Preserve a signed nanosecond coordinate exactly.
    pub const fn from_nanos(ns: i64) -> Self {
        Self(ns)
    }

    /// Return the exact signed nanosecond coordinate.
    pub const fn as_nanos(self) -> i64 {
        self.0
    }
}

impl std::fmt::Display for LogicalInstant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}ns", self.0)
    }
}

/// The result of driving a graph to quiescence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunOutcome {
    /// Tasks remained parked with no future clock event to wake them.
    pub deadlocked: bool,
}

/// A sleepable time source.
pub trait Clock {
    /// Current time in nanoseconds (virtual for sim, monotonic for real).
    fn now_ns(&self) -> i64;

    /// A future that resolves after `duration_ns` of this clock's time.
    /// Non-positive durations resolve after a single task yield.
    fn sleep(self: Rc<Self>, duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>>;

    /// A future that resolves at the absolute `deadline_ns` on this clock's
    /// timeline. A deadline at or before `now_ns` resolves after a single task
    /// yield.
    ///
    /// The default body converts the deadline to a saturating relative duration.
    /// Backends requiring exact absolute deadlines must override it when the
    /// remaining interval can exceed `i64::MAX`, including virtual clocks with
    /// negative origins. A real backend also overrides this to arm the deadline
    /// itself, so work between reading the clock and arming the timer (descriptor
    /// checkout, reactor registration) cannot be added to the wake.
    fn sleep_until(self: Rc<Self>, deadline_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
        let remaining_ns = deadline_ns.saturating_sub(self.now_ns());
        self.sleep(remaining_ns)
    }

    // Virtual-time control stays on the simulation clock because a real clock
    // cannot advance explicitly.

    /// Whether this clock requires an idle pump to advance virtual time.
    fn is_virtual(&self) -> bool {
        false
    }

    /// Anchor this run's monotonic timeline to a UTC instant.
    ///
    /// Called exactly once per run incarnation; the returned anchor is shared
    /// by value thereafter. Implementations must stay stateless — memoizing
    /// here would hide a double-capture bug instead of surfacing it, and
    /// `Clock` is shared as `Rc<dyn Clock>` across a `LocalSet`.
    ///
    /// The default body serves virtual clocks, which have no wall clock and so
    /// require `authored_utc_epoch_ns` and pair it with zero uncertainty; any
    /// other clock is refused with [`ClockAnchorError::Unsupported`] because it
    /// cannot honestly name a UTC instant. A real clock overrides this to
    /// calibrate the pairing from bracketed `SystemTime` reads.
    fn capture_utc_anchor(
        &self,
        authored_utc_epoch_ns: Option<i64>,
        max_uncertainty_ns: i64,
    ) -> Result<UtcMonotonicAnchor, ClockAnchorError> {
        if max_uncertainty_ns < 0 {
            return Err(ClockAnchorError::InvalidUncertainty(max_uncertainty_ns));
        }
        if !self.is_virtual() {
            return Err(ClockAnchorError::Unsupported);
        }
        let utc_ns = authored_utc_epoch_ns.ok_or(ClockAnchorError::AuthoredEpochRequired)?;
        UtcMonotonicAnchor::new(utc_ns, self.now_ns(), 0)
    }

    /// Drive `body` to completion using this clock's reactor discipline.
    ///
    /// Implementations choose their driver explicitly. Runtime-backed clocks
    /// use the runtime owner's local reactor; virtual clocks must retain their
    /// deterministic event pump. The scoped future is intentionally not Send,
    /// so worker-local bodies may borrow state and retain Rc values.
    fn drive(self: Rc<Self>, body: Pin<Box<dyn Future<Output = ()> + '_>>) -> RunOutcome;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    /// Records the duration the default [`Clock::sleep_until`] body derives.
    struct RecordingClock {
        now_ns: i64,
        slept_ns: Cell<Option<i64>>,
    }

    impl Clock for RecordingClock {
        fn now_ns(&self) -> i64 {
            self.now_ns
        }

        fn sleep(self: Rc<Self>, duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
            self.slept_ns.set(Some(duration_ns));
            Box::pin(std::future::ready(()))
        }

        fn drive(self: Rc<Self>, _body: Pin<Box<dyn Future<Output = ()> + '_>>) -> RunOutcome {
            RunOutcome { deadlocked: false }
        }
    }

    fn derived_sleep(now_ns: i64, deadline_ns: i64) -> Option<i64> {
        let clock = Rc::new(RecordingClock {
            now_ns,
            slept_ns: Cell::new(None),
        });
        drop(clock.clone().sleep_until(deadline_ns));
        clock.slept_ns.get()
    }

    #[test]
    fn default_sleep_until_derives_the_exact_remaining_duration() {
        assert_eq!(derived_sleep(1_500, 4_000), Some(2_500));
        // A deadline at or before now is handed a non-positive duration, which
        // every backend resolves after a single task yield.
        assert_eq!(derived_sleep(4_000, 4_000), Some(0));
        assert_eq!(derived_sleep(9_000, 4_000), Some(-5_000));
        // The subtraction saturates rather than wrapping into a huge wait.
        assert_eq!(derived_sleep(i64::MAX, i64::MIN), Some(i64::MIN));
    }

    #[test]
    fn projection_is_a_pure_increasing_function_of_the_anchor() {
        let anchor = UtcMonotonicAnchor::new(1_000_000_000, 50, 2).expect("valid anchor");
        for monotonic_ns in [50, 51, 1_000, 1_000_000] {
            assert_eq!(
                anchor.utc_ns_at(monotonic_ns),
                Ok(1_000_000_000 + (monotonic_ns - 50))
            );
        }
        assert!(anchor.utc_ns_at(100).ok() > anchor.utc_ns_at(99).ok());
        assert_eq!(
            anchor.utc_ns_at(i64::MAX),
            Err(ClockAnchorError::AnchorArithmeticOverflow)
        );
    }

    #[test]
    fn an_anchor_round_trips_through_serde() {
        let anchor = UtcMonotonicAnchor::new(1_764_000_000_000_000_000, -7, 3).expect("valid");
        let encoded = serde_json::to_string(&anchor).expect("anchor encodes");
        let decoded: UtcMonotonicAnchor = serde_json::from_str(&encoded).expect("anchor decodes");
        assert_eq!(decoded, anchor);
    }

    #[test]
    fn an_anchor_rejects_a_pre_epoch_instant_and_a_negative_uncertainty() {
        assert_eq!(
            UtcMonotonicAnchor::new(-1, 0, 0),
            Err(ClockAnchorError::BeforeUnixEpoch(-1))
        );
        assert_eq!(
            UtcMonotonicAnchor::new(0, 0, -1),
            Err(ClockAnchorError::InvalidUncertainty(-1))
        );
    }
}

/// Drive a scoped, non-Send body on the real-clock reactor discipline.
///
/// The current-thread LocalSet enables IO and timers, but not signals.
#[expect(
    clippy::expect_used,
    reason = "a runtime-construction failure at process bootstrap is unrecoverable for the driver; drive_local is the production real-clock path through RealClock::drive, so this is a retained production bootstrap panic"
)]
pub fn drive_local(body: Pin<Box<dyn Future<Output = ()> + '_>>) -> RunOutcome {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_io()
        .enable_time()
        .build()
        .expect("current-thread runtime for real-clock run driver");
    tokio::task::LocalSet::new().block_on(&runtime, body);
    RunOutcome { deadlocked: false }
}

/// The future did not resolve before the clock deadline.
///
/// Distinct from `tokio::time::error::Elapsed` because this timeout is driven
/// entirely by the injected [`Clock`]; no Tokio timer exists to name.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
#[error("operation timed out")]
pub struct TimeoutElapsed;

/// Race `future` against a [`Clock`] timer of `duration_ns`, returning
/// [`TimeoutElapsed`] if the timer fires first.
///
/// This is the clock-aware replacement for `tokio::time::timeout`: the timer
/// half is [`Clock::sleep`], so it resolves on real and virtual timelines alike
/// and never requires Tokio's time driver — safe to poll inside the
/// deliberately time-less sim runtime (`driver::drive_sim_inner`), where any
/// `tokio::time` call panics. The deadline is captured once from
/// [`Clock::now_ns`] at entry, matching `tokio::time::timeout`'s creation-time
/// deadline; a non-positive duration still gives `future` its first poll (the
/// select is `biased`), then fires after one task yield per the
/// [`Clock::sleep`] contract.
pub async fn timeout<T>(
    clock: &Rc<dyn Clock>,
    duration_ns: i64,
    future: impl Future<Output = T>,
) -> Result<T, TimeoutElapsed> {
    timeout_at(clock, clock.now_ns().saturating_add(duration_ns), future).await
}

/// Race `future` against an absolute [`Clock`] deadline in nanoseconds on the
/// clock's own timeline, returning [`TimeoutElapsed`] once
/// [`Clock::now_ns`] reaches `deadline_ns`.
///
/// The `tokio::time::timeout_at` analogue of [`timeout`]; the remaining budget
/// is re-read from the clock at entry, so sharing one `deadline_ns` across
/// sequential calls bounds their combined wait exactly as a shared
/// `tokio::time::Instant` deadline does. An already-passed deadline behaves
/// like a non-positive [`timeout`] duration: `future` is polled first, then
/// the timer fires.
pub async fn timeout_at<T>(
    clock: &Rc<dyn Clock>,
    deadline_ns: i64,
    future: impl Future<Output = T>,
) -> Result<T, TimeoutElapsed> {
    let timer = clock.clone().sleep_until(deadline_ns);
    tokio::pin!(future);
    tokio::select! {
        biased;
        result = &mut future => Ok(result),
        () = timer => Err(TimeoutElapsed),
    }
}

pub mod budget;
pub mod cancellation;
pub mod deadline;
pub mod driver;
pub mod dry_run;
pub mod offset;
pub mod park;
pub mod pump;
pub mod real_clock;
pub mod sim_clock;
#[cfg(feature = "test-util")]
pub mod test_util;
pub mod timer_resolution;

pub use deadline::ClockDeadline;
pub use driver::{Handle, SimDriveError, drive_real, drive_sim};
pub use pump::drive_sim_body;
pub use real_clock::{RealClock, RealClockAnchor, process_anchor, process_elapsed_ns, sleep_ns};
pub use sim_clock::SimClock;

#[cfg(test)]
mod runtime_tests {
    use super::*;
    use std::cell::Cell;

    /// Minimal virtual clock: the default `capture_utc_anchor` body serves it.
    struct CountingVirtualClock {
        now_ns: Cell<i64>,
    }

    impl Clock for CountingVirtualClock {
        fn now_ns(&self) -> i64 {
            self.now_ns.get()
        }

        fn sleep(self: Rc<Self>, _duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
            Box::pin(std::future::ready(()))
        }

        fn is_virtual(&self) -> bool {
            true
        }

        fn drive(
            self: std::rc::Rc<Self>,
            body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
        ) -> crate::clock::RunOutcome {
            crate::clock::drive_local(body)
        }
    }

    /// Neither virtual nor wall-clock capable: refused rather than allowed to
    /// invent a UTC instant.
    struct OpaqueClock;

    impl Clock for OpaqueClock {
        fn now_ns(&self) -> i64 {
            0
        }

        fn sleep(self: Rc<Self>, _duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
            Box::pin(std::future::ready(()))
        }

        fn drive(
            self: std::rc::Rc<Self>,
            body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
        ) -> crate::clock::RunOutcome {
            crate::clock::drive_local(body)
        }
    }

    #[test]
    fn virtual_clock_requires_an_authored_epoch_and_anchors_exactly() {
        let clock = CountingVirtualClock {
            now_ns: Cell::new(42),
        };
        assert_eq!(
            clock.capture_utc_anchor(None, 10),
            Err(ClockAnchorError::AuthoredEpochRequired)
        );

        let anchor = clock
            .capture_utc_anchor(Some(1_000_000_000), 0)
            .expect("an authored epoch anchors a virtual clock");
        assert_eq!(anchor.utc_ns, 1_000_000_000);
        assert_eq!(anchor.monotonic_ns, 42);
        assert_eq!(anchor.uncertainty_ns, 0);
    }

    /// The budget check precedes the virtual/real branch, so an ill-formed
    /// budget is rejected identically on every clock.
    #[test]
    fn a_negative_budget_is_rejected_before_the_clock_branch() {
        let virtual_clock = CountingVirtualClock {
            now_ns: Cell::new(0),
        };
        assert_eq!(
            virtual_clock.capture_utc_anchor(Some(0), -1),
            Err(ClockAnchorError::InvalidUncertainty(-1))
        );
        assert_eq!(
            OpaqueClock.capture_utc_anchor(None, -1),
            Err(ClockAnchorError::InvalidUncertainty(-1))
        );
        assert_eq!(
            OpaqueClock.capture_utc_anchor(None, 10),
            Err(ClockAnchorError::Unsupported)
        );
    }

    /// The timeout helpers run on a current-thread runtime with NO
    /// `enable_time` — the same time-less discipline as `drive_sim_inner` — so
    /// a regression to `tokio::time` inside them panics here instead of in a
    /// product run under the sim clock.
    #[test]
    fn timeout_races_on_the_injected_clock_without_tokio_timers() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("current_thread runtime");
        runtime.block_on(async {
            let sim = Rc::new(SimClock::new());
            let clock: Rc<dyn Clock> = sim.clone();

            // Biased poll order: a ready future wins even against a zero budget.
            assert_eq!(timeout(&clock, 0, std::future::ready(7_u8)).await, Ok(7));

            // A parked future loses once the clock crosses the deadline.
            let mut raced = std::pin::pin!(timeout(&clock, 1_000, std::future::pending::<u8>()));
            std::future::poll_fn(|cx| {
                assert!(
                    raced.as_mut().poll(cx).is_pending(),
                    "timer must park on the sim clock before the deadline"
                );
                std::task::Poll::Ready(())
            })
            .await;
            sim.advance_to(2_000);
            assert_eq!(raced.await, Err(TimeoutElapsed));

            // A shared deadline bounds sequential races like a shared
            // `tokio::time::Instant`: once crossed, a fresh race against it
            // fires without further advancement — but a ready future still
            // wins first, matching `tokio::time::timeout_at`'s poll order.
            let deadline_ns = clock.now_ns() + 5_000;
            assert_eq!(
                timeout_at(&clock, deadline_ns, std::future::ready(1_u8)).await,
                Ok(1)
            );
            sim.advance_to(deadline_ns + 1);
            assert_eq!(
                timeout_at(&clock, deadline_ns, std::future::ready(2_u8)).await,
                Ok(2)
            );
            assert_eq!(
                timeout_at(&clock, deadline_ns, std::future::pending::<u8>()).await,
                Err(TimeoutElapsed)
            );
        });
    }

    /// The virtual clock lands exactly on an absolute deadline, so a schedule
    /// expressed as absolute targets is reproducible to the nanosecond.
    #[test]
    fn virtual_sleep_until_lands_exactly_on_the_deadline() {
        let clock = Rc::new(SimClock::new());
        let body_clock: Rc<dyn Clock> = clock.clone();
        let outcome = drive_sim(clock, move |_handle| async move {
            body_clock.clone().sleep_until(1_234_567_890).await;
            assert_eq!(body_clock.now_ns(), 1_234_567_890);

            // A deadline at or before now never moves the timeline.
            body_clock.clone().sleep_until(1_234_567_890).await;
            assert_eq!(body_clock.now_ns(), 1_234_567_890);
            body_clock.clone().sleep_until(7).await;
            assert_eq!(body_clock.now_ns(), 1_234_567_890);

            // Consecutive absolute targets do not accumulate a per-wait offset.
            body_clock.clone().sleep_until(1_234_568_090).await;
            body_clock.clone().sleep_until(1_234_568_290).await;
            assert_eq!(body_clock.now_ns(), 1_234_568_290);
        });
        assert!(!outcome.deadlocked);
    }
}
