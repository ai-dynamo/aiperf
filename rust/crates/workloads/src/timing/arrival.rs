// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared absolute-arrival scheduling policy for the online loops.
//!
//! Native request-rate and graph loops pace arrivals off an
//! `IntervalGenerator`: the scheduled `RequestRateWorkload`
//! (`crate::scheduling::request_rate`) and graph `IntervalGraphArrival`
//! (`crate::graph::workload`). Both compute the same quantity — *the next
//! arrival's absolute target time on the clock timeline* — and differ in exactly
//! two policy axes this module names rather than leaving implicit in each loop's
//! shape:
//!
//! - [`FirstArrival`] — whether arrival 0 is due at `start` exactly
//!   ([`FirstArrival::AtStart`], the graph policy: a trace's first turn arrives at
//!   `run_start`) or one drawn interval in ([`FirstArrival::AfterInterval`], the
//!   scheduled policy: the first request is paced like every other).
//! - [`WhenBehind`] — when the computed target is already in the past, whether to
//!   re-anchor to `now` ([`WhenBehind::Reanchor`], the re-anchoring policy: a slow tick
//!   never fires a catch-up burst) or keep the absolute target
//!   ([`WhenBehind::KeepAbsolute`], the graph policy: the schedule is honored and
//!   the loop bursts to catch up).
//!
//! The scheduled request-rate loop refines the re-anchor axis with
//! [`bounded_reanchor_target`]: small wake-up lag keeps the absolute schedule,
//! while lag outside an explicit catch-up window re-anchors to `now`.
//!
//! Draw timing is observable when a generator is shared with live ramp actuators;
//! callers must preserve whether the draw occurs at the start or tail of an
//! iteration and whether closed-loop backpressure peeks the next target.

const MAX_CATCHUP_SECONDS_ENV: &str = "AIPERF_TIMING_MAX_CATCHUP_SECONDS";
const DEFAULT_MAX_CATCHUP_SECONDS: f64 = 0.01;
const MAX_CATCHUP_SECONDS: f64 = 10.0;
const NANOS_PER_SECOND: f64 = 1_000_000_000.0;

fn parse_max_catchup_seconds(raw: Option<&str>) -> anyhow::Result<i64> {
    let Some(raw) = raw else {
        return Ok((DEFAULT_MAX_CATCHUP_SECONDS * NANOS_PER_SECOND).round() as i64);
    };
    let seconds = raw.trim().parse::<f64>().map_err(|error| {
        anyhow::anyhow!(
            "{MAX_CATCHUP_SECONDS_ENV} rejected value {raw:?}; expected a finite number in 0..=10 seconds: {error}"
        )
    })?;
    if !seconds.is_finite() || !(0.0..=MAX_CATCHUP_SECONDS).contains(&seconds) {
        anyhow::bail!(
            "{MAX_CATCHUP_SECONDS_ENV} rejected value {raw:?}; expected a finite number in 0..=10 seconds"
        );
    }
    Ok((seconds * NANOS_PER_SECOND).round() as i64)
}

/// Read the shared bounded catch-up policy for ordinary request-rate issuers.
///
/// Defaults to ten milliseconds; explicit values must be finite and in 0..=10
/// seconds. Invalid or non-Unicode environment values fail before issuance.
pub fn max_catchup_ns_from_environment() -> anyhow::Result<i64> {
    match aiperf_core::env::read_raw(MAX_CATCHUP_SECONDS_ENV) {
        Ok(raw) => parse_max_catchup_seconds(raw.as_deref()),
        Err(error) => Err(non_unicode_catchup_error(error)),
    }
}

fn non_unicode_catchup_error(error: aiperf_core::env::EnvError) -> anyhow::Error {
    anyhow::anyhow!("{error}; expected a finite number in 0..=10 seconds")
}

/// Where the first arrival (the one with no prior target) is due.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FirstArrival {
    /// Due at `start_ns` exactly — no leading interval is drawn. The graph policy.
    AtStart,
    /// Due one drawn interval after `start_ns`. The scheduled policy.
    AfterInterval,
}

/// What to do when the freshly computed target is already in the past.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WhenBehind {
    /// Re-anchor the target to `now` — fire now, draw the following interval from
    /// `now`, never a catch-up burst. The scheduled policy.
    Reanchor,
    /// Keep the absolute target — honor the schedule and let the caller burst to
    /// catch up. The graph policy.
    KeepAbsolute,
}

/// Compute the next arrival's absolute target time on the clock timeline.
///
/// `prev_target_ns` is the previously returned target, or `None` for the first
/// arrival. `draw_interval_ns` is called to draw the next inter-arrival interval —
/// exactly once, and only when an interval is needed (never for
/// [`FirstArrival::AtStart`]'s first arrival).
///
/// See the module docs for the policy axes. The result is pure in its inputs; the
/// caller stores it as the next `prev_target_ns` and performs its own wait.
pub fn next_arrival_target(
    prev_target_ns: Option<i64>,
    start_ns: i64,
    now_ns: i64,
    first: FirstArrival,
    when_behind: WhenBehind,
    draw_interval_ns: impl FnOnce() -> i64,
) -> i64 {
    let raw = match prev_target_ns {
        None => match first {
            FirstArrival::AtStart => start_ns,
            FirstArrival::AfterInterval => start_ns.saturating_add(draw_interval_ns()),
        },
        Some(prev) => prev.saturating_add(draw_interval_ns()),
    };
    match when_behind {
        WhenBehind::Reanchor => raw.max(now_ns),
        WhenBehind::KeepAbsolute => raw,
    }
}

/// Apply a bounded catch-up window to an absolute arrival target.
///
/// A target exactly at the oldest retained instant remains on the absolute
/// schedule. Only an older target re-anchors, preventing recurring small
/// oversleeps from lowering the delivered rate while bounding post-stall bursts.
pub fn bounded_reanchor_target(target_ns: i64, now_ns: i64, max_catchup_ns: i64) -> i64 {
    debug_assert!(max_catchup_ns >= 0);
    if target_ns < now_ns.saturating_sub(max_catchup_ns) {
        now_ns
    } else {
        target_ns
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn max_catchup_seconds_defaults_and_rounds_once_to_nanoseconds() {
        assert_eq!(parse_max_catchup_seconds(None).unwrap(), 10_000_000);
        assert_eq!(parse_max_catchup_seconds(Some("0")).unwrap(), 0);
        assert_eq!(
            parse_max_catchup_seconds(Some("10")).unwrap(),
            10_000_000_000
        );
        assert_eq!(parse_max_catchup_seconds(Some("0.0000000015")).unwrap(), 2);
        assert_eq!(
            parse_max_catchup_seconds(Some(" 0.01 ")).unwrap(),
            10_000_000
        );
    }

    #[test]
    fn max_catchup_seconds_rejects_invalid_values_informatively() {
        for raw in ["not-a-number", "NaN", "inf", "-0.1", "10.000001"] {
            let error = parse_max_catchup_seconds(Some(raw))
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("AIPERF_TIMING_MAX_CATCHUP_SECONDS"),
                "missing variable name for {raw:?}: {error}"
            );
            assert!(
                error.contains(raw),
                "missing rejected value for {raw:?}: {error}"
            );
            assert!(
                error.contains("0..=10"),
                "missing accepted range for {raw:?}: {error}"
            );
        }
    }

    #[test]
    fn non_unicode_catchup_error_names_the_variable_without_duplicating_the_prefix() {
        let error = aiperf_core::env::EnvError::new(
            MAX_CATCHUP_SECONDS_ENV,
            "non-Unicode value \"\\xff\\xfe\"",
        );
        let message = non_unicode_catchup_error(error).to_string();
        assert!(
            message.contains("AIPERF_TIMING_MAX_CATCHUP_SECONDS"),
            "missing variable name: {message}"
        );
        assert_eq!(
            message.matches("AIPERF_TIMING_MAX_CATCHUP_SECONDS").count(),
            1,
            "variable name should appear exactly once, not duplicated: {message}"
        );
        assert!(
            message.contains("0..=10"),
            "missing accepted range: {message}"
        );
    }

    #[test]
    fn bounded_reanchor_preserves_small_lag_and_reanchors_large_lag() {
        const NOW_NS: i64 = 20_000_000;
        const WINDOW_NS: i64 = 10_000_000;

        assert_eq!(
            bounded_reanchor_target(19_999_999, NOW_NS, WINDOW_NS),
            19_999_999
        );
        assert_eq!(
            bounded_reanchor_target(10_000_000, NOW_NS, WINDOW_NS),
            10_000_000
        );
        assert_eq!(
            bounded_reanchor_target(9_999_999, NOW_NS, WINDOW_NS),
            NOW_NS
        );
    }

    #[test]
    fn zero_catchup_window_preserves_the_no_burst_policy() {
        assert_eq!(bounded_reanchor_target(99, 100, 0), 100);
        assert_eq!(bounded_reanchor_target(100, 100, 0), 100);
    }

    #[test]
    fn bounded_reanchor_uses_saturating_threshold_arithmetic() {
        assert_eq!(
            bounded_reanchor_target(i64::MIN, i64::MIN, i64::MAX),
            i64::MIN
        );
        assert_eq!(
            bounded_reanchor_target(i64::MIN, i64::MAX, i64::MAX),
            i64::MAX
        );
    }

    // The re-anchoring policy: first arrival one interval in, and a target that has
    // fallen behind re-anchors to `now` with no catch-up burst. Uses the
    // absolute next-target arithmetic shared by paced issuers.
    #[test]
    fn after_interval_reanchor_preserves_paced_arrivals() {
        let start = 1_000;
        // A generator emitting a fixed 100ns interval.
        let draw = || 100i64;
        let t0 = next_arrival_target(
            None,
            start,
            900,
            FirstArrival::AfterInterval,
            WhenBehind::Reanchor,
            draw,
        );
        assert_eq!(t0, 1_100);
        // On schedule: next = prev + interval, still ahead of the clock.
        let t1 = next_arrival_target(
            Some(t0),
            start,
            1_150,
            FirstArrival::AfterInterval,
            WhenBehind::Reanchor,
            draw,
        );
        assert_eq!(t1, 1_200);
        // Fallen behind (now=5_000 > prev+interval): re-anchor to now, no burst.
        let t2 = next_arrival_target(
            Some(t1),
            start,
            5_000,
            FirstArrival::AfterInterval,
            WhenBehind::Reanchor,
            draw,
        );
        assert_eq!(t2, 5_000);
        // The interval following a re-anchor is drawn from the re-anchored target.
        let t3 = next_arrival_target(
            Some(t2),
            start,
            5_000,
            FirstArrival::AfterInterval,
            WhenBehind::Reanchor,
            draw,
        );
        assert_eq!(t3, 5_100);
    }

    // The graph policy: first arrival at `start` exactly (no interval drawn), and
    // an absolute schedule that never re-anchors — the caller bursts to catch up.
    // Uses the same arrival policy as `IntervalGraphArrival::wait_for_arrival`.
    #[test]
    fn at_start_keep_absolute_matches_graph_loop() {
        let start = 1_000;
        let draw = || 100i64;
        // Ordinal 0 fires at start exactly; the closure must not be consulted.
        let t0 = next_arrival_target(
            None,
            start,
            10_000,
            FirstArrival::AtStart,
            WhenBehind::KeepAbsolute,
            || panic!("first AtStart arrival must not draw an interval"),
        );
        assert_eq!(t0, 1_000);
        // Subsequent arrivals accumulate absolutely, ignoring how far behind the
        // clock is (no re-anchor).
        let t1 = next_arrival_target(
            Some(t0),
            start,
            10_000,
            FirstArrival::AtStart,
            WhenBehind::KeepAbsolute,
            draw,
        );
        assert_eq!(t1, 1_100);
        let t2 = next_arrival_target(
            Some(t1),
            start,
            10_000,
            FirstArrival::AtStart,
            WhenBehind::KeepAbsolute,
            draw,
        );
        assert_eq!(t2, 1_200);
    }

    // Saturating arithmetic guards against a pathological interval overflowing the
    // timeline rather than panicking.
    #[test]
    fn saturates_on_overflow() {
        let t = next_arrival_target(
            Some(i64::MAX - 1),
            0,
            0,
            FirstArrival::AfterInterval,
            WhenBehind::KeepAbsolute,
            || 1_000,
        );
        assert_eq!(t, i64::MAX);
    }
}
