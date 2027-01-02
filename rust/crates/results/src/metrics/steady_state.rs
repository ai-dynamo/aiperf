// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Closed-loop steady-state measurement window for concurrency-target runs.
//!
//! A concurrency-target run has an unavoidable ramp-up (the load generator fills
//! its in-flight slots) and a drain (the last in-flight requests complete after
//! new admission stops). Summarizing the whole run blends those transients into
//! the steady interval and biases throughput low and tail latency high.
//!
//! This module detects the steady-state window automatically from the same
//! in-flight request-concurrency step function the rest of the metrics plane
//! already builds (`MetricsAccumulator::concurrency_curve`, backed by the
//! shared sweep-line curves). The window opens the first time that curve rises
//! to a configured fraction of the target and closes the last time it falls back
//! below, so ramp-up and drain are excluded. The
//! steady summary is then computed by the ordinary [`MetricsAccumulator`]
//! machinery over a half-open `[start, end)` time range, reusing the exact same
//! record timestamps and summary computation as the whole-run summary — no
//! separate metrics engine is introduced.
//!
//! The capability is gated: it only produces an outcome when the feature is
//! enabled *and* a positive concurrency target is set. Otherwise callers see
//! `None` and behavior is unchanged.

use crate::metrics::accumulator::MetricsAccumulator;
use crate::metrics::sweepline::StepFn;
use aiperf_core::model::metrics::accumulator::AccumulatorSummary;
use aiperf_core::model::metrics::steady_state::{
    DEFAULT_STEADY_STATE_FRACTION, SteadyStateConfig, SteadyStateOutcome, SteadyWindow,
    is_valid_steady_state_fraction,
};
use aiperf_core::model::metrics::window::{ExportContext, Phase};
use aiperf_core::model::report::metric_tag::MetricTagId;

/// Run-level rate metrics ("count over `BenchmarkDuration`") that hybrid mode
/// takes from the steady-state window rather than the whole-run summary. A
/// window that includes the ramp-up climb or drain decay mechanically
/// understates these, since concurrency wasn't at target for the whole span.
///
/// Deliberately excludes per-request/per-user metrics (e.g.
/// `OutputTokenThroughputPerUser`, `E2eOutputTokenThroughput`,
/// `ImageThroughput`) even though they have "throughput" in the name — those
/// are `Record`-kind distributions of per-request values, not a single
/// window-rate derivation, so they belong with the full-population set like
/// every other percentile metric.
const STEADY_WINDOW_RATE_TAGS: &[MetricTagId] = &[
    MetricTagId::RequestThroughput,
    MetricTagId::InputTokenThroughput,
    MetricTagId::OutputTokenThroughput,
    MetricTagId::TotalTokenThroughput,
    MetricTagId::Goodput,
];

/// Builds the hybrid summary: latency/percentile metrics from the whole
/// profiling phase (every request that returned, ramp-up and drain included
/// — no survivorship bias), with only [`STEADY_WINDOW_RATE_TAGS`] overridden
/// from the steady-state-windowed summary.
fn hybrid_summary(
    accumulator: &MetricsAccumulator,
    windowed: &AccumulatorSummary,
) -> AccumulatorSummary {
    let mut merged = accumulator.export_results(&ExportContext::phase(Phase::Profiling));
    for &tag in STEADY_WINDOW_RATE_TAGS {
        if let Some(result) = windowed.result(tag) {
            merged.insert_result(result.clone());
        }
    }
    merged
}

/// Wall-clock floor for the steady window before a short-window warning fires.
const MIN_STEADY_WINDOW_NS: i64 = 10_000_000_000; // 10 seconds
/// Fraction of total run duration below which the steady window is warned short.
const MIN_STEADY_WINDOW_RUN_FRACTION: f64 = 0.10;

/// Detects the steady-state window from an in-flight concurrency step function.
///
/// `concurrency` is the shared right-continuous request-concurrency curve
/// (`value` is the in-flight count held after each event timestamp). A single
/// linear scan finds the first timestamp whose held value reaches the threshold
/// and the last timestamp at which the value drops from at-or-above the
/// threshold back below it; when the curve ends while still saturated the window
/// closes at its final event. Returns `None` when the curve is empty, the target
/// is zero, or concurrency never reaches the threshold.
pub fn detect_steady_window(
    concurrency: &StepFn,
    target_concurrency: usize,
    fraction: f64,
) -> Option<SteadyWindow> {
    if concurrency.is_empty() || target_concurrency == 0 {
        return None;
    }
    let fraction = if is_valid_steady_state_fraction(fraction) {
        fraction
    } else {
        DEFAULT_STEADY_STATE_FRACTION
    };
    // ceil(fraction * target) without float rounding surprises; at least 1.
    let threshold = ((fraction * target_concurrency as f64).ceil() as usize).max(1);
    // Curve values are integer counts stored as f64; compare with a half-unit
    // margin so residual snapping never flips a boundary.
    let threshold_level = threshold as f64 - 0.5;

    let timestamps = concurrency.timestamps_ns();
    let values = concurrency.values();

    let mut peak: f64 = 0.0;
    let mut window_start: Option<i64> = None;
    let mut window_end: Option<i64> = None;
    let mut prev_saturated = false;

    for (&timestamp, &held) in timestamps.iter().zip(values) {
        peak = peak.max(held);
        let saturated = held >= threshold_level;
        // First event whose held value reaches the threshold from below.
        if saturated && window_start.is_none() {
            window_start = Some(timestamp as i64);
        }
        // Held value fell from at-or-above the threshold back below it; keep
        // overwriting so the window closes at the *last* such descent.
        if window_start.is_some() && prev_saturated && !saturated {
            window_end = Some(timestamp as i64);
        }
        prev_saturated = saturated;
    }

    let start_ns = window_start?;
    // If concurrency never fell back below the threshold after opening (e.g. the
    // run ended while still saturated), close at the last curve event.
    let end_ns =
        window_end.unwrap_or_else(|| timestamps.last().map(|&t| t as i64).unwrap_or(start_ns));
    Some(SteadyWindow {
        start_ns,
        end_ns: end_ns.max(start_ns),
        threshold,
        peak_concurrency: peak.round() as usize,
    })
}

/// Computes the steady-state outcome for a populated accumulator.
///
/// Returns `None` when the feature is disabled, the target is not positive, the
/// accumulator holds no timestamped records, or concurrency never reaches the
/// threshold. When it returns `Some`, the [`SteadyStateOutcome::summary`] is
/// produced by the ordinary accumulator export over the detected half-open
/// window, so it carries every catalog metric (throughput, TTFT, ITL/TPOT, …)
/// with steady-state attribution.
pub fn steady_state_summary(
    accumulator: &MetricsAccumulator,
    config: &SteadyStateConfig,
    target_concurrency: usize,
) -> Option<SteadyStateOutcome> {
    if !config.enabled || target_concurrency == 0 {
        return None;
    }

    // Steady-state windowing is a profiling-phase concept: warmup traffic ramps
    // admission separately and must not perturb the concurrency profile.
    let profiling = accumulator
        .column_store()
        .mask_for(&ExportContext::phase(Phase::Profiling));
    // Reuse the shared in-flight concurrency curve rather than re-deriving it
    // from raw start/end timestamps. The curve skips absent (NaN) rows, so its
    // first/last event bound the profiling-phase span.
    let concurrency = accumulator.concurrency_curve(&profiling);
    if concurrency.is_empty() {
        return None;
    }

    let window = detect_steady_window(
        &concurrency,
        target_concurrency,
        config.effective_fraction(),
    )?;

    let timestamps = concurrency.timestamps_ns();
    let run_start_ns = timestamps.first().map(|&t| t as i64).unwrap_or(0);
    let run_end_ns = timestamps.last().map(|&t| t as i64).unwrap_or(0);

    // Reuse the shared summary path over the detected half-open time range.
    let windowed =
        accumulator.export_results(&ExportContext::time_range(window.start_ns, window.end_ns));

    let summary = if config.hybrid_latency {
        hybrid_summary(accumulator, &windowed)
    } else {
        windowed
    };

    let run_duration_ns = (run_end_ns - run_start_ns).max(0);
    let floor_ns =
        MIN_STEADY_WINDOW_NS.max((run_duration_ns as f64 * MIN_STEADY_WINDOW_RUN_FRACTION) as i64);
    let short_window = window.duration_ns() < floor_ns;

    let outcome = SteadyStateOutcome {
        window,
        summary,
        run_start_ns,
        run_end_ns,
        short_window,
    };
    if outcome.short_window {
        // Structured fields avoid allocating a message string on the warn path.
        tracing::warn!(
            target: "aiperf::metrics::steady_state",
            window_s = outcome.window.duration_ns() as f64 / 1e9,
            run_s = (run_end_ns - run_start_ns).max(0) as f64 / 1e9,
            threshold_concurrency = outcome.window.threshold,
            "steady-state window is below the max(10s, 10% of run) floor; \
             steady-state summary may be unreliable"
        );
    }
    Some(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::sweepline::concurrency_sweep_line;

    /// Builds the shared in-flight concurrency step function from `[start, end)`
    /// intervals, exactly as the accumulator does for real records.
    fn curve(intervals: &[(i64, i64)]) -> StepFn {
        let starts: Vec<f64> = intervals.iter().map(|&(s, _)| s as f64).collect();
        let ends: Vec<f64> = intervals.iter().map(|&(_, e)| e as f64).collect();
        concurrency_sweep_line(&starts, &ends)
    }

    #[test]
    fn accepted_fraction_interval_is_half_open_at_zero_and_closed_at_one() {
        // The interval owner shared by the authoring validators and the runtime
        // fallbacks: 0.0 and every non-finite value are out, 1.0 is in.
        for fraction in [
            0.0,
            -0.5,
            1.5,
            1.0000001,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            assert!(
                !is_valid_steady_state_fraction(fraction),
                "{fraction} must be outside (0, 1]"
            );
        }
        for fraction in [f64::MIN_POSITIVE, 0.1, 0.8, 1.0] {
            assert!(
                is_valid_steady_state_fraction(fraction),
                "{fraction} must be inside (0, 1]"
            );
        }
    }

    #[test]
    fn threshold_is_ceil_of_fraction_times_target() {
        // Ten fully-overlapping requests saturate any threshold <= 10.
        let intervals: Vec<(i64, i64)> = (0..10).map(|k| (k, 1000)).collect();
        let curve = curve(&intervals);
        // target 10, fraction 0.8 -> ceil(8.0) = 8
        assert_eq!(detect_steady_window(&curve, 10, 0.8).unwrap().threshold, 8);
        // target 10, fraction 0.75 -> ceil(7.5) = 8
        assert_eq!(detect_steady_window(&curve, 10, 0.75).unwrap().threshold, 8);
    }

    #[test]
    fn window_opens_at_threshold_entry_and_closes_at_last_drop_below() {
        // Concurrency profile with target 4, threshold ceil(0.8*4)=4.
        // Ramp: starts at 0,1,2,3 (reaches 4 in-flight at t=3).
        // Steady: all four overlap until staggered drain.
        // Drain: ends at 20,21,22,23. Concurrency drops below 4 at the first
        // end (t=20) but a fresh start at t=19 re-saturates so the *last*
        // descent below the threshold governs.
        let intervals = vec![
            (0, 20),  // A
            (1, 21),  // B
            (2, 22),  // C
            (3, 30),  // D  (reaches 4 in-flight at its start at t=3)
            (19, 31), // E  (re-saturates after A leaves)
            (40, 45), // late straggler, below threshold, must be excluded
        ];
        let window = detect_steady_window(&curve(&intervals), 4, 0.8).unwrap();
        assert_eq!(window.threshold, 4);
        assert_eq!(
            window.start_ns, 3,
            "window must open where in-flight first reaches the threshold"
        );
        // E's start at 19 lifts in-flight to 5, so A ending at 20 only drops it
        // to 4 (still saturated). The last descent from 4 to 3 is B ending at
        // 21; C(22) and the late straggler are past the window.
        assert_eq!(
            window.end_ns, 21,
            "window must close at the last drop below the threshold"
        );
        assert_eq!(window.peak_concurrency, 5);
    }

    #[test]
    fn returns_none_when_threshold_never_reached() {
        // Only ever two concurrent, target 10 -> threshold 8, never met.
        let intervals = vec![(0, 5), (1, 6), (10, 15), (11, 16)];
        assert!(detect_steady_window(&curve(&intervals), 10, 0.8).is_none());
    }

    #[test]
    fn gated_off_returns_none() {
        assert!(detect_steady_window(&StepFn::empty(), 10, 0.8).is_none());
        assert!(detect_steady_window(&curve(&[(0, 1)]), 0, 0.8).is_none());
    }

    #[test]
    fn simultaneous_handoff_does_not_dip_below_threshold() {
        // target 2, threshold 2. A ends exactly when C starts; the shared curve
        // coalesces coincident events to the net level, so concurrency holds at
        // 2 across the handoff.
        let intervals = vec![
            (0, 10),  // A
            (1, 20),  // B
            (10, 30), // C starts exactly as A ends
        ];
        let window = detect_steady_window(&curve(&intervals), 2, 1.0).unwrap();
        assert_eq!(window.threshold, 2);
        assert_eq!(window.start_ns, 1);
        // The handoff at t=10 holds at 2. The last descent from 2 to 1 is B
        // ending at 20; C then runs alone below threshold.
        assert_eq!(window.end_ns, 20);
    }
}
