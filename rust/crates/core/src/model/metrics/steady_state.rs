// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Closed-loop steady-state configuration and outcome vocabulary.
//!
//! Detection over the accumulated concurrency curve lives in the metrics
//! engine (`aiperf_results::metrics::steady_state`).

use crate::model::metrics::accumulator::AccumulatorSummary;

/// Default steady-state occupancy fraction of the concurrency target.
pub const DEFAULT_STEADY_STATE_FRACTION: f64 = 0.8;

/// Returns whether `fraction` is a usable steady-state occupancy fraction: a
/// finite value in `(0, 1]`.
///
/// This is the single owner of the accepted interval. The config and CLI
/// authoring validators refuse an authored value outside it; the
/// runtime fallbacks below substitute [`DEFAULT_STEADY_STATE_FRACTION`] for a
/// value that bypassed validation.
pub fn is_valid_steady_state_fraction(fraction: f64) -> bool {
    fraction.is_finite() && fraction > 0.0 && fraction <= 1.0
}

/// Configuration for closed-loop steady-state windowing.
///
/// Co-located with the metrics-plane configuration ([`MetricsConfig`]) because
/// the window is computed from the same accumulated records as every other
/// summary. The concurrency *target* itself is owned by the workload/phase
/// configuration and is passed in at summary time.
///
/// [`MetricsConfig`]: crate::model::metrics::accumulator::MetricsConfig
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SteadyStateConfig {
    /// Enables steady-state detection and summarization for concurrency runs.
    pub enabled: bool,
    /// Occupancy fraction of the concurrency target that defines "steady".
    ///
    /// The detection threshold is `ceil(fraction * target_concurrency)`.
    /// Authored values outside `(0, 1]` are refused at config validation;
    /// a non-conforming value that still reaches here falls back to
    /// [`DEFAULT_STEADY_STATE_FRACTION`], the default.
    pub fraction: f64,
    /// Hybrid latency mode: latency/percentile metrics are computed over the
    /// *whole* profiling phase (every request that returned, including
    /// ramp-up and drain stragglers — no survivorship bias), while only the
    /// run-level rate metrics (request/token throughput) are computed over
    /// the detected steady-state window. Off by default, matching the plain
    /// windowed-everything behavior; enabled by `--steady-state-hybrid`.
    ///
    /// Rationale: a request's latency is a legitimate sample of system
    /// behavior regardless of when it happened to start, so discarding
    /// ramp/drain requests from percentiles is a form of survivorship bias.
    /// Throughput, by contrast, is a *rate* — a window that includes the
    /// ramp-up climb or the drain decay mechanically understates sustained
    /// capacity, since concurrency wasn't at target for that whole window.
    pub hybrid_latency: bool,
}

impl Default for SteadyStateConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            fraction: DEFAULT_STEADY_STATE_FRACTION,
            hybrid_latency: false,
        }
    }
}

impl SteadyStateConfig {
    /// Returns the occupancy fraction, falling back to
    /// [`DEFAULT_STEADY_STATE_FRACTION`] for any value outside `(0, 1]`.
    ///
    /// This is a last-resort guard, not clamping: an authored value outside the
    /// interval is refused at config validation, so the fallback
    /// only covers a value that bypassed validation.
    pub fn effective_fraction(self) -> f64 {
        if is_valid_steady_state_fraction(self.fraction) {
            self.fraction
        } else {
            DEFAULT_STEADY_STATE_FRACTION
        }
    }
}

/// The detected steady-state interval and the concurrency profile that bounds it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SteadyWindow {
    /// Inclusive lower bound in nanoseconds (first time in-flight concurrency
    /// rises to the threshold).
    pub start_ns: i64,
    /// Exclusive upper bound in nanoseconds (last time in-flight concurrency
    /// falls back below the threshold).
    pub end_ns: i64,
    /// Concurrency threshold, `ceil(fraction * target_concurrency)`.
    pub threshold: usize,
    /// Peak in-flight concurrency observed over the profiling phase.
    pub peak_concurrency: usize,
}

impl SteadyWindow {
    /// Returns the window duration in nanoseconds (never negative).
    pub fn duration_ns(self) -> i64 {
        (self.end_ns - self.start_ns).max(0)
    }
}

/// The steady-state window, its summary, and the short-window warning state.
#[derive(Debug, Clone, PartialEq)]
pub struct SteadyStateOutcome {
    /// The detected steady window.
    pub window: SteadyWindow,
    /// Summary computed over records started within the half-open window.
    pub summary: AccumulatorSummary,
    /// Profiling-phase span start in nanoseconds (earliest profiling record
    /// start).
    pub run_start_ns: i64,
    /// Profiling-phase span end in nanoseconds (latest profiling record end).
    pub run_end_ns: i64,
    /// True when the window is shorter than `max(10s, 10% of run duration)`.
    pub short_window: bool,
}

impl SteadyStateOutcome {
    /// Returns a human-readable short-window warning when one applies.
    pub fn warning(&self) -> Option<String> {
        if !self.short_window {
            return None;
        }
        let run_ns = (self.run_end_ns - self.run_start_ns).max(0);
        Some(format!(
            "steady-state window is {:.2}s of a {:.2}s run \
             (below the max(10s, 10% of run) floor); \
             steady-state summary may be unreliable — \
             increase run duration or concurrency",
            self.window.duration_ns() as f64 / 1e9,
            run_ns as f64 / 1e9,
        ))
    }
}
