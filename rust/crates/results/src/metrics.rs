// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! IO-free AIPerf metrics accumulation engine: the columnar `MetricsAccumulator`,
//! its column store and folds, the sweep-line curves, steady-state detection, and
//! the native metrics observer. The metric vocabulary it accumulates (catalog,
//! definitions, ingest facts, result shapes, report projection) lives in
//! `aiperf_core::model::metrics`.

pub mod accumulator;
pub mod fold;
pub mod observer;
#[cfg(test)]
mod report_tests;
pub mod steady_state;
pub mod store;
pub mod sweepline;

pub use accumulator::MetricsAccumulator;
pub use observer::{
    NativeMetricsCollection, NativeMetricsFinalizer, NativeMetricsObserver,
    native_report_observer_factory,
};
pub use steady_state::{detect_steady_window, steady_state_summary};
pub use store::{
    CategoryInterner, ColumnStore, ListMetricBackend, NumericColumn, RaggedReplay, RaggedSeries,
    SketchColumns, TagSketch,
};

pub mod worker_measurement;

/// The standard deviation implied by a streaming Welford `m2`, or `None` when
/// `m2` cannot be a truthful squared-deviation sum.
///
/// `m2` is a sum of squares, so a genuinely non-negative value can come out
/// slightly negative from floating-point roundoff. Only that case is clamped to
/// zero, and only when the negative is small enough to be rounding on the
/// magnitude the accumulator could legitimately reach. Every other invalid
/// state is reported as ABSENT: a non-finite `m2` means the accumulator
/// overflowed on legal but extreme finite samples (`f64::MAX` followed by
/// `-f64::MAX`), and a negative beyond roundoff cannot be a variance. Returning
/// `0.0` for either would be indistinguishable from a genuinely constant
/// series, which silently corrupts a measurement.
///
/// `min`/`max` are the accumulator's exact extrema over the same samples.
pub(crate) fn welford_std(m2: f64, count: usize, ddof: usize, min: f64, max: f64) -> Option<f64> {
    let denom = count.saturating_sub(ddof);
    if denom == 0 {
        // A single sample (or none) has no spread to report; a documented
        // convention, not an overflow.
        return Some(0.0);
    }
    let m2 = if m2.is_nan() {
        return None;
    } else if m2 < 0.0 {
        if min == max {
            // Every sample is identical and finite (the caller rejects
            // non-finite inputs before this helper), so the true `m2` is
            // exactly zero and any negative is pure roundoff.
            0.0
        } else {
            let tolerance = m2_roundoff_tolerance(count, min, max);
            if !tolerance.is_finite() || m2 < -tolerance {
                return None;
            }
            0.0
        }
    } else {
        m2
    };
    let std = (m2 / denom as f64).sqrt();
    std.is_finite().then_some(std)
}

/// An upper bound on how large a roundoff-only negative `m2` can be.
///
/// Popoviciu's inequality bounds the population variance by `(max - min)^2 / 4`,
/// so the true `m2` never exceeds `count * (max - min)^2 / 4`. Welford's
/// incremental and merge updates accumulate a few ULPs of error on that
/// magnitude; a negative within `ROUNDOFF_ULPS` of it is rounding, anything
/// beyond it is not.
fn m2_roundoff_tolerance(count: usize, min: f64, max: f64) -> f64 {
    /// Generous: Welford error is typically a few ULPs, and the Popoviciu bound
    /// already carries the sample-count factor.
    const ROUNDOFF_ULPS: f64 = 16.0;
    let span = max - min;
    let bound = count as f64 * span * span / 4.0;
    bound * f64::EPSILON * ROUNDOFF_ULPS
}
