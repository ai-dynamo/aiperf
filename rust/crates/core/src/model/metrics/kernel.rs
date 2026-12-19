// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Distribution kernels.
//!
//! The report kernel intentionally uses manual linear interpolation over the fixed
//! genai-perf percentile band. Error-adjusted distributions use nearest-rank so a
//! finite-to-`+inf` boundary never computes `inf - inf`.
//!
//! [`linear_distribution`] keeps organically-occurring `+inf`/`-inf` record values
//! in the working set (matching Python's `~np.isnan(col)` inclusion, which never
//! scrubs infinities) so `count`, sort order, and percentile rank are computed
//! against the true dataset rather than a silently-shrunk one. Any statistic that
//! itself evaluates to a non-finite float (avg, min, max, sum, or an individual
//! percentile landing on/interpolating across an infinite endpoint) still reports
//! [`MetricValue::Absent`] at the boundary, since [`MetricValue::PosInf`] is
//! reserved for the error-adjusted `adj_*` family. Standard deviation reports
//! `None` whenever an infinite value is present, avoiding an `inf - inf` term in
//! the variance sum.

use crate::model::metrics::MetricValue;
use rayon::prelude::ParallelSliceMut;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Percentile band used by AIPerf reports.
pub const PERCENTILES: [u32; 9] = [1, 5, 10, 25, 50, 75, 90, 95, 99];

// Trace replay commonly repeats one batch latency millions of times. Beyond
// this bound, probing cardinality costs less than one comparison-sort level.
const LOW_CARDINALITY_LIMIT: usize = 256;
const PARALLEL_SORT_MIN_VALUES: usize = 1_048_576;

fn sort_distribution_values(values: &mut [f64]) {
    // Reuse the caller's Rayon pool only for large materialized populations.
    // total_cmp-equal values have identical bits, so parallel partitioning
    // preserves the exact sorted sequence consumed by the scalar reductions.
    if values.len() >= PARALLEL_SORT_MIN_VALUES {
        values.par_sort_unstable_by(f64::total_cmp);
    } else {
        values.sort_unstable_by(f64::total_cmp);
    }
}

/// Summary statistics for a metric distribution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DistributionStats {
    /// Stable metric tag used by reports.
    pub tag: String,
    /// Arithmetic average.
    pub avg: MetricValue,
    /// Minimum value.
    pub min: MetricValue,
    /// Maximum value.
    pub max: MetricValue,
    /// Standard deviation; absent for error-adjusted `+inf` bands.
    pub std: Option<f64>,
    /// Sum of present values.
    pub sum: MetricValue,
    /// Number of present values.
    pub count: usize,
    /// Percentiles keyed by integer percentile.
    pub percentiles: BTreeMap<u32, MetricValue>,
}

/// Summary statistics for a concurrency/time sweep curve.
///
/// A sweep curve carries percentile-point aggregates and extrema but is
/// not a per-record distribution: it has no count or sum.  Giving it a
/// dedicated `MetricResultData` variant stops it from serializing
/// `"count": 0` and `"sum": null` in the report.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SweepStats {
    /// Arithmetic average of all curve points.
    pub avg: MetricValue,
    /// Minimum curve value.
    pub min: MetricValue,
    /// Maximum curve value.
    pub max: MetricValue,
    /// Standard deviation; absent when the curve has one point or all equal.
    pub std: Option<f64>,
    /// Selected percentile-point values.
    pub percentiles: BTreeMap<u32, MetricValue>,
}

/// Block-accumulator ratio statistics: the oracle's
/// `theoretical_prefix_cache_hit` shape — `count` carries the total blocks,
/// `sum` the hit blocks (both integers), and `avg`/`current` the hit
/// percentage. A dedicated `MetricResultData` variant keeps the integer
/// counts exact and the percentiles absent instead of faking a distribution.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RatioStats {
    /// Total blocks (denominator).
    pub count: u64,
    /// Hit blocks (numerator).
    pub sum: u64,
    /// Hit percentage.
    pub avg: MetricValue,
    /// The same cumulative percentage; the realtime-display value.
    pub current: MetricValue,
}

impl DistributionStats {
    /// Builds an empty distribution for a tag.
    pub fn empty(tag: impl Into<String>) -> Self {
        Self {
            tag: tag.into(),
            avg: MetricValue::Absent,
            min: MetricValue::Absent,
            max: MetricValue::Absent,
            std: None,
            sum: MetricValue::Absent,
            count: 0,
            percentiles: BTreeMap::new(),
        }
    }
}

/// Computes report statistics using manual linear interpolation.
pub fn linear_distribution(
    tag: impl Into<String>,
    mut values: Vec<f64>,
    running_sum: f64,
    ddof: usize,
) -> Option<DistributionStats> {
    // Only NaN denotes absence; organically infinite record values (e.g. a
    // divide-by-near-zero derived metric) stay in the working set so count,
    // sort order, and percentile rank reflect the true dataset. Matches
    // Python's `~np.isnan(col)` inclusion, which never scrubs infinities.
    values.retain(|value| !value.is_nan());
    if values.is_empty() {
        return None;
    }
    let tag = tag.into();
    if let Some(runs) = low_cardinality_runs(&values) {
        return Some(linear_distribution_from_runs(
            tag,
            &runs,
            values.len(),
            running_sum,
            ddof,
        ));
    }
    sort_distribution_values(&mut values);
    let count = values.len();
    // `total_cmp` places every `-inf` first and every `+inf` last, so any
    // infinite entry surfaces at a sorted endpoint.
    let has_infinite = values[0].is_infinite() || values[count - 1].is_infinite();
    let running_sum = if running_sum.is_finite() {
        running_sum
    } else {
        values.iter().sum()
    };
    let avg = running_sum / count as f64;
    let mut percentiles = BTreeMap::new();
    for percentile in PERCENTILES {
        let virtual_idx = percentile as f64 / 100.0 * (count - 1) as f64;
        let lo = virtual_idx.floor() as usize;
        let hi = (lo + 1).min(count - 1);
        let frac = virtual_idx - lo as f64;
        let value = values[lo] + frac * (values[hi] - values[lo]);
        percentiles.insert(percentile, MetricValue::from_f64(value, false));
    }
    let denom = count.saturating_sub(ddof);
    let std = if has_infinite {
        // `inf - inf` in the variance sum would corrupt the estimate with
        // NaN; report absent instead, matching `nearest_distribution`.
        None
    } else if denom == 0 {
        Some(0.0)
    } else {
        let std_mean = numpy_pairwise_sum(0, count, &mut |index| values[index]) / count as f64;
        let variance = numpy_pairwise_sum(0, count, &mut |index| {
            let diff = values[index] - std_mean;
            diff * diff
        }) / denom as f64;
        Some(variance.sqrt())
    };
    Some(DistributionStats {
        tag,
        avg: MetricValue::from_f64(avg, false),
        min: MetricValue::from_f64(values[0], false),
        max: MetricValue::from_f64(values[count - 1], false),
        std,
        sum: MetricValue::from_f64(running_sum, false),
        count,
        percentiles,
    })
}

/// Computes report statistics from a sorted, non-NaN value sequence without
/// materializing that sequence. The factory is called once for percentile and
/// reduction passes; each iterator must yield exactly `count` values in
/// `f64::total_cmp` order. This is the streaming equivalent of
/// [`linear_distribution`] after its NaN filtering and sort.
pub fn linear_distribution_from_sorted_iter<'a, E>(
    tag: impl Into<String>,
    count: usize,
    running_sum: f64,
    ddof: usize,
    mut sorted_values: impl FnMut() -> Box<dyn Iterator<Item = Result<f64, E>> + 'a>,
) -> Result<Option<DistributionStats>, E> {
    if count == 0 {
        return Ok(None);
    }
    let tag = tag.into();
    let targets = PERCENTILES
        .into_iter()
        .map(|percentile| {
            let virtual_idx = percentile as f64 / 100.0 * (count - 1) as f64;
            let lo = virtual_idx.floor() as usize;
            let hi = (lo + 1).min(count - 1);
            (percentile, lo, hi, virtual_idx - lo as f64)
        })
        .collect::<Vec<_>>();
    let mut percentile_values = targets
        .iter()
        .map(|(percentile, _, _, frac)| (*percentile, (None, None, *frac)))
        .collect::<BTreeMap<_, (Option<f64>, Option<f64>, f64)>>();
    let mut first = None;
    let mut last = 0.0;
    let mut sorted_sum = 0.0;
    let mut seen = 0_usize;
    for value in sorted_values() {
        let value = value?;
        first.get_or_insert(value);
        last = value;
        sorted_sum += value;
        for (percentile, lo, hi, _) in &targets {
            // Every target is installed above.
            let Some(values) = percentile_values.get_mut(percentile) else {
                continue;
            };
            if seen == *lo {
                values.0 = Some(value);
            }
            if seen == *hi {
                values.1 = Some(value);
            }
        }
        seen += 1;
    }
    let Some(first) = first.filter(|_| seen == count) else {
        return Ok(None);
    };
    let has_infinite = first.is_infinite() || last.is_infinite();
    let running_sum = if running_sum.is_finite() {
        running_sum
    } else {
        sorted_sum
    };
    let avg = running_sum / count as f64;
    let percentiles = percentile_values
        .into_iter()
        .map(|(percentile, (lo, hi, frac))| {
            let value = lo? + frac * (hi? - lo?);
            Some((percentile, MetricValue::from_f64(value, false)))
        })
        .collect::<Option<BTreeMap<_, _>>>();
    let Some(percentiles) = percentiles else {
        return Ok(None);
    };
    let denom = count.saturating_sub(ddof);
    let std = if has_infinite {
        None
    } else if denom == 0 {
        Some(0.0)
    } else {
        let mut read_error = None;
        let std_mean = {
            let mut values = sorted_values();
            let mut next_index = 0_usize;
            let mut value_at = |index: usize| {
                debug_assert_eq!(index, next_index, "the reduction reads in sorted order");
                next_index += 1;
                match values.next() {
                    Some(Ok(value)) => value,
                    Some(Err(error)) => {
                        read_error = Some(error);
                        0.0
                    }
                    None => 0.0,
                }
            };
            numpy_pairwise_sum(0, count, &mut value_at) / count as f64
        };
        let variance = {
            let mut values = sorted_values();
            let mut next_index = 0_usize;
            let mut value_at = |index: usize| {
                debug_assert_eq!(index, next_index, "the reduction reads in sorted order");
                next_index += 1;
                match values.next() {
                    Some(Ok(value)) => value,
                    Some(Err(error)) => {
                        read_error = Some(error);
                        0.0
                    }
                    None => 0.0,
                }
            };
            numpy_pairwise_sum(0, count, &mut |index| {
                let diff = value_at(index) - std_mean;
                diff * diff
            }) / denom as f64
        };
        if let Some(error) = read_error {
            return Err(error);
        }
        Some(variance.sqrt())
    };
    Ok(Some(DistributionStats {
        tag,
        avg: MetricValue::from_f64(avg, false),
        min: MetricValue::from_f64(first, false),
        max: MetricValue::from_f64(last, false),
        std,
        sum: MetricValue::from_f64(running_sum, false),
        count,
        percentiles,
    }))
}

fn low_cardinality_runs(values: &[f64]) -> Option<Vec<(f64, usize)>> {
    let first = values[0];
    if values[1..]
        .iter()
        .all(|value| value.to_bits() == first.to_bits())
    {
        return Some(vec![(first, values.len())]);
    }

    let mut counts = FxHashMap::with_capacity_and_hasher(LOW_CARDINALITY_LIMIT, Default::default());
    for &value in values {
        let bits = value.to_bits();
        if let Some(count) = counts.get_mut(&bits) {
            *count += 1;
            continue;
        }
        if counts.len() == LOW_CARDINALITY_LIMIT {
            return None;
        }
        counts.insert(bits, 1);
    }
    let mut runs = counts
        .into_iter()
        .map(|(bits, count)| (f64::from_bits(bits), count))
        .collect::<Vec<_>>();
    runs.sort_unstable_by(|left, right| left.0.total_cmp(&right.0));
    Some(runs)
}

// NumPy's float64 reduction on a contiguous sorted array uses eight lanes for
// blocks up to 128 values, then recursively splits on an eight-value boundary.
// The reported avg still uses the ingestion-order running sum; np.std computes
// a separate mean and variance with this reduction order.
fn numpy_pairwise_sum(
    value_start: usize,
    count: usize,
    value_at: &mut impl FnMut(usize) -> f64,
) -> f64 {
    if count < 8 {
        let mut sum = -0.0;
        for index in value_start..value_start + count {
            sum += value_at(index);
        }
        return sum;
    }
    if count > 128 {
        let left_count = (count / 2) & !7;
        return numpy_pairwise_sum(value_start, left_count, value_at)
            + numpy_pairwise_sum(value_start + left_count, count - left_count, value_at);
    }

    let mut lanes: [f64; 8] = std::array::from_fn(|index| value_at(value_start + index));
    let mut index = 8;
    while index < count - count % 8 {
        for (lane, sum) in lanes.iter_mut().enumerate() {
            *sum += value_at(value_start + index + lane);
        }
        index += 8;
    }
    let mut sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
        + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    while index < count {
        sum += value_at(value_start + index);
        index += 1;
    }
    sum
}

fn numpy_pairwise_sum_runs(runs: &[(f64, usize)], count: usize, term: impl Fn(f64) -> f64) -> f64 {
    // The pairwise walk visits ranks in order, so each run advances once.
    let mut run_index = 0;
    let mut run_end = runs[0].1;
    numpy_pairwise_sum(0, count, &mut |rank| {
        while rank >= run_end {
            run_index += 1;
            run_end += runs[run_index].1;
        }
        term(runs[run_index].0)
    })
}

fn linear_distribution_from_runs(
    tag: String,
    runs: &[(f64, usize)],
    count: usize,
    running_sum: f64,
    ddof: usize,
) -> DistributionStats {
    // Runs are sorted by `total_cmp` (see `low_cardinality_runs`), so an
    // infinite entry, if present, is at one of the two ends.
    let has_infinite = runs[0].0.is_infinite() || runs[runs.len() - 1].0.is_infinite();
    let running_sum = if running_sum.is_finite() {
        running_sum
    } else {
        let mut sum = 0.0;
        for &(value, repetitions) in runs {
            for _ in 0..repetitions {
                sum += value;
            }
        }
        sum
    };
    let avg = running_sum / count as f64;
    let mut percentiles = BTreeMap::new();
    for percentile in PERCENTILES {
        let virtual_idx = percentile as f64 / 100.0 * (count - 1) as f64;
        let lo = virtual_idx.floor() as usize;
        let hi = (lo + 1).min(count - 1);
        let frac = virtual_idx - lo as f64;
        let lo_value = run_value_at(runs, lo);
        let hi_value = run_value_at(runs, hi);
        let value = lo_value + frac * (hi_value - lo_value);
        percentiles.insert(percentile, MetricValue::from_f64(value, false));
    }
    let denom = count.saturating_sub(ddof);
    let std = if has_infinite {
        None
    } else if denom == 0 {
        Some(0.0)
    } else {
        let std_mean = numpy_pairwise_sum_runs(runs, count, |value| value) / count as f64;
        let variance = numpy_pairwise_sum_runs(runs, count, |value| {
            let diff = value - std_mean;
            diff * diff
        }) / denom as f64;
        Some(variance.sqrt())
    };
    DistributionStats {
        tag,
        avg: MetricValue::from_f64(avg, false),
        min: MetricValue::from_f64(runs[0].0, false),
        max: MetricValue::from_f64(runs[runs.len() - 1].0, false),
        std,
        sum: MetricValue::from_f64(running_sum, false),
        count,
        percentiles,
    }
}

fn run_value_at(runs: &[(f64, usize)], rank: usize) -> f64 {
    let mut seen = 0;
    for &(value, repetitions) in runs {
        seen += repetitions;
        if rank < seen {
            return value;
        }
    }
    runs[runs.len() - 1].0
}

/// Computes nearest-rank statistics, preserving positive infinity when requested.
pub fn nearest_distribution(
    tag: impl Into<String>,
    mut values: Vec<f64>,
    running_sum: f64,
    allow_pos_inf: bool,
) -> Option<DistributionStats> {
    values.retain(|value| {
        value.is_finite() || (allow_pos_inf && value.is_infinite() && value.is_sign_positive())
    });
    if values.is_empty() {
        return None;
    }
    values.sort_unstable_by(f64::total_cmp);
    let count = values.len();
    let finite: Vec<f64> = values
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .collect();
    let avg = if allow_pos_inf && values.iter().any(|value| value.is_infinite()) {
        f64::INFINITY
    } else {
        running_sum / count as f64
    };
    let mut percentiles = BTreeMap::new();
    for percentile in PERCENTILES {
        let idx = ((count - 1) as f64 * percentile as f64 / 100.0).round_ties_even() as usize;
        percentiles.insert(
            percentile,
            MetricValue::from_f64(values[idx.min(count - 1)], allow_pos_inf),
        );
    }
    let std = if allow_pos_inf && values.iter().any(|value| value.is_infinite()) {
        None
    } else {
        let avg_for_std = avg;
        let variance = finite
            .iter()
            .map(|value| {
                let diff = *value - avg_for_std;
                diff * diff
            })
            .sum::<f64>()
            / finite.len() as f64;
        Some(variance.sqrt())
    };
    Some(DistributionStats {
        tag: tag.into(),
        avg: MetricValue::from_f64(avg, allow_pos_inf),
        min: MetricValue::from_f64(values[0], allow_pos_inf),
        max: MetricValue::from_f64(values[count - 1], allow_pos_inf),
        std,
        sum: MetricValue::from_f64(
            if allow_pos_inf && values.iter().any(|value| value.is_infinite()) {
                f64::INFINITY
            } else {
                running_sum
            },
            allow_pos_inf,
        ),
        count,
        percentiles,
    })
}

#[cfg(test)]
mod tests {
    use super::{linear_distribution, linear_distribution_from_sorted_iter, nearest_distribution};
    use crate::model::metrics::MetricValue;

    #[test]
    fn sorted_iter_distribution_matches_materialized_statistics() {
        let mut values = (0..1_003)
            .map(|index| ((index as u64 * 65_537) % 1_000_003) as f64 / 17.0)
            .collect::<Vec<_>>();
        values.extend([-0.0, 0.0]);
        let running_sum = values.iter().sum();
        let expected = linear_distribution("latency", values.clone(), running_sum, 1).unwrap();
        values.sort_unstable_by(f64::total_cmp);
        let actual = linear_distribution_from_sorted_iter::<'_, std::convert::Infallible>(
            "latency",
            values.len(),
            running_sum,
            1,
            || Box::new(values.iter().copied().map(Ok)),
        )
        .unwrap()
        .unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn large_distribution_sort_matches_serial_bits_at_thresholds() {
        let threshold = super::PARALLEL_SORT_MIN_VALUES;
        for width in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(width)
                .build()
                .unwrap();
            for length in [threshold - 1, threshold, threshold + 17] {
                let mut actual = (0..length)
                    .map(|index| ((index as u64 * 65_537) % 1_000_003) as f64)
                    .collect::<Vec<_>>();
                actual[..6].copy_from_slice(&[
                    -0.0,
                    0.0,
                    f64::NEG_INFINITY,
                    f64::INFINITY,
                    f64::from_bits(0x7ff8_0000_0000_0001),
                    f64::from_bits(0xfff8_0000_0000_0001),
                ]);
                let mut expected = actual.clone();
                expected.sort_unstable_by(f64::total_cmp);
                pool.install(|| super::sort_distribution_values(&mut actual));
                assert!(
                    actual
                        .iter()
                        .zip(&expected)
                        .all(|(left, right)| left.to_bits() == right.to_bits()),
                    "length={length}, pool_width={width}"
                );
            }
        }
    }

    #[test]
    fn large_distribution_statistics_are_pool_width_independent() {
        let values = (0..super::PARALLEL_SORT_MIN_VALUES + 17)
            .map(|index| ((index as u64 * 65_537) % 1_000_003) as f64 / 17.0)
            .collect::<Vec<_>>();
        let sum = values.iter().sum();
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| linear_distribution("large", values.clone(), sum, 1))
            .unwrap();
        let four = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| linear_distribution("large", values, sum, 1))
            .unwrap();
        assert_eq!(
            serde_json::to_vec(&one).unwrap(),
            serde_json::to_vec(&four).unwrap()
        );
    }

    #[test]
    fn linear_kernel_uses_manual_percentile_band_and_population_std() {
        let stats = linear_distribution("latency", vec![1.0, 2.0, 3.0, 4.0], 10.0, 0).unwrap();
        assert_eq!(stats.count, 4);
        assert_eq!(stats.avg, MetricValue::Finite(2.5));
        assert_eq!(
            stats.percentiles.get(&50).copied(),
            Some(MetricValue::Finite(2.5))
        );
        assert!((stats.std.unwrap() - 1.118033988749895).abs() < 1e-12);
    }

    #[test]
    fn low_cardinality_std_uses_its_own_numpy_mean() {
        // NumPy 2.5.2 oracle: metric_result_from_array with the per-record
        // `running = running + value` sum (not Python's compensated sum()).
        let values = (0..1_000)
            .map(|index| 1e16 + (index % 8) as f64)
            .collect::<Vec<_>>();
        let stats = linear_distribution("latency", values, 1e19, 0).unwrap();
        let raw = serde_json::to_value(&stats).unwrap();

        assert_eq!(raw["avg"], serde_json::json!(1e16));
        assert_eq!(raw["sum"], serde_json::json!(1e19));
        assert_eq!(raw["std"], serde_json::json!(3.0));
        assert_eq!(raw["count"], serde_json::json!(1_000));
    }

    #[test]
    fn full_vector_std_uses_its_own_numpy_mean_with_ddof() {
        // More than 256 unique values force the full sorted-vector path.
        let values = (0..1_000)
            .map(|index| 1e14 + index as f64)
            .collect::<Vec<_>>();
        let stats = linear_distribution("latency", values, 1.0000000000049904e17, 1).unwrap();
        let raw = serde_json::to_value(&stats).unwrap();

        assert_eq!(raw["avg"], serde_json::json!(100000000000499.05));
        assert_eq!(raw["sum"], serde_json::json!(1.0000000000049904e17));
        assert_eq!(raw["std"], serde_json::json!(288.81943651882517));
        assert_eq!(raw["count"], serde_json::json!(1_000));
    }

    #[test]
    fn low_cardinality_kernel_replays_sorted_repetitions_exactly() {
        let values = vec![3.0, 1.0, 2.0, 1.0, 3.0, 1.0];
        let stats = linear_distribution("repeated", values.clone(), 11.0, 0).unwrap();
        let average = 11.0 / 6.0;
        let sorted = [1.0, 1.0, 1.0, 2.0, 3.0, 3.0];
        let expected_std = (sorted
            .iter()
            .map(|value| {
                let difference = *value - average;
                difference * difference
            })
            .sum::<f64>()
            / 6.0)
            .sqrt();

        assert_eq!(stats.std.unwrap().to_bits(), expected_std.to_bits());
        assert_eq!(stats.percentiles.get(&50), Some(&MetricValue::Finite(1.5)));

        let recomputed = linear_distribution("repeated", values, f64::NAN, 0).unwrap();
        assert_eq!(recomputed.sum, MetricValue::Finite(sorted.iter().sum()));
    }

    #[test]
    fn linear_kernel_keeps_infinite_records_in_count_and_percentile_rank() {
        // An organically infinite record value (e.g. a divide-by-near-zero
        // derived metric) must still count as a present record: Python's
        // `~np.isnan(col)` filter never scrubs it. Dropping it undercounts and
        // shifts every percentile rank.
        let values = vec![1.0, 2.0, 3.0, f64::INFINITY];
        let stats = linear_distribution("latency", values, f64::NAN, 0).unwrap();
        assert_eq!(stats.count, 4);
        // avg/sum/max are honestly Absent (PosInf is reserved for `adj_*`),
        // never a wrong finite number silently computed from a shrunk set.
        assert_eq!(stats.avg, MetricValue::Absent);
        assert_eq!(stats.sum, MetricValue::Absent);
        assert_eq!(stats.max, MetricValue::Absent);
        assert_eq!(stats.min, MetricValue::Finite(1.0));
        // p50 interpolates strictly within the finite region (rank 1.5 of 4
        // sorted values [1,2,3,inf]) and must stay a normal finite value.
        assert_eq!(
            stats.percentiles.get(&50).copied(),
            Some(MetricValue::Finite(2.5))
        );
        // std would require `inf - inf`; report absent rather than NaN.
        assert_eq!(stats.std, None);
    }

    #[test]
    fn linear_kernel_low_cardinality_path_keeps_infinite_records() {
        // Same contract through the run-length-encoded low-cardinality fast
        // path used for highly repetitive trace-replay data.
        let values = vec![f64::INFINITY, 5.0, 5.0, 5.0, f64::INFINITY];
        let stats = linear_distribution("repeated", values, f64::NAN, 0).unwrap();
        assert_eq!(stats.count, 5);
        assert_eq!(stats.min, MetricValue::Finite(5.0));
        assert_eq!(stats.max, MetricValue::Absent);
        assert_eq!(stats.std, None);
    }

    #[test]
    fn nearest_kernel_keeps_positive_infinity_for_adjusted_band() {
        let stats =
            nearest_distribution("adj_latency", vec![10.0, 20.0, f64::INFINITY], 30.0, true)
                .unwrap();
        assert_eq!(stats.std, None);
        assert_eq!(stats.max, MetricValue::PosInf);
        assert_eq!(
            stats.percentiles.get(&99).copied(),
            Some(MetricValue::PosInf)
        );
    }

    #[test]
    fn reported_avg_and_numpy_sum_stay_within_relative_tolerance_on_realistic_data() {
        // Millisecond-scale latencies with the kind of spread real records
        // have -- not an adversarial catastrophic-cancellation construction.
        // Deterministic LCG avoids pulling in a `rand` dev-dependency.
        let mut state: u64 = 0x2545F4914F6CDD1D;
        let mut values = Vec::with_capacity(200_000);
        for _ in 0..200_000 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let unit = (state >> 11) as f64 / (1u64 << 53) as f64;
            values.push(1.0 + unit * 5_000.0);
        }

        let sequential: f64 = values.iter().sum();
        let pairwise = super::numpy_pairwise_sum(0, values.len(), &mut |index| values[index]);

        let relative_diff = (sequential - pairwise).abs() / pairwise.abs();
        assert!(
            relative_diff < 1e-9,
            "sequential sum {sequential} diverged from pairwise sum {pairwise} \
             by relative {relative_diff:e}, exceeding the 1e-9 parity tolerance"
        );

        // Feeding either sum through the kernel as the pre-computed
        // `running_sum` should not observably change `avg`/`sum` at the
        // f64-display precision reports round to.
        let count = values.len();
        let stats_sequential =
            linear_distribution("latency", values.clone(), sequential, 0).unwrap();
        let stats_pairwise = linear_distribution("latency", values, pairwise, 0).unwrap();
        let avg_sequential = stats_sequential.avg.as_f64().unwrap();
        let avg_pairwise = stats_pairwise.avg.as_f64().unwrap();
        assert!(
            (avg_sequential - avg_pairwise).abs() / avg_pairwise.abs() < 1e-9,
            "avg diverged beyond tolerance: {avg_sequential} vs {avg_pairwise} (n={count})"
        );
    }
}
