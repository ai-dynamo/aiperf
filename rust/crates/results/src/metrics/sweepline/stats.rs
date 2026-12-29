// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Duration-weighted statistics over sweep-line step functions.
//!
//! Covers clipping, active masks, and duration-CDF percentiles.

use super::{StepFn, lower_bound, upper_bound};

/// Time-weighted statistics for one step function.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SweepLineStats {
    /// Duration-weighted average.
    pub avg: f64,
    /// Minimum step value in the window.
    pub min: f64,
    /// Maximum step value in the window.
    pub max: f64,
    /// Duration-weighted median.
    pub p50: f64,
    /// Duration-weighted p90.
    pub p90: f64,
    /// Duration-weighted p95.
    pub p95: f64,
    /// Duration-weighted p99.
    pub p99: f64,
    /// Duration-weighted population standard deviation.
    pub std: f64,
}

impl SweepLineStats {
    /// All-zero result returned for an empty curve or invalid window.
    pub const ZERO: Self = Self {
        avg: 0.0,
        min: 0.0,
        max: 0.0,
        p50: 0.0,
        p90: 0.0,
        p95: 0.0,
        p99: 0.0,
        std: 0.0,
    };
}

/// One clipped constant-value segment of a step function.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClippedSegment {
    /// Positive segment duration in nanoseconds.
    pub duration_ns: f64,
    /// Value held over the segment.
    pub value: f64,
}

/// Clips a step function to `[window_start_ns, window_end_ns]`.
///
/// The predecessor value is carried across the left boundary and zero is used
/// before the first event.
pub fn build_clipped_segments(
    curve: &StepFn,
    window_start_ns: f64,
    window_end_ns: f64,
) -> Vec<ClippedSegment> {
    if curve.is_empty() {
        return Vec::new();
    }
    let timestamps = curve.timestamps_ns();
    let values = curve.values();
    let lo = upper_bound(timestamps, window_start_ns).saturating_sub(1);
    let hi = (lower_bound(timestamps, window_end_ns) + 1).min(timestamps.len());
    let mut segments = Vec::with_capacity(hi.saturating_sub(lo) + 1);
    let mut segment_start = window_start_ns;
    let mut segment_value = if lo > 0 { values[lo - 1] } else { 0.0 };
    for (&event_start, &event_value) in timestamps[lo..hi].iter().zip(&values[lo..hi]) {
        let start = segment_start.max(window_start_ns);
        let end = event_start.min(window_end_ns);
        let duration_ns = (end - start).max(0.0);
        if duration_ns > 0.0 {
            segments.push(ClippedSegment {
                duration_ns,
                value: segment_value,
            });
        }
        segment_start = event_start;
        segment_value = event_value;
    }
    let duration_ns = (window_end_ns - segment_start.max(window_start_ns)).max(0.0);
    if duration_ns > 0.0 {
        segments.push(ClippedSegment {
            duration_ns,
            value: segment_value,
        });
    }
    segments
}

/// Computes duration-weighted statistics over a clipped step function.
///
/// Average and population variance use the full window span, including idle
/// zero-valued segments. Percentiles sort by value and locate the first
/// cumulative-duration fraction at or above 50/90/95/99 percent.
pub fn compute_time_weighted_stats(
    curve: &StepFn,
    window_start_ns: f64,
    window_end_ns: f64,
) -> SweepLineStats {
    let total_duration = window_end_ns - window_start_ns;
    if curve.is_empty() || total_duration <= 0.0 {
        return SweepLineStats::ZERO;
    }
    let segments = build_clipped_segments(curve, window_start_ns, window_end_ns);
    if segments.is_empty() {
        return SweepLineStats::ZERO;
    }
    weighted_stats(segments, total_duration)
}

/// Computes duration-weighted rate statistics only while `mask` is positive.
///
/// Idle segments do not enter the average, variance, or percentile CDF. The
/// merged grid includes only in-window rate/mask events plus exact window edges.
pub fn compute_active_weighted_stats(
    rate: &StepFn,
    mask: &StepFn,
    window_start_ns: f64,
    window_end_ns: f64,
) -> SweepLineStats {
    if window_end_ns <= window_start_ns || rate.is_empty() || mask.is_empty() {
        return SweepLineStats::ZERO;
    }

    let grid = merge_events_inside(
        rate.timestamps_ns(),
        mask.timestamps_ns(),
        window_start_ns,
        window_end_ns,
    );
    if grid.len() < 2 {
        return SweepLineStats::ZERO;
    }

    let mut segments = Vec::with_capacity(grid.len() - 1);
    let mut rate_cursor = StepCursor::new(rate, window_start_ns);
    let mut mask_cursor = StepCursor::new(mask, window_start_ns);
    for pair in grid.windows(2) {
        let duration_ns = pair[1] - pair[0];
        let rate_value = rate_cursor.value_at(pair[0]);
        let mask_value = mask_cursor.value_at(pair[0]);
        if duration_ns > 0.0 && mask_value > 0.0 {
            segments.push(ClippedSegment {
                duration_ns,
                value: rate_value,
            });
        }
    }
    let active_duration = segments
        .iter()
        .map(|segment| segment.duration_ns)
        .sum::<f64>();
    if active_duration <= 0.0 {
        return SweepLineStats::ZERO;
    }
    weighted_stats(segments, active_duration)
}

/// Computes effective statistics for `numerator / denominator` without retaining
/// the materialized merged-grid step function.
///
/// The boundary walk is exactly [`StepFn::divide`] followed by
/// [`compute_time_weighted_stats`]: all same-timestamp updates are applied before
/// the following segment and non-positive denominators yield zero.
#[cfg(any(test, feature = "test-util"))]
pub fn compute_divided_time_weighted_stats(
    numerator: &StepFn,
    denominator: &StepFn,
    window_start_ns: f64,
    window_end_ns: f64,
) -> SweepLineStats {
    compute_divided_weighted_stats(numerator, denominator, window_start_ns, window_end_ns).0
}

/// Computes active statistics for `numerator / denominator` without retaining
/// the materialized ratio curve.
#[cfg(any(test, feature = "test-util"))]
pub fn compute_divided_active_weighted_stats(
    numerator: &StepFn,
    denominator: &StepFn,
    window_start_ns: f64,
    window_end_ns: f64,
) -> SweepLineStats {
    compute_divided_weighted_stats(numerator, denominator, window_start_ns, window_end_ns).1
}

/// Computes effective and active statistics for `numerator / denominator` in one
/// merged-boundary walk and one value sort.
///
/// The first result includes the entire window; the second includes only segments
/// with a positive denominator. Computing them together avoids retaining a ratio
/// [`StepFn`] and avoids sorting the same per-user values twice.
pub fn compute_divided_weighted_stats(
    numerator: &StepFn,
    denominator: &StepFn,
    window_start_ns: f64,
    window_end_ns: f64,
) -> (SweepLineStats, SweepLineStats) {
    let total_duration = window_end_ns - window_start_ns;
    if total_duration <= 0.0 || numerator.is_empty() || denominator.is_empty() {
        return (SweepLineStats::ZERO, SweepLineStats::ZERO);
    }
    let mut numerator_cursor = StepCursor::new(numerator, window_start_ns);
    let mut denominator_cursor = StepCursor::new(denominator, window_start_ns);
    let numerator_events =
        lower_bound(numerator.timestamps_ns(), window_end_ns).saturating_sub(numerator_cursor.next);
    let denominator_events = lower_bound(denominator.timestamps_ns(), window_end_ns)
        .saturating_sub(denominator_cursor.next);
    let mut segments = Vec::with_capacity(numerator_events + denominator_events + 1);
    let mut segment_start = window_start_ns;
    loop {
        let numerator_value = numerator_cursor.current;
        let denominator_value = denominator_cursor.current;
        let next_numerator = numerator_cursor
            .timestamps
            .get(numerator_cursor.next)
            .copied();
        let next_denominator = denominator_cursor
            .timestamps
            .get(denominator_cursor.next)
            .copied();
        let next = match (next_numerator, next_denominator) {
            (Some(left), Some(right)) => {
                if left.total_cmp(&right) == std::cmp::Ordering::Greater {
                    right
                } else {
                    left
                }
            }
            (Some(value), None) | (None, Some(value)) => value,
            (None, None) => window_end_ns,
        };
        let segment_end = next.min(window_end_ns);
        let duration_ns = segment_end - segment_start;
        if duration_ns > 0.0 {
            segments.push(DividedSegment {
                // A signed duration records the active mask without expanding this
                // hot temporary from 16 to 24 bytes per event boundary.
                signed_duration_ns: if denominator_value > 0.0 {
                    duration_ns
                } else {
                    -duration_ns
                },
                value: if denominator_value > 0.0 {
                    numerator_value / denominator_value
                } else {
                    0.0
                },
            });
        }
        if next.total_cmp(&window_end_ns) != std::cmp::Ordering::Less {
            break;
        }
        segment_start = next;
        numerator_cursor.value_at(next);
        denominator_cursor.value_at(next);
    }
    divided_weighted_stats(segments, total_duration)
}

#[derive(Debug, Clone, Copy)]
struct DividedSegment {
    signed_duration_ns: f64,
    value: f64,
}

fn divided_weighted_stats(
    mut segments: Vec<DividedSegment>,
    total_duration: f64,
) -> (SweepLineStats, SweepLineStats) {
    if segments.is_empty() {
        return (SweepLineStats::ZERO, SweepLineStats::ZERO);
    }

    let effective_avg = segments
        .iter()
        .map(|segment| segment.value * segment.signed_duration_ns.abs())
        .sum::<f64>()
        / total_duration;
    let active_duration = segments
        .iter()
        .filter(|segment| segment.signed_duration_ns > 0.0)
        .map(|segment| segment.signed_duration_ns)
        .sum::<f64>();
    let active_avg = if active_duration > 0.0 {
        segments
            .iter()
            .filter(|segment| segment.signed_duration_ns > 0.0)
            .map(|segment| segment.value * segment.signed_duration_ns)
            .sum::<f64>()
            / active_duration
    } else {
        0.0
    };
    let effective_min = segments
        .iter()
        .map(|segment| segment.value)
        .min_by(f64::total_cmp)
        .unwrap_or(0.0);
    let effective_max = segments
        .iter()
        .map(|segment| segment.value)
        .max_by(f64::total_cmp)
        .unwrap_or(0.0);
    let active_min = segments
        .iter()
        .filter(|segment| segment.signed_duration_ns > 0.0)
        .map(|segment| segment.value)
        .min_by(f64::total_cmp)
        .unwrap_or(0.0);
    let active_max = segments
        .iter()
        .filter(|segment| segment.signed_duration_ns > 0.0)
        .map(|segment| segment.value)
        .max_by(f64::total_cmp)
        .unwrap_or(0.0);
    let effective_variance = segments
        .iter()
        .map(|segment| {
            let delta = segment.value - effective_avg;
            segment.signed_duration_ns.abs() * delta * delta
        })
        .sum::<f64>()
        / total_duration;
    let active_variance = if active_duration > 0.0 {
        segments
            .iter()
            .filter(|segment| segment.signed_duration_ns > 0.0)
            .map(|segment| {
                let delta = segment.value - active_avg;
                segment.signed_duration_ns * delta * delta
            })
            .sum::<f64>()
            / active_duration
    } else {
        0.0
    };

    let percentile_duration = segments
        .iter()
        .map(|segment| segment.signed_duration_ns.abs())
        .sum::<f64>();
    let [eff_p50, eff_p90, eff_p95, eff_p99] = weighted_quantiles_4(
        &mut segments,
        |segment| segment.value,
        |segment| segment.signed_duration_ns.abs(),
        percentile_duration,
    );

    let effective = SweepLineStats {
        avg: effective_avg,
        min: effective_min,
        max: effective_max,
        p50: eff_p50,
        p90: eff_p90,
        p95: eff_p95,
        p99: eff_p99,
        std: effective_variance.sqrt(),
    };
    let active = if active_duration > 0.0 {
        segments.retain(|segment| segment.signed_duration_ns > 0.0);
        let [act_p50, act_p90, act_p95, act_p99] = weighted_quantiles_4(
            &mut segments,
            |segment| segment.value,
            |segment| segment.signed_duration_ns,
            active_duration,
        );
        SweepLineStats {
            avg: active_avg,
            min: active_min,
            max: active_max,
            p50: act_p50,
            p90: act_p90,
            p95: act_p95,
            p99: act_p99,
            std: active_variance.sqrt(),
        }
    } else {
        SweepLineStats::ZERO
    };
    (effective, active)
}

fn merge_events_inside(left: &[f64], right: &[f64], start: f64, end: f64) -> Vec<f64> {
    let left = &left[upper_bound(left, start)..lower_bound(left, end)];
    let right = &right[upper_bound(right, start)..lower_bound(right, end)];
    let mut grid = Vec::with_capacity(left.len() + right.len() + 2);
    grid.push(start);
    let mut left_index = 0;
    let mut right_index = 0;
    while left_index < left.len() || right_index < right.len() {
        let take_left = right_index == right.len()
            || (left_index < left.len()
                && left[left_index].total_cmp(&right[right_index]) != std::cmp::Ordering::Greater);
        let timestamp = if take_left {
            let timestamp = left[left_index];
            left_index += 1;
            timestamp
        } else {
            let timestamp = right[right_index];
            right_index += 1;
            timestamp
        };
        if grid.last().is_none_or(|previous| {
            *previous != timestamp && !(previous.is_nan() && timestamp.is_nan())
        }) {
            grid.push(timestamp);
        }
    }
    if grid
        .last()
        .is_none_or(|previous| *previous != end && !(previous.is_nan() && end.is_nan()))
    {
        grid.push(end);
    }
    grid
}

struct StepCursor<'a> {
    timestamps: &'a [f64],
    values: &'a [f64],
    next: usize,
    current: f64,
}

impl<'a> StepCursor<'a> {
    fn new(curve: &'a StepFn, start: f64) -> Self {
        let next = upper_bound(curve.timestamps_ns(), start);
        let current = next
            .checked_sub(1)
            .and_then(|index| curve.values().get(index))
            .copied()
            .unwrap_or(0.0);
        Self {
            timestamps: curve.timestamps_ns(),
            values: curve.values(),
            next,
            current,
        }
    }

    fn value_at(&mut self, timestamp: f64) -> f64 {
        while self.next < self.timestamps.len()
            && self.timestamps[self.next].total_cmp(&timestamp) != std::cmp::Ordering::Greater
        {
            self.current = self.values[self.next];
            self.next += 1;
        }
        self.current
    }
}

fn weighted_stats(mut segments: Vec<ClippedSegment>, denominator_duration: f64) -> SweepLineStats {
    let avg = segments
        .iter()
        .map(|segment| segment.value * segment.duration_ns)
        .sum::<f64>()
        / denominator_duration;
    let min = segments
        .iter()
        .map(|segment| segment.value)
        .min_by(f64::total_cmp)
        .unwrap_or(0.0);
    let max = segments
        .iter()
        .map(|segment| segment.value)
        .max_by(f64::total_cmp)
        .unwrap_or(0.0);
    let variance = segments
        .iter()
        .map(|segment| {
            let delta = segment.value - avg;
            segment.duration_ns * delta * delta
        })
        .sum::<f64>()
        / denominator_duration;

    let percentile_duration = segments
        .iter()
        .map(|segment| segment.duration_ns)
        .sum::<f64>();
    let [p50, p90, p95, p99] = weighted_quantiles_4(
        &mut segments,
        |segment| segment.value,
        |segment| segment.duration_ns,
        percentile_duration,
    );

    SweepLineStats {
        avg,
        min,
        max,
        p50,
        p90,
        p95,
        p99,
        std: variance.sqrt(),
    }
}

/// Computes duration-weighted `[p50, p90, p95, p99]` in O(M) expected time
/// using 2-way Hoare weighted quickselect over `(value, weight)`.
///
/// Only partitions that contain at least one remaining target quantile are
/// descended into, avoiding a full O(M log M) sort of all clipped segments.
#[inline]
fn weighted_quantiles_4<T: Copy, V: Fn(&T) -> f64, W: Fn(&T) -> f64>(
    items: &mut [T],
    val: V,
    weight: W,
    denominator: f64,
) -> [f64; 4] {
    if items.is_empty() {
        return [0.0; 4];
    }
    let mut out = [0.0; 4];
    let targets = [(0usize, 0.50), (1, 0.90), (2, 0.95), (3, 0.99)];
    select_weighted_quantiles(items, &val, &weight, denominator, 0.0, &targets, &mut out);
    out
}

fn select_weighted_quantiles<T: Copy, V: Fn(&T) -> f64, W: Fn(&T) -> f64>(
    slice: &mut [T],
    val: &V,
    weight: &W,
    denominator: f64,
    base_weight: f64,
    targets: &[(usize, f64)],
    out: &mut [f64; 4],
) {
    const SMALL_SORT_THRESHOLD: usize = 64;
    if targets.is_empty() || slice.is_empty() {
        return;
    }
    if slice.len() <= SMALL_SORT_THRESHOLD {
        slice.sort_unstable_by(|left, right| val(left).total_cmp(&val(right)));
        let mut cumulative = base_weight;
        let mut next_target = 0usize;
        for item in slice.iter() {
            cumulative += weight(item);
            while next_target < targets.len() && cumulative / denominator >= targets[next_target].1
            {
                out[targets[next_target].0] = val(item);
                next_target += 1;
            }
            if next_target == targets.len() {
                return;
            }
        }
        let fallback = slice.last().map(val).unwrap_or(0.0);
        while next_target < targets.len() {
            out[targets[next_target].0] = fallback;
            next_target += 1;
        }
        return;
    }

    let len = slice.len();
    let mid = len / 2;
    let v0 = val(&slice[0]);
    let vm = val(&slice[mid]);
    let vl = val(&slice[len - 1]);
    let pivot = if v0.total_cmp(&vm) != std::cmp::Ordering::Greater {
        if vm.total_cmp(&vl) != std::cmp::Ordering::Greater {
            vm
        } else if v0.total_cmp(&vl) != std::cmp::Ordering::Greater {
            vl
        } else {
            v0
        }
    } else if v0.total_cmp(&vl) != std::cmp::Ordering::Greater {
        v0
    } else if vm.total_cmp(&vl) != std::cmp::Ordering::Greater {
        vl
    } else {
        vm
    };

    // 2-way Hoare partition into `< pivot` and `>= pivot`, accumulating `lt_weight`.
    let mut l = 0usize;
    let mut r = len;
    let mut lt_weight = 0.0_f64;
    loop {
        while l < r && val(&slice[l]).total_cmp(&pivot) == std::cmp::Ordering::Less {
            lt_weight += weight(&slice[l]);
            l += 1;
        }
        while l < r && val(&slice[r - 1]).total_cmp(&pivot) != std::cmp::Ordering::Less {
            r -= 1;
        }
        if l >= r {
            break;
        }
        r -= 1;
        slice.swap(l, r);
        lt_weight += weight(&slice[l]);
        l += 1;
    }

    if l == 0 {
        // Every element is `>= pivot`; peel off `== pivot` to guarantee progress on ties.
        let mut eq = 0usize;
        let mut rr = len;
        let mut eq_weight = 0.0_f64;
        loop {
            while eq < rr && val(&slice[eq]).total_cmp(&pivot) == std::cmp::Ordering::Equal {
                eq_weight += weight(&slice[eq]);
                eq += 1;
            }
            while eq < rr && val(&slice[rr - 1]).total_cmp(&pivot) != std::cmp::Ordering::Equal {
                rr -= 1;
            }
            if eq >= rr {
                break;
            }
            rr -= 1;
            slice.swap(eq, rr);
            eq_weight += weight(&slice[eq]);
            eq += 1;
        }
        let after_eq = base_weight + eq_weight;
        let mut right_targets = [(0usize, 0.0f64); 4];
        let mut right_len = 0usize;
        for &(slot, fraction) in targets {
            if after_eq / denominator >= fraction || eq == len {
                out[slot] = pivot;
            } else {
                right_targets[right_len] = (slot, fraction);
                right_len += 1;
            }
        }
        if right_len > 0 {
            select_weighted_quantiles(
                &mut slice[eq..],
                val,
                weight,
                denominator,
                after_eq,
                &right_targets[..right_len],
                out,
            );
        }
        return;
    }

    let after_lt = base_weight + lt_weight;
    let mut left_targets = [(0usize, 0.0f64); 4];
    let mut left_len = 0usize;
    let mut right_targets = [(0usize, 0.0f64); 4];
    let mut right_len = 0usize;
    for &(slot, fraction) in targets {
        if after_lt / denominator >= fraction {
            left_targets[left_len] = (slot, fraction);
            left_len += 1;
        } else {
            right_targets[right_len] = (slot, fraction);
            right_len += 1;
        }
    }

    if left_len > 0 {
        select_weighted_quantiles(
            &mut slice[..l],
            val,
            weight,
            denominator,
            base_weight,
            &left_targets[..left_len],
            out,
        );
    }
    if right_len > 0 {
        select_weighted_quantiles(
            &mut slice[l..],
            val,
            weight,
            denominator,
            after_lt,
            &right_targets[..right_len],
            out,
        );
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_curve_has_constant_statistics() {
        let curve = StepFn::new(vec![0.0, 100.0], vec![5.0, 0.0]);
        assert_eq!(
            compute_time_weighted_stats(&curve, 0.0, 100.0),
            SweepLineStats {
                avg: 5.0,
                min: 5.0,
                max: 5.0,
                p50: 5.0,
                p90: 5.0,
                p95: 5.0,
                p99: 5.0,
                std: 0.0,
            }
        );
    }

    #[test]
    fn statistics_are_weighted_by_duration() {
        let curve = StepFn::new(vec![0.0, 80.0, 100.0], vec![2.0, 10.0, 0.0]);
        let stats = compute_time_weighted_stats(&curve, 0.0, 100.0);
        assert!((stats.avg - 3.6).abs() < 1e-12);
        assert!((stats.std - 3.2).abs() < 1e-12);
    }

    #[test]
    fn percentile_uses_duration_cdf() {
        let curve = StepFn::new(vec![0.0, 900.0, 1000.0], vec![1.0, 100.0, 0.0]);
        let stats = compute_time_weighted_stats(&curve, 0.0, 1000.0);
        assert_eq!(stats.p50, 1.0);
        assert_eq!(stats.p90, 1.0);
        assert_eq!(stats.p95, 100.0);
        assert_eq!(stats.p99, 100.0);
    }

    #[test]
    fn clipping_carries_predecessor_state() {
        let curve = StepFn::new(vec![0.0, 50.0, 100.0], vec![1.0, 5.0, 0.0]);
        let stats = compute_time_weighted_stats(&curve, 50.0, 100.0);
        assert_eq!(stats.avg, 5.0);
        assert_eq!(stats.min, 5.0);
        assert_eq!(stats.max, 5.0);
    }

    #[test]
    fn active_statistics_exclude_idle_tail() {
        let rate = StepFn::new(vec![0.0, 50.0], vec![100.0, 0.0]);
        let mask = StepFn::new(vec![0.0, 50.0], vec![1.0, 0.0]);
        let full = compute_time_weighted_stats(&rate, 0.0, 100.0);
        let active = compute_active_weighted_stats(&rate, &mask, 0.0, 100.0);
        assert_eq!(full.avg, 50.0);
        assert_eq!(active.avg, 100.0);
        assert_eq!(active.p99, 100.0);
    }

    #[test]
    fn empty_mask_is_inactive_everywhere() {
        let rate = StepFn::new(vec![0.0, 50.0], vec![100.0, 0.0]);
        assert_eq!(
            compute_active_weighted_stats(&rate, &StepFn::empty(), 0.0, 100.0),
            SweepLineStats::ZERO
        );
    }

    #[test]
    fn divided_statistics_clip_long_curves_to_short_windows_exactly() {
        let timestamps: Vec<f64> = (0..20_000).map(|index| f64::from(index / 2)).collect();
        let numerator = StepFn::new(
            timestamps.clone(),
            (0..20_000).map(|index| f64::from(index % 11)).collect(),
        );
        let denominator = StepFn::new(
            timestamps,
            (0..20_000)
                .map(|index| match index % 13 {
                    0 => -1.0,
                    1 => 0.0,
                    _ => f64::from(index % 7 + 1),
                })
                .collect(),
        );
        let ratio = numerator.divide(&denominator);
        for start in [-2.0, -0.5, 0.0, 6.25, 7.25, 5_000.0, 9_998.75, 10_001.0] {
            let end = start + 1.25;
            assert_eq!(
                compute_divided_weighted_stats(&numerator, &denominator, start, end),
                (
                    compute_time_weighted_stats(&ratio, start, end),
                    compute_active_weighted_stats(&ratio, &denominator, start, end),
                ),
                "window {start}..{end}",
            );
        }
    }

    #[test]
    fn divided_statistics_preserve_linear_walk_bits_at_edge_cases() {
        // Retain the baseline walk independently of the binary-search initializer.
        fn linear_reference(
            numerator: &StepFn,
            denominator: &StepFn,
            start: f64,
            end: f64,
        ) -> (SweepLineStats, SweepLineStats) {
            fn advance(curve: &StepFn, index: &mut usize, value: &mut f64, at: f64) {
                while *index < curve.len()
                    && curve.timestamps_ns()[*index].total_cmp(&at) != std::cmp::Ordering::Greater
                {
                    *value = curve.values()[*index];
                    *index += 1;
                }
            }

            let duration = end - start;
            if duration <= 0.0 || numerator.is_empty() || denominator.is_empty() {
                return (SweepLineStats::ZERO, SweepLineStats::ZERO);
            }
            let mut numerator_index = 0;
            let mut denominator_index = 0;
            let mut numerator_value = 0.0;
            let mut denominator_value = 0.0;
            advance(numerator, &mut numerator_index, &mut numerator_value, start);
            advance(
                denominator,
                &mut denominator_index,
                &mut denominator_value,
                start,
            );
            let mut segments = Vec::new();
            let mut segment_start = start;
            loop {
                let next = match (
                    numerator.timestamps_ns().get(numerator_index).copied(),
                    denominator.timestamps_ns().get(denominator_index).copied(),
                ) {
                    (Some(left), Some(right)) => {
                        if left.total_cmp(&right) == std::cmp::Ordering::Greater {
                            right
                        } else {
                            left
                        }
                    }
                    (Some(value), None) | (None, Some(value)) => value,
                    (None, None) => end,
                };
                let segment_duration = next.min(end) - segment_start;
                if segment_duration > 0.0 {
                    segments.push(DividedSegment {
                        signed_duration_ns: if denominator_value > 0.0 {
                            segment_duration
                        } else {
                            -segment_duration
                        },
                        value: if denominator_value > 0.0 {
                            numerator_value / denominator_value
                        } else {
                            0.0
                        },
                    });
                }
                if next.total_cmp(&end) != std::cmp::Ordering::Less {
                    break;
                }
                segment_start = next;
                advance(numerator, &mut numerator_index, &mut numerator_value, next);
                advance(
                    denominator,
                    &mut denominator_index,
                    &mut denominator_value,
                    next,
                );
            }
            divided_weighted_stats(segments, duration)
        }

        let nan = f64::from_bits(0x7ff8_0000_0000_0042);
        let curves = [
            StepFn::empty(),
            StepFn::new(vec![0.0], vec![0.0]),
            StepFn::new(vec![0.0], vec![1.0]),
            StepFn::new(
                vec![-1.0, -0.0, 0.0, 1.0, 1.0, 2.0],
                vec![-0.0, nan, f64::INFINITY, f64::NEG_INFINITY, 0.0, 1.0],
            ),
            StepFn::new(
                vec![f64::NEG_INFINITY, -0.0, 0.0, 1.0, 2.0, f64::INFINITY, nan],
                vec![-1.0, 0.0, 1.0, nan, f64::INFINITY, f64::NEG_INFINITY, 2.0],
            ),
        ];
        let bits = |stats: SweepLineStats| {
            [
                stats.avg, stats.min, stats.max, stats.p50, stats.p90, stats.p95, stats.p99,
                stats.std,
            ]
            .map(f64::to_bits)
        };
        for (numerator_index, numerator) in curves.iter().enumerate() {
            for (denominator_index, denominator) in curves.iter().enumerate() {
                for (start, end) in [
                    (-2.0, -1.0),
                    (-1.0, 0.0),
                    (-0.0, 0.0),
                    (-0.0, 1.0),
                    (0.0, 1.0),
                    (1.0, 2.0),
                    (2.0, 3.0),
                    (3.0, 2.0),
                    (1.0, 1.0),
                    (f64::NEG_INFINITY, 2.0),
                    (0.0, f64::INFINITY),
                    (nan, 1.0),
                    (0.0, nan),
                ] {
                    let actual = compute_divided_weighted_stats(numerator, denominator, start, end);
                    let expected = linear_reference(numerator, denominator, start, end);
                    assert_eq!(
                        (bits(actual.0), bits(actual.1)),
                        (bits(expected.0), bits(expected.1)),
                        "curves {numerator_index}/{denominator_index}, window {start:?}..{end:?}",
                    );
                }
            }
        }
    }

    #[test]
    fn divided_statistics_match_the_materialized_ratio_exactly() {
        let numerator = StepFn::new(
            vec![-20.0, 0.0, 10.0, 10.0, 40.0, 75.0, 120.0],
            vec![2.0, 8.0, 10.0, 12.0, 3.0, 9.0, 0.0],
        );
        let denominator = StepFn::new(
            vec![-10.0, 0.0, 25.0, 40.0, 90.0, 120.0],
            vec![0.0, 2.0, 4.0, 0.0, 3.0, 0.0],
        );
        let ratio = numerator.divide(&denominator);

        for (window_start_ns, window_end_ns) in [
            (-30.0, -15.0),
            (-5.0, 130.0),
            (0.0, 120.0),
            (10.0, 40.0),
            (17.0, 83.0),
            (130.0, 140.0),
        ] {
            assert_eq!(
                compute_divided_time_weighted_stats(
                    &numerator,
                    &denominator,
                    window_start_ns,
                    window_end_ns,
                ),
                compute_time_weighted_stats(&ratio, window_start_ns, window_end_ns),
            );
            assert_eq!(
                compute_divided_active_weighted_stats(
                    &numerator,
                    &denominator,
                    window_start_ns,
                    window_end_ns,
                ),
                compute_active_weighted_stats(&ratio, &denominator, window_start_ns, window_end_ns,),
            );
        }
    }

    #[test]
    fn weighted_quickselect_matches_sorted_cdf_on_large_and_tied_segments() {
        let mut state: u64 = 0x1234_5678_9abc_def0;
        let mut segments = Vec::with_capacity(2_048);
        for i in 0..2_048usize {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let value = if i % 5 == 0 {
                42.0
            } else {
                ((state >> 32) % 10_000) as f64 * 0.25
            };
            let duration_ns = ((state & 0xfff) + 1) as f64;
            segments.push(ClippedSegment { duration_ns, value });
        }
        let mut sorted = segments.clone();
        sorted.sort_unstable_by(|a, b| a.value.total_cmp(&b.value));
        let denom: f64 = sorted.iter().map(|s| s.duration_ns).sum();
        let ref_pct = |fraction: f64| {
            let mut cum = 0.0;
            for s in &sorted {
                cum += s.duration_ns;
                if cum / denom >= fraction {
                    return s.value;
                }
            }
            sorted.last().map(|s| s.value).unwrap_or(0.0)
        };
        let got = weighted_quantiles_4(&mut segments, |s| s.value, |s| s.duration_ns, denom);
        assert_eq!(
            got,
            [ref_pct(0.50), ref_pct(0.90), ref_pct(0.95), ref_pct(0.99)]
        );
    }
}
