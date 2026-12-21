// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Polynomial percentile estimation for classic Prometheus histograms.
//!
//! Continuous scrape intervals learn single-bucket means/variance, phase
//! boundaries supply total cumulative-bucket deltas, and generated observations
//! use the exact histogram sum before NumPy-compatible linear percentiles are
//! evaluated.

use std::collections::{BTreeMap, BTreeSet};

use aiperf_core::model::metrics::PERCENTILES;

const MIN_VARIANCE_OBSERVATIONS: usize = 3;
/// Size of the synthetic sample the percentile estimator materializes.
///
/// This is a sampling resolution, not a measurement bound: the estimator
/// builds one `f64` per generated observation and sorts them, so memory and
/// time are O(count). A histogram with more observations is proportionally
/// resampled (per-bucket counts and the sum scale by the same ratio), which
/// preserves every bucket's share and the mean, so the percentiles are
/// unchanged to within sampling resolution. It never touches the reported
/// `count`, `sum`, `avg`, rates, or bucket deltas: those come from exact
/// cumulative counters in `accumulator.rs::histogram_series`. Removing it
/// would allocate `8 * count` bytes (8 GB at 1e9 observations) and turn a
/// healthy long run into an OOM.
const MAX_OBSERVATIONS: f64 = 100_000.0;

/// One cumulative histogram captured by a scrape.
#[derive(Debug, Clone, PartialEq)]
pub struct HistogramSnapshot {
    /// Scrape timestamp in Clock nanoseconds.
    pub timestamp_ns: i64,
    /// Cumulative histogram sum.
    pub sum: f64,
    /// Cumulative observation count.
    pub count: f64,
    /// Cumulative buckets keyed by upper bound.
    pub buckets: BTreeMap<String, f64>,
}

/// Learned statistics for one finite or `+Inf` bucket.
#[derive(Debug, Clone, PartialEq)]
pub struct BucketStatistics {
    bucket_le: String,
    observation_count: u64,
    weighted_mean_sum: f64,
    sample_count: usize,
    observed_mean_sum: f64,
    observed_mean_sum_m2: f64,
}

impl BucketStatistics {
    /// Builds empty statistics for one `le` bucket.
    pub fn new(bucket_le: impl Into<String>) -> Self {
        Self {
            bucket_le: bucket_le.into(),
            observation_count: 0,
            weighted_mean_sum: 0.0,
            sample_count: 0,
            observed_mean_sum: 0.0,
            observed_mean_sum_m2: 0.0,
        }
    }

    /// Bucket upper-bound string.
    pub fn bucket_le(&self) -> &str {
        &self.bucket_le
    }

    /// Total observations contributing to the weighted mean.
    pub fn observation_count(&self) -> u64 {
        self.observation_count
    }

    /// Number of single-bucket intervals learned.
    pub fn sample_count(&self) -> usize {
        self.sample_count
    }

    /// Weighted mean position across learned intervals.
    pub fn estimated_mean(&self) -> Option<f64> {
        (self.observation_count > 0)
            .then_some(self.weighted_mean_sum / self.observation_count as f64)
    }

    /// Sample variance (`ddof=1`) after at least three learned intervals.
    pub fn estimated_variance(&self) -> Option<f64> {
        if self.sample_count < MIN_VARIANCE_OBSERVATIONS {
            return None;
        }
        Some(self.observed_mean_sum_m2 / (self.sample_count - 1) as f64)
    }

    /// Records an exact mean from a single-bucket scrape interval.
    fn record(&mut self, mean: f64, count: u64) {
        self.observation_count = self.observation_count.saturating_add(count);
        self.weighted_mean_sum += mean * count as f64;
        self.sample_count += 1;
        self.observed_mean_sum += mean;
    }

    /// Accumulates the established two-pass variance in observation order.
    fn record_variance_observation(&mut self, mean: f64) {
        let established_mean = self.observed_mean_sum / self.sample_count as f64;
        let delta = mean - established_mean;
        self.observed_mean_sum_m2 += delta * delta;
    }
}

/// Learns per-bucket means from adjacent scrapes with exactly one active bucket.
///
/// Intervals missing a bucket on either side are skipped rather than treating a
/// partial exposition as zero.
pub fn accumulate_bucket_statistics(
    snapshots: &[HistogramSnapshot],
) -> BTreeMap<String, BucketStatistics> {
    let mut statistics = accumulate_bucket_statistics_iter(snapshots.iter().cloned());
    accumulate_bucket_variance_iter(snapshots.iter().cloned(), &mut statistics);
    statistics
}

/// Streaming form of [`accumulate_bucket_statistics`].
pub fn accumulate_bucket_statistics_iter(
    snapshots: impl IntoIterator<Item = HistogramSnapshot>,
) -> BTreeMap<String, BucketStatistics> {
    let mut statistics = BTreeMap::<String, BucketStatistics>::new();
    let mut previous = None;
    for current in snapshots {
        if let Some(previous) = previous.as_ref()
            && let Some((bucket, mean, count)) = single_bucket_mean(previous, &current)
        {
            statistics
                .entry(bucket.clone())
                .or_insert_with(|| BucketStatistics::new(&bucket))
                .record(mean, count);
        }
        previous = Some(current);
    }
    statistics
}

/// Second streaming pass preserving the established two-pass variance order.
pub fn accumulate_bucket_variance_iter(
    snapshots: impl IntoIterator<Item = HistogramSnapshot>,
    statistics: &mut BTreeMap<String, BucketStatistics>,
) {
    let mut previous = None;
    for current in snapshots {
        if let Some(previous) = previous.as_ref()
            && let Some((bucket, mean, _)) = single_bucket_mean(previous, &current)
            && let Some(statistics) = statistics.get_mut(&bucket)
        {
            statistics.record_variance_observation(mean);
        }
        previous = Some(current);
    }
}

fn single_bucket_mean(
    previous: &HistogramSnapshot,
    current: &HistogramSnapshot,
) -> Option<(String, f64, u64)> {
    let count_delta = (current.count - previous.count) as i64;
    if count_delta <= 0 {
        return None;
    }
    let bucket_names = previous
        .buckets
        .keys()
        .chain(current.buckets.keys())
        .cloned()
        .collect::<BTreeSet<_>>();
    if bucket_names
        .iter()
        .any(|name| !previous.buckets.contains_key(name) || !current.buckets.contains_key(name))
    {
        return None;
    }
    let sorted = sorted_bucket_names(bucket_names)?;
    let cumulative = sorted
        .iter()
        .map(|name| (current.buckets[name] - previous.buckets[name]).max(0.0))
        .collect::<Vec<_>>();
    let mut per_bucket = Vec::with_capacity(cumulative.len());
    for (index, value) in cumulative.iter().enumerate() {
        let previous = index
            .checked_sub(1)
            .map_or(0.0, |previous| cumulative[previous]);
        per_bucket.push((*value - previous).max(0.0));
    }
    let active = per_bucket
        .iter()
        .enumerate()
        .filter(|(_, value)| **value > 0.0)
        .map(|(index, _)| index)
        .collect::<Vec<_>>();
    if let [index] = active.as_slice() {
        let mean = (current.sum - previous.sum) / count_delta as f64;
        Some((sorted[*index].clone(), mean, count_delta as u64))
    } else {
        None
    }
}

/// Scale every bucket count (and `total_sum` with them) so the observation
/// count never exceeds [`MAX_OBSERVATIONS`].
///
/// The estimator materializes one observation per unit count, so a hostile
/// scrape reporting millions of observations would otherwise allocate
/// millions of `f64`s. Scaling counts and the sum by the same ratio preserves
/// the mean the estimator reports while bounding that allocation. Returns
/// whether the cap applied; callers that recompute their count after scaling
/// use it to skip the recompute when nothing changed.
fn cap_materialized_counts(
    counts: &mut BTreeMap<String, f64>,
    total_count: f64,
    total_sum: &mut f64,
) -> bool {
    // Scale only when the count is strictly greater than `MAX_OBSERVATIONS`.
    // Written through
    // `partial_cmp` rather than `total_count <= MAX_OBSERVATIONS` so a NaN
    // count takes this no-op branch: `NaN <= MAX` is false, so the positive
    // form would scale by a NaN ratio and corrupt every count.
    if total_count.partial_cmp(&MAX_OBSERVATIONS) != Some(std::cmp::Ordering::Greater) {
        return false;
    }
    let ratio = MAX_OBSERVATIONS / total_count;
    for count in counts.values_mut() {
        *count *= ratio;
    }
    *total_sum *= ratio;
    true
}

/// Computes variance-aware polynomial percentile estimates.
pub fn compute_estimated_percentiles(
    cumulative_bucket_deltas: &BTreeMap<String, f64>,
    bucket_stats: &BTreeMap<String, BucketStatistics>,
    total_sum: f64,
    total_count: u64,
) -> Option<BTreeMap<u32, f64>> {
    if total_count == 0
        || cumulative_bucket_deltas.is_empty()
        || !total_sum.is_finite()
        || total_sum < 0.0
    {
        return None;
    }
    if total_sum == 0.0 {
        return Some(
            PERCENTILES
                .into_iter()
                .map(|percentile| (percentile, 0.0))
                .collect(),
        );
    }
    let observations = materialize_observations(cumulative_bucket_deltas, bucket_stats, total_sum)?;
    Some(
        PERCENTILES
            .into_iter()
            .map(|percentile| {
                (
                    percentile,
                    linear_percentile_sorted(&observations, percentile as f64),
                )
            })
            .collect(),
    )
}

/// Materializes the observation vector the percentile estimator evaluates.
///
/// This is the production generation path: [`compute_estimated_percentiles`]
/// calls it for every estimate that requires observations (the zero-sum case
/// returns zero percentiles without materializing anything), and both
/// [`MAX_OBSERVATIONS`] applications live inside it. Its returned length is
/// therefore the estimator's resource bound, which is what the tests assert on.
fn materialize_observations(
    cumulative_bucket_deltas: &BTreeMap<String, f64>,
    bucket_stats: &BTreeMap<String, BucketStatistics>,
    mut total_sum: f64,
) -> Option<Vec<f64>> {
    let finite = sorted_finite_bucket_names(cumulative_bucket_deltas.keys().cloned())?;
    let max_finite = finite.last().and_then(|name| name.parse::<f64>().ok())?;
    let mut per_bucket = cumulative_to_per_bucket(cumulative_bucket_deltas)?;
    let observation_count = per_bucket.values().sum::<f64>();
    cap_materialized_counts(&mut per_bucket, observation_count, &mut total_sum);
    let raw_inf_count = per_bucket.get("+Inf").copied().unwrap_or(0.0);
    let inf_count = if raw_inf_count > 0.0 {
        raw_inf_count.ceil() as usize
    } else {
        0
    };
    let estimated_finite_sum = estimate_bucket_sums(&per_bucket, bucket_stats)?
        .values()
        .sum::<f64>();
    let inf_observations =
        estimate_inf_bucket_observations(total_sum, estimated_finite_sum, inf_count, max_finite);
    let actual_finite_sum = total_sum - inf_observations.iter().sum::<f64>();
    let mut observations =
        generate_observations_with_sum_constraint(&per_bucket, actual_finite_sum, bucket_stats)?;
    observations.extend(inf_observations);
    if observations.is_empty() {
        return None;
    }
    observations.sort_by(f64::total_cmp);
    Some(observations)
}

fn cumulative_to_per_bucket(cumulative: &BTreeMap<String, f64>) -> Option<BTreeMap<String, f64>> {
    let finite = sorted_finite_bucket_names(cumulative.keys().cloned())?;
    let mut output = BTreeMap::new();
    let mut previous = 0.0;
    for name in finite {
        let value = cumulative[&name];
        output.insert(name, value - previous);
        previous = value;
    }
    if let Some(infinite) = cumulative.get("+Inf") {
        output.insert("+Inf".to_string(), *infinite - previous);
    }
    Some(output)
}

fn estimate_bucket_sums(
    per_bucket: &BTreeMap<String, f64>,
    statistics: &BTreeMap<String, BucketStatistics>,
) -> Option<BTreeMap<String, f64>> {
    let finite = sorted_finite_bucket_names(per_bucket.keys().cloned())?;
    let mut sums = BTreeMap::new();
    for name in &finite {
        let count = per_bucket[name];
        if count <= 0.0 {
            continue;
        }
        let (lower, upper) = bucket_bounds(name, &finite)?;
        let midpoint = (lower + upper) / 2.0;
        let mean = statistics
            .get(name)
            .and_then(BucketStatistics::estimated_mean)
            .filter(|mean| *mean > lower && *mean < upper)
            .unwrap_or(midpoint);
        sums.insert(name.clone(), count * mean);
    }
    Some(sums)
}

fn estimate_inf_bucket_observations(
    total_sum: f64,
    estimated_finite_sum: f64,
    count: usize,
    max_finite: f64,
) -> Vec<f64> {
    if count == 0 {
        return Vec::new();
    }
    let infinite_sum = total_sum - estimated_finite_sum;
    let mut average = if infinite_sum <= 0.0 {
        max_finite * 1.5
    } else {
        infinite_sum / count as f64
    };
    if average <= max_finite {
        average = max_finite * 1.5;
    }
    let mut upper = 2.0 * average - max_finite;
    if upper <= max_finite {
        upper = max_finite * 2.0;
    }
    if count == 1 {
        return vec![average];
    }
    (0..count)
        .map(|index| max_finite + (upper - max_finite) * index as f64 / (count - 1) as f64)
        .collect()
}

fn generate_f3(count: usize, lower: f64, upper: f64, mean: f64, variance: f64) -> Vec<f64> {
    if count == 0 {
        return Vec::new();
    }
    let second = if mean - lower > 0.0 {
        mean + variance / (mean - lower)
    } else {
        upper
    }
    .clamp(lower, upper);
    let denominator = variance + (mean - lower).powi(2);
    let probability = if denominator > 0.0 {
        variance / denominator
    } else {
        0.5
    }
    .clamp(0.0, 1.0);
    let lower_count = (count as f64 * probability) as usize;
    (0..count)
        .map(|index| if index < lower_count { lower } else { second })
        .collect()
}

fn generate_variance_aware(count: usize, lower: f64, upper: f64, mean: f64, std: f64) -> Vec<f64> {
    if count == 0 {
        return Vec::new();
    }
    let lower_stds = if std > 0.0 {
        ((mean - lower) / std).min(3.0)
    } else {
        3.0
    };
    let upper_stds = if std > 0.0 {
        ((upper - mean) / std).min(3.0)
    } else {
        3.0
    };
    (0..count)
        .map(|index| {
            let fraction = (index as f64 + 0.5) / count as f64;
            let position = if fraction < 0.5 {
                mean - lower_stds * std * (1.0 - 2.0 * fraction)
            } else {
                mean + upper_stds * std * (2.0 * fraction - 1.0)
            };
            position.clamp(lower, upper)
        })
        .collect()
}

fn generate_blended(count: usize, lower: f64, upper: f64, mean: f64, std: f64) -> Vec<f64> {
    let width = upper - lower;
    let midpoint = (lower + upper) / 2.0;
    let shift = mean - midpoint;
    let variance = generate_variance_aware(count, lower, upper, mean, std);
    variance
        .into_iter()
        .enumerate()
        .map(|(index, variance_value)| {
            let fraction = (index as f64 + 0.5) / count as f64;
            let uniform = (lower + width * fraction + shift).clamp(lower, upper);
            (0.5 * uniform + 0.5 * variance_value).clamp(lower, upper)
        })
        .collect()
}

fn generate_observations_with_sum_constraint(
    source_counts: &BTreeMap<String, f64>,
    mut target_sum: f64,
    statistics: &BTreeMap<String, BucketStatistics>,
) -> Option<Vec<f64>> {
    let finite = sorted_finite_bucket_names(source_counts.keys().cloned())?;
    let mut counts = source_counts.clone();
    let mut total_count = finite.iter().map(|name| counts[name]).sum::<f64>();
    if cap_materialized_counts(&mut counts, total_count, &mut target_sum) {
        total_count = finite.iter().map(|name| counts[name]).sum();
    }
    let average = if total_count > 0.0 {
        target_sum / total_count
    } else {
        0.0
    };
    let dominant = if total_count > 0.0 {
        let max_count = finite
            .iter()
            .map(|name| counts[name])
            .max_by(f64::total_cmp)?;
        (max_count / total_count >= 0.95)
            .then(|| {
                finite
                    .iter()
                    .find(|name| counts[*name] == max_count)
                    .cloned()
            })
            .flatten()
    } else {
        None
    };
    let integer_counts = finite
        .iter()
        .map(|name| (name.clone(), counts[name].max(0.0) as usize))
        .collect::<BTreeMap<_, _>>();
    let capacity = integer_counts.values().sum::<usize>();
    if capacity == 0 {
        return Some(Vec::new());
    }
    let mut observations = Vec::with_capacity(capacity);
    let mut ranges = Vec::<(usize, usize, f64, f64)>::new();
    for name in &finite {
        let count = integer_counts[name].min(capacity - observations.len());
        if count == 0 {
            continue;
        }
        let (lower, upper) = bucket_bounds(name, &finite)?;
        let width = upper - lower;
        let midpoint = (lower + upper) / 2.0;
        let learned_mean = statistics
            .get(name)
            .and_then(BucketStatistics::estimated_mean)
            .filter(|mean| *mean > lower && *mean < upper);
        let learned_variance = statistics
            .get(name)
            .and_then(BucketStatistics::estimated_variance);
        let generated = if let (Some(mean), Some(variance)) = (learned_mean, learned_variance)
            && variance > 0.0
        {
            let std = variance.sqrt();
            let spread_coverage = 4.0 * std / width;
            let mean_offset = (mean - midpoint).abs() / width;
            if spread_coverage < 0.01 {
                generate_f3(count, lower, upper, mean, variance)
            } else if spread_coverage < 0.2 && mean_offset < 0.3 {
                generate_blended(count, lower, upper, mean, std)
            } else {
                generate_variance_aware(count, lower, upper, mean, std)
            }
        } else {
            let mut center = learned_mean.unwrap_or(midpoint);
            if dominant.as_ref() == Some(name) && average > lower && average < upper {
                center = average;
            }
            let shift = center - midpoint;
            (0..count)
                .map(|index| {
                    let fraction = (index as f64 + 0.5) / count as f64;
                    (lower + width * fraction + shift).clamp(lower, upper)
                })
                .collect()
        };
        let start = observations.len();
        observations.extend(generated);
        ranges.push((start, count, lower, upper));
    }

    let generated_sum = observations.iter().sum::<f64>();
    if generated_sum <= 0.0 || target_sum <= 0.0 {
        return Some(observations);
    }
    let discrepancy = target_sum - generated_sum;
    if discrepancy.abs() / target_sum < 0.001 {
        return Some(observations);
    }
    let range_count = ranges.len() as f64;
    for (start, count, lower, upper) in ranges {
        let bucket_sum = observations[start..start + count].iter().sum::<f64>();
        let weight = if generated_sum > 0.0 {
            bucket_sum / generated_sum
        } else {
            1.0 / range_count
        };
        let shift = (discrepancy * weight / count as f64)
            .clamp(-(upper - lower) * 0.4, (upper - lower) * 0.4);
        for value in &mut observations[start..start + count] {
            *value = (*value + shift).clamp(lower, upper);
        }
    }
    Some(observations)
}

fn bucket_bounds(name: &str, sorted_finite: &[String]) -> Option<(f64, f64)> {
    let index = sorted_finite
        .iter()
        .position(|candidate| candidate == name)?;
    let upper = name.parse::<f64>().ok()?;
    let lower = if index == 0 {
        0.0
    } else {
        sorted_finite[index - 1].parse::<f64>().ok()?
    };
    // The first finite bucket has no declared lower bound. Zero is a valid
    // implicit lower bound only when it does not exceed the upper bound;
    // otherwise there is no honest interval to materialize.
    (lower.is_finite() && upper.is_finite() && lower <= upper).then_some((lower, upper))
}

fn sorted_bucket_names(names: impl IntoIterator<Item = String>) -> Option<Vec<String>> {
    let mut names = names.into_iter().collect::<Vec<_>>();
    if names
        .iter()
        .any(|name| name != "+Inf" && name.parse::<f64>().is_err())
    {
        return None;
    }
    names.sort_by(|left, right| bucket_sort_value(left).total_cmp(&bucket_sort_value(right)));
    Some(names)
}

fn sorted_finite_bucket_names(names: impl IntoIterator<Item = String>) -> Option<Vec<String>> {
    // Parse each finite bound once; any non-finite or unparsable name
    // rejects the whole set.
    let mut keyed = names
        .into_iter()
        .filter(|name| name != "+Inf")
        .map(|name| {
            let bound = name.parse::<f64>().ok().filter(|bound| bound.is_finite())?;
            Some((bound, name))
        })
        .collect::<Option<Vec<_>>>()?;
    if keyed.is_empty() {
        return None;
    }
    keyed.sort_by(|(left, _), (right, _)| left.total_cmp(right));
    Some(keyed.into_iter().map(|(_, name)| name).collect())
}

fn bucket_sort_value(name: &str) -> f64 {
    if name == "+Inf" {
        f64::INFINITY
    } else {
        name.parse::<f64>().unwrap_or(f64::NAN)
    }
}

fn linear_percentile_sorted(values: &[f64], percentile: f64) -> f64 {
    let virtual_index = percentile / 100.0 * (values.len() - 1) as f64;
    let lower = virtual_index.floor() as usize;
    let upper = (lower + 1).min(values.len() - 1);
    values[lower] + (virtual_index - lower as f64) * (values[upper] - values[lower])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(entries: &[(&str, f64)]) -> BTreeMap<String, f64> {
        entries
            .iter()
            .map(|(name, value)| ((*name).to_string(), *value))
            .collect()
    }

    #[test]
    fn learner_requires_single_bucket_intervals_and_three_samples_for_variance() {
        let snapshots = (0..=3)
            .map(|index| HistogramSnapshot {
                timestamp_ns: index,
                sum: index as f64 * 2.0,
                count: index as f64 * 4.0,
                buckets: map(&[
                    ("0.5", index as f64 * 4.0),
                    ("1.0", index as f64 * 4.0),
                    ("+Inf", index as f64 * 4.0),
                ]),
            })
            .collect::<Vec<_>>();
        let statistics = accumulate_bucket_statistics(&snapshots);
        let first = &statistics["0.5"];
        assert_eq!(first.observation_count(), 12);
        assert_eq!(first.sample_count(), 3);
        assert_eq!(first.estimated_mean(), Some(0.5));
        assert_eq!(first.estimated_variance(), Some(0.0));
    }

    #[test]
    fn learned_schema_gaps_do_not_create_false_bucket_activity() {
        let snapshots = vec![
            HistogramSnapshot {
                timestamp_ns: 0,
                sum: 0.0,
                count: 0.0,
                buckets: map(&[("0.5", 0.0), ("+Inf", 0.0)]),
            },
            HistogramSnapshot {
                timestamp_ns: 1,
                sum: 1.0,
                count: 1.0,
                buckets: map(&[("0.5", 1.0), ("1.0", 1.0), ("+Inf", 1.0)]),
            },
        ];
        assert!(accumulate_bucket_statistics(&snapshots).is_empty());
    }

    #[test]
    fn estimator_matches_numpy_linear_golden_vector() {
        let buckets = map(&[("0.1", 20.0), ("0.5", 60.0), ("1.0", 90.0), ("+Inf", 100.0)]);
        let result = compute_estimated_percentiles(&buckets, &BTreeMap::new(), 45.0, 100).unwrap();
        let expected = [
            (1, 0.0),
            (5, 0.019_503_521_126_760_567),
            (10, 0.044_253_521_126_760_564),
            (25, 0.106_390_845_070_422_57),
            (50, 0.353_521_126_760_563_4),
            (75, 0.629_636_150_234_741_7),
            (90, 0.887_922_535_211_268_6),
            (95, 1.449_999_999_999_999_7),
            (99, 1.890_000_000_000_000_6),
        ];
        for (percentile, expected) in expected {
            assert!(
                (result[&percentile] - expected).abs() < 1e-12,
                "p{percentile}: {} != {expected}",
                result[&percentile]
            );
        }
    }

    #[test]
    fn one_inf_observation_absorbs_the_back_calculated_sum() {
        let result = compute_estimated_percentiles(
            &map(&[("0.001", 1.0), ("+Inf", 2.0)]),
            &BTreeMap::new(),
            100_000.0,
            2,
        )
        .unwrap();
        assert!(result[&99] > 1_000.0);
    }

    #[test]
    fn variance_strategy_paths_match_numpy_golden_vector() {
        let mut statistics = BTreeMap::new();
        for (bucket, means) in [
            ("0.1", [0.05, 0.0501, 0.0499]),
            ("1.0", [0.54, 0.55, 0.56]),
            ("10.0", [5.0, 7.0, 9.0]),
        ] {
            let snapshots = std::iter::once((0_usize, 0.0))
                .chain(
                    means
                        .into_iter()
                        .enumerate()
                        .map(|(index, mean)| (index + 1, mean * 10.0)),
                )
                .scan(0.0, |sum, (index, delta)| {
                    *sum += delta;
                    Some(HistogramSnapshot {
                        timestamp_ns: index as i64,
                        sum: *sum,
                        count: (index * 10) as f64,
                        buckets: map(&[
                            (bucket, (index * 10) as f64),
                            ("+Inf", (index * 10) as f64),
                        ]),
                    })
                })
                .collect::<Vec<_>>();
            statistics.extend(accumulate_bucket_statistics(&snapshots));
        }
        let result = compute_estimated_percentiles(
            &map(&[
                ("0.1", 30.0),
                ("1.0", 70.0),
                ("10.0", 95.0),
                ("+Inf", 100.0),
            ]),
            &statistics,
            180.0,
            100,
        )
        .unwrap();
        let expected = [
            (1, 0.029_202_474_272_917_767),
            (5, 0.029_202_474_272_917_767),
            (10, 0.029_202_474_272_917_767),
            (25, 0.029_202_474_272_917_767),
            (50, 0.321_225_932_098_367_1),
            (75, 1.009_948_884_878_778),
            (90, 6.103_795_539_515_114),
            (95, 7.415_805_762_539_349),
            (99, 17.525_000_000_000_013),
        ];
        for (percentile, expected) in expected {
            assert!(
                (result[&percentile] - expected).abs() < 1e-12,
                "p{percentile}: {} != {expected}",
                result[&percentile]
            );
        }
    }

    #[test]
    fn signed_and_non_finite_bucket_bounds_return_none_without_unwinding() {
        let signed = map(&[("-1", 1.0), ("2", 2.0), ("+Inf", 2.0)]);
        let signed_result = std::panic::catch_unwind(|| {
            compute_estimated_percentiles(&signed, &BTreeMap::new(), 0.5, 2)
        });
        assert!(
            matches!(signed_result, Ok(None)),
            "an active negative first bucket has no known lower bound"
        );

        let non_finite = map(&[("NaN", 1.0), ("+Inf", 2.0)]);
        let non_finite_result = std::panic::catch_unwind(|| {
            compute_estimated_percentiles(&non_finite, &BTreeMap::new(), 0.5, 2)
        });
        assert!(matches!(non_finite_result, Ok(None)));
    }

    #[test]
    fn zero_upper_bound_bucket_retains_finite_estimates() {
        let buckets = map(&[("0", 1.0), ("1", 2.0), ("+Inf", 2.0)]);
        let result = compute_estimated_percentiles(&buckets, &BTreeMap::new(), 0.5, 2)
            .expect("a zero-width first bucket is a valid point estimate");
        assert!(result.values().all(|value| value.is_finite()));
        assert_eq!(result[&50], 0.25);
        assert_eq!(result[&99], 0.495);
    }

    #[test]
    fn zero_sum_and_invalid_inputs_are_explicit() {
        let buckets = map(&[("1.0", 100.0), ("+Inf", 100.0)]);
        assert!(compute_estimated_percentiles(&buckets, &BTreeMap::new(), f64::NAN, 100).is_none());
        assert!(compute_estimated_percentiles(&buckets, &BTreeMap::new(), -1.0, 100).is_none());
        assert!(compute_estimated_percentiles(&buckets, &BTreeMap::new(), 1.0, 0).is_none());
        assert!(
            compute_estimated_percentiles(&buckets, &BTreeMap::new(), 0.0, 100)
                .unwrap()
                .values()
                .all(|value| *value == 0.0)
        );
    }

    #[test]
    fn estimator_caps_materialized_observations() {
        // The estimator materializes one observation per unit count, so the cap
        // is the resource bound. Assert that bound through the production
        // generation path: `compute_estimated_percentiles` estimates from
        // `materialize_observations`, and both of that path's cap applications
        // must hold. A helper-only assertion passes when the production calls
        // are removed, so the length of the production vector is the oracle.
        //
        // `+Inf` carries observations here (10M cumulative, 5M of them beyond
        // the finite bucket), so the outer cap is load-bearing for the infinite
        // bucket's observation count as well as for the finite ones.
        let hostile = map(&[("1.0", 5_000_000.0), ("+Inf", 10_000_000.0)]);
        let observations = materialize_observations(&hostile, &BTreeMap::new(), 5_000_000.0)
            .expect("the capped estimator still answers for a hostile scrape");
        assert!(
            !observations.is_empty(),
            "the hostile fixture must actually materialize observations"
        );
        assert!(
            observations.len() as f64 <= MAX_OBSERVATIONS,
            "the production path must bound materialized observations: {} > {MAX_OBSERVATIONS}",
            observations.len()
        );
        // The public entry point still reports percentiles for the same input.
        assert!(
            compute_estimated_percentiles(&hostile, &BTreeMap::new(), 5_000_000.0, 10_000_000)
                .is_some()
        );

        // Helper-level coverage of the scaling itself, retained alongside the
        // production-path bound above.
        let mut counts = map(&[("1.0", 10_000_000.0), ("+Inf", 10_000_000.0)]);
        let mut total_sum = 5_000_000.0;
        let total_count = counts.values().sum::<f64>();
        assert!(
            cap_materialized_counts(&mut counts, total_count, &mut total_sum),
            "a count above the ceiling must be capped"
        );
        let bounded = counts.values().sum::<f64>();
        assert!(
            bounded <= MAX_OBSERVATIONS,
            "the cap must bound materialized observations: {bounded} > {MAX_OBSERVATIONS}"
        );
        // A count already inside the ceiling is left untouched.
        let mut small = map(&[("1.0", 10.0)]);
        let mut small_sum = 5.0;
        assert!(!cap_materialized_counts(&mut small, 10.0, &mut small_sum));
        assert_eq!(small_sum, 5.0);
        assert_eq!(small["1.0"], 10.0);
        // A NaN count takes the no-op branch, matching the strict
        // `total_count > MAX_OBSERVATIONS` predicate instead of scaling by NaN.
        let mut nan_counts = map(&[("1.0", 10.0)]);
        let mut nan_sum = 5.0;
        assert!(!cap_materialized_counts(
            &mut nan_counts,
            f64::NAN,
            &mut nan_sum
        ));
        assert_eq!(nan_sum, 5.0);
        assert_eq!(nan_counts["1.0"], 10.0);
    }
}
