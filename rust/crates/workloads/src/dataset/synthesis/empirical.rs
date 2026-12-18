// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Data-learned empirical distribution sampler.
//!
//! Implements `aiperf.dataset.synthesis.EmpiricalSampler`: learn the
//! sorted distinct observations and their observed
//! frequencies, then redraw from that distribution on the derived
//! `dataset.synthesis.empirical_sampler` stream (pinned ai-dynamo/aiperf @ ea6756d171).
//!
//! Draws are byte-exact with the oracle. `numpy`'s `Generator.choice(p=...)`
//! normalizes the counts into a cumulative distribution and maps one
//! `next_double()` per draw through `cdf.searchsorted(..., side='right')`;
//! [`aiperf_core::rng::RandomGenerator::numpy_choice_weighted`] already implements
//! that path, so this module owns only the learning step (`np.unique` plus
//! `counts / counts.sum()`), the value typing, and the statistics. The stream
//! is pinned to the Python-parity backend rather than the runtime-selected
//! one, matching [`crate::dataset::synthesis::random_range`]: reproducing the oracle's draws is the
//! contract here, not a backend preference.
//!
//! Non-finite observations are rejected at construction. The oracle would learn
//! a `NaN` or infinite point and sample it back out; a distribution that can
//! emit a non-finite value is a defect, so the native port fails closed.
//!
//! Two edges sit outside the byte-exact claim. Mixed `-0.0`/`+0.0` observations
//! group together on both sides, but which sign survives deduplication is
//! implementation-defined — the oracle sorts with an unstable introsort, this
//! module with a stable sort — so a draw can return `-0.0` where the oracle
//! returns `0.0`. And an empty observation set learns the oracle's integer
//! point `0`, while the typed port returns `T::ZERO`, which is `0.0` for
//! `EmpiricalSampler<f64>`. The learned mean is not affected by the `-0.0`
//! edge: `numpy`'s `pairwise_sum` also starts its short-input fold from `+0.0`
//! (`loops_utils.h`: `@type@ res = 0.;`), so a `-0.0`-only distribution reports
//! a `+0.0` mean on both sides.
//!
//! Every draw rebuilds the normalized cumulative distribution, exactly as the
//! oracle's `Generator.choice(p=...)` does, so [`EmpiricalSampler::sample`]
//! costs one allocation per draw. [`EmpiricalSampler::sample_batch`] amortizes
//! it; a hot path should use the batch form rather than caching a distribution
//! here, which would fork the pinned draw semantics.

use std::cmp::Ordering;

use crate::dataset::error::{DatasetError, Result};
use aiperf_core::rng::namespace::DATASET_SYNTHESIS_EMPIRICAL_SAMPLER;
use aiperf_core::rng::{PythonRandomGenerator, RandomGenerator, RngRoot};

mod sealed {
    /// Prevents [`super::EmpiricalValue`] implementations outside this module.
    pub trait Sealed {}

    impl Sealed for i64 {}
    impl Sealed for f64 {}
}

/// A value an [`EmpiricalSampler`] can learn and redraw.
///
/// Implemented for the oracle's two accepted observation types, `list[int]`
/// and `list[float]`. The trait is sealed: [`EmpiricalSampler`] relies on
/// [`EmpiricalValue::compare`] being a total order over finite values to group
/// observations, so an outside implementation could silently corrupt the
/// learned distribution.
pub trait EmpiricalValue: sealed::Sealed + Copy + PartialEq {
    /// The value the oracle substitutes when there is nothing to learn from
    /// (`np.array([0])`).
    const ZERO: Self;

    /// Whether this value can be a distribution point.
    fn is_finite(self) -> bool;

    /// Ordering used by `np.unique`'s sort.
    ///
    /// Returns `None` only for a pair `numpy` leaves unordered, which
    /// construction rejects before sorting.
    fn compare(self, other: Self) -> Option<Ordering>;

    /// Widening used by [`EmpiricalSampler::stats`].
    fn as_f64(self) -> f64;
}

impl EmpiricalValue for i64 {
    const ZERO: Self = 0;

    fn is_finite(self) -> bool {
        true
    }

    fn compare(self, other: Self) -> Option<Ordering> {
        Some(self.cmp(&other))
    }

    fn as_f64(self) -> f64 {
        self as f64
    }
}

impl EmpiricalValue for f64 {
    const ZERO: Self = 0.0;

    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }

    fn compare(self, other: Self) -> Option<Ordering> {
        self.partial_cmp(&other)
    }

    fn as_f64(self) -> f64 {
        self
    }
}

/// Statistics about the learned distribution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EmpiricalSamplerStats {
    /// Smallest observed value.
    pub min: f64,
    /// Largest observed value.
    pub max: f64,
    /// Frequency-weighted mean of the distinct values.
    pub mean: f64,
    /// Median of the distinct values.
    pub median: f64,
    /// Number of distinct observed values.
    pub num_unique: usize,
}

/// Samples values from an empirical distribution learned from observations.
pub struct EmpiricalSampler<T: EmpiricalValue> {
    values: Vec<T>,
    probs: Vec<f64>,
    rng: PythonRandomGenerator,
}

impl<T: EmpiricalValue> EmpiricalSampler<T> {
    /// Learn the distribution of `data` and derive its draw stream from `root`.
    ///
    /// An empty observation set learns the oracle's single point `0` with
    /// probability `1`.
    pub fn new(data: &[T], root: RngRoot) -> Result<Self> {
        let (values, probs) = learn(data)?;
        Ok(Self {
            values,
            probs,
            rng: root.derive_generator(DATASET_SYNTHESIS_EMPIRICAL_SAMPLER),
        })
    }

    /// Distinct observed values in ascending order.
    pub fn values(&self) -> &[T] {
        &self.values
    }

    /// Observation frequency of each entry in [`Self::values`].
    pub fn probabilities(&self) -> &[f64] {
        &self.probs
    }

    /// Draw one value from the learned distribution.
    pub fn sample(&mut self) -> Result<T> {
        let index = self
            .rng
            .numpy_choice_weighted(&self.probs)
            .map_err(|error| DatasetError::Validation(error.to_string()))?;
        Ok(self.values[index])
    }

    /// Draw `size` values from the learned distribution, in draw order.
    pub fn sample_batch(&mut self, size: usize) -> Result<Vec<T>> {
        let indices = self
            .rng
            .numpy_choice_weighted_batch(&self.probs, size)
            .map_err(|error| DatasetError::Validation(error.to_string()))?;
        Ok(indices
            .into_iter()
            .map(|index| self.values[index])
            .collect())
    }

    /// Statistics over the learned distinct values.
    pub fn stats(&self) -> EmpiricalSamplerStats {
        let weighted: Vec<f64> = self
            .values
            .iter()
            .zip(&self.probs)
            .map(|(value, prob)| value.as_f64() * prob)
            .collect();
        let mean = pairwise_sum(&weighted) / pairwise_sum(&self.probs);
        let count = self.values.len();
        let median = if count % 2 == 1 {
            self.values[count / 2].as_f64()
        } else {
            (self.values[count / 2 - 1].as_f64() + self.values[count / 2].as_f64()) / 2.0
        };
        EmpiricalSamplerStats {
            min: self.values[0].as_f64(),
            max: self.values[count - 1].as_f64(),
            mean,
            median,
            num_unique: count,
        }
    }
}

/// `np.unique(data, return_counts=True)` followed by `counts / counts.sum()`.
fn learn<T: EmpiricalValue>(data: &[T]) -> Result<(Vec<T>, Vec<f64>)> {
    if data.is_empty() {
        return Ok((vec![T::ZERO], vec![1.0]));
    }
    if let Some(value) = data.iter().find(|value| !value.is_finite()) {
        return Err(DatasetError::Validation(format!(
            "empirical sampler observations must be finite; got {}",
            value.as_f64()
        )));
    }
    let mut sorted = data.to_vec();
    // Finite values are totally ordered, so the comparator never sees an
    // unordered pair; `Equal` is the unreachable fallback.
    sorted.sort_by(|a, b| a.compare(*b).unwrap_or(Ordering::Equal));
    let mut values = Vec::new();
    let mut counts = Vec::new();
    for run in sorted.chunk_by(|a, b| a == b) {
        values.push(run[0]);
        counts.push(run.len() as u64);
    }
    let total: u64 = counts.iter().sum();
    let probs = counts
        .iter()
        .map(|count| *count as f64 / total as f64)
        .collect();
    Ok((values, probs))
}

/// `numpy`'s `pairwise_sum_FLOAT` (`numpy/_core/src/umath/loops_utils.h`), the
/// summation `ndarray.sum()` uses for `float64`.
///
/// The weighted mean is `sum(values * probs) / sum(probs)`, so reproducing the
/// oracle's summation order is what makes the result bit-identical instead of
/// differing in the last place.
fn pairwise_sum(values: &[f64]) -> f64 {
    /// `PW_BLOCKSIZE`: above this the sum splits recursively.
    const BLOCK: usize = 128;

    let len = values.len();
    if len < 8 {
        return values.iter().fold(0.0, |acc, value| acc + value);
    }
    if len <= BLOCK {
        let mut accumulators = [0.0_f64; 8];
        accumulators.copy_from_slice(&values[..8]);
        let mut index = 8;
        while index < len - (len % 8) {
            for (accumulator, value) in accumulators.iter_mut().zip(&values[index..index + 8]) {
                *accumulator += value;
            }
            index += 8;
        }
        let mut sum = ((accumulators[0] + accumulators[1]) + (accumulators[2] + accumulators[3]))
            + ((accumulators[4] + accumulators[5]) + (accumulators[6] + accumulators[7]));
        for value in &values[index..] {
            sum += value;
        }
        return sum;
    }
    let mut split = len / 2;
    split -= split % 8;
    pairwise_sum(&values[..split]) + pairwise_sum(&values[split..])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Oracle vectors captured from the byte-identical Python
    /// `EmpiricalSampler` (`sha256 d54457f9e20482522b5fe259c78a2472dfe1acaac7d90ddc82d169355a228192`)
    /// running on numpy 2.5.4 / CPython 3.12.16. Every draw below is one
    /// `Generator.choice(p=...)` call on the derived
    /// `dataset.synthesis.empirical_sampler` stream (pinned ai-dynamo/aiperf @ ea6756d171).
    fn bits(value: f64) -> u64 {
        value.to_bits()
    }

    #[test]
    fn integer_observations_match_the_oracle_draw_sequence() {
        let data: [i64; 7] = [100, 200, 150, 300, 250, 100, 200];
        let mut sampler = EmpiricalSampler::new(&data, RngRoot::new(Some(42))).unwrap();
        assert_eq!(sampler.values(), &[100, 150, 200, 250, 300]);
        assert_eq!(
            sampler.probabilities(),
            &[2.0 / 7.0, 1.0 / 7.0, 2.0 / 7.0, 1.0 / 7.0, 1.0 / 7.0]
        );
        let singles: Vec<i64> = (0..12).map(|_| sampler.sample().unwrap()).collect();
        assert_eq!(
            singles,
            [200, 200, 300, 100, 150, 200, 300, 150, 100, 200, 100, 250]
        );
        assert_eq!(
            sampler.sample_batch(8).unwrap(),
            [200, 300, 100, 150, 250, 200, 150, 100]
        );

        let stats = sampler.stats();
        assert_eq!(stats.min, 100.0);
        assert_eq!(stats.max, 300.0);
        assert_eq!(bits(stats.mean), 4_640_738_257_095_023_471);
        assert_eq!(bits(stats.median), 4_641_240_890_982_006_784);
        assert_eq!(stats.num_unique, 5);
    }

    #[test]
    fn float_observations_match_the_oracle_draw_sequence() {
        let data = [0.5, 1.25, 0.5, 2.75, 1.25, 1.25];
        let mut sampler = EmpiricalSampler::new(&data, RngRoot::new(Some(7))).unwrap();
        assert_eq!(sampler.values(), &[0.5, 1.25, 2.75]);
        let singles: Vec<f64> = (0..10).map(|_| sampler.sample().unwrap()).collect();
        assert_eq!(
            singles,
            [0.5, 0.5, 2.75, 0.5, 0.5, 0.5, 1.25, 0.5, 0.5, 2.75]
        );
        assert_eq!(
            sampler.sample_batch(6).unwrap(),
            [0.5, 1.25, 2.75, 0.5, 0.5, 0.5]
        );

        let stats = sampler.stats();
        assert_eq!(stats.min, 0.5);
        assert_eq!(stats.max, 2.75);
        assert_eq!(bits(stats.mean), 4_608_308_318_706_860_033);
        assert_eq!(bits(stats.median), 4_608_308_318_706_860_032);
        assert_eq!(stats.num_unique, 3);
    }

    #[test]
    fn negative_float_observations_match_the_oracle_draw_sequence() {
        let data = [-2.5, 0.0, 3.75, -2.5, 10.5];
        let mut sampler = EmpiricalSampler::new(&data, RngRoot::new(Some(99))).unwrap();
        assert_eq!(sampler.values(), &[-2.5, 0.0, 3.75, 10.5]);
        let singles: Vec<f64> = (0..10).map(|_| sampler.sample().unwrap()).collect();
        assert_eq!(
            singles,
            [10.5, -2.5, -2.5, -2.5, -2.5, -2.5, 10.5, 10.5, 10.5, -2.5]
        );
        assert_eq!(
            sampler.sample_batch(5).unwrap(),
            [-2.5, 10.5, 0.0, 0.0, -2.5]
        );

        let stats = sampler.stats();
        assert_eq!(stats.min, -2.5);
        assert_eq!(stats.max, 10.5);
        assert_eq!(bits(stats.mean), 4_611_010_478_483_282_330);
        assert_eq!(bits(stats.median), 4_611_123_068_473_966_592);
        assert_eq!(stats.num_unique, 4);
    }

    #[test]
    fn empty_and_single_observation_sets_match_the_oracle() {
        let mut empty: EmpiricalSampler<i64> =
            EmpiricalSampler::new(&[], RngRoot::new(Some(42))).unwrap();
        assert_eq!(empty.values(), &[0]);
        assert_eq!(empty.probabilities(), &[1.0]);
        assert_eq!(
            (0..3).map(|_| empty.sample().unwrap()).collect::<Vec<_>>(),
            [0, 0, 0]
        );
        assert_eq!(empty.sample_batch(4).unwrap(), [0, 0, 0, 0]);
        let stats = empty.stats();
        assert_eq!(
            stats,
            EmpiricalSamplerStats {
                min: 0.0,
                max: 0.0,
                mean: 0.0,
                median: 0.0,
                num_unique: 1,
            }
        );

        let mut single = EmpiricalSampler::new(&[42_i64], RngRoot::new(Some(42))).unwrap();
        assert_eq!(
            (0..3).map(|_| single.sample().unwrap()).collect::<Vec<_>>(),
            [42, 42, 42]
        );
        assert_eq!(single.stats().mean, 42.0);
        assert_eq!(single.stats().num_unique, 1);
    }

    #[test]
    fn wide_observation_sets_match_the_oracle_pairwise_mean() {
        // 40 distinct values exercise numpy's eight-accumulator block sum.
        let data: Vec<i64> = (0..40).map(|i| i * 3 + (i % 5)).collect();
        let mut sampler = EmpiricalSampler::new(&data, RngRoot::new(Some(2024))).unwrap();
        assert_eq!(
            (0..8)
                .map(|_| sampler.sample().unwrap())
                .collect::<Vec<_>>(),
            [4, 4, 12, 76, 31, 46, 0, 83]
        );
        let stats = sampler.stats();
        assert_eq!(bits(stats.mean), 4_633_711_435_354_996_736);
        assert_eq!(bits(stats.median), 4_633_711_435_354_996_736);
        assert_eq!(stats.num_unique, 40);

        // 400 distinct values exercise the recursive pairwise split.
        let data: Vec<i64> = (0..400).map(|i| i * 7 + (i % 11)).collect();
        let mut sampler = EmpiricalSampler::new(&data, RngRoot::new(Some(2025))).unwrap();
        assert_eq!(
            (0..8)
                .map(|_| sampler.sample().unwrap())
                .collect::<Vec<_>>(),
            [1073, 2727, 1410, 1134, 571, 749, 1235, 263]
        );
        let stats = sampler.stats();
        assert_eq!(bits(stats.mean), 4_653_878_523_700_036_241);
        assert_eq!(bits(stats.median), 4_653_863_284_468_875_264);
        assert_eq!(stats.num_unique, 400);
    }

    #[test]
    fn non_finite_observations_fail_closed() {
        let cases: [&[f64]; 3] = [&[f64::NAN], &[f64::INFINITY], &[1.0, f64::NEG_INFINITY]];
        for data in cases {
            let error = EmpiricalSampler::new(data, RngRoot::new(Some(1)))
                .err()
                .expect("non-finite observations are rejected");
            assert!(
                error.to_string().contains("must be finite"),
                "unexpected error: {error}"
            );
        }
    }

    /// `numpy`'s `pairwise_sum` starts its `< 8`-value fold from `+0.0`
    /// (`loops_utils.h`: `@type@ res = 0.;`), so a distribution learned only
    /// from `-0.0` reports a `+0.0` mean on both sides. Pinning the sign keeps
    /// a future fold-start change from silently diverging from the oracle.
    #[test]
    fn mean_of_a_negative_zero_only_distribution_is_positive_zero() {
        let sampler = EmpiricalSampler::new(&[-0.0_f64], RngRoot::new(Some(42))).unwrap();
        let stats = sampler.stats();
        assert!(stats.mean.is_sign_positive(), "{:?}", stats.mean);
        assert_eq!(bits(stats.mean), bits(0.0));
    }

    #[test]
    fn pairwise_sum_sequential_branch_folds_left_to_right() {
        // Order-sensitive values: reordering the sum changes the result, so
        // this pins the `len < 8` branch's left-to-right fold rather than a
        // sum that happens to be exact under any order. The block and
        // recursive branches are pinned by the 40- and 400-distinct-value
        // oracle means above.
        for len in 0..8 {
            let values: Vec<f64> = (0..len).map(|index| 0.1 * (index as f64 + 1.0)).collect();
            let sequential = values.iter().fold(0.0, |acc, value| acc + value);
            assert_eq!(pairwise_sum(&values), sequential, "len {len}");
        }
    }
}
