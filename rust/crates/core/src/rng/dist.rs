// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sampling distributions backed by generic RNG capabilities.
//!
//! These types implement the distribution control flow: post-draw clamping and
//! integer ceiling; normal, log-normal, multimodal, and empirical raw sampling;
//! and cumulative probabilities, right-side search, and batch validation.

use crate::rng::error::{Result, RngError};
use crate::rng::generator::{RustRandomGenerator, positive_integer_from_f64};
use crate::rng::random_generator::RandomGenerator;

const PROBABILITY_SUM_REL_TOLERANCE: f64 = 1.0e-6;
const PROBABILITY_SUM_ABS_TOLERANCE: f64 = 1.0e-6;

/// Random operations required by workload distributions.
///
/// Any [`RandomGenerator`] implementer automatically satisfies this seam without
/// dynamic dispatch on the hot path.
pub trait SamplingRng {
    /// Draw a uniform value from `[0, 1)`.
    fn random(&mut self) -> f64;

    /// Draw `size` uniform values from `[0, 1)`.
    fn random_batch(&mut self, size: usize) -> Vec<f64> {
        (0..size).map(|_| self.random()).collect()
    }

    /// Draw from a bounded normal distribution.
    fn sample_normal(&mut self, mean: f64, stddev: f64, lower: f64, upper: f64) -> Result<f64>;

    /// Draw from a normal distribution truncated at zero.
    fn sample_positive_normal(&mut self, mean: f64, stddev: f64) -> Result<f64>;

    /// Draw a positive integer from a normal distribution truncated at zero.
    fn sample_positive_normal_integer(&mut self, mean: f64, stddev: f64) -> Result<i64>;
}

impl<R: RandomGenerator + ?Sized> SamplingRng for R {
    fn random(&mut self) -> f64 {
        RandomGenerator::random(self)
    }

    fn random_batch(&mut self, size: usize) -> Vec<f64> {
        RandomGenerator::random_batch(self, size)
    }

    fn sample_normal(&mut self, mean: f64, stddev: f64, lower: f64, upper: f64) -> Result<f64> {
        RandomGenerator::sample_normal(self, mean, stddev, lower, upper)
    }

    fn sample_positive_normal(&mut self, mean: f64, stddev: f64) -> Result<f64> {
        RandomGenerator::sample_positive_normal(self, mean, stddev)
    }

    fn sample_positive_normal_integer(&mut self, mean: f64, stddev: f64) -> Result<i64> {
        RandomGenerator::sample_positive_normal_integer(self, mean, stddev)
    }
}

/// Sampling contract implemented by every configured value distribution.
///
/// `R` is generic because sampling is a hot path. The closed five-way
/// [`SamplingDistribution`] enum is the configuration adapter; consumers that
/// provide another distribution can program against this trait directly.
pub trait DistributionSampler<R: SamplingRng + ?Sized = RustRandomGenerator> {
    /// Draw one bounded sample.
    fn sample(&self, rng: &mut R) -> Result<f64>;

    /// Draw one sample and return `max(1, ceil(sample))`. Bounded built-in
    /// distributions override this to respect their integer bounds.
    fn sample_int(&self, rng: &mut R) -> Result<i64> {
        positive_integer_from_f64(self.sample(rng)?.ceil(), "distribution integer sample")
    }

    /// Unclamped analytic expected value.
    fn expected_value(&self) -> f64;
}

/// Sampling contract implemented by sequence-length sources.
///
/// The trait leaves room for dataset-backed or graph-backed sequence sources
/// while [`SequenceLengthDistribution`] remains the concrete percentage model.
pub trait SequenceSampler<R: SamplingRng + ?Sized = RustRandomGenerator> {
    /// Draw one `(ISL, OSL)` pair.
    fn sample(&self, rng: &mut R) -> Result<(i64, i64)>;

    /// Draw `batch_size` `(ISL, OSL)` pairs.
    fn sample_batch(&self, rng: &mut R, batch_size: usize) -> Result<Vec<(i64, i64)>>;
}

/// A weighted component in a [`MultimodalDistribution`].
#[derive(Clone, Debug, PartialEq)]
pub struct PeakEntry {
    /// Distribution sampled when this peak is selected.
    distribution: SamplingDistribution,
    /// Relative non-negative weight.
    weight: f64,
}

impl PeakEntry {
    pub fn new(distribution: SamplingDistribution, weight: f64) -> Result<Self> {
        validate_weight(weight, "peak weight")?;
        Ok(Self {
            distribution,
            weight,
        })
    }

    /// Distribution sampled when this peak is selected.
    pub const fn distribution(&self) -> &SamplingDistribution {
        &self.distribution
    }

    /// Relative non-negative weight.
    pub const fn weight(&self) -> f64 {
        self.weight
    }
}

/// A weighted value in an [`EmpiricalDistribution`].
#[derive(Clone, Debug, PartialEq)]
pub struct EmpiricalPoint {
    /// The discrete sampled value.
    value: f64,
    /// Relative positive weight.
    weight: f64,
}

impl EmpiricalPoint {
    pub fn new(value: f64, weight: f64) -> Result<Self> {
        validate_finite(value, "empirical value")?;
        validate_weight(weight, "empirical weight")?;
        if weight <= 0.0 {
            return Err(RngError::InvalidWeights {
                reason: "empirical weights must be positive",
            });
        }
        Ok(Self { value, weight })
    }

    /// Discrete sampled value.
    pub const fn value(&self) -> f64 {
        self.value
    }

    /// Relative positive weight.
    pub const fn weight(&self) -> f64 {
        self.weight
    }
}

/// A constant-valued distribution.
#[derive(Clone, Debug, PartialEq)]
pub struct FixedDistribution {
    /// Constant value returned by every raw sample.
    pub value: f64,
    /// Optional inclusive lower clamp.
    pub min: Option<f64>,
    /// Optional inclusive upper clamp.
    pub max: Option<f64>,
}

impl FixedDistribution {
    pub fn new(value: f64) -> Result<Self> {
        validate_finite(value, "fixed value")?;
        Ok(Self {
            value,
            min: None,
            max: None,
        })
    }
}

/// Positive normal distribution parameterized by mean and stddev.
#[derive(Clone, Debug, PartialEq)]
pub struct NormalDistribution {
    /// Mean of the normal distribution.
    pub mean: f64,
    /// Standard deviation. Zero is deterministic.
    pub stddev: f64,
    /// Optional inclusive lower clamp.
    pub min: Option<f64>,
    /// Optional inclusive upper clamp.
    pub max: Option<f64>,
}

impl NormalDistribution {
    pub fn new(mean: f64, stddev: f64) -> Result<Self> {
        if mean < 0.0 {
            return Err(RngError::InvalidParameter {
                what: "normal mean",
                value: mean,
            });
        }
        validate_finite(mean, "normal mean")?;
        if stddev < 0.0 {
            return Err(RngError::InvalidParameter {
                what: "normal stddev",
                value: stddev,
            });
        }
        validate_finite(stddev, "normal stddev")?;
        Ok(Self {
            mean,
            stddev,
            min: None,
            max: None,
        })
    }
}

/// Log-normal distribution parameterized by real-space mean and median.
#[derive(Clone, Debug, PartialEq)]
pub struct LogNormalDistribution {
    /// Desired real-space mean.
    pub mean: f64,
    /// Desired median; must be `<= mean`.
    pub median: f64,
    /// Optional inclusive lower clamp.
    pub min: Option<f64>,
    /// Optional inclusive upper clamp.
    pub max: Option<f64>,
}

impl LogNormalDistribution {
    pub fn new(mean: f64, median: f64) -> Result<Self> {
        if mean <= 0.0 {
            return Err(RngError::InvalidParameter {
                what: "lognormal mean",
                value: mean,
            });
        }
        if median <= 0.0 {
            return Err(RngError::InvalidParameter {
                what: "lognormal median",
                value: median,
            });
        }
        validate_finite(mean, "lognormal mean")?;
        validate_finite(median, "lognormal median")?;
        if median > mean {
            return Err(RngError::InvalidParameter {
                what: "lognormal median",
                value: median,
            });
        }
        Ok(Self {
            mean,
            median,
            min: None,
            max: None,
        })
    }

    fn sigma(&self) -> f64 {
        if self.median >= self.mean {
            0.0
        } else {
            (2.0 * (self.mean / self.median).ln()).sqrt()
        }
    }
}

/// Weighted mixture of two or more distributions.
#[derive(Clone, Debug, PartialEq)]
pub struct MultimodalDistribution {
    /// Weighted peak list.
    peaks: Vec<PeakEntry>,
    cumulative_weights: Vec<f64>,
    total_weight: f64,
    /// Optional inclusive lower clamp.
    pub min: Option<f64>,
    /// Optional inclusive upper clamp.
    pub max: Option<f64>,
}

impl MultimodalDistribution {
    /// Requires at least two peaks.
    pub fn new(peaks: Vec<PeakEntry>) -> Result<Self> {
        if peaks.len() < 2 {
            return Err(RngError::EmptySequence { what: "peaks" });
        }
        let (cumulative_weights, total_weight) =
            cumulative_weights(peaks.iter().map(|peak| peak.weight).collect())?;
        Ok(Self {
            peaks,
            cumulative_weights,
            total_weight,
            min: None,
            max: None,
        })
    }

    /// Immutable weighted peaks.
    pub fn peaks(&self) -> &[PeakEntry] {
        &self.peaks
    }
}

/// Discrete weighted empirical distribution.
#[derive(Clone, Debug, PartialEq)]
pub struct EmpiricalDistribution {
    /// Weighted points to sample.
    points: Vec<EmpiricalPoint>,
    cumulative_weights: Vec<f64>,
    total_weight: f64,
    /// Optional inclusive lower clamp.
    pub min: Option<f64>,
    /// Optional inclusive upper clamp.
    pub max: Option<f64>,
}

impl EmpiricalDistribution {
    /// Requires at least one weighted point.
    pub fn new(points: Vec<EmpiricalPoint>) -> Result<Self> {
        if points.is_empty() {
            return Err(RngError::EmptySequence { what: "points" });
        }
        let (cumulative_weights, total_weight) =
            cumulative_weights(points.iter().map(|point| point.weight).collect())?;
        Ok(Self {
            points,
            cumulative_weights,
            total_weight,
            min: None,
            max: None,
        })
    }

    /// Immutable empirical points.
    pub fn points(&self) -> &[EmpiricalPoint] {
        &self.points
    }
}

/// Five-way sampling distribution used by AIPerf configuration.
#[derive(Clone, Debug, PartialEq)]
pub enum SamplingDistribution {
    /// Fixed value.
    Fixed(FixedDistribution),
    /// Positive normal.
    Normal(NormalDistribution),
    /// Log-normal.
    LogNormal(LogNormalDistribution),
    /// Weighted mixture of distributions.
    Multimodal(MultimodalDistribution),
    /// Discrete empirical points.
    Empirical(EmpiricalDistribution),
}

impl SamplingDistribution {
    pub fn fixed(value: f64) -> Result<Self> {
        Ok(Self::Fixed(FixedDistribution::new(value)?))
    }

    pub fn normal(mean: f64, stddev: f64) -> Result<Self> {
        Ok(Self::Normal(NormalDistribution::new(mean, stddev)?))
    }

    pub fn lognormal(mean: f64, median: f64) -> Result<Self> {
        Ok(Self::LogNormal(LogNormalDistribution::new(mean, median)?))
    }

    pub fn multimodal(peaks: Vec<PeakEntry>) -> Result<Self> {
        Ok(Self::Multimodal(MultimodalDistribution::new(peaks)?))
    }

    pub fn empirical(points: Vec<EmpiricalPoint>) -> Result<Self> {
        Ok(Self::Empirical(EmpiricalDistribution::new(points)?))
    }

    /// Applies validated optional inclusive bounds.
    pub fn with_bounds(mut self, min: Option<f64>, max: Option<f64>) -> Result<Self> {
        validate_bounds(min, max)?;
        match &mut self {
            Self::Fixed(d) => {
                d.min = min;
                d.max = max;
            }
            Self::Normal(d) => {
                d.min = min;
                d.max = max;
            }
            Self::LogNormal(d) => {
                d.min = min;
                d.max = max;
            }
            Self::Multimodal(d) => {
                d.min = min;
                d.max = max;
            }
            Self::Empirical(d) => {
                d.min = min;
                d.max = max;
            }
        }
        Ok(self)
    }

    /// Draw one sample, applying distribution-level bounds after the raw draw.
    pub fn sample_with<R: SamplingRng + ?Sized>(&self, rng: &mut R) -> Result<f64> {
        DistributionSampler::sample(self, rng)
    }

    /// Draw one sample, clamp it to the feasible positive integer bounds, and
    /// return `ceil(sample)` capped at `floor(max)` when a maximum is present.
    pub fn sample_int_with<R: SamplingRng + ?Sized>(&self, rng: &mut R) -> Result<i64> {
        DistributionSampler::sample_int(self, rng)
    }

    /// Draw one sample, applying distribution-level bounds after the raw draw.
    pub fn sample<R: SamplingRng + ?Sized>(&self, rng: &mut R) -> Result<f64> {
        self.sample_with(rng)
    }

    /// Draw one sample, clamp it to the feasible positive integer bounds, and
    /// return `ceil(sample)` capped at `floor(max)` when a maximum is present.
    pub fn sample_int<R: SamplingRng + ?Sized>(&self, rng: &mut R) -> Result<i64> {
        self.sample_int_with(rng)
    }

    /// Unclamped analytic expected value.
    pub fn expected_value(&self) -> f64 {
        DistributionSampler::<RustRandomGenerator>::expected_value(self)
    }

    /// The validated inclusive `(min, max)` bounds set by [`Self::with_bounds`].
    const fn bounds(&self) -> (Option<f64>, Option<f64>) {
        match self {
            Self::Fixed(d) => (d.min, d.max),
            Self::Normal(d) => (d.min, d.max),
            Self::LogNormal(d) => (d.min, d.max),
            Self::Multimodal(d) => (d.min, d.max),
            Self::Empirical(d) => (d.min, d.max),
        }
    }

    /// Clamp an integer drawn outside [`Self::sample_int`] (the oracle's
    /// `sample_positive_normal_integer` length draws) to the inclusive integer
    /// bounds `[ceil(min), floor(max)]`. `shift` re-expresses the value in the
    /// bounds' units first (a length drawn after subtracting server special
    /// tokens is clamped as the authored length, then shifted back). `floor`
    /// is the least legal drawn value (1 for a count, 0 for a delay, the
    /// prompt floor for an ISL body), so the bounds are intersected with the
    /// authored range `[floor + shift, i64::MAX]` and the result is never
    /// raised above `max` afterwards. A wide bound outside that range is
    /// nonbinding. Clamping after the draw consumes no randomness, so
    /// in-range and unbounded draws are unchanged.
    ///
    /// # Errors
    ///
    /// [`RngError::NoDrawableIntegerInBounds`] when that intersection is
    /// empty, whatever the drawn value: bounds with no integer
    /// (`min: 2.2, max: 2.8`), a `max` below `floor + shift`, or a `min`
    /// beyond `i64::MAX`.
    pub fn clamp_drawn_int(&self, value: i64, shift: i64, floor: i64) -> Result<i64> {
        let (min, max) = self.bounds();
        let least = floor.saturating_add(shift);
        let infeasible = || RngError::NoDrawableIntegerInBounds {
            least,
            lower: min.unwrap_or(f64::NEG_INFINITY),
            upper: max.unwrap_or(f64::INFINITY),
        };
        let (lower, upper) = integer_range(
            min.unwrap_or(f64::NEG_INFINITY),
            max.unwrap_or(f64::INFINITY),
        )
        .ok_or_else(infeasible)?;
        let lower = lower.max(least);
        if lower > upper {
            return Err(infeasible());
        }
        Ok(value
            .saturating_add(shift)
            .clamp(lower, upper)
            .saturating_sub(shift))
    }

    /// Integer stddev, matching Python's `_stddev_int` helper: only a `Normal` distribution
    /// carries a stddev at all — every other variant (`Fixed`, `LogNormal`, `Multimodal`,
    /// `Empirical`) reports 0, forcing the deterministic `round(mean)` branch of
    /// `sample_positive_normal_integer` rather than a Gaussian draw. Truncates toward zero,
    /// matching Python's `int()`.
    pub fn stddev_int(&self) -> i64 {
        match self {
            Self::Normal(distribution) => distribution.stddev as i64,
            Self::Fixed(_) | Self::LogNormal(_) | Self::Multimodal(_) | Self::Empirical(_) => 0,
        }
    }
}

/// `2^63`, the first value past `i64::MAX`; exactly representable as `f64`.
const I64_UPPER_EXCLUSIVE_AS_F64: f64 = 9_223_372_036_854_775_808.0;
/// `-2^63`, `i64::MIN`; exactly representable as `f64`.
const I64_MIN_AS_F64: f64 = -9_223_372_036_854_775_808.0;

/// The integers in `[ceil(lower), floor(upper)]` intersected with the `i64`
/// domain, or `None` when that intersection is empty. Bounds rounded inward
/// first, so a range with no integer (`[2.2, 2.8]`) is empty; a bound past
/// either end of the domain is nonbinding rather than saturating.
fn integer_range(lower: f64, upper: f64) -> Option<(i64, i64)> {
    let lower = lower.ceil().max(I64_MIN_AS_F64);
    let upper = upper.floor();
    if lower >= I64_UPPER_EXCLUSIVE_AS_F64 || lower > upper {
        return None;
    }
    // Both checks above prove `lower` is in `[-2^63, 2^63)`, so it converts
    // exactly; an `upper` at or past `2^63` spans the rest of the domain.
    let lower = lower as i64;
    let upper = if upper >= I64_UPPER_EXCLUSIVE_AS_F64 {
        i64::MAX
    } else {
        upper as i64
    };
    Some((lower, upper))
}

/// Positive-integer draw shared by every bounded distribution's `sample_int`:
/// the ceiled sample is clamped to the feasible integer range `[max(1,
/// ceil(min)), floor(max)]`, so `fixed(3.2)` with `max(3.8)` yields 3. An
/// infeasible range fails before the sample consumes the generator.
fn bounded_sample_int(
    min: Option<f64>,
    max: Option<f64>,
    sample: impl FnOnce() -> Result<f64>,
) -> Result<i64> {
    validate_bounds(min, max)?;
    // Intersect with the positive i64 output domain before converting bounds:
    // a very negative minimum or very large maximum need not constrain a draw.
    let (minimum, maximum) =
        integer_range(min.unwrap_or(1.0).max(1.0), max.unwrap_or(f64::INFINITY)).ok_or(
            RngError::NoIntegerInBounds {
                lower: min.unwrap_or(1.0),
                upper: max.unwrap_or(I64_UPPER_EXCLUSIVE_AS_F64),
            },
        )?;
    let sample = positive_integer_from_f64(sample()?.ceil(), "distribution integer sample")?;
    Ok(sample.clamp(minimum, maximum))
}

impl<R: SamplingRng + ?Sized> DistributionSampler<R> for FixedDistribution {
    fn sample(&self, _rng: &mut R) -> Result<f64> {
        Ok(clamp(self.value, (self.min, self.max)))
    }

    fn sample_int(&self, rng: &mut R) -> Result<i64> {
        bounded_sample_int(self.min, self.max, || {
            DistributionSampler::<R>::sample(self, rng)
        })
    }

    fn expected_value(&self) -> f64 {
        self.value
    }
}

impl<R: SamplingRng + ?Sized> DistributionSampler<R> for NormalDistribution {
    fn sample(&self, rng: &mut R) -> Result<f64> {
        let raw = if self.stddev <= 0.0 {
            self.mean
        } else {
            rng.sample_positive_normal(self.mean, self.stddev)?
        };
        Ok(clamp(raw, (self.min, self.max)))
    }

    fn sample_int(&self, rng: &mut R) -> Result<i64> {
        bounded_sample_int(self.min, self.max, || {
            DistributionSampler::<R>::sample(self, rng)
        })
    }

    fn expected_value(&self) -> f64 {
        self.mean
    }
}

impl<R: SamplingRng + ?Sized> DistributionSampler<R> for LogNormalDistribution {
    fn sample(&self, rng: &mut R) -> Result<f64> {
        let sigma = self.sigma();
        let raw = if sigma <= 0.0 {
            self.mean
        } else {
            rng.sample_normal(self.median.ln(), sigma, f64::NEG_INFINITY, f64::INFINITY)?
                .exp()
        };
        Ok(clamp(raw, (self.min, self.max)))
    }

    fn sample_int(&self, rng: &mut R) -> Result<i64> {
        bounded_sample_int(self.min, self.max, || {
            DistributionSampler::<R>::sample(self, rng)
        })
    }

    fn expected_value(&self) -> f64 {
        self.mean
    }
}

impl<R: SamplingRng + ?Sized> DistributionSampler<R> for MultimodalDistribution {
    fn sample(&self, rng: &mut R) -> Result<f64> {
        let idx =
            weighted_index_for_random(&self.cumulative_weights, self.total_weight, rng.random());
        let raw = DistributionSampler::<R>::sample(&self.peaks[idx].distribution, rng)?;
        Ok(clamp(raw, (self.min, self.max)))
    }

    fn sample_int(&self, rng: &mut R) -> Result<i64> {
        bounded_sample_int(self.min, self.max, || {
            DistributionSampler::<R>::sample(self, rng)
        })
    }

    fn expected_value(&self) -> f64 {
        self.peaks
            .iter()
            .map(|peak| {
                peak.weight / self.total_weight
                    * DistributionSampler::<RustRandomGenerator>::expected_value(&peak.distribution)
            })
            .sum()
    }
}

impl<R: SamplingRng + ?Sized> DistributionSampler<R> for EmpiricalDistribution {
    fn sample(&self, rng: &mut R) -> Result<f64> {
        let idx =
            weighted_index_for_random(&self.cumulative_weights, self.total_weight, rng.random());
        Ok(clamp(self.points[idx].value, (self.min, self.max)))
    }

    fn sample_int(&self, rng: &mut R) -> Result<i64> {
        bounded_sample_int(self.min, self.max, || {
            DistributionSampler::<R>::sample(self, rng)
        })
    }

    fn expected_value(&self) -> f64 {
        self.points
            .iter()
            .map(|point| point.weight / self.total_weight * point.value)
            .sum()
    }
}

impl<R: SamplingRng + ?Sized> DistributionSampler<R> for SamplingDistribution {
    fn sample(&self, rng: &mut R) -> Result<f64> {
        match self {
            Self::Fixed(distribution) => DistributionSampler::<R>::sample(distribution, rng),
            Self::Normal(distribution) => DistributionSampler::<R>::sample(distribution, rng),
            Self::LogNormal(distribution) => DistributionSampler::<R>::sample(distribution, rng),
            Self::Multimodal(distribution) => DistributionSampler::<R>::sample(distribution, rng),
            Self::Empirical(distribution) => DistributionSampler::<R>::sample(distribution, rng),
        }
    }

    fn sample_int(&self, rng: &mut R) -> Result<i64> {
        match self {
            Self::Fixed(distribution) => DistributionSampler::<R>::sample_int(distribution, rng),
            Self::Normal(distribution) => DistributionSampler::<R>::sample_int(distribution, rng),
            Self::LogNormal(distribution) => {
                DistributionSampler::<R>::sample_int(distribution, rng)
            }
            Self::Multimodal(distribution) => {
                DistributionSampler::<R>::sample_int(distribution, rng)
            }
            Self::Empirical(distribution) => {
                DistributionSampler::<R>::sample_int(distribution, rng)
            }
        }
    }

    fn expected_value(&self) -> f64 {
        match self {
            Self::Fixed(distribution) => {
                DistributionSampler::<RustRandomGenerator>::expected_value(distribution)
            }
            Self::Normal(distribution) => {
                DistributionSampler::<RustRandomGenerator>::expected_value(distribution)
            }
            Self::LogNormal(distribution) => {
                DistributionSampler::<RustRandomGenerator>::expected_value(distribution)
            }
            Self::Multimodal(distribution) => {
                DistributionSampler::<RustRandomGenerator>::expected_value(distribution)
            }
            Self::Empirical(distribution) => {
                DistributionSampler::<RustRandomGenerator>::expected_value(distribution)
            }
        }
    }
}

/// One ISL/OSL pair with probability and optional normal stddevs.
#[derive(Clone, Debug, PartialEq)]
pub struct SequenceLengthPair {
    /// Input sequence length mean.
    pub input_seq_len: i64,
    /// Output sequence length mean.
    pub output_seq_len: i64,
    /// Probability in percent, `[0, 100]`.
    pub probability: f64,
    /// Optional input sequence length stddev.
    pub input_seq_len_stddev: f64,
    /// Optional output sequence length stddev.
    pub output_seq_len_stddev: f64,
}

impl SequenceLengthPair {
    /// Validates positive lengths and probability in `[0, 100]`.
    pub fn new(input_seq_len: i64, output_seq_len: i64, probability: f64) -> Result<Self> {
        Self::new_with_stddev(input_seq_len, 0.0, output_seq_len, 0.0, probability)
    }

    /// Also validates finite, non-negative standard deviations.
    pub fn new_with_stddev(
        input_seq_len: i64,
        input_seq_len_stddev: f64,
        output_seq_len: i64,
        output_seq_len_stddev: f64,
        probability: f64,
    ) -> Result<Self> {
        if input_seq_len <= 0 {
            return Err(RngError::InvalidParameter {
                what: "input_seq_len",
                value: input_seq_len as f64,
            });
        }
        if output_seq_len <= 0 {
            return Err(RngError::InvalidParameter {
                what: "output_seq_len",
                value: output_seq_len as f64,
            });
        }
        if !(0.0..=100.0).contains(&probability) || !probability.is_finite() {
            return Err(RngError::InvalidParameter {
                what: "probability",
                value: probability,
            });
        }
        if input_seq_len_stddev < 0.0 || !input_seq_len_stddev.is_finite() {
            return Err(RngError::InvalidParameter {
                what: "input_seq_len_stddev",
                value: input_seq_len_stddev,
            });
        }
        if output_seq_len_stddev < 0.0 || !output_seq_len_stddev.is_finite() {
            return Err(RngError::InvalidParameter {
                what: "output_seq_len_stddev",
                value: output_seq_len_stddev,
            });
        }
        Ok(Self {
            input_seq_len,
            output_seq_len,
            probability,
            input_seq_len_stddev,
            output_seq_len_stddev,
        })
    }
}

/// Probability distribution over sequence-length pairs.
#[derive(Clone, Debug, PartialEq)]
pub struct SequenceLengthDistribution {
    pairs: Vec<SequenceLengthPair>,
    cumulative_probs: Vec<f64>,
}

impl SequenceLengthDistribution {
    /// Probabilities must sum close to 100.0 with
    /// `rtol=1e-6, atol=1e-6`.
    pub fn new(pairs: Vec<SequenceLengthPair>) -> Result<Self> {
        if pairs.is_empty() {
            return Err(RngError::EmptySequence {
                what: "sequence pairs",
            });
        }
        let total: f64 = pairs.iter().map(|p| p.probability).sum();
        if !probability_sum_is_close(total) {
            return Err(RngError::InvalidProbabilitySum { total });
        }
        let mut cumulative = Vec::with_capacity(pairs.len());
        let mut acc = 0.0;
        for pair in &pairs {
            acc += pair.probability / 100.0;
            cumulative.push(acc);
        }
        Ok(Self {
            pairs,
            cumulative_probs: cumulative,
        })
    }

    /// Immutable sequence pairs.
    pub fn pairs(&self) -> &[SequenceLengthPair] {
        &self.pairs
    }

    /// Draw one `(ISL, OSL)` pair.
    pub fn sample_with<R: SamplingRng + ?Sized>(&self, rng: &mut R) -> Result<(i64, i64)> {
        SequenceSampler::sample(self, rng)
    }

    /// Draw `batch_size` samples.
    pub fn sample_batch_with<R: SamplingRng + ?Sized>(
        &self,
        rng: &mut R,
        batch_size: usize,
    ) -> Result<Vec<(i64, i64)>> {
        SequenceSampler::sample_batch(self, rng, batch_size)
    }

    /// Draw one `(ISL, OSL)` pair.
    pub fn sample<R: SamplingRng + ?Sized>(&self, rng: &mut R) -> Result<(i64, i64)> {
        self.sample_with(rng)
    }

    /// Draw `batch_size` samples.
    pub fn sample_batch<R: SamplingRng + ?Sized>(
        &self,
        rng: &mut R,
        batch_size: usize,
    ) -> Result<Vec<(i64, i64)>> {
        self.sample_batch_with(rng, batch_size)
    }

    fn sample_pair_at<R: SamplingRng + ?Sized>(
        &self,
        idx: usize,
        rng: &mut R,
    ) -> Result<(i64, i64)> {
        let pair = &self.pairs[idx];
        let isl = if pair.input_seq_len_stddev > 0.0 {
            rng.sample_positive_normal_integer(
                pair.input_seq_len as f64,
                pair.input_seq_len_stddev,
            )?
        } else {
            pair.input_seq_len
        };
        let osl = if pair.output_seq_len_stddev > 0.0 {
            rng.sample_positive_normal_integer(
                pair.output_seq_len as f64,
                pair.output_seq_len_stddev,
            )?
        } else {
            pair.output_seq_len
        };
        Ok((isl, osl))
    }

    fn index_for_random(&self, r: f64) -> usize {
        let idx = self.cumulative_probs.partition_point(|p| *p <= r);
        usize::min(idx, self.pairs.len() - 1)
    }
}

impl<R: SamplingRng + ?Sized> SequenceSampler<R> for SequenceLengthDistribution {
    fn sample(&self, rng: &mut R) -> Result<(i64, i64)> {
        self.sample_pair_at(self.index_for_random(rng.random()), rng)
    }

    fn sample_batch(&self, rng: &mut R, batch_size: usize) -> Result<Vec<(i64, i64)>> {
        if batch_size == 0 {
            return Err(RngError::InvalidParameter {
                what: "batch_size",
                value: 0.0,
            });
        }
        // Every routing uniform is drawn before the first stddev sample, so the
        // batch matches the scalar order; mapping each uniform to its pair in
        // that same second pass avoids materializing the intermediate index
        // vector.
        let randoms = rng.random_batch(batch_size);
        let mut samples = Vec::with_capacity(batch_size);
        for random in randoms {
            samples.push(self.sample_pair_at(self.index_for_random(random), rng)?);
        }
        Ok(samples)
    }
}

/// Return whether a percentage sum satisfies the sampler's
/// `np.isclose(100, rtol=1e-6, atol=1e-6)` contract.
pub fn probability_sum_is_close(total: f64) -> bool {
    (total - 100.0).abs() <= PROBABILITY_SUM_ABS_TOLERANCE + PROBABILITY_SUM_REL_TOLERANCE * 100.0
}

fn weighted_index_for_random(cumulative_weights: &[f64], total: f64, random: f64) -> usize {
    let r = random * total;
    let idx = cumulative_weights.partition_point(|weight| *weight <= r);
    usize::min(idx, cumulative_weights.len() - 1)
}

fn validate_weight(weight: f64, what: &'static str) -> Result<()> {
    if !weight.is_finite() || weight < 0.0 {
        return Err(RngError::InvalidParameter {
            what,
            value: weight,
        });
    }
    Ok(())
}

fn cumulative_weights(mut weights: Vec<f64>) -> Result<(Vec<f64>, f64)> {
    let mut total = 0.0;
    for weight in &mut weights {
        if !weight.is_finite() || *weight < 0.0 {
            return Err(RngError::InvalidWeights {
                reason: "weights must be finite and non-negative",
            });
        }
        total += *weight;
        if !total.is_finite() {
            return Err(RngError::InvalidWeights {
                reason: "weights must have a finite sum",
            });
        }
        *weight = total;
    }
    if total <= 0.0 {
        return Err(RngError::InvalidWeights {
            reason: "weights must sum to a positive value",
        });
    }
    Ok((weights, total))
}

fn validate_finite(value: f64, what: &'static str) -> Result<()> {
    if !value.is_finite() {
        return Err(RngError::InvalidParameter { what, value });
    }
    Ok(())
}

fn validate_bounds(min: Option<f64>, max: Option<f64>) -> Result<()> {
    if let Some(min) = min {
        validate_finite(min, "min")?;
    }
    if let Some(max) = max {
        validate_finite(max, "max")?;
    }
    if let (Some(lower), Some(upper)) = (min, max)
        && lower > upper
    {
        return Err(RngError::InvalidBounds { lower, upper });
    }
    Ok(())
}

fn clamp(value: f64, bounds: (Option<f64>, Option<f64>)) -> f64 {
    let (min, max) = bounds;
    let mut out = value;
    if let Some(min) = min
        && out < min
    {
        out = min;
    }
    if let Some(max) = max
        && out > max
    {
        out = max;
    }
    out
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use super::*;
    use crate::rng::PythonRandomGenerator;

    fn mean(values: &[f64]) -> f64 {
        values.iter().sum::<f64>() / values.len() as f64
    }

    fn variance(values: &[f64]) -> f64 {
        let mean = mean(values);
        values
            .iter()
            .map(|value| (value - mean).powi(2))
            .sum::<f64>()
            / values.len() as f64
    }

    struct StubRng {
        randoms: VecDeque<f64>,
        normal: f64,
        positive_normal: f64,
        positive_integer: i64,
        normal_calls: usize,
        positive_calls: usize,
        integer_calls: usize,
        fail_normal: bool,
        fail_positive: bool,
        fail_integer: bool,
    }

    impl StubRng {
        fn new(randoms: impl IntoIterator<Item = f64>) -> Self {
            Self {
                randoms: randoms.into_iter().collect(),
                normal: 0.0,
                positive_normal: 0.0,
                positive_integer: 1,
                normal_calls: 0,
                positive_calls: 0,
                integer_calls: 0,
                fail_normal: false,
                fail_positive: false,
                fail_integer: false,
            }
        }
    }

    impl SamplingRng for StubRng {
        fn random(&mut self) -> f64 {
            self.randoms.pop_front().expect("scripted uniform draw")
        }

        fn sample_normal(
            &mut self,
            _mean: f64,
            _stddev: f64,
            _lower: f64,
            _upper: f64,
        ) -> Result<f64> {
            self.normal_calls += 1;
            if self.fail_normal {
                return Err(RngError::InvalidParameter {
                    what: "stub normal",
                    value: 0.0,
                });
            }
            Ok(self.normal)
        }

        fn sample_positive_normal(&mut self, _mean: f64, _stddev: f64) -> Result<f64> {
            self.positive_calls += 1;
            if self.fail_positive {
                return Err(RngError::InvalidParameter {
                    what: "stub positive normal",
                    value: 0.0,
                });
            }
            Ok(self.positive_normal)
        }

        fn sample_positive_normal_integer(&mut self, _mean: f64, _stddev: f64) -> Result<i64> {
            self.integer_calls += 1;
            if self.fail_integer {
                return Err(RngError::InvalidParameter {
                    what: "stub integer",
                    value: 0.0,
                });
            }
            Ok(self.positive_integer)
        }
    }

    #[test]
    fn fixed_distribution_samples_constant_and_clamps() {
        let mut rng = RustRandomGenerator::from_seed(Some(1));
        let dist = SamplingDistribution::fixed(10.0)
            .unwrap()
            .with_bounds(Some(0.0), Some(5.0))
            .unwrap();
        assert_eq!(dist.sample(&mut rng).unwrap(), 5.0);
        assert_eq!(dist.expected_value(), 10.0);
    }

    #[test]
    fn all_distribution_constructors_reject_invalid_models() {
        assert!(FixedDistribution::new(f64::NAN).is_err());
        assert!(NormalDistribution::new(-1.0, 1.0).is_err());
        assert!(NormalDistribution::new(f64::INFINITY, 1.0).is_err());
        assert!(NormalDistribution::new(1.0, -1.0).is_err());
        assert!(NormalDistribution::new(1.0, f64::NAN).is_err());
        assert!(LogNormalDistribution::new(0.0, 1.0).is_err());
        assert!(LogNormalDistribution::new(1.0, 0.0).is_err());
        assert!(LogNormalDistribution::new(f64::INFINITY, 1.0).is_err());
        assert!(LogNormalDistribution::new(1.0, f64::INFINITY).is_err());
        assert!(LogNormalDistribution::new(1.0, 2.0).is_err());
        assert!(SamplingDistribution::fixed(f64::NAN).is_err());
        assert!(SamplingDistribution::normal(-1.0, 1.0).is_err());
        assert!(SamplingDistribution::lognormal(1.0, 2.0).is_err());
        assert!(SamplingDistribution::multimodal(vec![]).is_err());

        let fixed = SamplingDistribution::fixed(1.0).unwrap();
        assert!(PeakEntry::new(fixed.clone(), -1.0).is_err());
        assert!(PeakEntry::new(fixed.clone(), f64::NAN).is_err());
        assert!(MultimodalDistribution::new(vec![]).is_err());
        assert!(
            MultimodalDistribution::new(vec![PeakEntry::new(fixed.clone(), 1.0).unwrap()]).is_err()
        );
        assert!(
            MultimodalDistribution::new(vec![
                PeakEntry::new(fixed.clone(), 0.0).unwrap(),
                PeakEntry::new(fixed.clone(), 0.0).unwrap(),
            ])
            .is_err()
        );
        assert!(
            MultimodalDistribution::new(vec![
                PeakEntry::new(fixed.clone(), f64::MAX).unwrap(),
                PeakEntry::new(fixed, f64::MAX).unwrap(),
            ])
            .is_err()
        );

        assert!(EmpiricalPoint::new(f64::NAN, 1.0).is_err());
        assert!(EmpiricalPoint::new(1.0, 0.0).is_err());
        assert!(EmpiricalPoint::new(1.0, -1.0).is_err());
        assert!(EmpiricalPoint::new(1.0, f64::INFINITY).is_err());
        assert!(EmpiricalDistribution::new(vec![]).is_err());
        assert!(
            EmpiricalDistribution::new(vec![
                EmpiricalPoint::new(1.0, f64::MAX).unwrap(),
                EmpiricalPoint::new(2.0, f64::MAX).unwrap(),
            ])
            .is_err()
        );
        assert!(cumulative_weights(vec![]).is_err());
        assert!(cumulative_weights(vec![-1.0, 2.0]).is_err());
        assert!(cumulative_weights(vec![f64::NAN]).is_err());
        assert!(cumulative_weights(vec![f64::MAX, f64::MAX]).is_err());
    }

    #[test]
    fn clamp_drawn_int_bounds_the_authored_value_and_shifts_back() {
        let distribution = SamplingDistribution::normal(256.0, 200.0)
            .unwrap()
            .with_bounds(Some(63.5), Some(512.9))
            .unwrap();
        assert_eq!(distribution.bounds(), (Some(63.5), Some(512.9)));
        // Inclusive integer bounds are [ceil(min), floor(max)] = [64, 512].
        assert_eq!(distribution.clamp_drawn_int(10, 0, 1).unwrap(), 64);
        assert_eq!(distribution.clamp_drawn_int(300, 0, 1).unwrap(), 300);
        assert_eq!(distribution.clamp_drawn_int(900, 0, 1).unwrap(), 512);
        // A body drawn one BOS below the authored length is clamped as the
        // authored length, then shifted back.
        assert_eq!(distribution.clamp_drawn_int(10, 1, 1).unwrap(), 63);
        assert_eq!(distribution.clamp_drawn_int(900, 1, 1).unwrap(), 511);
        let unbounded = SamplingDistribution::normal(256.0, 200.0).unwrap();
        assert_eq!(unbounded.clamp_drawn_int(900, 1, 1).unwrap(), 900);
    }

    #[test]
    fn clamp_drawn_int_rejects_bounds_without_an_integer() {
        let distribution = SamplingDistribution::normal(2.4, 0.0)
            .unwrap()
            .with_bounds(Some(2.2), Some(2.8))
            .unwrap();
        // Every drawn value is rejected, not just out-of-range ones: no
        // integer satisfies both bounds.
        for drawn in [2, 3] {
            assert!(matches!(
                distribution.clamp_drawn_int(drawn, 0, 1),
                Err(RngError::NoDrawableIntegerInBounds { least: 1, lower, upper })
                    if lower == 2.2 && upper == 2.8
            ));
        }
        let single = SamplingDistribution::normal(2.4, 0.0)
            .unwrap()
            .with_bounds(Some(1.5), Some(2.8))
            .unwrap();
        assert_eq!(single.clamp_drawn_int(9, 0, 1).unwrap(), 2);
    }

    #[test]
    fn clamp_drawn_int_never_returns_below_the_floor_or_above_max() {
        // Unbounded: the floor alone applies, in drawn units.
        let unbounded = SamplingDistribution::fixed(4.0).unwrap();
        assert_eq!(unbounded.clamp_drawn_int(-3, 8, 1).unwrap(), 1);
        assert_eq!(unbounded.clamp_drawn_int(0, 0, 0).unwrap(), 0);
        // `max` below `floor + shift` admits no legal draw: rejected rather
        // than raised to the floor above `max` (ISL [4, 4] with 8 overhead).
        let tight = SamplingDistribution::fixed(4.0)
            .unwrap()
            .with_bounds(Some(4.0), Some(4.0))
            .unwrap();
        assert!(matches!(
            tight.clamp_drawn_int(1, 8, 1),
            Err(RngError::NoDrawableIntegerInBounds { least: 9, .. })
        ));
        // A count bounded below one (`max: 0.5`) has no positive value.
        let sub_one = SamplingDistribution::fixed(2.0)
            .unwrap()
            .with_bounds(None, Some(0.5))
            .unwrap();
        assert!(matches!(
            sub_one.clamp_drawn_int(2, 0, 1),
            Err(RngError::NoDrawableIntegerInBounds { least: 1, lower, upper })
                if lower == f64::NEG_INFINITY && upper == 0.5
        ));
        // A sub-one mean with no bounds stays valid.
        let sub_one_mean = SamplingDistribution::fixed(0.5).unwrap();
        assert_eq!(sub_one_mean.clamp_drawn_int(0, 0, 1).unwrap(), 1);
    }

    #[test]
    fn clamp_drawn_int_intersects_bounds_with_the_i64_domain() {
        // A minimum past i64::MAX is unreachable: rejected, not saturated
        // to i64::MAX below the configured minimum.
        let huge_min = SamplingDistribution::fixed(1.0)
            .unwrap()
            .with_bounds(Some(1.0e20), None)
            .unwrap();
        assert!(matches!(
            huge_min.clamp_drawn_int(1, 0, 1),
            Err(RngError::NoDrawableIntegerInBounds { .. })
        ));
        // Wide bounds on either side are nonbinding.
        let wide = SamplingDistribution::fixed(1.0)
            .unwrap()
            .with_bounds(Some(-1.0e20), Some(1.0e20))
            .unwrap();
        assert_eq!(wide.clamp_drawn_int(7, 0, 1).unwrap(), 7);
        assert_eq!(wide.clamp_drawn_int(i64::MAX, 0, 1).unwrap(), i64::MAX);
    }

    #[test]
    fn bounds_apply_to_every_closed_union_variant() {
        let variants = vec![
            SamplingDistribution::fixed(10.0).unwrap(),
            SamplingDistribution::normal(10.0, 0.0).unwrap(),
            SamplingDistribution::lognormal(10.0, 10.0).unwrap(),
            SamplingDistribution::multimodal(vec![
                PeakEntry::new(SamplingDistribution::fixed(10.0).unwrap(), 1.0).unwrap(),
                PeakEntry::new(SamplingDistribution::fixed(11.0).unwrap(), 0.0).unwrap(),
            ])
            .unwrap(),
            SamplingDistribution::empirical(vec![EmpiricalPoint::new(10.0, 1.0).unwrap()]).unwrap(),
        ];
        let mut rng = RustRandomGenerator::from_seed(Some(1));
        for distribution in variants {
            let bounded = distribution.with_bounds(Some(2.0), Some(4.0)).unwrap();
            assert_eq!(bounded.sample(&mut rng).unwrap(), 4.0);
        }

        let lower_only = SamplingDistribution::fixed(-5.0)
            .unwrap()
            .with_bounds(Some(-2.0), None)
            .unwrap();
        let upper_only = SamplingDistribution::fixed(5.0)
            .unwrap()
            .with_bounds(None, Some(2.0))
            .unwrap();
        assert_eq!(lower_only.sample(&mut rng).unwrap(), -2.0);
        assert_eq!(upper_only.sample(&mut rng).unwrap(), 2.0);
    }

    #[test]
    fn sampler_trait_accepts_external_rng_and_distribution_implementations() {
        struct ExternalDistribution {
            fail: bool,
        }

        impl<R: SamplingRng + ?Sized> DistributionSampler<R> for ExternalDistribution {
            fn sample(&self, rng: &mut R) -> Result<f64> {
                if self.fail {
                    return Err(RngError::InvalidParameter {
                        what: "external sample",
                        value: 0.0,
                    });
                }
                Ok(10.0 + rng.random())
            }

            fn expected_value(&self) -> f64 {
                10.5
            }
        }

        let mut rng = StubRng::new([0.25]);
        assert_eq!(
            DistributionSampler::sample(&ExternalDistribution { fail: false }, &mut rng).unwrap(),
            10.25
        );
        assert_eq!(
            DistributionSampler::<StubRng>::expected_value(&ExternalDistribution { fail: false }),
            10.5
        );
        assert_eq!(
            DistributionSampler::sample_int(
                &ExternalDistribution { fail: false },
                &mut StubRng::new([0.25]),
            )
            .unwrap(),
            11
        );
        let mut failing_rng = StubRng::new([]);
        assert!(
            DistributionSampler::sample(&ExternalDistribution { fail: true }, &mut failing_rng)
                .is_err()
        );
        assert!(
            DistributionSampler::<StubRng>::sample_int(
                &ExternalDistribution { fail: true },
                &mut failing_rng,
            )
            .is_err()
        );
    }

    #[test]
    fn inherent_helpers_accept_python_parity_generators() {
        let mut rng = PythonRandomGenerator::from_child_seed(17);
        let dist = SamplingDistribution::normal(12.0, 0.0).unwrap();
        assert_eq!(dist.sample_with(&mut rng).unwrap(), 12.0);
        assert_eq!(dist.sample_int_with(&mut rng).unwrap(), 12);

        let sequence = SequenceLengthDistribution::new(vec![
            SequenceLengthPair::new_with_stddev(7, 0.0, 9, 0.0, 100.0).unwrap(),
        ])
        .unwrap();
        assert_eq!(sequence.sample_with(&mut rng).unwrap(), (7, 9));
        assert_eq!(
            sequence.sample_batch_with(&mut rng, 2).unwrap(),
            vec![(7, 9), (7, 9)]
        );
    }

    #[test]
    fn configured_distributions_propagate_sampling_source_errors() {
        let normal = NormalDistribution::new(10.0, 1.0).unwrap();
        let mut failing_positive = StubRng::new([]);
        failing_positive.fail_positive = true;
        assert!(DistributionSampler::<StubRng>::sample(&normal, &mut failing_positive).is_err());

        let mut invalid_normal = normal.clone();
        invalid_normal.mean = -1.0;
        assert!(
            DistributionSampler::<RustRandomGenerator>::sample(
                &invalid_normal,
                &mut RustRandomGenerator::from_seed(Some(1)),
            )
            .is_err()
        );
        assert!(
            SamplingDistribution::Normal(invalid_normal.clone())
                .sample_int(&mut RustRandomGenerator::from_seed(Some(10)))
                .is_err()
        );

        let lognormal = LogNormalDistribution::new(10.0, 5.0).unwrap();
        let mut failing_normal = StubRng::new([]);
        failing_normal.fail_normal = true;
        assert!(DistributionSampler::<StubRng>::sample(&lognormal, &mut failing_normal).is_err());

        let mut invalid_lognormal = lognormal;
        invalid_lognormal.median = f64::NAN;
        assert!(
            DistributionSampler::<RustRandomGenerator>::sample(
                &invalid_lognormal,
                &mut RustRandomGenerator::from_seed(Some(2)),
            )
            .is_err()
        );

        let multimodal = MultimodalDistribution::new(vec![
            PeakEntry::new(SamplingDistribution::normal(10.0, 1.0).unwrap(), 1.0).unwrap(),
            PeakEntry::new(SamplingDistribution::fixed(1.0).unwrap(), 0.0).unwrap(),
        ])
        .unwrap();
        let mut failing_peak = StubRng::new([0.0]);
        failing_peak.fail_positive = true;
        assert!(DistributionSampler::<StubRng>::sample(&multimodal, &mut failing_peak).is_err());

        let mut invalid_multimodal = multimodal;
        invalid_multimodal.peaks[0].distribution = SamplingDistribution::Normal(invalid_normal);
        assert!(
            DistributionSampler::<RustRandomGenerator>::sample(
                &invalid_multimodal,
                &mut RustRandomGenerator::from_seed(Some(3)),
            )
            .is_err()
        );
    }

    #[test]
    fn normal_distribution_uses_positive_normal_semantics() {
        let mut rng = RustRandomGenerator::from_seed(Some(2));
        let dist = SamplingDistribution::normal(100.0, 10.0).unwrap();
        let samples: Vec<_> = (0..20_000)
            .map(|_| dist.sample(&mut rng).unwrap())
            .collect();
        let sample_mean = mean(&samples);
        assert!((sample_mean - 100.0).abs() / 100.0 < 0.02, "{sample_mean}");
        let sample_variance = variance(&samples);
        assert!(
            (sample_variance - 100.0).abs() / 100.0 < 0.05,
            "{sample_variance}"
        );
        assert!(samples.iter().all(|v| *v >= 0.0));

        let mut stub = StubRng::new([]);
        stub.positive_normal = 7.5;
        let direct = NormalDistribution::new(100.0, 10.0).unwrap();
        assert_eq!(
            DistributionSampler::<StubRng>::sample(&direct, &mut stub).unwrap(),
            7.5
        );
        assert_eq!(stub.positive_calls, 1);
        assert_eq!(
            DistributionSampler::<StubRng>::expected_value(&direct),
            100.0
        );
        assert_eq!(dist.expected_value(), 100.0);
        let deterministic = NormalDistribution::new(12.0, 0.0).unwrap();
        assert_eq!(
            DistributionSampler::<StubRng>::sample(&deterministic, &mut StubRng::new([])).unwrap(),
            12.0
        );
        let enum_normal = SamplingDistribution::Normal(direct);
        let mut enum_stub = StubRng::new([]);
        enum_stub.positive_normal = 8.0;
        assert_eq!(
            DistributionSampler::sample(&enum_normal, &mut enum_stub).unwrap(),
            8.0
        );
    }

    #[test]
    fn lognormal_distribution_derives_sigma_from_mean_and_median() {
        let mut rng = RustRandomGenerator::from_seed(Some(3));
        let deterministic = SamplingDistribution::lognormal(5.0, 5.0).unwrap();
        assert_eq!(deterministic.sample(&mut rng).unwrap(), 5.0);

        let skewed = SamplingDistribution::lognormal(10.0, 5.0).unwrap();
        let samples: Vec<_> = (0..80_000)
            .map(|_| skewed.sample(&mut rng).unwrap())
            .collect();
        let sample_mean = mean(&samples);
        assert!((sample_mean - 10.0).abs() / 10.0 < 0.05, "{sample_mean}");
        let sample_variance = variance(&samples);
        assert!(
            (sample_variance - 300.0).abs() / 300.0 < 0.12,
            "{sample_variance}"
        );

        let mut stub = StubRng::new([]);
        stub.normal = 7.0_f64.ln();
        let direct = LogNormalDistribution::new(10.0, 5.0).unwrap();
        assert!(
            (DistributionSampler::<StubRng>::sample(&direct, &mut stub).unwrap() - 7.0).abs()
                < 1.0e-12
        );
        assert_eq!(stub.normal_calls, 1);
        assert_eq!(
            DistributionSampler::<StubRng>::expected_value(&direct),
            10.0
        );
        assert_eq!(skewed.expected_value(), 10.0);
        let deterministic_direct = LogNormalDistribution::new(6.0, 6.0).unwrap();
        assert_eq!(
            DistributionSampler::<StubRng>::sample(&deterministic_direct, &mut StubRng::new([]),)
                .unwrap(),
            6.0
        );
        let enum_lognormal = SamplingDistribution::LogNormal(direct);
        let mut enum_stub = StubRng::new([]);
        enum_stub.normal = 9.0_f64.ln();
        assert!(
            (DistributionSampler::sample(&enum_lognormal, &mut enum_stub).unwrap() - 9.0).abs()
                < 1.0e-12
        );
    }

    #[test]
    fn multimodal_distribution_uses_weighted_cumulative_walk() {
        let mut rng = RustRandomGenerator::from_seed(Some(4));
        let dist = SamplingDistribution::multimodal(vec![
            PeakEntry::new(SamplingDistribution::fixed(1.0).unwrap(), 0.0).unwrap(),
            PeakEntry::new(SamplingDistribution::fixed(9.0).unwrap(), 5.0).unwrap(),
        ])
        .unwrap();
        for _ in 0..100 {
            assert_eq!(dist.sample(&mut rng).unwrap(), 9.0);
        }
        assert_eq!(dist.expected_value(), 9.0);

        let balanced_inner = MultimodalDistribution::new(vec![
            PeakEntry::new(SamplingDistribution::fixed(1.0).unwrap(), 1.0).unwrap(),
            PeakEntry::new(SamplingDistribution::fixed(2.0).unwrap(), 1.0).unwrap(),
        ])
        .unwrap();
        let balanced = SamplingDistribution::Multimodal(balanced_inner.clone());
        let mut first = StubRng::new([0.0]);
        let mut boundary = StubRng::new([0.5]);
        let mut defensive_fallback = StubRng::new([1.0]);
        assert_eq!(
            DistributionSampler::sample(&balanced, &mut first).unwrap(),
            1.0
        );
        assert_eq!(
            DistributionSampler::sample(&balanced, &mut boundary).unwrap(),
            2.0
        );
        assert_eq!(
            DistributionSampler::sample(&balanced, &mut defensive_fallback).unwrap(),
            2.0
        );
        assert_eq!(balanced_inner.peaks().len(), 2);
        assert_eq!(balanced_inner.peaks()[0].weight(), 1.0);
        assert_eq!(
            balanced_inner.peaks()[0].distribution().expected_value(),
            1.0
        );
        assert_eq!(weighted_index_for_random(&[1.0, 2.0], 2.0, 0.0), 0);
        assert_eq!(weighted_index_for_random(&[1.0, 2.0], 2.0, 0.5), 1);
        assert_eq!(weighted_index_for_random(&[1.0, 2.0], 2.0, 1.0), 1);
    }

    #[test]
    fn empirical_distribution_uses_weighted_values() {
        let mut rng = RustRandomGenerator::from_seed(Some(5));
        assert!(EmpiricalPoint::new(1.0, 0.0).is_err());
        assert!(SamplingDistribution::empirical(Vec::new()).is_err());

        let dist = SamplingDistribution::empirical(vec![
            EmpiricalPoint::new(1.0, 1.0).unwrap(),
            EmpiricalPoint::new(3.0, 3.0).unwrap(),
        ])
        .unwrap();
        assert_eq!(dist.expected_value(), 2.5);
        let samples: Vec<_> = (0..20_000)
            .map(|_| dist.sample(&mut rng).unwrap())
            .collect();
        let sample_mean = mean(&samples);
        assert!((sample_mean - 2.5).abs() / 2.5 < 0.03, "{sample_mean}");
        assert!((variance(&samples) - 0.75).abs() / 0.75 < 0.05);

        let inspected = EmpiricalDistribution::new(vec![
            EmpiricalPoint::new(1.0, 1.0).unwrap(),
            EmpiricalPoint::new(2.0, 1.0).unwrap(),
        ])
        .unwrap();
        assert_eq!(inspected.points().len(), 2);
        assert_eq!(inspected.points()[0].value(), 1.0);
        assert_eq!(inspected.points()[0].weight(), 1.0);

        let enum_empirical = SamplingDistribution::Empirical(
            EmpiricalDistribution::new(vec![EmpiricalPoint::new(7.0, 1.0).unwrap()]).unwrap(),
        );
        assert_eq!(
            DistributionSampler::sample(&enum_empirical, &mut StubRng::new([0.0])).unwrap(),
            7.0
        );
    }

    #[test]
    fn distribution_integer_sampling_uses_ceil_minimum_and_checked_range() {
        let mut rng = RustRandomGenerator::from_seed(Some(33));
        assert_eq!(
            SamplingDistribution::fixed(-2.0)
                .unwrap()
                .sample_int(&mut rng)
                .unwrap(),
            1
        );
        assert_eq!(
            SamplingDistribution::fixed(1.2)
                .unwrap()
                .sample_int(&mut rng)
                .unwrap(),
            2
        );
        assert!(
            SamplingDistribution::fixed(9_223_372_036_854_775_808.0)
                .unwrap()
                .sample_int(&mut rng)
                .is_err()
        );
        assert_eq!(
            SamplingDistribution::fixed(3.2)
                .unwrap()
                .with_bounds(None, Some(3.8))
                .unwrap()
                .sample_int(&mut rng)
                .unwrap(),
            3
        );
        assert_eq!(
            SamplingDistribution::fixed(2.4)
                .unwrap()
                .with_bounds(Some(2.2), Some(2.8))
                .unwrap()
                .sample_int(&mut rng),
            Err(RngError::NoIntegerInBounds {
                lower: 2.2,
                upper: 2.8,
            })
        );
        // The trait method agrees with the inherent one on the whole enum and
        // on the bounded component, so generic consumers see the same cap.
        let capped = SamplingDistribution::fixed(3.2)
            .unwrap()
            .with_bounds(None, Some(3.8))
            .unwrap();
        assert_eq!(
            DistributionSampler::<RustRandomGenerator>::sample_int(&capped, &mut rng).unwrap(),
            3
        );
        let SamplingDistribution::Fixed(component) = &capped else {
            panic!("fixed constructor yields the fixed variant");
        };
        assert_eq!(
            DistributionSampler::<RustRandomGenerator>::sample_int(component, &mut rng).unwrap(),
            3
        );
    }

    #[test]
    fn distribution_integer_sampling_accepts_nonbinding_wide_bounds() {
        let variants = [
            SamplingDistribution::fixed(3.0).unwrap(),
            SamplingDistribution::normal(3.0, 0.0).unwrap(),
            SamplingDistribution::lognormal(3.0, 3.0).unwrap(),
            SamplingDistribution::multimodal(vec![
                PeakEntry::new(SamplingDistribution::fixed(3.0).unwrap(), 1.0).unwrap(),
                PeakEntry::new(SamplingDistribution::fixed(3.0).unwrap(), 1.0).unwrap(),
            ])
            .unwrap(),
            SamplingDistribution::empirical(vec![EmpiricalPoint::new(3.0, 1.0).unwrap()]).unwrap(),
        ];
        let upper_exclusive = 9_223_372_036_854_775_808.0;
        for distribution in variants {
            for (min, max) in [
                (None, Some(upper_exclusive)),
                (None, Some(1.0e20)),
                (Some(-1.0e20), None),
                (Some(-f64::MAX), Some(f64::MAX)),
                (Some(-1.0e20), Some(3.8)),
            ] {
                let bounded = distribution.clone().with_bounds(min, max).unwrap();
                assert_eq!(
                    bounded.sample_int(&mut StubRng::new([0.0])).unwrap(),
                    3,
                    "{bounded:?}",
                );
            }
        }
        // Wide bounds must not change ceiling or the positive floor either.
        for (value, expected) in [(3.2, 4), (-1.0e20, 1)] {
            let bounded = SamplingDistribution::fixed(value)
                .unwrap()
                .with_bounds(Some(-f64::MAX), Some(f64::MAX))
                .unwrap();
            assert_eq!(bounded.sample_int(&mut StubRng::new([])).unwrap(), expected);
        }
    }

    #[test]
    fn distribution_integer_sampling_rejects_infeasible_domain_before_drawing() {
        let upper_exclusive = 9_223_372_036_854_775_808.0;
        for (min, max) in [
            (Some(2.2), Some(2.8)),
            (None, Some(0.9)),
            (Some(-f64::MAX), Some(-1.0e20)),
            (Some(upper_exclusive), None),
            (Some(1.0e20), Some(f64::MAX)),
        ] {
            assert_eq!(
                bounded_sample_int(min, max, || panic!("infeasible bounds must not draw")),
                Err(RngError::NoIntegerInBounds {
                    lower: min.unwrap_or(1.0),
                    upper: max.unwrap_or(upper_exclusive),
                }),
            );
        }
    }

    #[test]
    fn distribution_integer_sampling_checks_actual_output_with_wide_bounds() {
        let upper_exclusive = 9_223_372_036_854_775_808.0_f64;
        // i64::MAX rounds up to 2^63 as f64; its predecessor is representable.
        let largest_sample = upper_exclusive.next_down();
        let bounded = SamplingDistribution::fixed(largest_sample)
            .unwrap()
            .with_bounds(Some(largest_sample), Some(f64::MAX))
            .unwrap();
        assert_eq!(
            bounded.sample_int(&mut StubRng::new([])).unwrap(),
            9_223_372_036_854_774_784,
        );
        for value in [upper_exclusive, 1.0e20, f64::MAX] {
            let bounded = SamplingDistribution::fixed(value)
                .unwrap()
                .with_bounds(Some(-f64::MAX), Some(f64::MAX))
                .unwrap();
            assert_eq!(
                bounded.sample_int(&mut StubRng::new([])),
                Err(RngError::InvalidParameter {
                    what: "distribution integer sample",
                    value,
                }),
            );
        }
        // An actually binding maximum still rescues an otherwise huge draw.
        let capped = SamplingDistribution::fixed(1.0e20)
            .unwrap()
            .with_bounds(Some(-f64::MAX), Some(3.8))
            .unwrap();
        assert_eq!(capped.sample_int(&mut StubRng::new([])).unwrap(), 3);
    }

    #[test]
    fn distribution_bounds_reject_non_finite_or_inverted_values() {
        assert!(
            SamplingDistribution::fixed(1.0)
                .unwrap()
                .with_bounds(Some(2.0), Some(1.0))
                .is_err()
        );
        assert!(
            SamplingDistribution::fixed(1.0)
                .unwrap()
                .with_bounds(Some(f64::NAN), None)
                .is_err()
        );
        assert!(
            SamplingDistribution::fixed(1.0)
                .unwrap()
                .with_bounds(None, Some(f64::INFINITY))
                .is_err()
        );
    }

    #[test]
    fn sequence_distribution_validates_probability_sum() {
        assert!(SequenceLengthDistribution::new(vec![]).is_err());
        let bad =
            SequenceLengthDistribution::new(vec![SequenceLengthPair::new(10, 20, 90.0).unwrap()]);
        assert!(bad.is_err());
    }

    #[test]
    fn sequence_pairs_validate_every_field() {
        assert!(SequenceLengthPair::new(0, 1, 100.0).is_err());
        assert!(SequenceLengthPair::new(-1, 1, 100.0).is_err());
        assert!(SequenceLengthPair::new(1, 0, 100.0).is_err());
        assert!(SequenceLengthPair::new(1, -1, 100.0).is_err());
        for probability in [-1.0, 101.0, f64::NAN, f64::INFINITY] {
            assert!(SequenceLengthPair::new(1, 1, probability).is_err());
        }
        assert!(SequenceLengthPair::new_with_stddev(1, -1.0, 1, 0.0, 100.0).is_err());
        assert!(SequenceLengthPair::new_with_stddev(1, f64::NAN, 1, 0.0, 100.0).is_err());
        assert!(SequenceLengthPair::new_with_stddev(1, 0.0, 1, -1.0, 100.0).is_err());
        assert!(SequenceLengthPair::new_with_stddev(1, 0.0, 1, f64::INFINITY, 100.0).is_err());
        assert!(SequenceLengthPair::new(1, 1, 0.0).is_ok());
        assert!(SequenceLengthPair::new(1, 1, 100.0).is_ok());
    }

    #[test]
    fn sequence_distribution_probability_sum_uses_isclose_tolerance() {
        let accepted = SequenceLengthDistribution::new(vec![
            SequenceLengthPair::new(10, 20, 50.0).unwrap(),
            SequenceLengthPair::new(30, 40, 50.000_05).unwrap(),
        ]);
        assert!(accepted.is_ok());

        let rejected = SequenceLengthDistribution::new(vec![
            SequenceLengthPair::new(10, 20, 50.0).unwrap(),
            SequenceLengthPair::new(30, 40, 50.001).unwrap(),
        ]);
        assert!(rejected.is_err());
    }

    #[test]
    fn sequence_batch_draws_all_routing_uniforms_before_stddev_samples() {
        let dist = SequenceLengthDistribution::new(vec![
            SequenceLengthPair::new_with_stddev(100, 10.0, 50, 5.0, 40.0).unwrap(),
            SequenceLengthPair::new_with_stddev(200, 10.0, 80, 5.0, 60.0).unwrap(),
        ])
        .unwrap();

        let mut batch_rng = RustRandomGenerator::from_seed(Some(7));
        let batch = dist.sample_batch(&mut batch_rng, 16).unwrap();

        let mut expected_rng = RustRandomGenerator::from_seed(Some(7));
        let indices: Vec<_> = expected_rng
            .random_batch(16)
            .into_iter()
            .map(|r| dist.index_for_random(r))
            .collect();
        let expected: Vec<_> = indices
            .into_iter()
            .map(|idx| dist.sample_pair_at(idx, &mut expected_rng).unwrap())
            .collect();

        assert_eq!(batch, expected);
    }

    #[test]
    fn sequence_sampler_trait_uses_right_side_routing_and_default_batch_draws() {
        let dist = SequenceLengthDistribution::new(vec![
            SequenceLengthPair::new(10, 20, 50.0).unwrap(),
            SequenceLengthPair::new(30, 40, 50.0).unwrap(),
        ])
        .unwrap();
        assert_eq!(dist.pairs().len(), 2);

        let mut scalar = StubRng::new([0.5]);
        assert_eq!(
            SequenceSampler::sample(&dist, &mut scalar).unwrap(),
            (30, 40)
        );
        let mut inherent = RustRandomGenerator::from_seed(Some(100));
        assert!([(10, 20), (30, 40)].contains(&dist.sample(&mut inherent).unwrap()));

        // StubRng intentionally uses SamplingRng's default random_batch method.
        let mut batch = StubRng::new([0.0, 0.499_999, 0.5, 0.999_999]);
        assert_eq!(
            SequenceSampler::sample_batch(&dist, &mut batch, 4).unwrap(),
            vec![(10, 20), (10, 20), (30, 40), (30, 40)]
        );
        assert!(SequenceSampler::sample_batch(&dist, &mut StubRng::new([]), 0).is_err());
    }

    #[test]
    fn sequence_sampler_trait_leaves_room_for_external_sources() {
        struct ExternalSequence;

        impl<R: SamplingRng + ?Sized> SequenceSampler<R> for ExternalSequence {
            fn sample(&self, _rng: &mut R) -> Result<(i64, i64)> {
                Ok((8, 9))
            }

            fn sample_batch(&self, rng: &mut R, batch_size: usize) -> Result<Vec<(i64, i64)>> {
                (0..batch_size).map(|_| self.sample(rng)).collect()
            }
        }

        fn draw<S: SequenceSampler<StubRng>>(
            source: &S,
            rng: &mut StubRng,
        ) -> Result<Vec<(i64, i64)>> {
            source.sample_batch(rng, 2)
        }

        assert_eq!(
            draw(&ExternalSequence, &mut StubRng::new([])).unwrap(),
            vec![(8, 9), (8, 9)]
        );
    }

    #[test]
    fn sequence_distribution_uses_right_side_search_and_clamp() {
        let dist = SequenceLengthDistribution::new(vec![
            SequenceLengthPair::new(10, 20, 50.0).unwrap(),
            SequenceLengthPair::new(30, 40, 50.0).unwrap(),
        ])
        .unwrap();
        assert_eq!(dist.index_for_random(0.0), 0);
        assert_eq!(dist.index_for_random(0.499_999), 0);
        assert_eq!(dist.index_for_random(0.5), 1);
        assert_eq!(dist.index_for_random(1.0), 1);
    }

    #[test]
    fn sequence_distribution_samples_stddev_pairs() {
        let mut rng = RustRandomGenerator::from_seed(Some(6));
        let dist = SequenceLengthDistribution::new(vec![
            SequenceLengthPair::new_with_stddev(100, 10.0, 50, 5.0, 100.0).unwrap(),
        ])
        .unwrap();
        assert!(dist.sample_batch(&mut rng, 0).is_err());
        let samples = dist.sample_batch(&mut rng, 100).unwrap();
        assert_eq!(samples.len(), 100);
        assert!(samples.iter().all(|(isl, osl)| *isl >= 1 && *osl >= 1));
        assert!(samples.iter().any(|(isl, _)| *isl != 100));
    }

    #[test]
    fn sequence_stddev_sampling_covers_each_optional_side() {
        let input_only = SequenceLengthDistribution::new(vec![
            SequenceLengthPair::new_with_stddev(100, 1.0, 50, 0.0, 100.0).unwrap(),
        ])
        .unwrap();
        let mut input_rng = StubRng::new([0.0]);
        input_rng.positive_integer = 101;
        assert_eq!(
            SequenceSampler::sample(&input_only, &mut input_rng).unwrap(),
            (101, 50)
        );
        assert_eq!(input_rng.integer_calls, 1);

        let output_only = SequenceLengthDistribution::new(vec![
            SequenceLengthPair::new_with_stddev(100, 0.0, 50, 1.0, 100.0).unwrap(),
        ])
        .unwrap();
        let mut output_rng = StubRng::new([0.0]);
        output_rng.positive_integer = 51;
        assert_eq!(
            SequenceSampler::sample(&output_only, &mut output_rng).unwrap(),
            (100, 51)
        );
        assert_eq!(output_rng.integer_calls, 1);

        let mut failed_input = StubRng::new([0.0]);
        failed_input.fail_integer = true;
        assert!(SequenceSampler::sample(&input_only, &mut failed_input).is_err());
        let mut failed_output = StubRng::new([0.0]);
        failed_output.fail_integer = true;
        assert!(SequenceSampler::sample(&output_only, &mut failed_output).is_err());

        let huge_input = SequenceLengthDistribution::new(vec![
            SequenceLengthPair::new_with_stddev(i64::MAX, 1.0, 1, 0.0, 100.0).unwrap(),
        ])
        .unwrap();
        let huge_output = SequenceLengthDistribution::new(vec![
            SequenceLengthPair::new_with_stddev(1, 0.0, i64::MAX, 1.0, 100.0).unwrap(),
        ])
        .unwrap();
        let mut real = RustRandomGenerator::from_seed(Some(5));
        assert!(huge_input.sample(&mut real).is_err());
        assert!(huge_output.sample(&mut real).is_err());
    }

    #[test]
    fn sequence_pair_frequencies_match_configured_probabilities() {
        let dist = SequenceLengthDistribution::new(vec![
            SequenceLengthPair::new(10, 20, 20.0).unwrap(),
            SequenceLengthPair::new(30, 40, 30.0).unwrap(),
            SequenceLengthPair::new(50, 60, 50.0).unwrap(),
        ])
        .unwrap();
        let mut rng = RustRandomGenerator::from_seed(Some(919));
        let samples = dist.sample_batch(&mut rng, 100_000).unwrap();
        let expected = [((10, 20), 0.2), ((30, 40), 0.3), ((50, 60), 0.5)];
        for (pair, probability) in expected {
            let observed = samples.iter().filter(|sample| **sample == pair).count() as f64
                / samples.len() as f64;
            assert!(
                (observed - probability).abs() < 0.01,
                "{pair:?}: {observed}"
            );
        }
    }

    #[derive(serde::Deserialize)]
    struct DistributionGolden {
        #[serde(rename = "multimodal_lognormal_peaks_identifier")]
        multimodal_identifier: String,
        #[serde(rename = "multimodal_lognormal_peaks_32x_bits")]
        multimodal_bits: Vec<u64>,
        #[serde(rename = "lognormal_256_226_identifier")]
        lognormal_identifier: String,
        #[serde(rename = "lognormal_256_226_16x_bits")]
        lognormal_bits: Vec<u64>,
        #[serde(rename = "multimodal_bounded_300_1500_identifier")]
        bounded_identifier: String,
        #[serde(rename = "multimodal_bounded_300_1500_32x_bits")]
        bounded_bits: Vec<u64>,
        #[serde(rename = "empirical_weighted_points_identifier")]
        empirical_identifier: String,
        #[serde(rename = "empirical_weighted_points_32x_bits")]
        empirical_bits: Vec<u64>,
    }

    fn load_distribution_golden() -> DistributionGolden {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/rng/data/distribution_python_parity.json"
        );
        let raw = std::fs::read_to_string(path).expect("read distribution parity golden vectors");
        serde_json::from_str(&raw).expect("parse distribution parity golden vectors")
    }

    /// The env_var_production template's ISL peaks: two lognormal modes at 70/30.
    fn template_peaks() -> SamplingDistribution {
        SamplingDistribution::multimodal(vec![
            PeakEntry::new(
                SamplingDistribution::lognormal(256.0, 214.0).expect("peak 0"),
                70.0,
            )
            .expect("peak 0 entry"),
            PeakEntry::new(
                SamplingDistribution::lognormal(2048.0, 1891.0).expect("peak 1"),
                30.0,
            )
            .expect("peak 1 entry"),
        ])
        .expect("template peaks")
    }

    fn assert_oracle_parity(
        distribution: &SamplingDistribution,
        identifier: &str,
        expected_bits: &[u64],
    ) {
        let mut rng = PythonRandomGenerator::from_child_seed(
            PythonRandomGenerator::derive_child_seed(42, identifier),
        );
        for (index, expected) in expected_bits.iter().enumerate() {
            let sample = distribution.sample(&mut rng).expect("sample");
            assert_eq!(
                sample.to_bits(),
                *expected,
                "sample {index} diverged from oracle golden for {identifier}"
            );
        }
    }

    #[test]
    fn distribution_samples_match_oracle_goldens() {
        let golden = load_distribution_golden();
        assert_oracle_parity(
            &template_peaks(),
            &golden.multimodal_identifier,
            &golden.multimodal_bits,
        );
        assert_oracle_parity(
            &SamplingDistribution::lognormal(256.0, 226.0).expect("lognormal"),
            &golden.lognormal_identifier,
            &golden.lognormal_bits,
        );
        assert_oracle_parity(
            &template_peaks()
                .with_bounds(Some(300.0), Some(1500.0))
                .expect("bounded peaks"),
            &golden.bounded_identifier,
            &golden.bounded_bits,
        );
        assert_oracle_parity(
            &SamplingDistribution::empirical(vec![
                EmpiricalPoint::new(128.0, 40.0).expect("point 0"),
                EmpiricalPoint::new(512.0, 35.0).expect("point 1"),
                EmpiricalPoint::new(2048.0, 20.0).expect("point 2"),
                EmpiricalPoint::new(8192.0, 5.0).expect("point 3"),
            ])
            .expect("empirical"),
            &golden.empirical_identifier,
            &golden.empirical_bits,
        );
    }

    #[derive(serde::Deserialize)]
    struct SequenceGolden {
        identifier: String,
        long_context_fixed_32x: Vec<(i64, i64)>,
        stddev_pairs_16x: Vec<(i64, i64)>,
    }

    fn load_sequence_golden() -> SequenceGolden {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/rng/data/sequence_distribution_python_parity.json"
        );
        let raw = std::fs::read_to_string(path).expect("read sequence parity golden vectors");
        serde_json::from_str(&raw).expect("parse sequence parity golden vectors")
    }

    fn assert_sequence_oracle_parity(
        pairs: Vec<SequenceLengthPair>,
        identifier: &str,
        expected: &[(i64, i64)],
    ) {
        let distribution = SequenceLengthDistribution::new(pairs).expect("valid pairs");
        // The oracle sampler lazily derives its RNG from this fixed identifier.
        let mut rng = PythonRandomGenerator::from_child_seed(
            PythonRandomGenerator::derive_child_seed(42, identifier),
        );
        for (index, &expected_pair) in expected.iter().enumerate() {
            let sample = distribution.sample(&mut rng).expect("sample");
            assert_eq!(
                sample, expected_pair,
                "sample {index} diverged from oracle golden for {identifier}"
            );
        }
    }

    #[test]
    fn sequence_distribution_samples_match_oracle_goldens() {
        let golden = load_sequence_golden();
        // long_context.yaml's four weighted fixed pairs.
        assert_sequence_oracle_parity(
            vec![
                SequenceLengthPair::new(2048, 256, 30.0).expect("pair 0"),
                SequenceLengthPair::new(8192, 512, 35.0).expect("pair 1"),
                SequenceLengthPair::new(32000, 512, 25.0).expect("pair 2"),
                SequenceLengthPair::new(64000, 256, 10.0).expect("pair 3"),
            ],
            &golden.identifier,
            &golden.long_context_fixed_32x,
        );
        // Stddevs route both lengths of the first pair through the gauss path
        // while the second pair consumes only the index draw.
        assert_sequence_oracle_parity(
            vec![
                SequenceLengthPair::new_with_stddev(2048, 50.0, 256, 25.0, 60.0).expect("pair 0"),
                SequenceLengthPair::new(8192, 512, 40.0).expect("pair 1"),
            ],
            &golden.identifier,
            &golden.stddev_pairs_16x,
        );
    }
}
