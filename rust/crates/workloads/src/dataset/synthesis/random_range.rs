// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reference-compatible random ISL/OSL range plans.

use std::collections::HashSet;
use std::sync::{Mutex, OnceLock};

use crate::dataset::error::{DatasetError, Result};
use aiperf_core::rng::RandomGenerator;
use aiperf_core::rng::compat::numpy_generator::NumpyGenerator;
use aiperf_core::rng::compat::numpy_random_state::{NumpyRandomState, fold_seed_to_uint32};
use aiperf_core::rng::compat::python_random::PythonRandomGenerator;

pub(crate) use aiperf_core::config::model::random_range::{
    RandomCorpusStyle, RandomRangeRatioInput,
};

/// Independent input/output window ratios.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RandomRangeRatio {
    input: f64,
    output: f64,
}

impl RandomRangeRatio {
    /// Lower the authored syntax into checked ratios for `style`.
    ///
    /// Inherent to the checked type rather than to `RandomRangeRatioInput`
    /// because the authored syntax is owned by `aiperf_core::config`.
    pub fn from_input(input: RandomRangeRatioInput, style: RandomCorpusStyle) -> Result<Self> {
        let ratio = match input {
            RandomRangeRatioInput::Same(value) => Self::same(value)?,
            RandomRangeRatioInput::Split { input, output } => Self::new(input, output)?,
        };
        ratio.validate(style)
    }

    /// Apply one ratio to both input and output windows.
    pub fn same(ratio: f64) -> Result<Self> {
        Self::new(ratio, ratio)
    }

    /// Construct independently authored input/output ratios.
    pub fn new(input: f64, output: f64) -> Result<Self> {
        if !input.is_finite() || !output.is_finite() || input < 0.0 || output < 0.0 {
            return Err(DatasetError::Validation(format!(
                "random range ratios must be finite and non-negative; got input={input}, output={output}"
            )));
        }
        Ok(Self { input, output })
    }

    /// Validate style-specific endpoints and shape.
    pub fn validate(self, style: RandomCorpusStyle) -> Result<Self> {
        match style {
            RandomCorpusStyle::Vllm if self.input >= 1.0 || self.output >= 1.0 => {
                Err(DatasetError::Validation(format!(
                    "vllm random range ratios must be within [0, 1); got input={}, output={}",
                    self.input, self.output
                )))
            }
            RandomCorpusStyle::Sglang
                if self.input > 1.0
                    || self.output > 1.0
                    || self.input.to_bits() != self.output.to_bits() =>
            {
                Err(DatasetError::Validation(format!(
                    "sglang random range ratio must be one value within [0, 1]; got input={}, output={}",
                    self.input, self.output
                )))
            }
            _ => Ok(self),
        }
    }
}

/// Checked style-specific bounds, before a run seed is applied.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RandomRangePlan {
    style: RandomCorpusStyle,
    input_bounds: (i64, i64),
    output_bounds: (i64, i64),
    special_tokens: i64,
}

impl RandomRangePlan {
    /// Build inclusive bounds from authored fixed means.
    pub fn new(
        style: RandomCorpusStyle,
        input_mean: i64,
        output_mean: i64,
        ratio: RandomRangeRatio,
        special_tokens: i64,
    ) -> Result<Self> {
        if input_mean < 0 || output_mean <= 0 || special_tokens < 0 {
            return Err(DatasetError::Validation(format!(
                "random range means require ISL >= 0, OSL > 0, and special tokens >= 0; got ISL={input_mean}, OSL={output_mean}, special={special_tokens}"
            )));
        }
        let ratio = ratio.validate(style)?;
        let bounds = |mean: i64, r: f64, floor: i64| {
            let low = ((mean as f64) * (1.0 - r)).floor() as i64;
            let high = ((mean as f64) * (1.0 + r)).ceil() as i64;
            (low.max(floor), high.max(floor))
        };
        let (input_bounds, output_bounds) = match style {
            RandomCorpusStyle::Vllm => (
                bounds((input_mean - special_tokens).max(0), ratio.input, 0),
                bounds(output_mean, ratio.output, 1),
            ),
            RandomCorpusStyle::Sglang => (
                (
                    (((input_mean as f64) * ratio.input).floor() as i64)
                        .max(1)
                        .min(input_mean),
                    input_mean,
                ),
                (
                    (((output_mean as f64) * ratio.output).floor() as i64)
                        .max(1)
                        .min(output_mean),
                    output_mean,
                ),
            ),
        };
        Ok(Self {
            style,
            input_bounds,
            output_bounds,
            special_tokens,
        })
    }

    /// Inclusive input bounds before SGLang's per-sample adjustment.
    pub const fn input_bounds(&self) -> (i64, i64) {
        self.input_bounds
    }

    /// Inclusive output bounds.
    pub const fn output_bounds(&self) -> (i64, i64) {
        self.output_bounds
    }

    /// Reject a vLLM window whose smallest prefix-plus-body input is empty.
    pub fn validate_minimum_input(&self, prefix_tokens: usize) -> Result<()> {
        if self.style == RandomCorpusStyle::Sglang {
            return Ok(());
        }
        let prefix_tokens = i64::try_from(prefix_tokens).map_err(|_| {
            DatasetError::Validation("synthetic prompt prefix length exceeds i64".into())
        })?;
        let minimum = prefix_tokens
            .checked_add(self.input_bounds.0)
            .ok_or_else(|| DatasetError::Validation("minimum synthetic input overflow".into()))?;
        if minimum < 1 {
            return Err(DatasetError::Validation(format!(
                "vllm random range produces a minimum input of {minimum} tokens after special-token adjustment; increase --isl or --prompt-prefix-length, or reduce --random-range-ratio"
            )));
        }
        Ok(())
    }

    /// Apply the style-specific post-draw input adjustment.
    pub fn adjust_input(&self, input: i64) -> i64 {
        match self.style {
            RandomCorpusStyle::Vllm => input,
            RandomCorpusStyle::Sglang => (input - self.special_tokens).max(1),
        }
    }

    /// Live `(ISL, OSL)` pair draw on the oracle's derived
    /// `models.range_ratio.distribution` PCG64 stream — the
    /// `RangeRatioDistribution.sample` path taken when no preseed cache is
    /// active or once it is exhausted. Both reference
    /// styles draw on this stream; SGLang overrides only the preseed
    /// algorithm. Applies the style's post-draw input adjustment like the
    /// oracle's `adjust_sampled_isl`.
    pub fn live_pair(&self, rng: &mut PythonRandomGenerator) -> Result<(i64, i64)> {
        let input = live_integers(rng, self.input_bounds)?;
        let output = live_integers(rng, self.output_bounds)?;
        Ok((self.adjust_input(input), output))
    }

    /// Draw all inputs, then outputs, then offsets from one reference stream.
    /// A latched `cancellation` returns typed interruption before the next draw.
    pub fn preseed(
        &self,
        entries: usize,
        seed: u64,
        vocab_size: u32,
        cancellation: Option<&aiperf_core::clock::cancellation::RunCancellation>,
    ) -> Result<SeededRandomRangePlan> {
        if vocab_size == 0 {
            return Err(DatasetError::Validation(
                "random corpus requires a non-empty tokenizer vocabulary".into(),
            ));
        }
        if self.style == RandomCorpusStyle::Sglang && seed > u64::from(u32::MAX) {
            warn_folded_sglang_seed(seed);
        }
        let mut inputs = Vec::with_capacity(entries);
        let mut outputs = Vec::with_capacity(entries);
        let mut offsets = Vec::with_capacity(entries);
        let mut stream = ReferenceRandomStream::from_seed(self.style, seed);
        let check_cancellation = || -> Result<()> {
            if cancellation.is_some_and(|source| source.is_cancelled()) {
                return Err(aiperf_core::clock::cancellation::RunCancellationError(
                    "dataset random-range sampling cancelled",
                )
                .into());
            }
            Ok(())
        };
        for _ in 0..entries {
            check_cancellation()?;
            inputs.push(self.adjust_input(stream.draw_inclusive(self.input_bounds)?));
        }
        for _ in 0..entries {
            check_cancellation()?;
            outputs.push(stream.draw_inclusive(self.output_bounds)?);
        }
        for _ in 0..entries {
            check_cancellation()?;
            offsets.push(stream.draw_indices(vocab_size as usize, 1)?[0]);
        }
        Ok(SeededRandomRangePlan {
            policy: self.clone(),
            inputs,
            outputs,
            offsets,
            seed,
            vocab_size,
        })
    }
}

/// Cached reference draws for one synthetic dataset composition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeededRandomRangePlan {
    policy: RandomRangePlan,
    inputs: Vec<i64>,
    outputs: Vec<i64>,
    offsets: Vec<usize>,
    seed: u64,
    vocab_size: u32,
}

impl SeededRandomRangePlan {
    /// Preseeded inputs in conversation order.
    pub fn inputs(&self) -> &[i64] {
        &self.inputs
    }
    /// Preseeded outputs in conversation order.
    pub fn outputs(&self) -> &[i64] {
        &self.outputs
    }
    /// Preseeded prompt offsets in conversation order.
    pub fn offsets(&self) -> &[usize] {
        &self.offsets
    }

    /// Reference corpus style retained by this seeded plan.
    pub const fn style(&self) -> RandomCorpusStyle {
        self.policy.style
    }

    /// Recreate the shared reference stream immediately after the offset draws.
    pub(crate) fn continuation(&self) -> Result<ReferenceRandomStream> {
        let mut stream = ReferenceRandomStream::from_seed(self.policy.style, self.seed);
        for _ in 0..self.inputs.len() {
            stream.draw_inclusive(self.policy.input_bounds)?;
        }
        for _ in 0..self.outputs.len() {
            stream.draw_inclusive(self.policy.output_bounds)?;
        }
        for _ in 0..self.offsets.len() {
            stream.draw_indices(self.vocab_size as usize, 1)?;
        }
        Ok(stream)
    }

    /// Cached pair at one turn ordinal; `None` signals reference-cache exhaustion.
    pub fn pair(&self, ordinal: usize) -> Option<(i64, i64)> {
        Some((*self.inputs.get(ordinal)?, *self.outputs.get(ordinal)?))
    }

    /// Deterministic post-cache pair. Reference parity has already ended
    /// here; the oracle falls back to live draws on the derived
    /// `models.range_ratio.distribution` PCG64 stream.
    pub fn fallback_pair(&self, rng: &mut PythonRandomGenerator) -> Result<(i64, i64)> {
        self.policy.live_pair(rng)
    }
}

/// How a random-range run sources its paired ISL/OSL draws.
///
/// The oracle preseeds the reference stream only when the corpus is RANDOM;
/// every other corpus takes the live-draw path for every turn.
#[derive(Clone, Debug, PartialEq)]
pub enum RandomRangeDraws {
    /// RANDOM corpus: reference-ordered preseeded pairs; turns past the cache
    /// live-draw on the derived range-ratio stream.
    Preseeded(SeededRandomRangePlan),
    /// Non-RANDOM corpora: every turn live-draws on the derived range-ratio
    /// stream.
    Live(RandomRangePlan),
}

/// `integers(low, high + 1)` with the same bound guards as the preseed
/// path's `ReferenceRandomStream::draw_inclusive`: the numpy PCG64 mirror
/// supports spans up to `u32::MAX`.
fn live_integers(rng: &mut PythonRandomGenerator, bounds: (i64, i64)) -> Result<i64> {
    let (low, high) = bounds;
    if low < 0 || high < low {
        return Err(DatasetError::Validation(format!(
            "random range bounds must satisfy 0 <= low <= high; got {low}..={high}"
        )));
    }
    let high_exclusive = high
        .checked_add(1)
        .ok_or_else(|| DatasetError::Validation("random range upper bound exceeds i64".into()))?;
    let span = u64::try_from(high - low)
        .map_err(|_| DatasetError::Validation("random range span is invalid".into()))?;
    if span > u64::from(u32::MAX) {
        return Err(DatasetError::Validation(format!(
            "random range span {span} exceeds the supported u32 interval"
        )));
    }
    Ok(rng.integers(low, high_exclusive))
}

fn warn_folded_sglang_seed(seed: u64) {
    static WARNED: OnceLock<Mutex<HashSet<u64>>> = OnceLock::new();
    let warned = WARNED.get_or_init(|| Mutex::new(HashSet::new()));
    let is_first = warned
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .insert(seed);
    if is_first {
        tracing::warn!(
            component = "dataset.random_range",
            seed,
            folded_seed = fold_seed_to_uint32(seed),
            "SGLang MT19937 folds seeds wider than u32; distinct authored seeds may alias"
        );
    }
}

pub(crate) struct ReferenceRandomStream {
    inner: ReferenceRandomStreamKind,
}

#[allow(clippy::large_enum_variant)]
enum ReferenceRandomStreamKind {
    Vllm(NumpyGenerator),
    Sglang(NumpyRandomState),
}

impl ReferenceRandomStream {
    fn from_seed(style: RandomCorpusStyle, seed: u64) -> Self {
        let inner = match style {
            RandomCorpusStyle::Vllm => {
                ReferenceRandomStreamKind::Vllm(NumpyGenerator::from_seed(seed))
            }
            RandomCorpusStyle::Sglang => {
                ReferenceRandomStreamKind::Sglang(NumpyRandomState::from_u64_seed(seed))
            }
        };
        Self { inner }
    }

    fn draw_inclusive(&mut self, bounds: (i64, i64)) -> Result<i64> {
        let (low, high) = bounds;
        if low < 0 || high < low {
            return Err(DatasetError::Validation(format!(
                "random range bounds must satisfy 0 <= low <= high; got {low}..={high}"
            )));
        }
        match &mut self.inner {
            ReferenceRandomStreamKind::Vllm(rng) => {
                let high_exclusive = high.checked_add(1).ok_or_else(|| {
                    DatasetError::Validation("vllm random range upper bound exceeds i64".into())
                })?;
                let span = u64::try_from(high - low).map_err(|_| {
                    DatasetError::Validation("vllm random range span is invalid".into())
                })?;
                if span > u64::from(u32::MAX) {
                    return Err(DatasetError::Validation(format!(
                        "vllm random range span {span} exceeds the supported u32 interval"
                    )));
                }
                Ok(rng.integers(low, high_exclusive))
            }
            ReferenceRandomStreamKind::Sglang(rng) => {
                let low = u32::try_from(low).map_err(|_| {
                    DatasetError::Validation("sglang random range lower bound exceeds u32".into())
                })?;
                let high = u32::try_from(high).map_err(|_| {
                    DatasetError::Validation("sglang random range upper bound exceeds u32".into())
                })?;
                sglang_inclusive(rng, i64::from(low), i64::from(high))
            }
        }
    }

    pub(crate) fn draw_indices(&mut self, upper: usize, count: usize) -> Result<Vec<usize>> {
        if upper == 0 {
            return Err(DatasetError::Validation(
                "reference random token pool cannot be empty".into(),
            ));
        }
        let upper = u32::try_from(upper).map_err(|_| {
            DatasetError::Validation("reference random token pool exceeds u32".into())
        })?;
        match &mut self.inner {
            ReferenceRandomStreamKind::Vllm(rng) => Ok((0..count)
                .map(|_| rng.integers(0, i64::from(upper)) as usize)
                .collect()),
            ReferenceRandomStreamKind::Sglang(rng) => Ok((0..count)
                .map(|_| sglang_inclusive(rng, 0, i64::from(upper) - 1).map(|draw| draw as usize))
                .collect::<Result<Vec<_>>>()?),
        }
    }
}

/// One SGLang MT19937 draw over an inclusive range.
///
/// Every caller validates the bounds first (`0 <= low <= high`, both within
/// `u32`), so the sampler's empty-range rejection is unreachable from here; it
/// is surfaced as a validation error rather than unwrapped so a future caller
/// that drops the guard fails closed.
fn sglang_inclusive(rng: &mut NumpyRandomState, low: i64, high: i64) -> Result<i64> {
    rng.integers_inclusive(low, high).map_err(|error| {
        DatasetError::Validation(format!(
            "sglang reference draw over {low}..={high} failed: {error}"
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancelled_random_range_sampling_preserves_typed_interruption() {
        let source = aiperf_core::clock::cancellation::RunCancellation::new();
        source.cancel();
        let plan = RandomRangePlan::new(
            RandomCorpusStyle::Vllm,
            12,
            4,
            RandomRangeRatio::same(0.0).unwrap(),
            0,
        )
        .unwrap();
        let error = plan.preseed(100, 0, 10, Some(&source)).unwrap_err();
        assert_eq!(error.to_string(), "dataset random-range sampling cancelled");
        assert!(
            anyhow::Error::new(error).chain().any(|cause| {
                cause.is::<aiperf_core::clock::cancellation::RunCancellationError>()
            })
        );
    }

    /// Oracle-pinned SGLang preseed: `np.random.RandomState(fold(seed))` draws
    /// `randint(input_low, input_high + 1, n)`, then the same for outputs,
    /// then `randint(0, vocab_size, n)` for the offsets, each ISL shifted by
    /// `max(1, isl - num_special_tokens)` after the draw.
    ///
    /// Reference vectors captured from the Python oracle at `ea6756d171`,
    /// using numpy 2.5.4.
    #[test]
    fn sglang_preseed_matches_the_oracle() {
        for (
            input_mean,
            output_mean,
            ratio,
            special_tokens,
            seed,
            vocab_size,
            inputs,
            outputs,
            offsets,
        ) in [
            (
                1024,
                256,
                0.5,
                0,
                42_u64,
                50_257,
                vec![614, 947, 782, 618, 583],
                vec![148, 230, 249, 202, 215],
                vec![44_131, 16_023, 41_090, 1685, 769],
            ),
            (
                // The same stream as seed 5: 2**32 + 4 folds to 5.
                1024,
                256,
                0.5,
                0,
                4_294_967_300_u64,
                50_257,
                vec![718, 630, 912, 585, 520],
                vec![240, 135, 241, 208, 155],
                vec![42_028, 8397, 36_271, 34_772, 31_830],
            ),
            (
                100,
                50,
                0.25,
                3,
                7_u64,
                1000,
                vec![69, 90, 47, 89],
                vec![31, 35, 40, 26],
                vec![535, 584, 345, 366],
            ),
        ] {
            let entries = inputs.len();
            let plan = RandomRangePlan::new(
                RandomCorpusStyle::Sglang,
                input_mean,
                output_mean,
                RandomRangeRatio::same(ratio).unwrap(),
                special_tokens,
            )
            .unwrap()
            .preseed(entries, seed, vocab_size, None)
            .unwrap();
            assert_eq!(plan.inputs(), inputs, "inputs for seed {seed}");
            assert_eq!(plan.outputs(), outputs, "outputs for seed {seed}");
            assert_eq!(plan.offsets(), offsets, "offsets for seed {seed}");
        }
    }

    #[test]
    fn continuation_starts_after_all_lengths_and_offsets() {
        for (style, expected) in [
            (RandomCorpusStyle::Vllm, vec![4, 2, 2, 0, 0]),
            (RandomCorpusStyle::Sglang, vec![3, 3, 7, 3, 5]),
        ] {
            let ratio = RandomRangeRatio::same(match style {
                RandomCorpusStyle::Vllm => 0.0,
                RandomCorpusStyle::Sglang => 1.0,
            })
            .unwrap();
            let plan = RandomRangePlan::new(style, 12, 4, ratio, 0)
                .unwrap()
                .preseed(2, 0, 10, None)
                .unwrap();
            assert_eq!(
                plan.continuation().unwrap().draw_indices(9, 5).unwrap(),
                expected
            );
        }
    }

    #[test]
    fn unsupported_reference_bounds_fail_instead_of_panicking() {
        let plan = RandomRangePlan::new(
            RandomCorpusStyle::Vllm,
            i64::MAX,
            1,
            RandomRangeRatio::same(0.0).unwrap(),
            0,
        )
        .unwrap();
        assert!(plan.preseed(1, 0, 10, None).is_err());

        let plan = RandomRangePlan::new(
            RandomCorpusStyle::Sglang,
            i64::from(u32::MAX) + 1,
            1,
            RandomRangeRatio::same(1.0).unwrap(),
            0,
        )
        .unwrap();
        assert!(plan.preseed(1, 0, 10, None).is_err());
    }

    #[test]
    fn vllm_empty_minimum_requires_an_additive_prefix() {
        let plan = RandomRangePlan::new(
            RandomCorpusStyle::Vllm,
            2,
            16,
            RandomRangeRatio::same(0.9).unwrap(),
            0,
        )
        .unwrap();
        let error = plan.validate_minimum_input(0).unwrap_err().to_string();
        assert!(error.contains("--isl"));
        assert!(error.contains("--prompt-prefix-length"));
        assert!(error.contains("--random-range-ratio"));
        plan.validate_minimum_input(20).unwrap();

        RandomRangePlan::new(
            RandomCorpusStyle::Sglang,
            2,
            16,
            RandomRangeRatio::same(0.9).unwrap(),
            0,
        )
        .unwrap()
        .validate_minimum_input(0)
        .unwrap();
    }
}
