// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Portions derived from NumPy (numpy.random), BSD-3-Clause / NCSA. See ATTRIBUTIONS.md.

//! Byte-exact `numpy.random.RandomState` (legacy MT19937) compatibility.
//!
//! Reproduces the pre-`Generator` numpy API: `init_genrand` seeding,
//! `genrand_int32` tempering, and `_rand_int64`'s bounded sampling, which is
//! what `RandomState.randint` calls. AIPerf's SGLang random-corpus preseed
//! draws its ISL/OSL/offset and BPE top-up sequences from exactly this surface
//! (the Python oracle's `_LegacyRNG`, a thin wrapper over
//! `np.random.RandomState`).
//!
//! This is a different stream from [`super::python_mt::PythonMt19937`]: both
//! are Mersenne Twisters, but CPython seeds through `init_by_array` and draws
//! through `getrandbits`, so the same seed yields unrelated sequences. It is
//! also unrelated to [`super::numpy_generator::NumpyGenerator`] (PCG64).
//!
//! Seeds are 32-bit, because `numpy.random.seed`/`RandomState` reject anything
//! outside `[0, 2**32 - 1]`. AIPerf run seeds are 64-bit — adaptive sweeps and
//! `multi_run.vary_seed_per_trial` hash to the full width, and `--random-seed`
//! is only bounded below — so [`NumpyRandomState::from_u64_seed`] folds first
//! with [`fold_seed_to_uint32`]. The fold is deterministic but not injective:
//! `seed = hi * 2**32 + lo` reduces to `hi ^ lo`, so distinct authored seeds
//! can drive the same stream. That aliasing is a property of MT19937's seeding
//! API, not of the fold, and the oracle warns rather than rejects.
//!
//! Golden vectors in this file's tests were captured from `numpy 2.5.4` at the
//! pinned oracle revision (`aiperf` `ea6756d171`).

use crate::rng::error::{Result, RngError};

/// MT19937 state-vector length.
const STATE_LEN: usize = 624;
/// MT19937 middle-word offset.
const MIDDLE_WORD: usize = 397;
/// MT19937 twist matrix coefficient.
const MATRIX_A: u32 = 0x9908_b0df;
/// Most significant bit of a state word.
const UPPER_MASK: u32 = 0x8000_0000;
/// Remaining bits of a state word.
const LOWER_MASK: u32 = 0x7fff_ffff;

/// A numpy legacy `RandomState` (MT19937) reproduced bit-for-bit.
///
/// Mirrors the Python oracle's `_LegacyRNG`, whose only sampler is
/// `RandomState.randint`. [`Self::integers_inclusive`] is the form the SGLang
/// preseed draws through; the exclusive [`Self::integers`] and
/// [`Self::integers_batch`] forms complete the general-purpose surface this
/// module owns, so a future consumer does not have to re-derive the port.
pub struct NumpyRandomState {
    state: [u32; STATE_LEN],
    index: usize,
}

impl NumpyRandomState {
    /// Construct exactly as `np.random.RandomState(seed)` for a 32-bit seed.
    pub fn from_seed(seed: u32) -> Self {
        let mut state = [0; STATE_LEN];
        state[0] = seed;
        for i in 1..STATE_LEN {
            state[i] = 1_812_433_253_u32
                .wrapping_mul(state[i - 1] ^ (state[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        Self {
            state,
            index: STATE_LEN,
        }
    }

    /// Construct from a full-width AIPerf seed, applying the oracle's
    /// [`fold_seed_to_uint32`] XOR fold first.
    ///
    /// Equivalent to the oracle's
    /// `_LegacyRNG(fold_seed_to_uint32(seed))`.
    pub fn from_u64_seed(seed: u64) -> Self {
        Self::from_seed(fold_seed_to_uint32(seed))
    }

    /// The next tempered 32-bit output word (`genrand_int32`).
    ///
    /// This is the raw stream every legacy draw consumes; it is exposed so
    /// callers and tests can pin the underlying sequence. It is *not* a
    /// uniform draw in any interval — use [`Self::integers`] for that.
    pub fn next_u32(&mut self) -> u32 {
        if self.index >= STATE_LEN {
            // The twist, split at the two points where its modular indices wrap
            // so neither `(i + 1) % STATE_LEN` nor `(i + MIDDLE_WORD) %
            // STATE_LEN` costs a division: `i + 1` only wraps for the final
            // word, and `i + MIDDLE_WORD` wraps from `STATE_LEN - MIDDLE_WORD`
            // onward (there it reads `i + MIDDLE_WORD - STATE_LEN`, the word
            // this pass already rewrote — the in-place aliasing the recurrence
            // requires, and the reason the ranges are ordered exactly as the
            // single loop ran them).
            for i in 0..(STATE_LEN - MIDDLE_WORD) {
                let y = (self.state[i] & UPPER_MASK) | (self.state[i + 1] & LOWER_MASK);
                self.state[i] = self.state[i + MIDDLE_WORD] ^ (y >> 1) ^ mag01(y);
            }
            for i in (STATE_LEN - MIDDLE_WORD)..(STATE_LEN - 1) {
                let y = (self.state[i] & UPPER_MASK) | (self.state[i + 1] & LOWER_MASK);
                self.state[i] = self.state[i + MIDDLE_WORD - STATE_LEN] ^ (y >> 1) ^ mag01(y);
            }
            let y = (self.state[STATE_LEN - 1] & UPPER_MASK) | (self.state[0] & LOWER_MASK);
            self.state[STATE_LEN - 1] = self.state[MIDDLE_WORD - 1] ^ (y >> 1) ^ mag01(y);
            self.index = 0;
        }
        let mut value = self.state[self.index];
        self.index += 1;
        value ^= value >> 11;
        value ^= (value << 7) & 0x9d2c_5680;
        value ^= (value << 15) & 0xefc6_0000;
        value ^ (value >> 18)
    }

    /// `RandomState.randint(low, high)` — one draw in `[low, high)`.
    ///
    /// The oracle's `_LegacyRNG.integers(low)` with no `high` is
    /// `integers(0, low)`.
    pub fn integers(&mut self, low: i64, high: i64) -> Result<i64> {
        let span = exclusive_span(low, high)?;
        Ok(offset(low, self.bounded(span)))
    }

    /// `RandomState.randint(low, high, size)` — `size` independent draws in
    /// `[low, high)`.
    pub fn integers_batch(&mut self, low: i64, high: i64, size: usize) -> Result<Vec<i64>> {
        let span = exclusive_span(low, high)?;
        Ok((0..size).map(|_| offset(low, self.bounded(span))).collect())
    }

    /// `RandomState.randint(low, high + 1)` — one draw in `[low, high]`.
    ///
    /// A one-value interval (`low == high`) returns `low` without consuming a
    /// draw, exactly as numpy's bounded sampler short-circuits a span of one.
    /// The full 64-bit interval (`i64::MIN..=i64::MAX`) has an inclusive span
    /// of `u64::MAX`, whose mask accepts every word, so it draws one unmasked
    /// 64-bit word.
    pub fn integers_inclusive(&mut self, low: i64, high: i64) -> Result<i64> {
        if high < low {
            return Err(RngError::EmptyRange {
                what: "numpy legacy RandomState integers",
            });
        }
        let span = (high as u64).wrapping_sub(low as u64).wrapping_add(1);
        let draw = if span == 0 {
            self.next_u64()
        } else {
            self.bounded(span)
        };
        Ok(offset(low, draw))
    }

    /// The next 64-bit word (`mt19937_next64`): the first `next_u32` output in
    /// the high half, the second in the low half.
    fn next_u64(&mut self) -> u64 {
        let high = u64::from(self.next_u32());
        let low = u64::from(self.next_u32());
        (high << 32) | low
    }

    /// numpy's masked bounded sampler for an exclusive span.
    ///
    /// `span == 1` returns zero without consuming a draw; otherwise the
    /// rejection loop masks each word to the span's bit width and retries
    /// until the value is in range. Spans whose mask fits in 32 bits consume
    /// one `next_u32` per attempt, wider spans one `next_u64` — the split
    /// numpy's `_rand_int64` makes.
    fn bounded(&mut self, span: u64) -> u64 {
        if span == 1 {
            return 0;
        }
        let mask = fill_mask(span - 1);
        if mask <= u64::from(u32::MAX) {
            loop {
                let value = u64::from(self.next_u32()) & mask;
                if value < span {
                    return value;
                }
            }
        } else {
            loop {
                let value = self.next_u64() & mask;
                if value < span {
                    return value;
                }
            }
        }
    }
}

/// Fold a 64-bit AIPerf seed into numpy's legacy 32-bit seeding range.
///
/// XOR-folds the high half into the low half, so every input bit still
/// contributes to the result while landing in `[0, 2**32 - 1]`. Seeds already
/// below `2**32` are returned unchanged, so folding never perturbs an existing
/// reproducible run.
pub fn fold_seed_to_uint32(seed: u64) -> u32 {
    (seed as u32) ^ ((seed >> 32) as u32)
}

/// The exclusive span `high - low`, rejecting an empty interval.
fn exclusive_span(low: i64, high: i64) -> Result<u64> {
    if high <= low {
        return Err(RngError::EmptyRange {
            what: "numpy legacy RandomState integers",
        });
    }
    Ok((high as u64).wrapping_sub(low as u64))
}

/// `low + draw` in wrapping `u64` arithmetic, reinterpreted as `i64` — how
/// numpy applies a bounded draw to a possibly negative offset.
fn offset(low: i64, draw: u64) -> i64 {
    (low as u64).wrapping_add(draw) as i64
}

/// The `mag01` twist term: `MATRIX_A` when `y` is odd, else `0`.
///
/// Written branchlessly (`-(y & 1) & MATRIX_A`) because the low bit of a
/// twisted word is random, so a conditional here mispredicts about half the
/// time across the 624-term twist.
#[inline]
fn mag01(y: u32) -> u32 {
    (y & 1).wrapping_neg() & MATRIX_A
}

/// Set every bit below the highest set bit of `value` (`fill_mask`).
fn fill_mask(mut value: u64) -> u64 {
    value |= value >> 1;
    value |= value >> 2;
    value |= value >> 4;
    value |= value >> 8;
    value |= value >> 16;
    value |= value >> 32;
    value
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Raw tempered words, pinned via `RandomState(seed).randint(0, 2**32, n)`
    /// — a span of `2**32` masks to `0xFFFFFFFF`, so each draw is exactly one
    /// `next_u32` output.
    #[test]
    fn tempered_stream_matches_numpy() {
        for (seed, expected) in [
            (
                0_u32,
                [2_357_136_044, 2_546_248_239, 3_071_714_933, 3_626_093_760],
            ),
            (
                42,
                [1_608_637_542, 3_421_126_067, 4_083_286_876, 787_846_414],
            ),
            (
                1,
                [1_791_095_845, 4_282_876_139, 3_093_770_124, 4_005_303_368],
            ),
            (
                12_345,
                [3_992_670_690, 3_823_185_381, 1_358_822_685, 561_383_553],
            ),
            (
                u32::MAX,
                [419_326_371, 479_346_978, 3_918_654_476, 2_416_749_639],
            ),
        ] {
            let mut state = NumpyRandomState::from_seed(seed);
            let got: Vec<u32> = (0..4).map(|_| state.next_u32()).collect();
            assert_eq!(got, expected, "seed {seed}");
        }
    }

    #[test]
    fn integers_matches_numpy_random_state() {
        for (seed, low, high, expected) in [
            (0_u32, 0_i64, 10_i64, [5, 0, 3, 3, 7, 9]),
            (1, 0, 10, [5, 8, 9, 5, 0, 0]),
            (42, 0, 10, [6, 3, 7, 4, 6, 9]),
            (12_345, 0, 10, [2, 5, 1, 4, 9, 5]),
            (u32::MAX, 0, 10, [3, 2, 7, 4, 0, 6]),
            (42, 1, 100, [52, 93, 15, 72, 61, 21]),
            (0, 0, 50_257, [2732, 43_567, 42_613, 45_891, 21_243, 30_403]),
            (42, 0, 50_257, [15_795, 860, 38_158, 44_732, 11_284, 6265]),
        ] {
            let mut state = NumpyRandomState::from_seed(seed);
            let got = state.integers_batch(low, high, 6).unwrap();
            assert_eq!(got, expected, "seed {seed} [{low}, {high})");
        }
    }

    /// Spans wider than `u32` take numpy's 64-bit path; negative offsets wrap
    /// through `u64` exactly as numpy's `off + value` does.
    #[test]
    fn integers_matches_numpy_for_wide_and_negative_ranges() {
        let mut state = NumpyRandomState::from_seed(42);
        assert_eq!(
            state.integers_batch(0, 1 << 40, 4).unwrap(),
            [
                441_507_790_259_i64,
                395_924_837_646,
                458_615_280_711,
                810_017_303_572
            ]
        );

        let mut state = NumpyRandomState::from_seed(0);
        assert_eq!(
            state.integers_batch(0, 1 << 40, 4).unwrap(),
            [
                741_280_623_151_i64,
                506_137_267_392,
                291_447_657_211,
                841_157_541_223
            ]
        );

        let mut state = NumpyRandomState::from_seed(42);
        assert_eq!(
            state.integers_batch(-100, -50, 4).unwrap(),
            [-62_i64, -72, -86, -58]
        );

        let mut state = NumpyRandomState::from_seed(0);
        assert_eq!(
            state.integers_batch(-100, -50, 4).unwrap(),
            [-56_i64, -53, -100, -97]
        );

        // A span of exactly 2**32 still masks to 32 bits, so it draws one word
        // per value rather than switching to the 64-bit path.
        let mut state = NumpyRandomState::from_seed(42);
        assert_eq!(
            state.integers_batch(0, 1 << 32, 4).unwrap(),
            [1_608_637_542_i64, 3_421_126_067, 4_083_286_876, 787_846_414]
        );

        // One past that boundary is the smallest span on the 64-bit path: two
        // words per attempt, high word first. The mask keeps only the low bit
        // of the high word, so these values are the stream's second, fourth,
        // sixth and eighth words (the high words are even and mask to zero).
        let mut state = NumpyRandomState::from_seed(42);
        assert_eq!(
            state.integers_batch(0, (1 << 32) + 1, 4).unwrap(),
            [3_421_126_067_i64, 787_846_414, 3_348_747_335, 2_563_451_924]
        );
        let mut state = NumpyRandomState::from_seed(0);
        assert_eq!(
            state.integers_batch(0, (1 << 32) + 1, 4).unwrap(),
            [2_546_248_239_i64, 1_277_901_399, 243_580_376, 1_171_049_868]
        );
    }

    /// numpy's bounded sampler returns the offset of a one-value interval
    /// without drawing: the stream position after `randint(12, 13)` twice is
    /// still the start of the stream.
    #[test]
    fn one_value_intervals_do_not_advance_the_stream() {
        let mut state = NumpyRandomState::from_seed(0);
        assert_eq!(state.integers(12, 13).unwrap(), 12);
        assert_eq!(state.integers(12, 13).unwrap(), 12);
        assert_eq!(state.integers_inclusive(7, 7).unwrap(), 7);
        assert_eq!(
            state.integers_batch(0, 10, 3).unwrap(),
            [5, 0, 3],
            "no draw may be consumed by the constant intervals"
        );
    }

    #[test]
    fn integers_inclusive_matches_randint_with_an_inclusive_high() {
        for (seed, low, high, expected) in [
            (0_u32, 0_i64, 9_i64, [5, 0, 3, 3, 7, 9]),
            (42, 1, 99, [52, 93, 15, 72, 61, 21]),
            (7, 0, 999, [175, 196, 537, 502, 579, 211]),
        ] {
            let mut state = NumpyRandomState::from_seed(seed);
            let got: Vec<i64> = (0..6)
                .map(|_| state.integers_inclusive(low, high).unwrap())
                .collect();
            assert_eq!(got, expected, "seed {seed} [{low}, {high}]");
        }
    }

    #[test]
    fn batch_matches_the_scalar_sequence() {
        let mut batch = NumpyRandomState::from_seed(12_345);
        let batched = batch.integers_batch(0, 50_257, 16).unwrap();
        let mut scalar = NumpyRandomState::from_seed(12_345);
        let sequential: Vec<i64> = (0..16)
            .map(|_| scalar.integers(0, 50_257).unwrap())
            .collect();
        assert_eq!(batched, sequential);
        assert_eq!(
            batch.next_u32(),
            scalar.next_u32(),
            "both must leave the stream at the same position"
        );
    }

    #[test]
    fn fold_matches_the_oracle() {
        for (seed, folded) in [
            (0_u64, 0_u32),
            (5, 5),
            (4_294_967_295, 4_294_967_295),
            (4_294_967_296, 1),
            (4_294_967_300, 5),
            (0xDEAD_BEEF_CAFE_BABE, 340_984_913),
            ((1 << 63) + 7, 2_147_483_655),
            (u64::MAX, 0),
        ] {
            assert_eq!(fold_seed_to_uint32(seed), folded, "seed {seed}");
        }
    }

    /// A folded 64-bit seed must reproduce the oracle's
    /// `RandomState(fold_seed_to_uint32(seed))` stream, and seeds that fold
    /// together alias by construction.
    #[test]
    fn from_u64_seed_applies_the_fold() {
        let mut folded = NumpyRandomState::from_u64_seed(4_294_967_300);
        assert_eq!(folded.integers_batch(0, 10, 3).unwrap(), [3, 6, 6]);

        let mut direct = NumpyRandomState::from_seed(5);
        assert_eq!(direct.integers_batch(0, 10, 3).unwrap(), [3, 6, 6]);

        let mut aliased = NumpyRandomState::from_u64_seed(u64::MAX);
        let mut zero = NumpyRandomState::from_seed(0);
        assert_eq!(
            aliased.integers_batch(0, 1000, 4).unwrap(),
            zero.integers_batch(0, 1000, 4).unwrap()
        );
    }

    #[test]
    fn empty_ranges_are_rejected() {
        let mut state = NumpyRandomState::from_seed(0);
        assert_eq!(
            state.integers(5, 5).unwrap_err(),
            RngError::EmptyRange {
                what: "numpy legacy RandomState integers"
            }
        );
        assert_eq!(
            state.integers(5, 4).unwrap_err(),
            RngError::EmptyRange {
                what: "numpy legacy RandomState integers"
            }
        );
        assert_eq!(
            state.integers_inclusive(5, 4).unwrap_err(),
            RngError::EmptyRange {
                what: "numpy legacy RandomState integers"
            }
        );
    }

    /// The full 64-bit interval is expressible: numpy's inclusive span is
    /// `u64::MAX`, whose mask accepts every word, so each draw is one unmasked
    /// `next_u64`. Pinned with the following draws so the stream position is
    /// covered too.
    #[test]
    fn full_width_interval_matches_numpy() {
        for (seed, expected, tail) in [
            (
                42_u32,
                [
                    -2_314_326_399_425_823_309_i64,
                    8_314_211_556_539_077_902,
                    4_279_532_810_384_561_223,
                    1_819_927_849_474_927_636,
                ],
                [614_i64, 121, 466],
            ),
            (
                0,
                [
                    900_450_186_894_289_455_i64,
                    3_969_543_146_641_149_120,
                    1_895_649_597_198_586_619,
                    827_948_490_035_658_087,
                ],
                [9_i64, 723, 277],
            ),
        ] {
            let mut state = NumpyRandomState::from_seed(seed);
            let got: Vec<i64> = (0..4)
                .map(|_| state.integers_inclusive(i64::MIN, i64::MAX).unwrap())
                .collect();
            assert_eq!(got, expected, "seed {seed}");
            assert_eq!(
                state.integers_batch(0, 1000, 3).unwrap(),
                tail,
                "stream position after the full-width draws, seed {seed}"
            );
        }
    }
}
