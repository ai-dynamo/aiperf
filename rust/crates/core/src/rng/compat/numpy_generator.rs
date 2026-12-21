// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Portions derived from NumPy (numpy.random), BSD-3-Clause / NCSA. See ATTRIBUTIONS.md.
//! Byte-exact `numpy.random.Generator` compatibility atop
//! the [`NumpyPcg64`] bit generator.
//!
//! Reproduces `np.random.default_rng(seed).<method>()` bit-for-bit for the
//! methods AIPerf's seeded dataset generators use: `random`, `standard_normal`,
//! `normal`, `lognormal`, `integers`, `bytes`, and weighted/uniform `choice`.
//! Algorithms are transcribed from the NumPy 1.26.4 C source
//! (`src/distributions/distributions.c`, `_generator.pyx`), cited per method;
//! the normal-ziggurat tables are extracted verbatim in
//! `crate::rng::compat::ziggurat_constants`. The golden vectors in this file's
//! tests come from numpy 2.5.1, which produces the same streams for these
//! methods.

use crate::rng::compat::numpy_pcg64::NumpyPcg64;
use crate::rng::compat::ziggurat_constants::{
    FI_DOUBLE, KI_DOUBLE, WI_DOUBLE, ZIGGURAT_NOR_INV_R, ZIGGURAT_NOR_R,
};
use crate::rng::error::{Result, RngError};

/// A numpy `Generator` (PCG64) reproduced bit-for-bit.
#[derive(Clone)]
pub struct NumpyGenerator {
    bit: NumpyPcg64,
}

impl NumpyGenerator {
    /// Construct from an integer seed, exactly as `np.random.default_rng(seed)`.
    pub fn from_seed(seed: u64) -> Self {
        Self {
            bit: NumpyPcg64::from_u64_seed(seed),
        }
    }

    /// `random()` — a float64 in `[0, 1)` (`next_double`).
    pub fn random(&mut self) -> f64 {
        self.bit.next_double()
    }

    /// `random(size)` — `size` draws.
    pub fn random_batch(&mut self, size: usize) -> Vec<f64> {
        (0..size).map(|_| self.bit.next_double()).collect()
    }

    /// `shuffle(x)` — Fisher-Yates in place, delegating to the wrapped
    /// [`NumpyPcg64`] bit generator.
    pub fn shuffle<T>(&mut self, x: &mut [T]) {
        self.bit.shuffle(x);
    }

    /// `standard_normal()` — the byte-exact normal ziggurat from
    /// `random_standard_normal` (`distributions.c`). 99.3% fast path.
    pub fn standard_normal(&mut self) -> f64 {
        loop {
            let r = self.bit.next_u64();
            let idx = (r & 0xff) as usize;
            let r = r >> 8;
            let sign = r & 0x1;
            let rabs = (r >> 1) & 0x000f_ffff_ffff_ffff;
            let mut x = rabs as f64 * WI_DOUBLE[idx];
            if sign & 0x1 == 1 {
                x = -x;
            }
            if rabs < KI_DOUBLE[idx] {
                return x; // 99.3% of the time
            }
            if idx == 0 {
                // Tail: sample from the exponential tail beyond R.
                loop {
                    let xx = -ZIGGURAT_NOR_INV_R * (-self.bit.next_double()).ln_1p();
                    let yy = -(-self.bit.next_double()).ln_1p();
                    if yy + yy > xx * xx {
                        return if (rabs >> 8) & 0x1 == 1 {
                            -(ZIGGURAT_NOR_R + xx)
                        } else {
                            ZIGGURAT_NOR_R + xx
                        };
                    }
                }
            } else if (FI_DOUBLE[idx - 1] - FI_DOUBLE[idx]) * self.bit.next_double()
                + FI_DOUBLE[idx]
                < (-0.5 * x * x).exp()
            {
                return x;
            }
        }
    }

    /// `normal(loc, scale)` = `loc + scale * standard_normal()`
    /// (`random_normal`).
    pub fn normal(&mut self, loc: f64, scale: f64) -> f64 {
        loc + scale * self.standard_normal()
    }

    /// `normal(loc, scale, size)` — `size` independent draws.
    pub fn normal_batch(&mut self, loc: f64, scale: f64, size: usize) -> Vec<f64> {
        (0..size).map(|_| self.normal(loc, scale)).collect()
    }

    /// `lognormal(mean, sigma)` = `exp(normal(mean, sigma))`
    /// (`random_lognormal`).
    pub fn lognormal(&mut self, mean: f64, sigma: f64) -> f64 {
        self.normal(mean, sigma).exp()
    }

    /// Bounded uint32 via numpy's Lemire algorithm
    /// (`buffered_bounded_lemire_uint32`). `rng` is the inclusive span
    /// (`high - 1 - low` for an exclusive `high`), and must be `!= 0xFFFFFFFF`.
    fn bounded_lemire_u32(&mut self, rng: u32) -> u32 {
        let rng_excl = (rng as u64) + 1;
        let mut m = (self.bit.next_u32() as u64) * rng_excl;
        let mut leftover = m & 0xFFFF_FFFF;
        if leftover < rng_excl {
            let threshold = (u32::MAX as u64 - rng as u64) % rng_excl;
            while leftover < threshold {
                m = (self.bit.next_u32() as u64) * rng_excl;
                leftover = m & 0xFFFF_FFFF;
            }
        }
        (m >> 32) as u32
    }

    /// `integers(low, high)` (endpoint exclusive) — one draw in `[low, high)`.
    /// Uses `random_bounded_uint64_fill`'s `rng <= 0xFFFFFFFF` Lemire path,
    /// which is the branch AIPerf's small-range integer draws hit.
    pub fn integers(&mut self, low: i64, high: i64) -> i64 {
        let rng = (high - 1 - low) as u64; // inclusive span
        if rng == 0 {
            return low;
        }
        assert!(
            rng <= 0xFFFF_FFFF,
            "integers range must fit in u32 for NumPy-compatible sampling"
        );
        if rng == 0xFFFF_FFFF {
            return low + self.bit.next_u32() as i64;
        }
        low + self.bounded_lemire_u32(rng as u32) as i64
    }

    /// `integers(low, high, size)` — `size` independent draws.
    pub fn integers_batch(&mut self, low: i64, high: i64, size: usize) -> Vec<i64> {
        (0..size).map(|_| self.integers(low, high)).collect()
    }

    /// `bytes(length)` — `ceil(length/4)` raw uint32 words written little-endian,
    /// truncated to `length` (`integers(0, 2**32, n_uint32, uint32).tobytes()`;
    /// that range hits the `rng == 0xFFFFFFFF` raw-`next_uint32` path).
    pub fn bytes(&mut self, length: usize) -> Vec<u8> {
        let mut out = vec![0; length];
        self.fill_bytes_into(&mut out);
        out
    }

    /// The allocation-free form of [`Self::bytes`]: the identical words are
    /// written little-endian straight into `dest` (same draws, same order,
    /// same truncation), without the intermediate `Vec` and copy.
    pub fn fill_bytes_into(&mut self, dest: &mut [u8]) {
        let (chunks, remainder) = dest.as_chunks_mut::<4>();
        for chunk in chunks {
            *chunk = self.bit.next_u32().to_le_bytes();
        }
        if !remainder.is_empty() {
            let word = self.bit.next_u32().to_le_bytes();
            remainder.copy_from_slice(&word[..remainder.len()]);
        }
    }

    /// `choice(n, p=weights)` (replace=True, size=None) — one weighted index in
    /// `[0, n)` using `cdf = cumsum(p); cdf /= cdf[-1];
    /// idx = cdf.searchsorted(random(), side='right')`.
    ///
    /// Errs, without consuming a draw, when `weights` is empty, holds a
    /// negative or non-finite entry, or does not sum to a finite positive
    /// total (numpy rejects the same inputs in `choice`).
    pub fn choice_weighted(&mut self, weights: &[f64]) -> Result<usize> {
        validate_choice_weights(weights)?;
        let cdf = normalized_cdf(weights);
        Ok(searchsorted_right(&cdf, self.bit.next_double()))
    }

    /// `choice(pop_size, size)` (replace=True, p=None) — uniform indices via
    /// `integers(0, pop_size, size)`.
    pub fn choice_uniform(&mut self, pop_size: i64, size: usize) -> Vec<i64> {
        (0..size).map(|_| self.integers(0, pop_size)).collect()
    }

    /// `choice(n, size, p=weights)` (replace=True) — `size` weighted indices,
    /// one shared cdf, one `next_double()` draw per index in order (matches
    /// `uniform_samples = self.random(shape); idx =
    /// cdf.searchsorted(uniform_samples, side='right')`).
    ///
    /// Errs, without consuming a draw, on the weights
    /// [`Self::choice_weighted`] rejects.
    pub fn choice_weighted_batch(&mut self, weights: &[f64], size: usize) -> Result<Vec<usize>> {
        validate_choice_weights(weights)?;
        let cdf = normalized_cdf(weights);
        Ok((0..size)
            .map(|_| searchsorted_right(&cdf, self.bit.next_double()))
            .collect())
    }

    /// `choice(n, size, replace=False, p=weights)` — `size` distinct weighted
    /// indices, `_generator.pyx`'s rejection-refill loop: each round draws
    /// `size - n_uniq` uniforms against the cdf of the still-unselected
    /// weights (already selected entries zeroed), keeps only the values
    /// that are the first occurrence of their index within the round
    /// (`np.unique(..., return_index=True)` + position-sort), and repeats
    /// until `size` distinct indices are collected.
    pub fn choice_weighted_without_replacement(
        &mut self,
        weights: &[f64],
        size: usize,
    ) -> Result<Vec<usize>> {
        let nonzero = weights.iter().filter(|&&w| w > 0.0).count();
        if nonzero < size {
            return Err(RngError::InvalidWeights {
                reason: "fewer non-zero entries in p than size",
            });
        }
        let mut p = weights.to_vec();
        let mut found = Vec::with_capacity(size);
        while found.len() < size {
            let batch = size - found.len();
            let draws = self.random_batch(batch);
            for &idx in &found {
                p[idx] = 0.0;
            }
            let cdf = normalized_cdf(&p);
            let mut seen = std::collections::HashSet::new();
            for &x in &draws {
                let idx = searchsorted_right(&cdf, x);
                if seen.insert(idx) {
                    found.push(idx);
                    if found.len() == size {
                        break;
                    }
                }
            }
        }
        Ok(found)
    }
}

/// Rejects weights `choice(n, p=weights)` cannot draw from: empty, negative or
/// non-finite entries, or a total that is not finite and positive. Valid
/// weights pass through untouched, so accepted draws stay byte-exact.
fn validate_choice_weights(weights: &[f64]) -> Result<()> {
    if weights.is_empty() {
        return Err(RngError::InvalidWeights {
            reason: "weights cannot be empty",
        });
    }
    if weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
        return Err(RngError::InvalidWeights {
            reason: "weights must be finite and non-negative",
        });
    }
    let total: f64 = weights.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        return Err(RngError::InvalidWeights {
            reason: "weights must sum to a finite positive value",
        });
    }
    Ok(())
}

/// `cdf = cumsum(weights); cdf /= cdf[-1]`.
fn normalized_cdf(weights: &[f64]) -> Vec<f64> {
    let mut cdf: Vec<f64> = Vec::with_capacity(weights.len());
    let mut acc = 0.0;
    for &w in weights {
        acc += w;
        cdf.push(acc);
    }
    let Some(&total) = cdf.last() else {
        return cdf;
    };
    for c in &mut cdf {
        *c /= total;
    }
    cdf
}

/// `cdf.searchsorted(x, side='right')`: first index with `cdf[idx] > x`,
/// clamped to the last index (numpy's cdf always ends at exactly `1.0`). An
/// empty `cdf` has no index to clamp to and yields `0`; callers validate
/// non-empty weights first.
///
/// `cdf` is a normalized cumulative sum of validated finite, non-negative
/// weights, so it is non-decreasing and NaN-free; `x` is a `[0, 1)` uniform
/// draw. Under those preconditions "first index with `cdf[idx] > x`" is exactly
/// the partition point of `cdf[idx] <= x`, which binary-searches in O(log n)
/// instead of scanning the whole CDF on every draw.
fn searchsorted_right(cdf: &[f64], x: f64) -> usize {
    cdf.partition_point(|c| *c <= x)
        .min(cdf.len().saturating_sub(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Golden vectors captured from numpy 2.5.1: np.random.default_rng(42).
    #[test]
    fn random_matches_numpy() {
        let mut g = NumpyGenerator::from_seed(42);
        let got = [g.random(), g.random(), g.random()];
        assert_eq!(got[0].to_bits(), 0.773_956_048_555_963_3_f64.to_bits());
        assert_eq!(got[1].to_bits(), 0.438_878_439_752_052_3_f64.to_bits());
        assert_eq!(got[2].to_bits(), 0.858_597_919_911_382_5_f64.to_bits());
    }

    #[test]
    fn standard_normal_matches_numpy() {
        let mut g = NumpyGenerator::from_seed(42);
        let got = [
            g.standard_normal(),
            g.standard_normal(),
            g.standard_normal(),
        ];
        assert_eq!(got[0].to_bits(), 0.304_717_079_754_431_35_f64.to_bits());
        assert_eq!(got[1].to_bits(), (-1.039_984_106_240_495_5_f64).to_bits());
        assert_eq!(got[2].to_bits(), 0.750_451_195_806_457_2_f64.to_bits());
    }

    #[test]
    fn integers_matches_numpy() {
        let mut g = NumpyGenerator::from_seed(42);
        let got: Vec<i64> = (0..5).map(|_| g.integers(1, 100)).collect();
        assert_eq!(got, [9, 77, 65, 44, 43]);
    }

    #[test]
    fn bytes_matches_numpy() {
        let mut g = NumpyGenerator::from_seed(42);
        assert_eq!(hex(&g.bytes(8)), "8826d916cdfb21c6");
    }

    #[test]
    fn fill_bytes_into_matches_bytes_and_consumes_the_same_stream() {
        for length in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 33, 1024, 786_432] {
            let mut reference = NumpyGenerator::from_seed(42);
            let expected = reference.bytes(length);
            let mut direct = NumpyGenerator::from_seed(42);
            let mut dest = vec![0xAB; length];
            direct.fill_bytes_into(&mut dest);
            assert_eq!(dest, expected, "length {length}");
            // Identical draw count: both generators must be at the same
            // stream position afterwards.
            assert_eq!(
                reference.random().to_bits(),
                direct.random().to_bits(),
                "stream state after length {length}"
            );
        }
    }

    #[test]
    fn choice_uniform_matches_numpy() {
        // np.random.default_rng(42).choice([10,20,30,40],3) -> [10,40,30] (idx 0,3,2)
        let mut g = NumpyGenerator::from_seed(42);
        assert_eq!(g.choice_uniform(4, 3), [0, 3, 2]);
    }

    #[test]
    fn choice_weighted_matches_numpy() {
        // np.random.default_rng(42).choice(5, p=[.1,.2,.3,.25,.15]) x8
        let mut g = NumpyGenerator::from_seed(42);
        let w = [0.1, 0.2, 0.3, 0.25, 0.15];
        let got: Vec<usize> = (0..8).map(|_| g.choice_weighted(&w).unwrap()).collect();
        assert_eq!(got, [3, 2, 4, 3, 0, 4, 3, 3]);
    }

    #[test]
    fn lognormal_matches_numpy() {
        let mut g = NumpyGenerator::from_seed(42);
        let got = [
            g.lognormal(0.0, 1.0),
            g.lognormal(0.0, 1.0),
            g.lognormal(0.0, 1.0),
        ];
        assert_eq!(got[0].to_bits(), 1.356_241_240_616_863_6_f64.to_bits());
        assert_eq!(got[1].to_bits(), 0.353_460_299_727_134_55_f64.to_bits());
        assert_eq!(got[2].to_bits(), 2.117_955_413_661_803_3_f64.to_bits());
    }

    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    #[test]
    fn searchsorted_right_matches_a_linear_scan() {
        // The binary search must return the same index as the linear scan it
        // replaced, for every draw over a range of normalized CDFs. Exact
        // CDF entries and their float neighbours pin the strict `cdf > x`
        // boundary that `side='right'` requires.
        let weight_sets: [&[f64]; 6] = [
            &[1.0],
            &[0.25, 0.5, 0.75, 1.0],
            &[1.0, 1.0, 1.0, 1.0, 1.0],
            &[0.0, 1.0, 0.0, 1.0],
            &[3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0],
            &[1e-12, 1.0, 1e12, 0.5],
        ];
        for weights in weight_sets {
            let cdf = normalized_cdf(weights);
            let mut draws = vec![0.0, 1.0, f64::MIN_POSITIVE];
            draws.extend(cdf.iter().copied());
            // Float neighbours of each positive entry (`0.0` has no finite
            // predecessor, and a NaN draw is not reachable from a uniform
            // sample, so it is not part of the contract).
            draws.extend(
                cdf.iter()
                    .filter(|c| **c > 0.0)
                    .map(|c| f64::from_bits(c.to_bits() - 1)),
            );
            draws.extend(cdf.iter().map(|c| f64::from_bits(c.to_bits() + 1)));
            draws.extend((0..=1000).map(|i| f64::from(i) / 1000.0));
            let mut g = NumpyGenerator::from_seed(42);
            draws.extend((0..1000).map(|_| g.random()));

            for x in draws {
                let linear = cdf.iter().position(|&c| c > x).unwrap_or(cdf.len() - 1);
                assert_eq!(searchsorted_right(&cdf, x), linear, "cdf {cdf:?} x {x}");
            }
        }
    }

    #[test]
    fn choice_weighted_rejects_undrawable_weights_without_consuming_a_draw() {
        let invalid: [&[f64]; 5] = [
            &[],
            &[0.0, 0.0],
            &[1.0, -0.5],
            &[1.0, f64::NAN],
            &[f64::MAX, f64::MAX],
        ];
        for weights in invalid {
            let mut g = NumpyGenerator::from_seed(42);
            assert!(
                matches!(
                    g.choice_weighted(weights),
                    Err(RngError::InvalidWeights { .. })
                ),
                "weights {weights:?}"
            );
            assert!(
                matches!(
                    g.choice_weighted_batch(weights, 3),
                    Err(RngError::InvalidWeights { .. })
                ),
                "weights {weights:?}"
            );
            // A rejected call leaves the stream where a fresh generator starts.
            assert_eq!(
                g.random().to_bits(),
                NumpyGenerator::from_seed(42).random().to_bits(),
                "weights {weights:?}"
            );
        }
    }

    #[test]
    fn choice_weighted_rejects_empty_weights() {
        let mut g = NumpyGenerator::from_seed(42);
        assert_eq!(
            g.choice_weighted(&[]),
            Err(RngError::InvalidWeights {
                reason: "weights cannot be empty",
            })
        );
        assert_eq!(
            g.choice_weighted_batch(&[], 4),
            Err(RngError::InvalidWeights {
                reason: "weights cannot be empty",
            })
        );
    }

    #[test]
    fn choice_weighted_batch_matches_the_single_draw_stream() {
        let w = [0.1, 0.2, 0.3, 0.25, 0.15];
        let mut batch = NumpyGenerator::from_seed(42);
        assert_eq!(
            batch.choice_weighted_batch(&w, 8).unwrap(),
            [3, 2, 4, 3, 0, 4, 3, 3]
        );
    }

    #[test]
    fn searchsorted_right_on_an_empty_cdf_does_not_underflow() {
        assert_eq!(searchsorted_right(&[], 0.5), 0);
    }
}
