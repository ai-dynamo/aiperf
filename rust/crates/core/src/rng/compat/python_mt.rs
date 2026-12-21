// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Portions derived from CPython (Lib/random.py, Modules/_randommodule.c), PSF License. See ATTRIBUTIONS.md.
// The MT19937 core derives from the original C code by Makoto Matsumoto and Takuji Nishimura,
// Copyright (C) 1997 - 2002, Makoto Matsumoto and Takuji Nishimura, All rights reserved;
// redistributed under the conditions and disclaimer reproduced in ATTRIBUTIONS.md
// ("Upstream MT19937 notice" under "CPython `random` module").

//! Byte-exact CPython `random.Random` Mersenne Twister.
//!
//! AgentX random sampling draws with replacement via
//! `random.Random(seed).choice(ids)`. NumPy-compatible PCG64
//! ([`crate::rng::compat::numpy_pcg64`]) drives the shuffle/`t*` draws; the with-replacement
//! `RandomSampler` uses CPython's stdlib `random` instead, a DIFFERENT algorithm,
//! so it needs its own byte-exact implementation.
//!
//! Source reference: CPython 3.12 (stream-stable across 3.x):
//!   - `Modules/_randommodule.c`: `init_genrand`, `init_by_array`,
//!     `genrand_uint32`, and integer seeding in `random_seed` (absolute value
//!     split into little-endian 32-bit key words, then `init_by_array`).
//!   - CPython's `random` module: `Random.getrandbits` (for `k <= 32`,
//!     `genrand_uint32() >> (32 - k)`), `Random._randbelow_with_getrandbits`, and
//!     `Random.choice` (`seq[_randbelow(len(seq))]`).
//!
//! Committed golden vectors pin the stream.

use crate::rng::error::{Result, RngError};

/// `math.log(4.0)`, CPython `random.LOG4` — Cheng's-method constant in
/// [`PythonMt19937::gammavariate`]'s `alpha > 1.0` branch.
const LOG4: f64 = 1.386_294_361_119_890_6;
/// `1.0 + math.log(4.5)`, CPython `random.SG_MAGICCONST` — the same branch's
/// acceptance-test constant.
const SG_MAGICCONST: f64 = 2.504_077_396_776_274;
/// `2.0 * math.pi`, CPython `random.TWOPI` — [`PythonMt19937::gauss`]'s
/// Box-Muller angle scale.
const TWOPI: f64 = std::f64::consts::TAU;

/// Mersenne Twister state size (`N` in `_randommodule.c`).
const N: usize = 624;
/// Mersenne Twister recurrence offset (`M`).
const M: usize = 397;
/// Twist matrix constant `MATRIX_A`.
const MATRIX_A: u32 = 0x9908_b0df;
/// High-order bit mask `UPPER_MASK`.
const UPPER_MASK: u32 = 0x8000_0000;
/// Low-order bits mask `LOWER_MASK`.
const LOWER_MASK: u32 = 0x7fff_ffff;
/// Independent seeds whose serial seeding recurrences are interleaved by
/// [`PythonMt19937::randbelow_batch`].
const BATCH_LANES: usize = 8;

/// `init_genrand(19650218)` state (`_randommodule.c`): `init_by_array` always
/// starts from this constant vector, so it is computed once at compile time
/// with the exact recurrence instead of per seed.
const INIT_STATE: [u32; N] = {
    let mut mt = [0u32; N];
    mt[0] = 19_650_218;
    let mut i = 1;
    while i < N {
        let prev = mt[i - 1];
        mt[i] = 1_812_433_253_u32
            .wrapping_mul(prev ^ (prev >> 30))
            .wrapping_add(i as u32);
        i += 1;
    }
    mt
};

/// CPython `random.Random`'s MT19937 generator, seeded from an integer.
///
/// Construct with [`PythonMt19937::from_u64_seed`] to match `random.Random(seed)`
/// for a non-negative integer seed, then draw with [`PythonMt19937::next_u32`],
/// [`PythonMt19937::getrandbits`], or [`PythonMt19937::randbelow`] (the
/// `choice`-index primitive).
#[derive(Clone)]
pub struct PythonMt19937 {
    /// The 624-word state vector (`mt`).
    mt: [u32; N],
    /// Index of the next word to temper; `>= N` forces a fresh twist block.
    index: usize,
    /// `random.Random.gauss_next`: the cached second Box-Muller variate from the
    /// previous [`PythonMt19937::gauss`] call, consumed (and cleared) by the next
    /// one. `None` means the next call must draw a fresh pair.
    gauss_next: Option<f64>,
}

impl PythonMt19937 {
    /// Seed exactly as `random.Random(seed)` does for a non-negative integer:
    /// split the value into little-endian 32-bit key words (dropping trailing
    /// zero words but keeping at least one — seed `0` yields key `[0]`), then run
    /// `init_by_array` (`_randommodule.c` `random_seed`). The key length is the
    /// number of 32-bit words the value occupies, so `seed < 2^32` uses `[low]`
    /// and a larger `u64` uses `[low, high]`.
    pub fn from_u64_seed(seed: u64) -> Self {
        // Stack key words: seed `0` yields `[0]`, `seed < 2^32` one word, and
        // any larger `u64` exactly `[low, high]` (the high word is nonzero, so
        // no trailing-zero trim is reachable here).
        let low = seed as u32;
        let high = (seed >> 32) as u32;
        let key: &[u32] = if seed == 0 {
            &[0]
        } else if high == 0 {
            &[low]
        } else {
            &[low, high]
        };
        Self::from_key_words(key)
    }

    /// Seed from an arbitrary-precision non-negative integer exactly as
    /// `random.Random(int)` does (`_randommodule.c` `random_seed`): the
    /// absolute value split into little-endian 32-bit key words (trailing
    /// zero words dropped, at least one kept), then `init_by_array`. This is
    /// the constructor for seeds larger than `u64` — e.g. a full 32-byte
    /// digest read as one big-endian integer (least significant word first).
    pub fn from_key_words(key: &[u32]) -> Self {
        // Trailing zero words are dropped, at least one kept; an empty key
        // seeds as `[0]`. No heap copy: the trim only narrows the slice.
        let mut len = key.len();
        while len > 1 && key[len - 1] == 0 {
            len -= 1;
        }
        let key = if len == 0 { &[0][..] } else { &key[..len] };
        let mut generator = Self {
            mt: INIT_STATE,
            index: N,
            gauss_next: None,
        };
        generator.init_by_array(key);
        generator
    }

    /// `init_by_array` (`_randommodule.c`): mix the key words into the
    /// constant `init_genrand(19650218)` state ([`INIT_STATE`]). Callers must
    /// construct `self.mt` from `INIT_STATE` before calling.
    fn init_by_array(&mut self, key: &[u32]) {
        let key_length = key.len();
        let mut i = 1usize;
        let mut j = 0usize;
        // First loop: run max(N, key_length) mixing steps folding in key words.
        let mut k = if N > key_length { N } else { key_length };
        while k > 0 {
            let prev = self.mt[i - 1];
            self.mt[i] = (self.mt[i] ^ ((prev ^ (prev >> 30)).wrapping_mul(1_664_525)))
                .wrapping_add(key[j])
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= N {
                self.mt[0] = self.mt[N - 1];
                i = 1;
            }
            if j >= key_length {
                j = 0;
            }
            k -= 1;
        }
        // Second loop: N-1 further mixing steps that decorrelate the state.
        let mut k = N - 1;
        while k > 0 {
            let prev = self.mt[i - 1];
            self.mt[i] = (self.mt[i] ^ ((prev ^ (prev >> 30)).wrapping_mul(1_566_083_941)))
                .wrapping_sub(i as u32);
            i += 1;
            if i >= N {
                self.mt[0] = self.mt[N - 1];
                i = 1;
            }
            k -= 1;
        }
        // MSB is 1, assuring a non-zero initial array.
        self.mt[0] = 0x8000_0000;
    }

    /// Regenerate the 624-word block (the twist), resetting the temper index.
    fn generate_block(&mut self) {
        Self::twist(&mut self.mt);
        self.index = 0;
    }

    /// The 624-word twist over a bare state vector.
    fn twist(mt: &mut [u32; N]) {
        for kk in 0..(N - M) {
            let y = (mt[kk] & UPPER_MASK) | (mt[kk + 1] & LOWER_MASK);
            mt[kk] = mt[kk + M] ^ (y >> 1) ^ mag01(y);
        }
        for kk in (N - M)..(N - 1) {
            let y = (mt[kk] & UPPER_MASK) | (mt[kk + 1] & LOWER_MASK);
            mt[kk] = mt[kk + M - N] ^ (y >> 1) ^ mag01(y);
        }
        let y = (mt[N - 1] & UPPER_MASK) | (mt[0] & LOWER_MASK);
        mt[N - 1] = mt[M - 1] ^ (y >> 1) ^ mag01(y);
    }

    /// Draw the next tempered 32-bit word (`genrand_uint32`).
    pub fn next_u32(&mut self) -> u32 {
        if self.index >= N {
            self.generate_block();
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        // Standard MT19937 tempering.
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    /// `Random.random()` (`_randommodule.c` `random_random` / `genrand_res53`):
    /// draw two tempered words, take the high 27 and 26 bits respectively, and
    /// combine into a 53-bit-mantissa double in `[0.0, 1.0)`:
    /// `(a * 2^26 + b) / 2^53` with `a = next_u32() >> 5`, `b = next_u32() >> 6`.
    pub fn random(&mut self) -> f64 {
        let a = (self.next_u32() >> 5) as f64;
        let b = (self.next_u32() >> 6) as f64;
        (a * 67_108_864.0 + b) * (1.0 / 9_007_199_254_740_992.0)
    }

    /// `Random.getrandbits(k)` for `0 < k <= 32`: `genrand_uint32() >> (32 - k)`.
    ///
    /// The recorded-graph `choice` never needs more than a corpus-size worth of
    /// bits (`k <= 32`), so the arbitrary-precision `k > 32` path CPython supports
    /// is intentionally unimplemented here; it asserts rather than silently
    /// diverging.
    pub fn getrandbits(&mut self, k: u32) -> u32 {
        assert!(
            (1..=32).contains(&k),
            "PythonMt19937::getrandbits supports 1..=32 bits (choice never needs more)"
        );
        self.next_u32() >> (32 - k)
    }

    /// `Random._randbelow_with_getrandbits(n)`: uniform int in `[0, n)`.
    ///
    /// `n == 0` returns `0` (CPython leaves it undefined, but `choice` guards the
    /// empty sequence, so this is the safe corpus-degenerate answer). Otherwise
    /// draws `getrandbits(bit_length(n))` and rejects values `>= n`. `bit_length`
    /// uses `n` itself (not `n - 1`), matching CPython's comment that `n` can be
    /// `1`.
    pub fn randbelow(&mut self, n: u64) -> u64 {
        if n == 0 {
            return 0;
        }
        let k = 64 - n.leading_zeros();
        let mut r = self.getrandbits_u64(k);
        while r >= n {
            r = self.getrandbits_u64(k);
        }
        r
    }

    /// `randbelow(n)` for many independent integer seeds at once.
    ///
    /// Byte-identical to calling [`PythonMt19937::from_u64_seed`] and then
    /// [`PythonMt19937::randbelow`] for each seed; only the scheduling differs.
    /// `init_by_array` is a serial recurrence — each state word depends on the
    /// one before it — so one seed runs at the recurrence's latency and leaves
    /// most of the machine idle. Independent seeds are independent recurrences,
    /// so seeding several together fills the pipeline without changing any
    /// seed's result.
    ///
    /// A one-word key (`seed < 2^32`, which `random.Random(int)` mixes with a
    /// different `j` cycle) is astronomically rare for a digest-derived seed,
    /// so those lanes take the ordinary serial path rather than complicating
    /// the interleaved loop.
    ///
    /// The lanes are interleaved at whatever width the caller supplies, not only
    /// at [`BATCH_LANES`]: a caller whose batches are shorter than that — a
    /// recorded message carries a handful of blocks — still gets the interleaved
    /// recurrence instead of paying each seeding chain in turn.
    pub fn randbelow_batch(seeds: &[u64], n: u64) -> Vec<u64> {
        let mut out = Vec::with_capacity(seeds.len());
        if n == 0 {
            out.resize(seeds.len(), 0);
            return out;
        }
        let mut rest = seeds;
        while rest.len() >= BATCH_LANES {
            let (chunk, tail) = rest.split_at(BATCH_LANES);
            rest = tail;
            if chunk.iter().any(|&seed| seed >> 32 == 0) {
                for &seed in chunk {
                    out.push(PythonMt19937::from_u64_seed(seed).randbelow(n));
                }
                continue;
            }
            let mut states = [[0u32; N]; BATCH_LANES];
            let mut keys = [[0u32; 2]; BATCH_LANES];
            for (lane, &seed) in chunk.iter().enumerate() {
                states[lane] = INIT_STATE;
                keys[lane] = [seed as u32, (seed >> 32) as u32];
            }
            Self::init_by_array_lanes(&mut states, &keys);
            for state in states.iter_mut() {
                Self::twist(state);
                let mut generator = PythonMt19937 {
                    mt: *state,
                    index: 0,
                    gauss_next: None,
                };
                out.push(generator.randbelow(n));
            }
        }
        if !rest.is_empty() {
            // A recorded message carries a handful of blocks, so the remainder is
            // the common case rather than an afterthought. Interleave it at its
            // own width: the lanes are independent, and sizing the state array to
            // the lanes present means a short tail neither pays for unused lanes
            // nor falls back to running each seeding recurrence in turn.
            if rest.iter().any(|&seed| seed >> 32 == 0) {
                for &seed in rest {
                    out.push(PythonMt19937::from_u64_seed(seed).randbelow(n));
                }
            } else {
                let mut buffer = [0u64; BATCH_LANES];
                buffer[..rest.len()].copy_from_slice(rest);
                match rest.len() {
                    1 => out.extend_from_slice(&Self::randbelow_lanes::<1>(&buffer[..1], n)),
                    2 => out.extend_from_slice(&Self::randbelow_lanes::<2>(&buffer[..2], n)),
                    3 => out.extend_from_slice(&Self::randbelow_lanes::<3>(&buffer[..3], n)),
                    4 => out.extend_from_slice(&Self::randbelow_lanes::<4>(&buffer[..4], n)),
                    5 => out.extend_from_slice(&Self::randbelow_lanes::<5>(&buffer[..5], n)),
                    6 => out.extend_from_slice(&Self::randbelow_lanes::<6>(&buffer[..6], n)),
                    7 => out.extend_from_slice(&Self::randbelow_lanes::<7>(&buffer[..7], n)),
                    // The remainder is shorter than BATCH_LANES; seed any other
                    // length one key at a time (the lanes are independent).
                    _ => {
                        for &seed in rest {
                            out.push(PythonMt19937::from_u64_seed(seed).randbelow(n));
                        }
                    }
                }
            }
        }
        out
    }

    /// Seed `L` independent two-word keys together and draw one `randbelow(n)`
    /// from each, returning the draws in seed order.
    ///
    /// `L` is the number of lanes actually present, so the state array is exactly
    /// the width being interleaved and no lane is reserved and left idle.
    fn randbelow_lanes<const L: usize>(seeds: &[u64], n: u64) -> [u64; L] {
        debug_assert_eq!(seeds.len(), L);
        let mut states = [[0u32; N]; L];
        let mut keys = [[0u32; 2]; L];
        for lane in 0..L {
            states[lane] = INIT_STATE;
            keys[lane] = [seeds[lane] as u32, (seeds[lane] >> 32) as u32];
        }
        Self::init_by_array_lanes(&mut states, &keys);
        let mut out = [0u64; L];
        for lane in 0..L {
            Self::twist(&mut states[lane]);
            let mut generator = PythonMt19937 {
                mt: states[lane],
                index: 0,
                gauss_next: None,
            };
            out[lane] = generator.randbelow(n);
        }
        out
    }

    /// [`Self::init_by_array`] over `L` independent two-word keys.
    ///
    /// Every lane here holds a two-word key, so the key-word index `j`
    /// alternates `0, 1, 0, 1, …` identically for all lanes and is shared.
    fn init_by_array_lanes<const L: usize>(states: &mut [[u32; N]; L], keys: &[[u32; 2]; L]) {
        // First loop: `max(N, key_length)` mixing steps; `key_length` is 2 here.
        let mut i = 1usize;
        let mut j = 0usize;
        let mut k = N;
        while k > 0 {
            for lane in 0..L {
                let prev = states[lane][i - 1];
                states[lane][i] = (states[lane][i]
                    ^ ((prev ^ (prev >> 30)).wrapping_mul(1_664_525)))
                .wrapping_add(keys[lane][j])
                .wrapping_add(j as u32);
            }
            i += 1;
            if i >= N {
                for state in states.iter_mut() {
                    state[0] = state[N - 1];
                }
                i = 1;
            }
            j ^= 1;
            k -= 1;
        }
        // Second loop: N-1 further mixing steps that decorrelate the state.
        let mut k = N - 1;
        while k > 0 {
            for state in states.iter_mut() {
                let prev = state[i - 1];
                state[i] = (state[i] ^ ((prev ^ (prev >> 30)).wrapping_mul(1_566_083_941)))
                    .wrapping_sub(i as u32);
            }
            i += 1;
            if i >= N {
                for state in states.iter_mut() {
                    state[0] = state[N - 1];
                }
                i = 1;
            }
            k -= 1;
        }
        // MSB is 1, assuring a non-zero initial array.
        for state in states.iter_mut() {
            state[0] = 0x8000_0000;
        }
    }

    /// `Random.randrange(0, 2**64)`: `_randbelow(2**64)` draws
    /// `getrandbits(65)` (three words, least significant first, the last
    /// shifted to one bit) and rejects every draw whose 65th bit is set.
    pub fn randrange_full_u64(&mut self) -> u64 {
        loop {
            let low = u64::from(self.next_u32());
            let high = u64::from(self.next_u32());
            if self.next_u32() >> 31 == 0 {
                return low | (high << 32);
            }
        }
    }

    /// `Random.getrandbits(k)` for `0 < k <= 64` (`_randommodule.c`): one
    /// shifted word for `k <= 32`; otherwise 32-bit words least significant
    /// first, the final word shifted right to the remaining bit count.
    fn getrandbits_u64(&mut self, k: u32) -> u64 {
        if k <= 32 {
            return u64::from(self.getrandbits(k));
        }
        let low = u64::from(self.next_u32());
        let high = u64::from(self.next_u32() >> (64 - k));
        low | (high << 32)
    }

    /// `Random.gauss(mu, sigma)`: the cached two-variable Box-Muller transform.
    ///
    /// Each pair of draws yields two independent standard-normal variates; the
    /// second is cached in `Self::gauss_next` and returned (scaled) by the
    /// following call instead of drawing a fresh pair, so the two calls together
    /// consume exactly two [`Self::random`] draws.
    pub fn gauss(&mut self, mu: f64, sigma: f64) -> f64 {
        let z = match self.gauss_next.take() {
            Some(z) => z,
            None => {
                let x2pi = self.random() * TWOPI;
                let g2rad = (-2.0 * (1.0 - self.random()).ln()).sqrt();
                let z = x2pi.cos() * g2rad;
                self.gauss_next = Some(x2pi.sin() * g2rad);
                z
            }
        };
        mu + z * sigma
    }

    /// `Random.expovariate(lambd)`: `-ln(1 - random()) / lambd`.
    pub fn expovariate(&mut self, lambd: f64) -> f64 {
        -(1.0 - self.random()).ln() / lambd
    }

    /// `Random.gammavariate(alpha, beta)`: Cheng's method (`alpha > 1.0`), the
    /// exponential shortcut (`alpha == 1.0`), or Ahrens-Dieter algorithm GS
    /// (`0 < alpha < 1.0`).
    pub fn gammavariate(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        if alpha <= 0.0 || beta <= 0.0 {
            return Err(RngError::InvalidParameter {
                what: "gammavariate: alpha and beta must be > 0.0",
                value: if alpha <= 0.0 { alpha } else { beta },
            });
        }
        if alpha > 1.0 {
            let ainv = (2.0 * alpha - 1.0).sqrt();
            let bbb = alpha - LOG4;
            let ccc = alpha + ainv;
            loop {
                let u1 = self.random();
                if !(1e-7 < u1 && u1 < 0.9999999) {
                    continue;
                }
                let u2 = 1.0 - self.random();
                let v = (u1 / (1.0 - u1)).ln() / ainv;
                let x = alpha * v.exp();
                let z = u1 * u1 * u2;
                let r = bbb + ccc * v - x;
                if r + SG_MAGICCONST - 4.5 * z >= 0.0 || r >= z.ln() {
                    return Ok(x * beta);
                }
            }
        } else if alpha == 1.0 {
            return Ok(-(1.0 - self.random()).ln() * beta);
        }
        // 0 < alpha < 1.0: Ahrens-Dieter algorithm GS.
        let e = std::f64::consts::E;
        loop {
            let u = self.random();
            let b = (e + alpha) / e;
            let p = b * u;
            let x = if p <= 1.0 {
                p.powf(1.0 / alpha)
            } else {
                -((b - p) / alpha).ln()
            };
            let u1 = self.random();
            if p > 1.0 {
                if u1 <= x.powf(alpha - 1.0) {
                    return Ok(x * beta);
                }
            } else if u1 <= (-x).exp() {
                return Ok(x * beta);
            }
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn randbelow_batch_matches_the_serial_path() {
        // Two seed sets: one where every key is two words (the interleaved
        // lanes), and one that includes a one-word key (the serial fallback).
        let wide: Vec<u64> = (0..19u64)
            .map(|i| {
                i.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(0x1_0000_0000)
            })
            .collect();
        let mixed: Vec<u64> = (0..19u64)
            .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(7))
            .collect();
        for seeds in [&wide, &mixed] {
            for n in [1u64, 2, 16, 50_000, 262_144, 1_000_003, 1 << 40] {
                let batched = PythonMt19937::randbelow_batch(seeds, n);
                let serial: Vec<u64> = seeds
                    .iter()
                    .map(|&seed| PythonMt19937::from_u64_seed(seed).randbelow(n))
                    .collect();
                assert_eq!(batched, serial, "n={n}");
            }
        }
    }

    #[test]
    fn randbelow_batch_tail_lanes_match_the_serial_path() {
        // Every remainder width is interleaved at its own lane count, including
        // the one- and two-block messages a recorded prompt actually produces.
        // Each width must draw exactly what seeding that seed alone would.
        let seeds: Vec<u64> = (0..BATCH_LANES as u64)
            .map(|i| {
                i.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(0x1_0000_0000)
            })
            .collect();
        for width in 1..=BATCH_LANES {
            let tail = &seeds[..width];
            for n in [1u64, 2, 16, 50_000, 262_144, 1_000_003, 1 << 40] {
                let batched = PythonMt19937::randbelow_batch(tail, n);
                let serial: Vec<u64> = tail
                    .iter()
                    .map(|&seed| PythonMt19937::from_u64_seed(seed).randbelow(n))
                    .collect();
                assert_eq!(batched, serial, "width={width} n={n}");
            }
        }
    }

    #[test]
    fn mt_core_seed_zero_sanity() {
        // The seeding contract's canary: `random.Random(0)` first four
        // `getrandbits(32)` draws (also the first four `genrand_uint32`).
        let mut generator = PythonMt19937::from_u64_seed(0);
        assert_eq!(
            [
                generator.next_u32(),
                generator.next_u32(),
                generator.next_u32(),
                generator.next_u32(),
            ],
            [3_626_764_237, 1_654_615_998, 3_255_389_356, 3_823_568_514]
        );
    }

    #[test]
    fn init_state_const_matches_documented_recurrence() {
        // Guards the compile-time constant against transcription drift: the
        // CPython draw vectors (here and in `hash_id`) prove the recurrence
        // itself is the byte-exact oracle one.
        let mut expected = [0u32; N];
        expected[0] = 19_650_218;
        for i in 1..N {
            let prev = expected[i - 1];
            expected[i] = 1_812_433_253_u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        assert_eq!(INIT_STATE, expected);
    }

    #[test]
    fn u64_seed_key_split_matches_cpython_word_rule() {
        // `random.Random(int)` splits into little-endian 32-bit words, drops
        // trailing zeros, keeps at least one: seed 0 -> [0], seed < 2^32 one
        // word, larger seeds two. Equivalent seeds must produce identical
        // streams across the `from_key_words` spelling of the same key.
        for (seed, key) in [
            (0u64, vec![0u32]),
            (1, vec![1]),
            (0xffff_ffff, vec![0xffff_ffff]),
            (0x1_0000_0000, vec![0, 1]),
            (0xffff_ffff_0000_0000, vec![0, 0xffff_ffff]),
            (u64::MAX, vec![0xffff_ffff, 0xffff_ffff]),
        ] {
            let mut a = PythonMt19937::from_u64_seed(seed);
            let mut b = PythonMt19937::from_key_words(&key);
            let draws_a: Vec<u32> = (0..8).map(|_| a.next_u32()).collect();
            let draws_b: Vec<u32> = (0..8).map(|_| b.next_u32()).collect();
            assert_eq!(draws_a, draws_b, "seed {seed:#x}");
        }
    }

    #[derive(serde::Deserialize)]
    struct MtVector {
        seed: u64,
        vals: Vec<u32>,
    }

    #[derive(serde::Deserialize)]
    struct ChoiceVector {
        seed: u64,
        n: u64,
        seq: Vec<u64>,
    }

    #[derive(serde::Deserialize)]
    struct Fixtures {
        mt_getrandbits32: Vec<MtVector>,
        choice_stream: Vec<ChoiceVector>,
    }

    fn load_fixtures() -> Fixtures {
        // The fixture pins the CPython MT and choice streams owned by this crate.
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/rng/data/random_sampler_vectors.json"
        );
        let raw = std::fs::read_to_string(path).expect("read CPython random sampler vectors");
        serde_json::from_str(&raw).expect("parse CPython random sampler vectors")
    }

    #[test]
    fn mt_getrandbits32_matches_cpython() {
        // Layer 1: MT seeding + genrand core against `getrandbits(32)` streams.
        let fixtures = load_fixtures();
        assert!(!fixtures.mt_getrandbits32.is_empty());
        for vector in &fixtures.mt_getrandbits32 {
            let mut generator = PythonMt19937::from_u64_seed(vector.seed);
            for (draw, &expected) in vector.vals.iter().enumerate() {
                assert_eq!(
                    generator.getrandbits(32),
                    expected,
                    "seed {} draw {draw}",
                    vector.seed
                );
            }
        }
    }

    /// Parse a Rust hex-float literal (`0x1.35517978b5bf3p-2`,
    /// `-0x1.65eb880d86c3cp-2`) into its `f64` value via `f64::from_bits`,
    /// avoiding any decimal round-trip. Golden values were captured with
    /// `float.hex()` from a local CPython 3.12.10 interpreter
    /// (`python3 -c "import random; ..."`), which emits this same syntax.
    fn hexf(s: &str) -> f64 {
        let (neg, s) = match s.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, s),
        };
        let s = s.strip_prefix("0x").expect("hex float prefix");
        let (mantissa, exp) = s.split_once('p').expect("hex float exponent");
        let (int_part, frac_part) = mantissa.split_once('.').unwrap_or((mantissa, ""));
        let int_val = u64::from_str_radix(int_part, 16).expect("hex int part");
        let mut frac_val = 0.0f64;
        let mut scale = 1.0f64 / 16.0;
        for c in frac_part.chars() {
            frac_val += (c.to_digit(16).expect("hex frac digit") as f64) * scale;
            scale /= 16.0;
        }
        let exp_val: i32 = exp.parse().expect("hex exponent");
        let value = (int_val as f64 + frac_val) * 2f64.powi(exp_val);
        if neg { -value } else { value }
    }

    #[test]
    fn gauss_matches_cpython() {
        // python3 -c "import random; r = random.Random(999888777);
        //   print([r.gauss(0.0, 1.0).hex() for _ in range(8)])"
        let expected = [
            "0x1.35517978b5bf3p-2",
            "-0x1.65eb880d86c3cp-2",
            "0x1.c81db64ee9223p-1",
            "-0x1.4f8c93553eee2p+0",
            "0x1.cc41c0f5400b5p-1",
            "0x1.f5c4d0bc36ceep-3",
            "0x1.1e43d46feed4cp-1",
            "0x1.84209d0647111p-2",
        ];
        let mut r = PythonMt19937::from_u64_seed(999_888_777);
        for (i, hex) in expected.iter().enumerate() {
            assert_eq!(r.gauss(0.0, 1.0).to_bits(), hexf(hex).to_bits(), "draw {i}");
        }
    }

    #[test]
    fn expovariate_matches_cpython() {
        // python3 -c "import random; r = random.Random(12345);
        //   print([r.expovariate(2.0).hex() for _ in range(5)])"
        let expected = [
            "0x1.13ecd5daa2246p-2",
            "0x1.4eede17bc72fep-8",
            "0x1.be809e3475578p-1",
            "0x1.6b3f54020f85bp-3",
            "0x1.d68bc1b7451d2p-3",
        ];
        let mut r = PythonMt19937::from_u64_seed(12345);
        for (i, hex) in expected.iter().enumerate() {
            assert_eq!(
                r.expovariate(2.0).to_bits(),
                hexf(hex).to_bits(),
                "draw {i}"
            );
        }
    }

    #[test]
    fn gammavariate_alpha_gt_one_matches_cpython() {
        // python3 -c "import random; r = random.Random(42424242);
        //   print([r.gammavariate(3.5, 2.0).hex() for _ in range(5)])"
        let expected = [
            "0x1.87a957e064260p+3",
            "0x1.ad97651fe88c8p+3",
            "0x1.8e7971d23cea5p+0",
            "0x1.3355354c9df94p+3",
            "0x1.318a44c171fbbp+2",
        ];
        let mut r = PythonMt19937::from_u64_seed(42_424_242);
        for (i, hex) in expected.iter().enumerate() {
            assert_eq!(
                r.gammavariate(3.5, 2.0).unwrap().to_bits(),
                hexf(hex).to_bits(),
                "draw {i}"
            );
        }
    }

    #[test]
    fn gammavariate_alpha_eq_one_matches_cpython() {
        // python3 -c "import random; r = random.Random(7);
        //   print([r.gammavariate(1.0, 1.5).hex() for _ in range(5)])"
        let expected = [
            "0x1.2c87a0ff48909p-1",
            "0x1.f65425ad92286p-3",
            "0x1.9428877c32687p+0",
            "0x1.cdfd9c43ddb52p-4",
            "0x1.26c3c4ae9cb51p+0",
        ];
        let mut r = PythonMt19937::from_u64_seed(7);
        for (i, hex) in expected.iter().enumerate() {
            assert_eq!(
                r.gammavariate(1.0, 1.5).unwrap().to_bits(),
                hexf(hex).to_bits(),
                "draw {i}"
            );
        }
    }

    #[test]
    fn gammavariate_alpha_lt_one_matches_cpython() {
        // python3 -c "import random; r = random.Random(31415);
        //   print([r.gammavariate(0.5, 1.0).hex() for _ in range(5)])"
        let expected = [
            "0x1.f39ffb7f45de7p-2",
            "0x1.4aa3d348ae418p+0",
            "0x1.8cd4e298e4b9cp-2",
            "0x1.7dd94ed2820ebp-1",
            "0x1.4021cab812a56p-2",
        ];
        let mut r = PythonMt19937::from_u64_seed(31415);
        for (i, hex) in expected.iter().enumerate() {
            assert_eq!(
                r.gammavariate(0.5, 1.0).unwrap().to_bits(),
                hexf(hex).to_bits(),
                "draw {i}"
            );
        }
    }

    #[test]
    fn gammavariate_rejects_non_positive_parameters() {
        let mut r = PythonMt19937::from_u64_seed(0);
        assert!(r.gammavariate(0.0, 1.0).is_err());
        assert!(r.gammavariate(1.0, 0.0).is_err());
        assert!(r.gammavariate(-1.0, 1.0).is_err());
    }

    #[test]
    fn choice_stream_matches_cpython_with_replacement() {
        // Layer 2: `_randbelow` + `choice(range(n))` (with replacement) streams.
        let fixtures = load_fixtures();
        assert!(!fixtures.choice_stream.is_empty());
        for vector in &fixtures.choice_stream {
            let mut generator = PythonMt19937::from_u64_seed(vector.seed);
            for (draw, &expected) in vector.seq.iter().enumerate() {
                assert_eq!(
                    generator.randbelow(vector.n),
                    expected,
                    "seed {} n {} draw {draw}",
                    vector.seed,
                    vector.n
                );
            }
        }
    }
}
