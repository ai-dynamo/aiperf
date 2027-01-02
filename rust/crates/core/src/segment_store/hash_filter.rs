// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exact-miss pre-filter over a published layer's sorted hash index.
//!
//! Both owners of a layered hash-cons index — the content store's
//! [`ContentLayer`](crate::segment_store::layered) and the program arena's
//! [`ProgramLayer`](crate::segment_store::program) — answer every append with a binary search
//! over a sorted `(u64, u32)` slab that can hold millions of entries. On a
//! corpus whose content is new, that probe misses, and a miss costs
//! `log2(entries)` dependent cache misses (≈21 for 1.9 M entries) before it can
//! conclude nothing matches.
//!
//! This filter answers the same question from one memory line. A **negative**
//! answer is authoritative — the hash is provably absent, so the caller may skip
//! the sorted probe entirely. A **positive** answer is only a hint: the caller
//! still runs the exact probe, so a false positive costs the work that would
//! have happened anyway and can never change a result. The filter therefore
//! preserves the exact behaviour of the index it fronts; it only removes
//! provably useless probes.

/// Fixed-size two-probe bit filter sized at roughly ten bits per key.
#[derive(Debug, Clone, Default)]
pub(crate) struct HashFilter {
    bits: Vec<u64>,
    mask: usize,
}

impl HashFilter {
    /// Size a filter for `entries` keys, or an empty filter for none.
    ///
    /// Ten bits per key is the usual point where two probes reach a false
    /// positive rate near one percent; the table is a power of two so the probe
    /// is a mask rather than a modulo.
    pub(crate) fn with_capacity(entries: usize) -> Self {
        if entries == 0 {
            return Self::default();
        }
        let bits = entries.saturating_mul(10).next_power_of_two().max(64);
        Self {
            bits: vec![0; bits / 64],
            mask: bits - 1,
        }
    }

    /// Record one key. Must be called for every entry the index holds.
    pub(crate) fn insert(&mut self, hash: u64) {
        if self.bits.is_empty() {
            return;
        }
        let (first, second) = positions(hash, self.mask);
        self.bits[first / 64] |= 1 << (first % 64);
        self.bits[second / 64] |= 1 << (second % 64);
    }

    /// Backing words, for memory accounting.
    pub(crate) fn words(&self) -> &Vec<u64> {
        &self.bits
    }

    /// Whether the key may be present.
    ///
    /// `false` is authoritative and lets the caller skip its exact probe;
    /// `true` requires that probe. An empty filter is only built for a layer
    /// with no entries, so it answers `false` for every key.
    pub(crate) fn might_contain(&self, hash: u64) -> bool {
        if self.bits.is_empty() {
            return false;
        }
        let (first, second) = positions(hash, self.mask);
        self.bits[first / 64] & (1 << (first % 64)) != 0
            && self.bits[second / 64] & (1 << (second % 64)) != 0
    }
}

/// Two independent bit positions derived from one 64-bit hash.
///
/// The first is the hash's own low bits. The second comes from a full
/// avalanche of the same value, because a merely rotated or shifted half of a
/// hash is not independent of its low bits — a multiplicative key sequence
/// leaves the high half nearly constant, and two correlated probes collapse to
/// one. The mix costs a handful of arithmetic ops against a probe that would
/// otherwise be a cache miss.
fn positions(hash: u64, mask: usize) -> (usize, usize) {
    let first = (hash as usize) & mask;
    let second = (mix(hash) as usize) & mask;
    (first, second)
}

/// SplitMix64 finalizer: a bijective avalanche of one 64-bit value.
fn mix(mut value: u64) -> u64 {
    value ^= value >> 30;
    value = value.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(index: u64) -> u64 {
        use std::hash::Hasher;
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        hasher.write_u64(index);
        hasher.finish()
    }

    #[test]
    fn inserted_keys_are_never_reported_absent() {
        let keys: Vec<u64> = (0..5_000u64).map(key).collect();
        let mut filter = HashFilter::with_capacity(keys.len());
        for &key in &keys {
            filter.insert(key);
        }
        for &key in &keys {
            assert!(
                filter.might_contain(key),
                "inserted key {key} reported absent"
            );
        }
    }

    #[test]
    fn absent_keys_are_mostly_rejected() {
        let mut filter = HashFilter::with_capacity(5_000);
        for index in 0..5_000u64 {
            filter.insert(key(index));
        }
        let rejected = (1_000_000u64..1_010_000u64)
            .filter(|&index| !filter.might_contain(key(index)))
            .count();
        // Ten bits per key with two probes rejects the overwhelming majority;
        // the exact rate is not load-bearing, only that the filter is selective.
        assert!(rejected > 9_500, "filter rejected only {rejected} of 10000");
    }

    #[test]
    fn empty_filter_rejects_everything() {
        let filter = HashFilter::default();
        assert!(!filter.might_contain(0));
        assert!(!filter.might_contain(u64::MAX));
    }
}
