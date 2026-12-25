// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Buffered t-digest: an exact Rust port of the pinned Python oracle's sketch
//! (crick 0.0.8 `tdigest_stubs.c`, the Dunning reference C implementation),
//! used by the oracle's metric aggregation at the pinned revision.
//!
//! The port preserves the C algorithm's arithmetic operation order, which is
//! observable in the output: buffered ingest with a fixed-capacity pending
//! buffer, flush on buffer-full, a stable mergesort of the pending buffer, an
//! interleaved merge of pending and committed centroids, the K1 scale
//! `integrate(c, q) = c·(asin(2q−1)+π/2)/π` governing cluster width, and
//! weight-space quantile interpolation against center weights with
//! `(0, min)` / `(total, max)` anchors. The executable parity contract is exactly:
//! bit-exact single-digest quantiles (plus count/min/max) at compression 500
//! on the golden vectors, single query batch after full ingestion, pinned
//! Linux-GNU (see `tests/model/report/integration/crick_exact_parity.rs`).
//!
//! Divergences from crick, all recorded:
//!
//! 1. Compression is NOT clipped to 1000
//!    (crick's `tdigest_new` clip; the oracle's own knob documents 20..=10000
//!    and silently ignores anything above 1000; not
//!    ported), so above 1000 the pending-buffer capacity continues as
//!    `int(0.37·δ)`: crick's quadratic fit crosses zero at δ≈1870.05, and no
//!    oracle counterpart exists there to match (the arms are discontinuous at
//!    the boundary — 177 entries at δ=1000 vs 370 at δ=1001 — flush timing is
//!    observable, and the oracle clips both sides to 1000, so no counterpart
//!    exists on either side). Crick's clip is two-sided ([20, 1000]); native
//!    also drops the lower clip and floors at 1 instead, which is unreachable
//!    in product (the env knob validates 20..=10000 and fails closed).
//! 2. Digest MERGE folds (distributed shards) have no oracle counterpart
//!    (Python never merges digests); the contract — fold in ascending
//!    worker-group order, adopting the lowest-ordered shard's state as-is and
//!    re-adding each subsequent shard's committed centroids in order through
//!    the pending buffer — is preserved.
//!    Structurally, native `merge` flushes a CLONE of `other` while crick's
//!    `tdigest_merge` flushes `other` in place; equal whenever `other` is not
//!    INGESTED into after the merge (queries and re-merges of an un-ingested
//!    `other` are equal under both semantics — the controller re-merges
//!    retained heartbeats every cadence), no fold site ingests into `other`,
//!    and the golden merge schedule is bit-equal to crick's.
//! 3. Queries do not flush the digest (a deliberate divergence). crick flushes the digest ITSELF on every
//!    query (`tdigest_query_prep` → `tdigest_flush`), so interleaved
//!    mid-ingest queries perturb crick's later results (executed on the
//!    pinned oracle: with a 3-quantile query every 1,000 values, 4/9 report
//!    percentiles differ bitwise at n=5,000 and 9/9 at n=100k, worst
//!    7.1e-3/2.3e-3 relative). Native queries flush a clone — the digest's
//!    state is schedule-independent, the better live-metrics semantics — and
//!    the divergence is product-unreachable in the oracle (its phase-scoped
//!    and export paths return before `backend.to_result` whenever a mask
//!    exists).
//! 4. Value-level edges: a non-finite quantile argument returns `Some(NaN)`
//!    where crick's wrapper raises `ValueError` (unreachable — the percentile
//!    band is fixed); an empty digest's `None` answers crick's `NaN`
//!    (equivalent in product — the oracle's count-0 result carries no
//!    percentiles).

use std::cmp::Ordering;
use std::f64::consts::{FRAC_PI_2, PI};

use serde::{Deserialize, Serialize};

/// Default compression (δ), matching the pinned Python list-metric aggregator.
/// Larger keeps more centroids: finer quantiles, more bytes on the wire (~δ
/// scale units after a flush). The implementation matches crick's arithmetic
/// exactly; bit-identity with crick holds at δ=500 on the golden
/// vectors, single query batch after full ingestion, pinned Linux-GNU — it
/// does NOT hold above δ=1000, where crick clips and native does not (module
/// note, divergence 1), and interleaved query schedules are out of the claim
/// (divergence 3).
pub const DEFAULT_COMPRESSION: f64 = 500.0;

/// A cluster of ingested values summarized by their mean and total weight.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
struct Centroid {
    mean: f64,
    weight: f64,
}

/// A deterministic buffered t-digest (crick port).
///
/// Wire discipline: this struct crosses the positional MessagePack
/// partition codec inside the column store and the streaming sidecar. Every
/// field always encodes, in declaration order — no `skip_serializing_if`, no
/// compaction, no flush on serialize: a resumed digest must continue exactly
/// from its pending buffer. The layout has no compatibility shim: partitions
/// are never persisted and fleets are same-version by contract, so a shape
/// change surfaces as a
/// loud decode failure against a mismatched peer, with the schema-version
/// handshake (`REGISTRATION_PROTOCOL_VERSION`) gating enrollment — not as
/// silent misread state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TDigest {
    /// Committed centroids, sorted by mean (crick's `centroids`).
    centroids: Vec<Centroid>,
    /// Pending ingested values not yet flushed (crick's `buffer_centroids`).
    pending: Vec<Centroid>,
    /// Weight committed into `centroids` (crick's `total_weight`; pending is
    /// absorbed into it only at a flush).
    committed_weight: f64,
    /// Weight sitting in `pending` (crick's `buffer_total_weight`).
    pending_weight: f64,
    /// Exact minimum ingested value, crick's `DBL_MAX` sentinel when empty;
    /// anchors quantile 0.
    min: f64,
    /// Exact maximum ingested value, crick's `-DBL_MAX` sentinel when empty;
    /// anchors quantile 1.
    max: f64,
    /// Compression parameter δ (NOT clipped — see the module note).
    compression: f64,
    /// Pending-buffer capacity triggering a flush (crick's `buffer_size`).
    pending_capacity: usize,
}

impl TDigest {
    /// Translates every retained value without recompressing or changing weights.
    pub fn translate(&mut self, offset: f64) {
        if self.count() == 0 {
            return;
        }
        for centroid in self.centroids.iter_mut().chain(&mut self.pending) {
            centroid.mean += offset;
        }
        self.min += offset;
        self.max += offset;
    }

    /// Builds an empty digest with the [default compression](DEFAULT_COMPRESSION).
    pub fn new() -> Self {
        Self::with_compression(DEFAULT_COMPRESSION)
    }

    /// The compression δ this digest clusters at.
    pub const fn compression(&self) -> f64 {
        self.compression
    }

    /// Re-points this digest at an explicit compression δ (floored at 1).
    ///
    /// Used when adopting another shard's values into an empty accumulator that
    /// must keep its own identity; does not recompress existing centroids.
    /// crick has no such mutation; existing pending contents are retained and
    /// only the capacity that triggers future flushes is recomputed.
    pub fn set_compression(&mut self, compression: f64) {
        self.compression = compression.max(1.0);
        self.pending_capacity = pending_capacity(self.compression);
    }

    /// Builds an empty digest with an explicit compression δ (floored at 1).
    pub fn with_compression(compression: f64) -> Self {
        let compression = compression.max(1.0);
        Self {
            centroids: Vec::new(),
            pending: Vec::new(),
            committed_weight: 0.0,
            pending_weight: 0.0,
            min: f64::MAX,
            max: f64::MIN,
            compression,
            pending_capacity: pending_capacity(compression),
        }
    }

    /// Ingests one finite value. Non-finite values are ignored (crick's
    /// `tdigest_add` guard; a sketch never stores NaN/±inf sentinels).
    pub fn add(&mut self, value: f64) {
        self.add_weighted(value, 1.0);
    }

    /// Ingests every finite value in `values`.
    pub fn extend_from(&mut self, values: impl IntoIterator<Item = f64>) {
        for value in values {
            self.add(value);
        }
    }

    /// The number of ingested values (committed plus pending).
    pub fn count(&self) -> u64 {
        (self.committed_weight + self.pending_weight) as u64
    }

    /// The weighted mean of every ingested value (committed plus pending), or
    /// `None` when empty. Centroid merging preserves total weighted sum, so
    /// this equals the arithmetic mean of the ingested values up to
    /// floating-point summation order.
    pub fn mean(&self) -> Option<f64> {
        let weight = self.committed_weight + self.pending_weight;
        if weight == 0.0 {
            return None;
        }
        let sum: f64 = self
            .centroids
            .iter()
            .chain(&self.pending)
            .map(|centroid| centroid.mean * centroid.weight)
            .sum();
        Some(sum / weight).filter(|mean| mean.is_finite())
    }

    /// Whether no value has been ingested.
    pub fn is_empty(&self) -> bool {
        self.committed_weight == 0.0 && self.pending_weight == 0.0
    }

    /// The exact minimum ingested value, or `None` when empty. Pending values
    /// are scanned with crick's flush tie discipline (tdigest_stubs.c:227-232):
    /// the first of an IEEE-equal class wins the pending min (strict `<`),
    /// matching the stable-sorted buffer's head, and the committed min wins
    /// ties (flush updates on strict `>`). No mutation, and identical to the
    /// post-flush anchor.
    pub fn min(&self) -> Option<f64> {
        if self.is_empty() {
            return None;
        }
        let mut min = self.min;
        for centroid in &self.pending {
            if centroid.mean < min {
                min = centroid.mean;
            }
        }
        Some(min)
    }

    /// The exact maximum ingested value, or `None` when empty. Pending values
    /// are scanned with crick's flush tie discipline (tdigest_stubs.c:227-232):
    /// the flush takes the stable-sorted pending buffer's LAST element, so the
    /// last ingested of an IEEE-equal class wins the pending max (`>=`), and
    /// the committed max then wins ties against it (flush updates on strict
    /// `<`). Among IEEE-equal values only ±0.0 differ in bits, so this matters
    /// exactly there — the signed-zero vector.
    pub fn max(&self) -> Option<f64> {
        if self.is_empty() {
            return None;
        }
        let mut pending_max = f64::MIN;
        for centroid in &self.pending {
            if centroid.mean >= pending_max {
                pending_max = centroid.mean;
            }
        }
        Some(if pending_max > self.max {
            pending_max
        } else {
            self.max
        })
    }

    /// Merges `other` into `self` the crick way (`tdigest_merge`): flush the
    /// other digest, then re-add its committed centroids in order through this
    /// digest's pending buffer. Min and max stay exact. There is no oracle
    /// counterpart (Python never merges digests); the native fold contract is
    /// stated in the module note and the metrics spec. Merge order is
    /// observable, so folds must pin a fixed shard order.
    pub fn merge(&mut self, other: &TDigest) {
        let mut other = other.clone();
        other.flush();
        if other.committed_weight == 0.0 {
            return;
        }
        for centroid in &other.centroids {
            self.add_weighted(centroid.mean, centroid.weight);
        }
        if other.min < self.min {
            self.min = other.min;
        }
        if other.max > self.max {
            self.max = other.max;
        }
    }

    /// Estimates the value at quantile `q`, or `None` when empty. `q <= 0`
    /// returns the exact min and `q >= 1` the exact max (crick's raw-`q`
    /// anchors; no clamping). For several quantiles of one snapshot prefer
    /// [`quantiles`](Self::quantiles), which flushes and preps once.
    pub fn quantile(&self, q: f64) -> Option<f64> {
        if self.is_empty() {
            return None;
        }
        let mut prepped = self.clone();
        let centers = prepped.query_prep();
        Some(prepped.quantile_at(&centers, q))
    }

    /// Estimates several quantiles with one flush/prep (crick's
    /// `tdigest_quantile_ndarray` schedule), returning `None` per entry when
    /// empty.
    pub fn quantiles(&self, quantiles: &[f64]) -> Vec<Option<f64>> {
        if self.is_empty() {
            return vec![None; quantiles.len()];
        }
        let mut prepped = self.clone();
        let centers = prepped.query_prep();
        quantiles
            .iter()
            .map(|&q| Some(prepped.quantile_at(&centers, q)))
            .collect()
    }

    /// Flushes the pending buffer into the committed centroids (crick's
    /// `tdigest_flush`). Every query/merge flushes first, so this is a no-op
    /// then; callers wanting the compact stable form use this.
    pub fn compress(&mut self) {
        self.flush();
    }

    /// Crick's `tdigest_add(x, w)`: buffer `(x, w)`, flushing first when the
    /// pending buffer is full. The C's runtime guard is exactly
    /// `!isfinite(x) || w <= DBL_EPSILON` (tdigest_stubs.c:285); it covers
    /// non-finite weights only by an `assert` that compiles out under NDEBUG
    /// (:281), while crick's Python wrapper raises on them before reaching C —
    /// so the effective oracle rejects them, as does this port's
    /// `!weight.is_finite()` arm (stricter than the C runtime, equal to the
    /// effective oracle). The
    /// fullness check is `>=`, not the C's `==`: indistinguishable at constant
    /// compression (a flush always leaves `len < capacity`), but
    /// [`Self::set_compression`] — which crick does not have — can shrink the
    /// capacity below the current pending length.
    fn add_weighted(&mut self, mean: f64, weight: f64) {
        if !mean.is_finite() || !weight.is_finite() || weight <= f64::EPSILON {
            return;
        }
        if self.pending.len() >= self.pending_capacity {
            self.flush();
        }
        self.pending.push(Centroid { mean, weight });
        self.pending_weight += weight;
    }

    /// Crick's `tdigest_flush`: stable-sort the pending buffer by mean, update
    /// min/max from its ends, absorb the pending weight into the committed
    /// weight BEFORE merging (the C ordering is observable), then interleave
    /// pending and committed centroids in mean order — committed first on
    /// ties, crick's `centroid_compare` interleave — merging through
    /// [`Self::centroid_merge`].
    fn flush(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        // Crick's centroid_sort is a stable bottom-up mergesort comparing
        // `a.mean < b.mean`; a stable sort over IEEE partial order matches it
        // exactly, including -0.0/+0.0 ties (means are finite by the ingest
        // guard, so `partial_cmp` is always `Some`).
        self.pending
            .sort_by(|a, b| a.mean.partial_cmp(&b.mean).unwrap_or(Ordering::Equal));
        if self.min > self.pending[0].mean {
            self.min = self.pending[0].mean;
        }
        if self.max < self.pending[self.pending.len() - 1].mean {
            self.max = self.pending[self.pending.len() - 1].mean;
        }

        let existing = std::mem::take(&mut self.centroids);
        self.committed_weight += self.pending_weight;
        self.pending_weight = 0.0;
        let compression = self.compression;
        let total_weight = self.committed_weight;

        let mut merged: Vec<Centroid> = Vec::with_capacity(existing.len() + self.pending.len());
        let mut k1 = 0.0;
        let mut weight_so_far = 0.0;
        let mut i = 0;
        let mut j = 0;
        while i < self.pending.len() && j < existing.len() {
            let next = if self.pending[i].mean < existing[j].mean {
                i += 1;
                self.pending[i - 1]
            } else {
                j += 1;
                existing[j - 1]
            };
            k1 = Self::centroid_merge(
                compression,
                total_weight,
                &mut merged,
                weight_so_far,
                k1,
                next.mean,
                next.weight,
            );
            weight_so_far += next.weight;
        }
        while i < self.pending.len() {
            let next = self.pending[i];
            i += 1;
            k1 = Self::centroid_merge(
                compression,
                total_weight,
                &mut merged,
                weight_so_far,
                k1,
                next.mean,
                next.weight,
            );
            weight_so_far += next.weight;
        }
        while j < existing.len() {
            let next = existing[j];
            j += 1;
            k1 = Self::centroid_merge(
                compression,
                total_weight,
                &mut merged,
                weight_so_far,
                k1,
                next.mean,
                next.weight,
            );
            weight_so_far += next.weight;
        }
        self.pending.clear();
        self.centroids = merged;
    }

    /// Crick's `centroid_merge`: merge `w` at mean `u` into the last cluster
    /// while the K1 scale span stays within one unit; otherwise start a new
    /// cluster. Returns the running start-of-cluster scale `k1`. The C updates
    /// the cluster weight FIRST and divides by the updated weight in the mean
    /// correction; the order is observable.
    fn centroid_merge(
        compression: f64,
        total_weight: f64,
        merged: &mut Vec<Centroid>,
        weight_so_far: f64,
        k1: f64,
        u: f64,
        w: f64,
    ) -> f64 {
        let k2 = integrate(compression, (weight_so_far + w) / total_weight);
        match merged.last_mut() {
            None => {
                merged.push(Centroid { mean: u, weight: w });
            }
            Some(last) if k2 - k1 <= 1.0 => {
                last.weight += w;
                last.mean += (u - last.mean) * w / last.weight;
            }
            Some(_) => {
                merged.push(Centroid { mean: u, weight: w });
                return integrate(compression, weight_so_far / total_weight);
            }
        }
        k1
    }

    /// Crick's `tdigest_query_prep`: flush, then compute each centroid's center
    /// weight (`cumulative + weight/2`) for the bisection.
    fn query_prep(&mut self) -> Vec<Centroid> {
        self.flush();
        let mut cumulative = 0.0;
        self.centroids
            .iter()
            .map(|centroid| {
                let center = Centroid {
                    mean: centroid.mean,
                    weight: cumulative + centroid.weight / 2.0,
                };
                cumulative += centroid.weight;
                center
            })
            .collect()
    }

    /// Crick's `tdigest_quantile` over prepped center weights: bracket
    /// `index = q·total` by the first center weight ≥ index (crick's
    /// `bisect_weight`), then interpolate in weight space with the `(0, min)` /
    /// `(total, max)` anchors. Caller must have run [`Self::query_prep`]; the
    /// empty case is handled by the public entry points.
    fn quantile_at(&self, centers: &[Centroid], q: f64) -> f64 {
        if q <= 0.0 {
            return self.min;
        }
        if q >= 1.0 {
            return self.max;
        }
        if self.centroids.len() == 1 {
            return self.centroids[0].mean;
        }
        let index = q * self.committed_weight;
        let i = centers.partition_point(|center| center.weight < index);
        let (x0, y0) = if i == 0 {
            (0.0, self.min)
        } else {
            (centers[i - 1].weight, centers[i - 1].mean)
        };
        let (x1, y1) = if i == centers.len() {
            (self.committed_weight, self.max)
        } else {
            (centers[i].weight, centers[i].mean)
        };
        y0 + (index - x0) * (y1 - y0) / (x1 - x0)
    }
}

impl Default for TDigest {
    fn default() -> Self {
        Self::new()
    }
}

/// Crick's `integrate(c, q)`: the K1 scale, `c·(asin(2q−1)+π/2)/π`, with the
/// C's exact operation order and the `q > 1` threshold guard (roundoff can
/// push `q` slightly past 1). `f64::asin` lowers to the same host libm as
/// crick's `npy_asin` on pinned Linux-GNU, as a differential probe confirms.
fn integrate(c: f64, q: f64) -> f64 {
    let q = if q > 1.0 { 1.0 } else { q };
    (c * ((2.0 * q - 1.0).asin() + FRAC_PI_2)) / PI
}

/// Crick's pending-buffer capacity for δ ≤ 1000: `int(7.5 + 0.37·δ − 2e-4·δ²)`
/// with C's double→int truncation. Above 1000 — reachable only in native,
/// since crick clips δ and native does not — the quadratic fit
/// crosses zero at δ≈1870.05, so the capacity continues linearly as
/// `int(0.37·δ)`. The two arms are discontinuous at the boundary (177 entries
/// at δ=1000, 370 at δ=1001); flush timing is observable, so the crick-formula
/// arm must match exactly wherever the oracle can run, and the linear arm is
/// native's documented choice where no oracle counterpart exists.
fn pending_capacity(compression: f64) -> usize {
    if compression > 1000.0 {
        (0.37 * compression) as usize
    } else {
        let size = 7.5 + 0.37 * compression - 2e-4 * compression * compression;
        (size as isize).max(1) as usize
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn translation_preserves_weights_and_moves_pending_and_committed_values() {
        let mut digest = super::TDigest::with_compression(20.0);
        for value in 0..100 {
            digest.add(value as f64);
        }
        let before = digest.clone();
        digest.translate(5_000_000_000.0);
        assert_eq!(digest.count(), before.count());
        for quantile in [0.0, 0.5, 1.0] {
            assert_eq!(
                digest.quantile(quantile),
                before
                    .quantile(quantile)
                    .map(|value| value + 5_000_000_000.0)
            );
        }
    }

    /// The report percentile set, duplicated from `aiperf_results::metrics`.
    ///
    /// Not imported: `aiperf_results::metrics` depends on this crate, so naming it
    /// here would be a dependency cycle. These are the percentiles the sketch
    /// must stay accurate at, so pinning them locally is the point of the test.
    const REPORT_PERCENTILES: [u32; 9] = [1, 5, 10, 25, 50, 75, 90, 95, 99];

    use super::*;

    #[test]
    fn serialization_round_trips_exact_state_without_flushing() {
        // Empty, partially filled pending buffer, and just-flushed states; the
        // wire form must carry all of them bit-exactly, with no flush or
        // compaction on serialize (discipline: always-encode, no
        // skips, fixed field order).
        for (compression, count) in [
            (100.0, 0_usize),
            (100.0, 41),
            (100.0, 42),
            (100.0, 43),
            (DEFAULT_COMPRESSION, 141),
            (DEFAULT_COMPRESSION, 142),
            (DEFAULT_COMPRESSION, 143),
        ] {
            let mut digest = TDigest::with_compression(compression);
            digest.extend_from((0..count).map(|i| ((i * 7919) % count) as f64 + 0.25));
            let before = digest.clone();
            let bytes = rmp_serde::to_vec(&digest).unwrap();
            assert_eq!(
                digest, before,
                "c={compression} n={count}: serialize must not mutate"
            );
            let restored: TDigest = rmp_serde::from_slice(&bytes).unwrap();
            assert_eq!(
                restored, digest,
                "c={compression} n={count}: exact state round-trip incl. pending buffer"
            );
            // Decode the positional form independently of TDigest's derive:
            // 8 fields in declaration order, always encoded.
            let fields: (Vec<Centroid>, Vec<Centroid>, f64, f64, f64, f64, f64, usize) =
                rmp_serde::from_slice(&bytes).unwrap();
            assert_eq!(fields.0, digest.centroids);
            assert_eq!(fields.1, digest.pending);
            assert_eq!(
                (fields.2, fields.3, fields.4, fields.5, fields.6, fields.7),
                (
                    digest.committed_weight,
                    digest.pending_weight,
                    digest.min,
                    digest.max,
                    digest.compression,
                    digest.pending_capacity
                )
            );
            let named = serde_json::to_value(&digest).unwrap();
            assert_eq!(named.as_object().unwrap().len(), 8);
            for field in [
                "centroids",
                "pending",
                "committed_weight",
                "pending_weight",
                "min",
                "max",
                "compression",
                "pending_capacity",
            ] {
                assert!(named.get(field).is_some(), "missing field {field}");
            }
        }
    }

    /// The report's exact type-7 linear-interpolation percentile (`kernel.rs`).
    fn exact_percentile(sorted: &[f64], percentile: f64) -> f64 {
        let count = sorted.len();
        let virtual_idx = percentile / 100.0 * (count - 1) as f64;
        let lo = virtual_idx.floor() as usize;
        let hi = (lo + 1).min(count - 1);
        let frac = virtual_idx - lo as f64;
        sorted[lo] + frac * (sorted[hi] - sorted[lo])
    }

    /// Deterministic pseudo-random values (a small LCG — no `rand`, no wall clock)
    /// over `[0, range)`, so tests are reproducible.
    fn samples(count: usize, range: f64, seed: u64) -> Vec<f64> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let unit = (state >> 11) as f64 / (1u64 << 53) as f64;
                unit * range
            })
            .collect()
    }

    #[test]
    fn empty_and_single_value() {
        let mut digest = TDigest::new();
        assert!(digest.is_empty());
        assert_eq!(digest.quantile(0.5), None);
        digest.add(7.5);
        assert_eq!(digest.count(), 1);
        assert_eq!(digest.quantile(0.0), Some(7.5));
        assert_eq!(digest.quantile(0.5), Some(7.5));
        assert_eq!(digest.quantile(1.0), Some(7.5));
    }

    #[test]
    fn non_finite_values_are_ignored() {
        let mut digest = TDigest::new();
        digest.extend_from([1.0, f64::NAN, 2.0, f64::INFINITY, 3.0, f64::NEG_INFINITY]);
        assert_eq!(digest.count(), 3);
        assert_eq!(digest.min(), Some(1.0));
        assert_eq!(digest.max(), Some(3.0));
    }

    #[test]
    fn quantile_anchors_are_exact_and_unclamped() {
        // Crick's raw-q anchors: q <= 0 returns the exact min, q >= 1 the exact
        // max — including out-of-range q, which is NOT clamped first.
        let mut digest = TDigest::new();
        digest.extend_from([10.0, 20.0, 30.0, 40.0, 50.0]);
        assert_eq!(digest.quantile(-0.5), Some(10.0));
        assert_eq!(digest.quantile(0.0), Some(10.0));
        assert_eq!(digest.quantile(1.0), Some(50.0));
        assert_eq!(digest.quantile(1.5), Some(50.0));
        assert_eq!(digest.min(), Some(10.0));
        assert_eq!(digest.max(), Some(50.0));
    }

    #[test]
    fn signed_zero_extrema_match_crick_tie_discipline() {
        // Crick's flush takes the sorted pending buffer's LAST element for max
        // and the FIRST for min (tdigest_stubs.c:227-232), so among IEEE-equal
        // values the last ingested wins max: [0.0, -0.0] yields max -0.0 and
        // [-0.0, 0.0] yields +0.0 (executed against the pinned crick 0.0.8).
        // The accessors
        // must agree with the flush path that quantile(0.0)/quantile(1.0)
        // expose on the same values.
        let mut digest = TDigest::new();
        digest.extend_from([0.0, -0.0]);
        assert_eq!(digest.max().map(f64::to_bits), Some((-0.0f64).to_bits()));
        assert_eq!(digest.min().map(f64::to_bits), Some(0.0f64.to_bits()));
        assert_eq!(
            digest.max().map(f64::to_bits),
            digest.quantile(1.0).map(f64::to_bits),
            "max() must agree with the post-flush quantile anchor"
        );
        assert_eq!(
            digest.min().map(f64::to_bits),
            digest.quantile(0.0).map(f64::to_bits),
        );

        let mut reversed = TDigest::new();
        reversed.extend_from([-0.0, 0.0]);
        assert_eq!(reversed.max().map(f64::to_bits), Some(0.0f64.to_bits()));
        assert_eq!(reversed.min().map(f64::to_bits), Some((-0.0f64).to_bits()));

        // The committed max wins ties against pending (crick updates max only
        // on a strict `<` at flush): flush 0.0 in, then leave -0.0 pending.
        let mut committed = TDigest::new();
        committed.add(0.0);
        committed.compress();
        committed.add(-0.0);
        assert_eq!(committed.max().map(f64::to_bits), Some(0.0f64.to_bits()));
    }

    #[test]
    fn pending_buffer_flushes_only_at_capacity() {
        // Crick's buffering is observable: at δ=500 the capacity is
        // int(7.5 + 0.37·500 − 2e-4·500²) = int(142.5) = 142, and the flush
        // fires on the add that ARRIVES at a full buffer. 141 and 142 adds
        // leave everything pending; the 143rd flushes 142 and keeps 1 pending.
        let mut digest = TDigest::with_compression(500.0);
        assert_eq!(digest.pending_capacity, 142);
        digest.extend_from((0..141).map(|i| i as f64));
        assert_eq!(digest.centroids.len(), 0);
        assert_eq!(digest.pending.len(), 141);
        digest.add(141.0);
        assert_eq!(digest.centroids.len(), 0);
        assert_eq!(digest.pending.len(), 142);
        digest.add(142.0);
        assert_eq!(digest.committed_weight, 142.0);
        assert_eq!(digest.pending.len(), 1);
        assert!(digest.centroids.len() > 1);
        assert_eq!(digest.count(), 143);

        // δ=100: int(7.5 + 37 − 2) = 42.
        let digest = TDigest::with_compression(100.0);
        assert_eq!(digest.pending_capacity, 42);
    }

    /// Queries never flush or mutate the digest, so an interleaved-query
    /// schedule is bit-identical to the end-only schedule. crick flushes the
    /// digest ITSELF on every query (`tdigest_query_prep` → `tdigest_flush`),
    /// so mid-ingest queries perturb crick's later results (executed on the
    /// pinned oracle's crick 0.0.8: report percentiles differ bitwise between
    /// interleaved and end-only schedules). That observer effect is
    /// deliberately not ported — non-mutating observation is the better
    /// live-metrics semantics.
    #[test]
    fn interleaved_queries_do_not_perturb_the_digest() {
        let values = samples(5_000, 1_000.0, 0xA22312);
        let mut interleaved = TDigest::new();
        let mut end_only = TDigest::new();
        for (index, &value) in values.iter().enumerate() {
            interleaved.add(value);
            end_only.add(value);
            if (index + 1) % 1_000 == 0 {
                // The interleaved arm answers a 3-quantile query mid-ingest —
                // the crick observer-effect trigger.
                let _ = interleaved.quantiles(&[0.5, 0.9, 0.99]);
            }
        }
        assert_eq!(
            interleaved, end_only,
            "quantile queries must leave digest state untouched"
        );
        for percentile in REPORT_PERCENTILES {
            let q = f64::from(percentile) / 100.0;
            assert_eq!(
                interleaved.quantile(q).map(f64::to_bits),
                end_only.quantile(q).map(f64::to_bits),
                "p{percentile}: interleaved-query and end-only schedules diverged"
            );
        }
        // min()/max() are &self reads as well (crick's wrappers flush in place).
        let before = interleaved.clone();
        let _ = (interleaved.min(), interleaved.max());
        assert_eq!(interleaved, before, "min/max must not mutate the digest");
    }

    #[test]
    fn compression_is_not_clipped() {
        // Crick clips δ to [20, 1000]; native honors the documented
        // 20..=10000 range. Above 1000 the buffer capacity continues linearly.
        let digest = TDigest::with_compression(2000.0);
        assert_eq!(digest.compression(), 2000.0);
        assert_eq!(digest.pending_capacity, 740);
        let digest = TDigest::with_compression(10_000.0);
        assert_eq!(digest.compression(), 10_000.0);
        assert_eq!(digest.pending_capacity, 3700);
    }

    #[test]
    fn quantiles_converge_to_the_exact_report_percentiles() {
        let mut values = samples(20_000, 1000.0, 0xC0FFEE);
        let mut digest = TDigest::new();
        digest.extend_from(values.iter().copied());
        values.sort_by(f64::total_cmp);

        // t-digest is tail-accurate; assert each report percentile is within a small
        // fraction of the value range of the exact linear-interpolation percentile.
        let tolerance = 1000.0 * 0.01; // 1% of range
        for percentile in REPORT_PERCENTILES {
            let exact = exact_percentile(&values, percentile as f64);
            let sketch = digest.quantile(percentile as f64 / 100.0).unwrap();
            assert!(
                (sketch - exact).abs() <= tolerance,
                "p{percentile}: sketch {sketch:.3} vs exact {exact:.3} exceeds {tolerance}"
            );
        }
        assert_eq!(digest.min(), Some(values[0]));
        assert_eq!(digest.max(), Some(*values.last().unwrap()));
    }

    #[test]
    fn merge_matches_a_single_digest_of_the_whole() {
        let all = samples(12_000, 500.0, 0xABCDEF);
        let mut whole = TDigest::new();
        whole.extend_from(all.iter().copied());

        // Split across three shards, merge — quantiles must match the single digest
        // closely (both are sketches of the same data).
        let mut shards = [TDigest::new(), TDigest::new(), TDigest::new()];
        for (index, &value) in all.iter().enumerate() {
            shards[index % 3].add(value);
        }
        let mut merged = TDigest::new();
        for shard in &shards {
            merged.merge(shard);
        }

        assert_eq!(merged.count(), whole.count());
        assert_eq!(merged.min(), whole.min());
        assert_eq!(merged.max(), whole.max());
        for percentile in REPORT_PERCENTILES {
            let q = percentile as f64 / 100.0;
            let a = whole.quantile(q).unwrap();
            let b = merged.quantile(q).unwrap();
            assert!(
                (a - b).abs() <= 500.0 * 0.02,
                "p{percentile}: whole {a:.3} vs merged {b:.3}"
            );
        }
    }

    #[test]
    fn merge_is_deterministic_for_a_fixed_shard_order() {
        // The crick merge re-adds each shard's committed centroids through the
        // pending buffer, so the fold is order-DEPENDENT (no oracle
        // counterpart; the metrics spec pins ascending worker-group order).
        // What is guaranteed: a fixed order is bit-reproducible.
        let all = samples(6_000, 100.0, 42);
        let mut shards = [TDigest::new(), TDigest::new()];
        for (index, &value) in all.iter().enumerate() {
            shards[index % 2].add(value);
        }
        let (a, b) = (shards[0].clone(), shards[1].clone());

        let mut first = TDigest::new();
        first.merge(&a);
        first.merge(&b);
        let mut second = TDigest::new();
        second.merge(&a);
        second.merge(&b);
        assert_eq!(first, second, "same shard order must fold identically");
        for percentile in REPORT_PERCENTILES {
            let q = percentile as f64 / 100.0;
            assert_eq!(first.quantile(q), second.quantile(q));
        }
    }

    #[test]
    fn serde_round_trip_preserves_quantiles() {
        let mut digest = TDigest::new();
        digest.extend_from(samples(8_000, 250.0, 7));
        digest.compress();

        let bytes = rmp_serde::to_vec(&digest).expect("encode");
        let restored: TDigest = rmp_serde::from_slice(&bytes).expect("decode");
        assert_eq!(restored, digest);
        for percentile in REPORT_PERCENTILES {
            let q = percentile as f64 / 100.0;
            assert_eq!(restored.quantile(q), digest.quantile(q));
        }
    }

    /// Emit or verify the native-algorithm golden fixture.
    ///
    /// Replays committed inputs and checks recorded outputs; algorithm/default
    /// changes require regeneration with `UPDATE_SKETCH_GOLDEN=1`. This is not a
    /// Python-oracle golden — oracle bit-parity is pinned separately by
    /// `tests/model/report/integration/crick_exact_parity.rs`.
    ///
    /// Only outputs are compared, never the input arrays: whether a 5000-element `f64` array
    /// round-trips through JSON byte-for-byte is a serde question, not a t-digest one.
    #[test]
    fn tdigest_golden_fixture_matches_this_implementation() {
        use std::path::PathBuf;

        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/model/report/fixtures/sketch_golden/tdigest.json");

        let quantile_band = [0.0, 0.5, 0.9, 0.95, 0.99, 1.0];

        // Inputs come from the fixture when it exists so both languages replay the same values;
        // the generator seeds them the first time.
        let generate = std::env::var("UPDATE_SKETCH_GOLDEN").is_ok();
        let (broad, worker_groups, tiny) = if generate {
            (
                samples(5_000, 1_000.0, 7),
                (0..3)
                    .map(|worker_group| samples(1_500, 1_000.0, 100 + worker_group as u64))
                    .collect::<Vec<Vec<f64>>>(),
                vec![1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0],
            )
        } else {
            let committed: serde_json::Value = serde_json::from_str(
                &std::fs::read_to_string(&path)
                    .expect("sketch golden fixture missing — run with UPDATE_SKETCH_GOLDEN=1"),
            )
            .expect("fixture parses");
            let floats = |value: &serde_json::Value| -> Vec<f64> {
                value
                    .as_array()
                    .expect("array")
                    .iter()
                    .map(|v| v.as_f64().expect("f64"))
                    .collect()
            };
            (
                floats(&committed["cases"]["broad"]["input"]),
                committed["cases"]["folded"]["worker_groups"]
                    .as_array()
                    .expect("worker_groups")
                    .iter()
                    .map(floats)
                    .collect(),
                floats(&committed["cases"]["tiny"]["input"]),
            )
        };

        let digest_of = |values: &[f64]| {
            let mut digest = TDigest::new();
            digest.extend_from(values.iter().copied());
            digest.compress();
            digest
        };

        let broad_digest = digest_of(&broad);
        let mut folded = TDigest::new();
        for slice in &worker_groups {
            folded.merge(&digest_of(slice));
        }
        let tiny_digest = digest_of(&tiny);

        let describe = |digest: &TDigest| {
            serde_json::json!({
                "count": digest.count(),
                "min": digest.min(),
                "max": digest.max(),
                "centroid_count": digest.centroids.len(),
                "centroid_means": digest.centroids.iter().map(|c| c.mean).collect::<Vec<_>>(),
                "centroid_weights": digest.centroids.iter().map(|c| c.weight).collect::<Vec<_>>(),
                "quantiles": quantile_band
                    .iter()
                    .map(|&q| digest.quantile(q))
                    .collect::<Vec<_>>(),
            })
        };

        if generate {
            let fixture = serde_json::json!({
                "compression": DEFAULT_COMPRESSION,
                "quantile_band": quantile_band,
                "cases": {
                    "broad": { "input": broad, "digest": describe(&broad_digest) },
                    "folded": { "worker_groups": worker_groups, "digest": describe(&folded) },
                    "tiny": { "input": tiny, "digest": describe(&tiny_digest) },
                },
            });
            std::fs::create_dir_all(path.parent().expect("fixture dir")).expect("create dir");
            std::fs::write(
                &path,
                serde_json::to_string_pretty(&fixture).expect("serialize"),
            )
            .expect("write fixture");
            return;
        }

        // A 1e-9 relative tolerance is far tighter than any behaviour change
        // this native golden replay exists to catch; it is not a Python parity bound.
        fn close(a: f64, b: f64) -> bool {
            // Finiteness first: a relative bound against a non-finite value degenerates, since
            // `1e-9 * INFINITY` is `INFINITY` and `INFINITY <= INFINITY` holds. A digest that
            // lost its min would otherwise compare equal to one that kept it.
            if !a.is_finite() || !b.is_finite() {
                return a == b;
            }
            (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
        }
        fn assert_field(expected: &serde_json::Value, actual: &serde_json::Value, what: &str) {
            match (expected, actual) {
                (serde_json::Value::Array(want), serde_json::Value::Array(got)) => {
                    assert_eq!(want.len(), got.len(), "{what}: length");
                    for (i, (w, g)) in want.iter().zip(got).enumerate() {
                        assert_field(w, g, &format!("{what}[{i}]"));
                    }
                }
                (serde_json::Value::Null, serde_json::Value::Null) => {}
                _ => {
                    let want = expected
                        .as_f64()
                        .unwrap_or_else(|| panic!("{what}: not a number"));
                    let got = actual
                        .as_f64()
                        .unwrap_or_else(|| panic!("{what}: not a number"));
                    assert!(close(want, got), "{what}: expected {want}, got {got}");
                }
            }
        }

        let committed: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&path).expect("read sketch golden fixture"),
        )
        .expect("fixture parses");
        for (case, digest) in [
            ("broad", &broad_digest),
            ("folded", &folded),
            ("tiny", &tiny_digest),
        ] {
            let want = &committed["cases"][case]["digest"];
            let got = describe(digest);
            for field in [
                "count",
                "min",
                "max",
                "centroid_count",
                "centroid_means",
                "centroid_weights",
                "quantiles",
            ] {
                assert_field(&want[field], &got[field], &format!("{case}.{field}"));
            }
        }
    }

    #[test]
    fn centroid_count_stays_bounded_by_compression() {
        let mut digest = TDigest::with_compression(100.0);
        digest.extend_from(samples(100_000, 1000.0, 99));
        digest.compress();
        // The K1 scale spans δ units and each cluster spans at most one, so a
        // flush keeps ~δ+1 centroids — well under the raw count.
        assert!(
            digest.centroids.len() < 200,
            "compressed to {} centroids",
            digest.centroids.len()
        );
    }

    #[test]
    fn digest_state_stays_within_cricks_structural_caps() {
        // The structural bound the observability snapshot's derived size limit
        // rests on (streaming_observability.rs). This test exercises one
        // 100k-sample δ=500 ingest schedule: at most crick's array bound of
        // 2·⌈δ⌉ committed centroids (tdigest_stubs.c:65) and at most the
        // buffering formula's 142 pending entries (`int(7.5 + 0.37δ − 2e-4·δ²)`).
        // Generality across schedules comes from the invariant, not the tested
        // schedule: `add` compresses whenever pending reaches capacity, so the
        // caps hold after any ingest schedule.
        let mut digest = TDigest::new();
        digest.extend_from(samples(100_000, 1000.0, 7));
        let capacity = 142;
        assert_eq!(digest.pending_capacity, capacity);
        assert!(
            digest.centroids.len() <= 2 * 500,
            "committed centroids {} exceed crick's 2·ceil(δ) array bound",
            digest.centroids.len()
        );
        assert!(digest.pending.len() <= capacity);
        digest.compress();
        assert!(digest.pending.is_empty());
        assert!(digest.centroids.len() <= 2 * 500);
    }

    #[test]
    fn mean_is_preserved_across_flushes_and_merges() {
        let mut left = TDigest::new();
        assert_eq!(left.mean(), None);
        left.extend_from((1..=5_000).map(f64::from));
        let mut right = TDigest::new();
        right.extend_from((5_001..=10_000).map(f64::from));
        left.merge(&right);
        let mean = left.mean().unwrap();
        assert!((mean - 5_000.5).abs() < 1e-6, "{mean}");
    }
}
