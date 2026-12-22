// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Absolute-request-index-addressed columnar storage for inference metric records.
//!
//! Numeric columns keep absolute request-index alignment with NaN absence sentinels.
//! Metadata dimensions are stored separately and categorical values receive dense
//! first-appearance codes. The sparse-column and query semantics and the exact
//! CSR list replay are implemented in this module.

use crate::metrics::fold::{
    DIGEST_QUANTILE_REL_EPSILON, Fold, FoldClass, SUM_REL_EPSILON, agrees_within,
};
use aiperf_core::model::exchange::dispatch::ObservedSpecDecodeAcceptance;
use aiperf_core::model::exchange::measure::RequestTrace;
use aiperf_core::model::metrics::capabilities::Capabilities;
use aiperf_core::model::metrics::ingest::{ModelEndpoint, RecordIngest, UsageMetrics};
use aiperf_core::model::metrics::kernel::{DistributionStats, PERCENTILES};
use aiperf_core::model::metrics::outcome::Outcome;
use aiperf_core::model::metrics::storage::{MetricsStorageMode, OrdinalMergeError};
use aiperf_core::model::metrics::value::MetricValue;
use aiperf_core::model::metrics::window::{ExportContext, Phase, ProfileMetricDurationCoverage};
use aiperf_core::model::report::metric_tag::MetricTagId;
use aiperf_core::model::report::sketch::TDigest;
use rustc_hash::{FxHashMap, FxHasher};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::borrow::Borrow;
use std::collections::BTreeMap;
use std::fmt::Debug;
use std::hash::{Hash, Hasher};

/// A NaN-sparse numeric column aligned by absolute request index.
///
/// Serialized with a binary serde format only: the NaN absence sentinels are not
/// representable in JSON, so a wire-shipped `ColumnStorePartition` uses a format
/// that round-trips raw `f64` bits (see `crate::metrics::distributed::shard`).
///
/// `ColumnStorePartition`: `crate::metrics::distributed::shard::ColumnStorePartition`
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct NumericColumn {
    values: Vec<f64>,
}

impl NumericColumn {
    /// Builds an empty numeric column.
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds a column with `rows` absent entries.
    pub fn with_absent_rows(rows: usize) -> Self {
        Self {
            values: vec![f64::NAN; rows],
        }
    }

    /// Appends a raw value; NaN denotes absence while infinity remains present.
    pub fn push_f64(&mut self, value: f64) {
        self.values.push(value);
    }

    /// Appends an explicit absent value.
    pub fn push_absent(&mut self) {
        self.values.push(f64::NAN);
    }

    /// Replaces one absolute request-index row.
    ///
    /// # Panics
    ///
    /// Panics when `row` is outside the column.
    pub fn set_f64(&mut self, row: usize, value: f64) {
        self.values[row] = value;
    }

    /// Replaces one row with a boundary-safe metric value.
    pub fn set_metric_value(&mut self, row: usize, value: MetricValue) {
        self.set_f64(row, raw_metric_value(value));
    }

    /// Returns a present value, treating only NaN as absent (infinity is present).
    pub fn get(&self, row: usize) -> Option<f64> {
        self.values
            .get(row)
            .copied()
            .filter(|value| !value.is_nan())
    }

    /// Returns the raw index-aligned values, including NaN sentinels.
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Returns the stable absolute-request-index-order sum of present values.
    pub fn running_sum(&self) -> f64 {
        self.values.iter().filter(|value| !value.is_nan()).sum()
    }

    /// Returns the number of present values.
    pub fn present_count(&self) -> usize {
        self.values.iter().filter(|value| !value.is_nan()).count()
    }

    /// Returns present values selected by an index-aligned mask.
    ///
    /// # Panics
    ///
    /// Panics when `mask` has a different row count.
    pub fn masked_values(&self, mask: &[bool]) -> Vec<f64> {
        assert_eq!(self.values.len(), mask.len());
        self.values
            .iter()
            .zip(mask)
            .filter_map(|(value, selected)| (*selected && !value.is_nan()).then_some(*value))
            .collect()
    }

    /// Returns the absolute-request-index-order sum and count for selected present rows.
    pub fn masked_sum_count(&self, mask: &[bool]) -> (f64, usize) {
        assert_eq!(self.values.len(), mask.len());
        self.values
            .iter()
            .zip(mask)
            .filter(|(value, selected)| **selected && !value.is_nan())
            .fold((0.0, 0), |(sum, count), (value, _)| {
                (sum + *value, count + 1)
            })
    }

    /// Returns the row count.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Returns true when the column has no rows.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    fn resize_absent(&mut self, rows: usize) {
        if self.values.len() < rows {
            self.values.resize(rows, f64::NAN);
        }
    }

    /// Drops every row while retaining the backing allocation (sketch-mode reuse).
    fn clear(&mut self) {
        self.values.clear();
    }
}

/// Borrowed exact replay data exposed by a list-metric backend.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RaggedReplay<'a> {
    /// Concatenated list values.
    pub values: &'a [f64],
    /// First flat-value offset for every record; unused rows contain zero.
    pub offsets: &'a [usize],
    /// Flat-value count for every record; unused rows contain zero.
    pub lengths: &'a [usize],
    /// Record indices in the order their contiguous value slices were appended.
    pub append_order: &'a [usize],
}

impl RaggedReplay<'_> {
    /// Expands record ownership lazily without retaining one index per value.
    pub fn record_indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.append_order
            .iter()
            .copied()
            .flat_map(|row| std::iter::repeat_n(row, self.lengths[row]))
    }
}

/// Extension seam for exact or bounded-memory list-valued metric storage.
pub trait ListMetricBackend: Debug + Default {
    /// Prepares index metadata for an absolute request-slot span.
    fn prepare_rows(&mut self, _rows: usize) {}

    /// Appends one record's list values.
    fn add_for_record(&mut self, row: usize, values: &[f64]);

    /// Appends one record's generated list values without requiring the caller
    /// to allocate a temporary contiguous buffer.
    fn add_for_record_iter(&mut self, row: usize, values: &mut dyn Iterator<Item = f64>) {
        let values = values.collect::<Vec<_>>();
        self.add_for_record(row, &values);
    }

    /// Returns all values selected by a record mask.
    fn values_for_mask(&self, record_mask: &[bool]) -> Vec<f64>;

    /// Returns the values retained for one record, when the backend can answer
    /// without materializing a selection.
    ///
    /// The default materializes nothing and reports no per-record slice, so a
    /// backend that only implements the mask form keeps working; callers fall
    /// back to [`Self::values_for_mask`]. Sketch ingestion asks per record, where
    /// building a full-width mask and a temporary selection for one row is pure
    /// overhead.
    fn record_values(&self, _row: usize) -> Option<&[f64]> {
        None
    }

    /// Drops every retained row while retaining capacity, for the sketch path's
    /// per-record scratch reset. The default replaces the backend outright.
    fn clear(&mut self) {
        *self = Self::default();
    }

    /// Returns exact per-record replay data when retained by this backend.
    fn replay(&self) -> Option<RaggedReplay<'_>>;

    /// Appends another backend after shifting its record indices by `row_offset`.
    /// `other_rows` includes rows with no list value so later appends stay aligned.
    fn append_shifted(&mut self, other: &Self, row_offset: usize, other_rows: usize);
}

/// Exact CSR-style list backend used for ICL distributions and sweep replay.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RaggedSeries {
    values: Vec<f64>,
    offsets: Vec<usize>,
    lengths: Vec<usize>,
    append_order: Vec<usize>,
    present: Vec<bool>,
}

impl RaggedSeries {
    /// Builds an empty exact ragged series.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns all concatenated values.
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// The present rows in ascending slot order.
    ///
    /// `append_order` is insertion order, which is *completion* order within one
    /// worker -- rows land at their dispatch slot as requests finish -- but
    /// *ascending slot* order after a merge, because `append_shifted` re-adds
    /// rows `0..other_rows`. Float addition is not associative, so a consumer
    /// that summed in insertion order would give different totals for the same
    /// records depending on the worker-group topology. Every consumer that sums
    /// walks this instead.
    ///
    /// `present` already records exactly the rows `append_order` holds, in
    /// ascending slot order by construction, so this needs neither a clone nor
    /// a sort.
    fn canonical_order(&self) -> impl Iterator<Item = usize> + '_ {
        self.present
            .iter()
            .enumerate()
            .filter_map(|(row, present)| present.then_some(row))
    }

    /// Each present row's value slice, in canonical row order.
    #[cfg(any(test, feature = "test-util"))]
    fn canonical_values(&self) -> impl Iterator<Item = (usize, &[f64])> + '_ {
        self.canonical_order()
            .map(|row| (row, self.row_values(row)))
    }

    /// The value slice of a present row.
    fn row_values(&self, row: usize) -> &[f64] {
        let start = self.offsets[row];
        &self.values[start..start + self.lengths[row]]
    }

    /// Expands owning record indices lazily in flat-value order.
    #[cfg(any(test, feature = "test-util"))]
    pub fn record_indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.canonical_order()
            .flat_map(|row| std::iter::repeat_n(row, self.lengths[row]))
    }

    /// Returns one start offset per record; absent rows contain zero.
    pub fn offsets(&self) -> &[usize] {
        &self.offsets
    }

    /// Returns one value count per absolute record slot.
    pub fn lengths(&self) -> &[usize] {
        &self.lengths
    }

    /// Returns the values stored for one record.
    pub fn values_for_record(&self, row: usize) -> Option<&[f64]> {
        if !self.present.get(row).copied().unwrap_or(false) {
            return None;
        }
        Some(self.row_values(row))
    }

    /// Computes cumulative sums that reset at each record boundary.
    #[cfg(any(test, feature = "test-util"))]
    pub fn grouped_cumsum(&self) -> Vec<f64> {
        let mut result = Vec::with_capacity(self.values.len());
        for (_, values) in self.canonical_values() {
            let mut cumulative = 0.0;
            for &value in values {
                cumulative += value;
                result.push(cumulative);
            }
        }
        result
    }
}

impl ListMetricBackend for RaggedSeries {
    fn prepare_rows(&mut self, rows: usize) {
        self.offsets.resize(rows, 0);
        self.lengths.resize(rows, 0);
        self.present.resize(rows, false);
    }

    fn add_for_record(&mut self, row: usize, values: &[f64]) {
        if self.offsets.len() <= row {
            self.offsets.resize(row + 1, 0);
            self.lengths.resize(row + 1, 0);
            self.present.resize(row + 1, false);
        }
        assert!(!self.present[row], "a ragged row may only be appended once");
        if values.is_empty() {
            return;
        }
        self.offsets[row] = self.values.len();
        self.lengths[row] = values.len();
        self.present[row] = true;
        self.append_order.push(row);
        self.values.extend_from_slice(values);
    }

    fn add_for_record_iter(&mut self, row: usize, values: &mut dyn Iterator<Item = f64>) {
        if self.offsets.len() <= row {
            self.offsets.resize(row + 1, 0);
            self.lengths.resize(row + 1, 0);
            self.present.resize(row + 1, false);
        }
        assert!(!self.present[row], "a ragged row may only be appended once");
        let start = self.values.len();
        self.values.extend(values);
        let added = self.values.len() - start;
        if added == 0 {
            return;
        }
        self.offsets[row] = start;
        self.lengths[row] = added;
        self.present[row] = true;
        self.append_order.push(row);
    }

    fn record_values(&self, row: usize) -> Option<&[f64]> {
        self.values_for_record(row)
    }

    fn clear(&mut self) {
        self.values.clear();
        self.offsets.clear();
        self.lengths.clear();
        self.append_order.clear();
        self.present.clear();
    }

    #[expect(
        clippy::panic,
        reason = "restored partitions whose selected rows alias beyond addressable memory are \
                  unrepresentable on this target"
    )]
    fn values_for_mask(&self, record_mask: &[bool]) -> Vec<f64> {
        // Size from checked slices, not unvalidated restored row lengths, before
        // copying potentially run-sized gap arrays.
        // Restored rows may alias overlapping ranges of `values`, so the sum is
        // bounded by present rows × `values.len()`, not `values.len()`; it can
        // overflow `usize` on 32-bit targets.
        // Check the mask before slicing, so an excluded restored row is never
        // sliced.
        let selected_rows = || {
            self.canonical_order()
                .filter(|&row| record_mask.get(row).copied().unwrap_or(false))
        };
        let Some(capacity) = selected_rows()
            .map(|row| self.row_values(row).len())
            .try_fold(0_usize, usize::checked_add)
        else {
            panic!("selected ragged values exceed addressable capacity");
        };
        if capacity == 0 {
            return Vec::new();
        }
        let mut selected = Vec::with_capacity(capacity);
        for row in selected_rows() {
            selected.extend_from_slice(self.row_values(row));
        }
        selected
    }

    fn replay(&self) -> Option<RaggedReplay<'_>> {
        Some(RaggedReplay {
            values: &self.values,
            offsets: &self.offsets,
            lengths: &self.lengths,
            append_order: &self.append_order,
        })
    }

    fn append_shifted(&mut self, other: &Self, row_offset: usize, other_rows: usize) {
        if self.offsets.len() < row_offset {
            self.offsets.resize(row_offset, 0);
            self.lengths.resize(row_offset, 0);
            self.present.resize(row_offset, false);
        }
        for row in 0..other_rows {
            let Some(values) = other.values_for_record(row) else {
                continue;
            };
            self.add_for_record(row_offset + row, values);
        }
        if self.offsets.len() < row_offset + other_rows {
            self.offsets.resize(row_offset + other_rows, 0);
            self.lengths.resize(row_offset + other_rows, 0);
            self.present.resize(row_offset + other_rows, false);
        }
    }
}

/// Dense, first-appearance categorical interner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CategoryInterner<T: Eq + Hash> {
    codes_by_hash: FxHashMap<u64, HashCodes>,
    values: Vec<T>,
    /// Code returned by the previous lookup.
    ///
    /// A category column is overwhelmingly a run of one value — every record in
    /// a phase carries the same phase name, phase kind, and model — so the
    /// previous answer is almost always the next one. Hitting this skips hashing
    /// the value and probing the map, leaving a single equality compare. Safe
    /// because codes are stable: `values` is append-only and nothing reassigns
    /// or removes a code once issued.
    ///
    /// This is on the record-fold hot path, which under a single-issuer dispatch
    /// mode runs entirely on the one thread that bounds the run.
    last: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum HashCodes {
    One(u32),
    Collision(Vec<u32>),
}

impl<T: Eq + Hash> Default for CategoryInterner<T> {
    fn default() -> Self {
        Self {
            codes_by_hash: FxHashMap::default(),
            values: Vec::new(),
            last: None,
        }
    }
}

impl<T> CategoryInterner<T>
where
    T: Clone + Eq + Hash,
{
    /// Returns the existing dense code or inserts the value at the next code.
    pub fn intern(&mut self, value: T) -> u32 {
        if let Some(code) = self.repeated(&value) {
            return code;
        }
        let hash = category_hash(&value);
        if let Some(code) = self.code_with_hash(hash, &value) {
            self.last = Some(code);
            return code;
        }
        self.insert_new(hash, value)
    }

    /// Returns the existing dense code, cloning only when the value is new.
    pub fn intern_ref(&mut self, value: &T) -> u32 {
        if let Some(code) = self.repeated(value) {
            return code;
        }
        let hash = category_hash(value);
        if let Some(code) = self.code_with_hash(hash, value) {
            self.last = Some(code);
            return code;
        }
        self.insert_new(hash, value.clone())
    }

    /// The previous lookup's code when this is the same value again.
    fn repeated(&self, value: &T) -> Option<u32> {
        let code = self.last?;
        (self.values[code as usize] == *value).then_some(code)
    }

    /// Drops every interned value and its lookup index while retaining both
    /// allocations.
    ///
    /// Sketch mode reuses one store as a single-record scratch: it harvests a
    /// row and then resets the categorical columns for the next record. Replacing
    /// the interner with `default()` would free the value vector and the hash
    /// table and re-allocate both on the next record, so the reset clears in
    /// place instead. Dense codes still restart at zero, exactly as a fresh
    /// interner would assign them.
    pub fn clear(&mut self) {
        self.codes_by_hash.clear();
        self.values.clear();
        self.last = None;
    }

    /// Looks up a previously interned value.
    pub fn code<Q>(&self, value: &Q) -> Option<u32>
    where
        T: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        self.code_with_hash(category_hash(value), value)
    }

    /// Returns the interned value for a dense code.
    pub fn value(&self, code: u32) -> Option<&T> {
        self.values.get(code as usize)
    }

    /// Returns values in first-appearance order.
    pub fn values(&self) -> &[T] {
        &self.values
    }

    /// Returns the number of unique values.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Returns true when no value has been interned.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    #[expect(
        clippy::expect_used,
        reason = "invariant: a run cannot intern more than u32::MAX distinct category \
                  values (model and endpoint names) in memory"
    )]
    fn insert_new(&mut self, hash: u64, value: T) -> u32 {
        let code = u32::try_from(self.values.len()).expect("category cardinality exceeds u32");
        self.values.push(value);
        match self.codes_by_hash.get_mut(&hash) {
            Some(slot) => match slot {
                HashCodes::One(existing) => {
                    let existing = *existing;
                    *slot = HashCodes::Collision(vec![existing, code]);
                }
                HashCodes::Collision(codes) => codes.push(code),
            },
            None => {
                self.codes_by_hash.insert(hash, HashCodes::One(code));
            }
        }
        self.last = Some(code);
        code
    }

    fn code_with_hash<Q>(&self, hash: u64, value: &Q) -> Option<u32>
    where
        T: Borrow<Q>,
        Q: Eq + ?Sized,
    {
        let matches = |code: u32| <T as Borrow<Q>>::borrow(&self.values[code as usize]) == value;
        match self.codes_by_hash.get(&hash)? {
            HashCodes::One(code) => matches(*code).then_some(*code),
            HashCodes::Collision(codes) => codes.iter().copied().find(|code| matches(*code)),
        }
    }
}

// The interner serializes as its dense first-appearance `values` alone; the
// `codes_by_hash` index is a rebuildable acceleration structure, not primary
// state. Re-interning the values in order reproduces byte-identical dense codes
// (code = insertion position) and an equal index, so the wire form is lossless
// while carrying no redundant hash table.
impl<T> Serialize for CategoryInterner<T>
where
    T: Eq + Hash + Serialize,
{
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        self.values.serialize(serializer)
    }
}

impl<'de, T> Deserialize<'de> for CategoryInterner<T>
where
    T: Clone + Eq + Hash + Deserialize<'de>,
{
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let values = Vec::<T>::deserialize(deserializer)?;
        let mut interner = Self::default();
        for value in values {
            interner.intern(value);
        }
        Ok(interner)
    }
}

fn category_hash<T: Hash + ?Sized>(value: &T) -> u64 {
    let mut hasher = FxHasher::default();
    value.hash(&mut hasher);
    hasher.finish()
}

/// One tag's streaming aggregate: a t-digest for approximate percentiles plus an
/// exact running count/sum/min/max and a Welford mean/M2 for the standard
/// deviation. Every scalar except the percentiles is exact; the percentiles track
/// the exact linear-interpolation band to well under a percent on broad
/// distributions (see the t-digest convergence test in `aiperf_core::model::report::sketch`).
/// Infinities remain in count/sum/min/max but are absent from the finite-only
/// t-digest, so percentiles then describe the finite subpopulation and std is absent.
///
/// The running sum is summed in record-arrival order rather than the exact path's
/// absolute-row order, so an integer-valued metric's sum is bitwise identical while
/// a float metric's sum may differ by a few ULPs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TagSketch {
    digest: TDigest,
    sum: f64,
    count: u64,
    min: f64,
    max: f64,
    mean: f64,
    m2: f64,
}

impl TagSketch {
    /// Builds report statistics from this bounded-memory sketch instead of the
    /// full value vector. Count, sum, average, min, and max stay exact; the standard
    /// deviation is the streaming Welford estimate; the percentiles are the
    /// t-digest's approximation of the same linear-interpolation band
    /// [`aiperf_core::model::metrics::kernel::linear_distribution`] computes exactly.
    /// Returns `None` for an empty sketch, preserving the exact path.
    pub fn distribution_stats(
        &self,
        tag: impl Into<String>,
        ddof: usize,
    ) -> Option<DistributionStats> {
        let count = self.count();
        if count == 0 {
            return None;
        }
        let count = count as usize;
        let sum = self.sum();
        let avg = sum / count as f64;
        let quantile_points = PERCENTILES
            .iter()
            .map(|percentile| *percentile as f64 / 100.0)
            .collect::<Vec<_>>();
        let mut percentiles = BTreeMap::new();
        for (percentile, value) in PERCENTILES.iter().zip(self.quantiles(&quantile_points)) {
            if let Some(value) = value {
                percentiles.insert(*percentile, MetricValue::from_f64(value, false));
            }
        }
        Some(DistributionStats {
            tag: tag.into(),
            avg: MetricValue::from_f64(avg, false),
            min: MetricValue::from_f64(self.min(), false),
            max: MetricValue::from_f64(self.max(), false),
            std: self.std(ddof),
            sum: MetricValue::from_f64(sum, false),
            count,
            percentiles,
        })
    }

    /// Builds an empty sketch with an explicit t-digest compression.
    fn with_compression(compression: f64) -> Self {
        Self {
            digest: TDigest::with_compression(compression),
            sum: 0.0,
            count: 0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            mean: 0.0,
            m2: 0.0,
        }
    }

    /// Ingests one non-NaN value, updating every exact aggregate and the digest.
    fn add(&mut self, value: f64) {
        if value.is_nan() {
            return;
        }
        self.count += 1;
        let delta = value - self.mean;
        self.mean += delta / self.count as f64;
        let delta2 = value - self.mean;
        self.m2 += delta * delta2;
        self.sum += value;
        if value < self.min {
            self.min = value;
        }
        if value > self.max {
            self.max = value;
        }
        // TDigest admits finite values only. Infinities remain in the exact
        // aggregates above, while percentiles describe the finite subpopulation.
        self.digest.add(value);
    }

    /// Merges another shard's sketch with the parallel (Chan) Welford update.
    /// Counts/extrema stay exact; sums, variance and quantiles can depend on fold order.
    fn merge(&mut self, other: &TagSketch) {
        if other.count == 0 {
            return;
        }
        if self.count == 0 {
            // Adopt the values, not the compression: `SketchColumns::merge`
            // creates missing entries at `self.compression`, so cloning
            // wholesale would make an empty accumulator take the other shard's
            // compression and give the merge two different identities depending
            // on which side is empty.
            let compression = self.digest.compression();
            *self = other.clone();
            self.digest.set_compression(compression);
            return;
        }
        let (count_a, count_b) = (self.count as f64, other.count as f64);
        let total = count_a + count_b;
        let delta = other.mean - self.mean;
        self.mean += delta * count_b / total;
        self.m2 += other.m2 + delta * delta * count_a * count_b / total;
        self.count += other.count;
        self.sum += other.sum;
        if other.min < self.min {
            self.min = other.min;
        }
        if other.max > self.max {
            self.max = other.max;
        }
        self.digest.merge(&other.digest);
    }

    /// Flushes the digest's pending buffer into its committed centroids — the
    /// compact stable form. Value-neutral: the exact scalars are untouched and
    /// quantile queries already evaluate the flushed form on a clone.
    fn compress(&mut self) {
        self.digest.compress();
    }

    /// The number of ingested values.
    pub fn count(&self) -> u64 {
        self.count
    }

    /// The exact record-arrival-order sum of ingested values.
    pub fn sum(&self) -> f64 {
        self.sum
    }

    /// The exact minimum ingested value (`+inf` when empty).
    pub fn min(&self) -> f64 {
        self.min
    }

    /// The exact maximum ingested value (`-inf` when empty).
    pub fn max(&self) -> f64 {
        self.max
    }

    /// The standard deviation with the given delta-degrees-of-freedom, from the
    /// streaming Welford M2 (population std at `ddof == 0`).
    ///
    /// Every production caller in this crate passes `ddof == 0`, matching
    /// Python's `metric_dicts.metric_result_from_array` default for the
    /// record/aggregate metric pipeline this type serves (non-zero `ddof`
    /// is used elsewhere in the product for telemetry/CI-width sample
    /// statistics, which are a separate subsystem and do not go through
    /// `TagSketch`). The parameter stays general rather than hardcoded so a
    /// future sample-statistics caller can reuse this streaming estimator.
    ///
    /// Returns `None` when an infinite sample is present or `m2` cannot be a
    /// truthful squared-deviation sum — see `crate::metrics::welford_std`. A
    /// `0.0` is only ever reported for a genuinely constant finite series or a
    /// demonstrably roundoff-scale negative `m2`, never for an overflowed
    /// accumulator.
    pub fn std(&self, ddof: usize) -> Option<f64> {
        if !self.min.is_finite() || !self.max.is_finite() {
            return None;
        }
        crate::metrics::welford_std(self.m2, self.count as usize, ddof, self.min, self.max)
    }

    /// Estimates several quantiles (each `q` in `[0, 1]`) from the digest.
    /// The digest excludes infinities, so these describe the finite subpopulation.
    pub fn quantiles(&self, quantiles: &[f64]) -> Vec<Option<f64>> {
        self.digest.quantiles(quantiles)
    }
}

/// Per-phase and per-phase-instance bounded-memory streaming sketches.
///
/// Phase separation preserves the warmup/profiling phase
/// mask the exact path applies over rows. Worker-group folds retain exact counts
/// and extrema, with floating reduction-order sensitivity and approximate quantiles.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SketchColumns {
    compression: f64,
    tags: FxHashMap<(Phase, Option<usize>, u16), TagSketch>,
}

// Private reference view, never a Native metric catalog tag.
const AGENTX_EFFECTIVE_LATENCY_SKETCH_KEY: u16 = u16::MAX;
const _: () = assert!(MetricTagId::COUNT < u16::MAX as usize);

type SpecDecodeHistogramPool = BTreeMap<(Phase, Option<usize>), BTreeMap<u64, u128>>;

fn serialize_spec_decode_histograms<S>(
    histograms: &SpecDecodeHistogramPool,
    serializer: S,
) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    let mut narrowed = BTreeMap::new();
    for (key, histogram) in histograms {
        let mut narrowed_histogram = BTreeMap::new();
        for (bucket, count) in histogram {
            let count = u64::try_from(*count).map_err(|_| {
                serde::ser::Error::custom(
                    "speculative-decoding histogram count exceeds the MessagePack u64 wire",
                )
            })?;
            narrowed_histogram.insert(*bucket, count);
        }
        narrowed.insert(*key, narrowed_histogram);
    }
    narrowed.serialize(serializer)
}

fn deserialize_spec_decode_histograms<'de, D>(
    deserializer: D,
) -> Result<SpecDecodeHistogramPool, D::Error>
where
    D: Deserializer<'de>,
{
    let narrowed =
        BTreeMap::<(Phase, Option<usize>), BTreeMap<u64, u64>>::deserialize(deserializer)?;
    Ok(narrowed
        .into_iter()
        .map(|(key, histogram)| {
            (
                key,
                histogram
                    .into_iter()
                    .map(|(bucket, count)| (bucket, u128::from(count)))
                    .collect(),
            )
        })
        .collect())
}

impl SketchColumns {
    /// Builds an empty sketch column set with the given digest compression.
    pub fn new(compression: f64) -> Self {
        Self {
            compression,
            tags: FxHashMap::default(),
        }
    }

    /// Ingests one non-NaN value into the phase aggregate and, when present, the
    /// concrete phase-instance sketch.
    pub fn add(&mut self, phase: Phase, phase_index: Option<usize>, tag: MetricTagId, value: f64) {
        self.add_index(phase, phase_index, tag.index() as u16, value);
    }

    fn add_index(&mut self, phase: Phase, phase_index: Option<usize>, index: u16, value: f64) {
        let compression = self.compression;
        self.tags
            .entry((phase, None, index))
            .or_insert_with(|| TagSketch::with_compression(compression))
            .add(value);
        if let Some(phase_index) = phase_index {
            self.tags
                .entry((phase, Some(phase_index), index))
                .or_insert_with(|| TagSketch::with_compression(compression))
                .add(value);
        }
    }

    /// Returns the sketch for one `(phase, tag)`, if any value was ingested.
    pub fn tag(&self, phase: Phase, tag: MetricTagId) -> Option<&TagSketch> {
        self.tags.get(&(phase, None, tag.index() as u16))
    }

    /// Resolves a tag sketch for an optional phase and phase-instance context.
    pub fn resolve(
        &self,
        phase: Option<Phase>,
        phase_index: Option<usize>,
        tag: MetricTagId,
    ) -> Option<TagSketch> {
        self.resolve_index(phase, phase_index, tag.index() as u16)
    }

    pub(crate) fn resolve_agentx_effective_latency(
        &self,
        phase: Option<Phase>,
        phase_index: Option<usize>,
    ) -> Option<TagSketch> {
        self.resolve_index(phase, phase_index, AGENTX_EFFECTIVE_LATENCY_SKETCH_KEY)
    }

    fn resolve_index(
        &self,
        phase: Option<Phase>,
        phase_index: Option<usize>,
        index: u16,
    ) -> Option<TagSketch> {
        if let Some(phase) = phase {
            return self.tags.get(&(phase, phase_index, index)).cloned();
        }
        // Fold in key order, not hash order. `tags` is an `FxHashMap`, so
        // iterating it folds the phases in an order that varies with the hash
        // seed and insertion history; the digest merge and the Welford update
        // are both order-sensitive in the last bits, so the same run reported
        // different percentiles from one process to the next. Reached from
        // `summarize()` whenever the export context spans all phases.
        let mut keys: Vec<_> = self
            .tags
            .keys()
            .filter(|(_, entry_phase_index, tag_index)| {
                *tag_index == index
                    && match phase_index {
                        Some(expected) => *entry_phase_index == Some(expected),
                        None => entry_phase_index.is_none(),
                    }
            })
            .copied()
            .collect();
        keys.sort_unstable();

        let mut merged: Option<TagSketch> = None;
        for key in keys {
            let sketch = &self.tags[&key];
            match &mut merged {
                Some(accumulated) => accumulated.merge(sketch),
                None => merged = Some(sketch.clone()),
            }
        }
        merged
    }

    /// Merges another shard's sketch columns into this one.
    pub fn merge(&mut self, other: &SketchColumns) {
        for (key, sketch) in &other.tags {
            let compression = self.compression;
            self.tags
                .entry(*key)
                .or_insert_with(|| TagSketch::with_compression(compression))
                .merge(sketch);
        }
    }

    /// Flushes every tag sketch's pending buffer into its committed centroids —
    /// the compact stable form the terminal ship carries: the wire drops the pending tail while reported values are
    /// unchanged, because quantile queries already evaluate the flushed form on
    /// a clone and the exact count/sum/min/max/std scalars are untouched.
    /// Serialization itself never flushes; mid-run snapshots keep
    /// their exact pending state through the accumulator path.
    pub fn compress(&mut self) {
        for sketch in self.tags.values_mut() {
            sketch.compress();
        }
    }
}

/// Absolute-request-index-aligned metric and metadata columns.
///
/// A worker's store is directly serializable and mergeable as a
/// `ColumnStorePartition`. Serde bounds are conditional on the list backend `B`, so the trait
/// [`ListMetricBackend`] stays serde-free and only stores whose `B` is
/// serializable gain the wire form. Use a binary serde format — the NaN-sparse
/// numeric columns are not JSON-representable.
///
/// `ColumnStorePartition`: crate::metrics::distributed::shard::ColumnStorePartition
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColumnStore<B: ListMetricBackend = RaggedSeries> {
    occupied: Vec<bool>,
    occupied_count: usize,
    start_ns: Vec<f64>,
    end_ns: Vec<f64>,
    generation_start_ns: Vec<f64>,
    observed_output_sequence_length: Vec<f64>,
    session_nums: Vec<u64>,
    turn_indices: Vec<u32>,
    phase_codes: Vec<u32>,
    correlation_codes: Vec<u32>,
    dimension_codes: Vec<u32>,
    worker_codes: Vec<Option<u32>>,
    conversation_codes: Vec<Option<u32>>,
    errored: Vec<bool>,
    canceled: Vec<bool>,
    // Record-level content presence (first token or last content), written at
    // ingest before any outcome gating — RequestCount cannot carry it
    // (suppressed for every cancellation) and the collapsed outcome loses it
    // behind `Canceled`.
    content_present: Vec<bool>,
    phases: CategoryInterner<Phase>,
    correlations: CategoryInterner<String>,
    dimensions: CategoryInterner<ModelEndpoint>,
    workers: CategoryInterner<String>,
    conversations: CategoryInterner<String>,
    // Dense columns use `MetricTagId::index()` because the tag set is a small fixed
    // enum; the `*_present` lists keep iteration limited to populated tags.
    numeric: Vec<Option<NumericColumn>>,
    numeric_present: Vec<MetricTagId>,
    ragged: Vec<Option<B>>,
    ragged_present: Vec<MetricTagId>,
    // Capabilities fixed for the whole run: streaming mode and the input/output
    // modalities. Set once by the accumulator at construction. Not serialized --
    // each process sets it from the same resolved config, and shipping it would
    // make an otherwise-identical partition compare unequal on merge. A plain
    // `serde(skip)` would decode as the EMPTY bitset and gate every
    // capability-bearing metric off, so decode defaults to `all()`: an
    // undescribed run is unconstrained, and a decoded partition has already had
    // its records written and gated in the producing process.
    #[serde(skip, default = "Capabilities::all")]
    run_capabilities: Capabilities,
    // Bounded-memory sketch retention. `Some` only under
    // [`MetricsStorageMode::Sketch`]; the accumulator then uses the row columns as
    // a transient single-record scratch, harvesting each finished record into this
    // sketch and clearing the rows so memory stays O(1) in the record count.
    #[serde(default)]
    sketch: Option<SketchColumns>,
    // Monotonic count of every record ever ingested, unaffected by [`Self::clear_rows`]
    // (which resets `occupied_count` after each sketch harvest) and summed on
    // [`Self::append_store`]. It is the true record total on the sketch path, where the
    // store retains no rows; on exact/exact-fold stores it equals `occupied_count`. It
    // travels with the serialized store so a distributed controller's merged sketch store
    // reports the real record count, not 0. `#[serde(default)]` keeps wire compatibility.
    #[serde(default)]
    ingested_total: u64,
    // New positional MessagePack fields must remain after every earlier field.
    #[serde(default)]
    phase_indices: Vec<Option<usize>>,
    #[serde(
        default,
        serialize_with = "serialize_spec_decode_histograms",
        deserialize_with = "deserialize_spec_decode_histograms"
    )]
    spec_decode_histograms: SpecDecodeHistogramPool,
    #[serde(default)]
    spec_decode_acceptance: Vec<Option<Box<ObservedSpecDecodeAcceptance>>>,
    // Network RTT (ns) of the worker group that issued each row, index-aligned
    // with `start_ns`; NaN means the row carries no RTT. Stored per row because
    // the distributed merges interleave worker groups' rows, so a row range
    // cannot identify its group. May be shorter than `row_count()` after
    // decoding a store written before this field; missing tail rows read as NaN.
    #[serde(default)]
    network_rtt_ns: Vec<f64>,
    // Skip-path context-overflow records (`RecordIngest::context_overflow_skip`)
    // keyed by `(phase, phase_index)` in first-seen order. Not a row: it survives
    // `clear_rows`, sums on `append_store`, and travels with the serialized store.
    // Appended last because the MessagePack encoding is positional.
    #[serde(default)]
    skipped_context_overflow: Vec<(Phase, Option<usize>, u64)>,
    // Per-`(phase, phase_index)` `(min start_ns, max end_ns)` over every ingested
    // record, errored and cancelled included, in first-seen order. It dates a run
    // whose records all failed, where no success-only timestamp metric exists.
    // Like `skipped_context_overflow`: not a row, survives `clear_rows`, widens on
    // `append_store`, and is appended last for the positional MessagePack form.
    #[serde(default)]
    record_spans: Vec<(Phase, Option<usize>, i64, i64)>,
    // Success-only span survives sketch row clearing and store partition merges.
    // Appended after record_spans for the positional MessagePack wire.
    #[serde(default)]
    successful_record_spans: Vec<(Phase, Option<usize>, i64, i64)>,
    // Metric-record response boundary, separate from the transport terminal.
    // Mandatory same-version dimension: never default an unknown response end.
    response_end_ns: Vec<f64>,
    // Reference distribution only; appended for same-version positional partitions.
    agentx_effective_latency: NumericColumn,
    // Plan-fidelity tally over agent-fact records. Not a row: survives
    // `clear_rows`, sums on every merge, appended last for the positional wire.
    #[serde(default)]
    plan_fidelity: aiperf_core::model::metrics::ingest::PlanFidelityTally,
    // Loop-scenario measured slices: per-`(phase, phase_index, lane)`
    // `(min start_ns, max end_ns)` over the slice requests of each lane
    // (`RecordIngest::slice_lane`), in first-seen order. Not a row: survives
    // `clear_rows`, widens on every merge, appended last for the positional wire.
    #[serde(default)]
    slice_spans: Vec<(Phase, Option<usize>, u32, i64, i64)>,
    // Position of each `(phase, phase_index, lane)` in `slice_spans`, so a
    // slice request widens its lane without scanning every lane. Derived, not
    // wire state: rebuilt from `slice_spans` when the two disagree in length
    // (after a decode).
    #[serde(skip)]
    slice_span_index: FxHashMap<(Phase, Option<usize>, u32), usize>,
}

impl<B: ListMetricBackend> Default for ColumnStore<B> {
    fn default() -> Self {
        Self {
            occupied: Vec::new(),
            occupied_count: 0,
            start_ns: Vec::new(),
            end_ns: Vec::new(),
            generation_start_ns: Vec::new(),
            observed_output_sequence_length: Vec::new(),
            session_nums: Vec::new(),
            turn_indices: Vec::new(),
            phase_codes: Vec::new(),
            correlation_codes: Vec::new(),
            dimension_codes: Vec::new(),
            worker_codes: Vec::new(),
            conversation_codes: Vec::new(),
            errored: Vec::new(),
            canceled: Vec::new(),
            content_present: Vec::new(),
            phases: CategoryInterner::default(),
            correlations: CategoryInterner::default(),
            dimensions: CategoryInterner::default(),
            workers: CategoryInterner::default(),
            conversations: CategoryInterner::default(),
            numeric: (0..MetricTagId::COUNT).map(|_| None).collect(),
            numeric_present: Vec::new(),
            ragged: (0..MetricTagId::COUNT).map(|_| None).collect(),
            ragged_present: Vec::new(),
            run_capabilities: Capabilities::all(),
            sketch: None,
            ingested_total: 0,
            phase_indices: Vec::new(),
            spec_decode_histograms: BTreeMap::new(),
            spec_decode_acceptance: Vec::new(),
            network_rtt_ns: Vec::new(),
            skipped_context_overflow: Vec::new(),
            record_spans: Vec::new(),
            successful_record_spans: Vec::new(),
            response_end_ns: Vec::new(),
            agentx_effective_latency: NumericColumn::new(),
            plan_fidelity: aiperf_core::model::metrics::ingest::PlanFidelityTally::default(),
            slice_spans: Vec::new(),
            slice_span_index: FxHashMap::default(),
        }
    }
}

impl<B: ListMetricBackend> ColumnStore<B> {
    /// Translates absolute timestamp columns and spans; duration columns stay unchanged.
    /// Returns `None` on integer overflow without changing the store.
    pub fn shift_timeline(&mut self, delta_ns: i64) -> Option<()> {
        if delta_ns == 0 {
            return Some(());
        }
        for (_, _, start, end) in self
            .record_spans
            .iter()
            .chain(&self.successful_record_spans)
        {
            start.checked_add(delta_ns)?;
            end.checked_add(delta_ns)?;
        }
        for (_, _, _, start, end) in &self.slice_spans {
            start.checked_add(delta_ns)?;
            end.checked_add(delta_ns)?;
        }
        for column in [
            &mut self.start_ns,
            &mut self.end_ns,
            &mut self.response_end_ns,
            &mut self.generation_start_ns,
        ] {
            for value in column {
                *value += delta_ns as f64;
            }
        }
        for tag in [
            MetricTagId::MinRequestTimestamp,
            MetricTagId::MaxResponseTimestamp,
        ] {
            if let Some(column) = &mut self.numeric[tag.index()] {
                for value in &mut column.values {
                    *value += delta_ns as f64;
                }
            }
            if let Some(sketches) = &mut self.sketch {
                for ((_, _, index), sketch) in &mut sketches.tags {
                    if *index == tag.index() as u16 && sketch.count != 0 {
                        let offset = delta_ns as f64;
                        sketch.digest.translate(offset);
                        sketch.sum += offset * sketch.count as f64;
                        sketch.mean += offset;
                        sketch.min += offset;
                        sketch.max += offset;
                    }
                }
            }
        }
        for (_, _, start, end) in self
            .record_spans
            .iter_mut()
            .chain(&mut self.successful_record_spans)
        {
            *start += delta_ns;
            *end += delta_ns;
        }
        for (_, _, _, start, end) in &mut self.slice_spans {
            *start += delta_ns;
            *end += delta_ns;
        }
        Some(())
    }

    /// Builds an empty column store honoring the requested retention mode.
    ///
    /// Under [`MetricsStorageMode::Sketch`] the store allocates the per-tag sketch
    /// columns; the row columns then serve only as a one-record scratch that the
    /// accumulator harvests and clears.
    pub fn with_storage_mode(mode: MetricsStorageMode) -> Self {
        let mut store = Self::default();
        if let MetricsStorageMode::Sketch { compression } = mode {
            store.sketch = Some(SketchColumns::new(compression));
        }
        store
    }

    /// Returns the bounded-memory sketch columns when the store is in sketch mode.
    pub fn sketch(&self) -> Option<&SketchColumns> {
        self.sketch.as_ref()
    }

    /// Flushes every sketch digest's pending buffer into its committed
    /// centroids, leaving the compact stable form the terminal ship carries.
    /// Value-neutral — quantile queries already
    /// evaluate the flushed form on a clone, and the exact scalars are
    /// untouched. A no-op when the store is not in sketch mode.
    pub fn compress_sketches(&mut self) {
        if let Some(sketches) = &mut self.sketch {
            sketches.compress();
        }
    }

    /// Harvests one populated row's non-NaN metric values into the sketch columns,
    /// keyed by `phase`, so the row storage can then be cleared. A no-op when the
    /// store is not in sketch mode.
    pub fn harvest_row_to_sketch(&mut self, row: usize, phase: Phase, phase_index: Option<usize>) {
        let Some(mut sketch) = self.sketch.take() else {
            return;
        };
        for &tag in &self.numeric_present {
            if let Some(column) = &self.numeric[tag.index()]
                && let Some(value) = column.get(row)
            {
                sketch.add(phase, phase_index, tag, value);
            }
        }
        if let Some(value) = self.agentx_effective_latency.get(row) {
            sketch.add_index(
                phase,
                phase_index,
                AGENTX_EFFECTIVE_LATENCY_SKETCH_KEY,
                value,
            );
        }
        if !self.ragged_present.is_empty() {
            // One scratch row exists at a time here, so ask each backend for that
            // row's slice directly. Building a run-width mask and a temporary
            // selection per tag would allocate on every record of the pass.
            let mut mask = None;
            for &tag in &self.ragged_present {
                let Some(backend) = &self.ragged[tag.index()] else {
                    continue;
                };
                if let Some(values) = backend.record_values(row) {
                    for value in values {
                        sketch.add(phase, phase_index, tag, *value);
                    }
                    continue;
                }
                let rows = self.row_count();
                let mask = mask.get_or_insert_with(|| {
                    let mut mask = vec![false; rows];
                    if let Some(slot) = mask.get_mut(row) {
                        *slot = true;
                    }
                    mask
                });
                for value in backend.values_for_mask(mask) {
                    sketch.add(phase, phase_index, tag, value);
                }
            }
        }
        self.sketch = Some(sketch);
    }

    /// Clears every row-addressed column and categorical interner while retaining
    /// the sketch columns and allocated capacity. Used between records in sketch
    /// mode so the transient row scratch never grows.
    pub fn clear_rows(&mut self) {
        self.occupied.clear();
        self.occupied_count = 0;
        self.start_ns.clear();
        self.end_ns.clear();
        self.response_end_ns.clear();
        self.agentx_effective_latency.values.clear();
        self.generation_start_ns.clear();
        self.observed_output_sequence_length.clear();
        self.session_nums.clear();
        self.turn_indices.clear();
        self.phase_codes.clear();
        self.phase_indices.clear();
        self.spec_decode_acceptance.clear();
        self.network_rtt_ns.clear();
        self.correlation_codes.clear();
        self.dimension_codes.clear();
        self.worker_codes.clear();
        self.conversation_codes.clear();
        self.errored.clear();
        self.canceled.clear();
        self.content_present.clear();
        // Reset in place rather than replacing with `default()`: sketch mode
        // performs this reset once per record, and re-allocating every interner
        // and list backend on each record is the whole per-record allocation
        // cost of the sketch pass.
        self.phases.clear();
        self.correlations.clear();
        self.dimensions.clear();
        self.workers.clear();
        self.conversations.clear();
        for column in self.numeric.iter_mut().flatten() {
            column.clear();
        }
        for backend in self.ragged.iter_mut().flatten() {
            backend.clear();
        }
    }

    /// Prepares every index-aligned column for an absolute request-slot span.
    ///
    /// Subsequent inserts still decide which slots are occupied; this only
    /// removes per-record vector growth from known-size ingestion paths. A no-op
    /// in sketch mode, where the store never retains more than one record.
    pub fn prepare_request_slots(&mut self, rows: usize) {
        if self.sketch.is_some() {
            return;
        }
        self.ensure_row_count(rows);
        for backend in self.ragged.iter_mut().flatten() {
            backend.prepare_rows(rows);
        }
    }

    /// Appends one raw record for producers without an authored absolute index.
    pub fn push_record(&mut self, record: &RecordIngest) -> usize {
        let row = self.row_count();
        self.insert_record_at_with_run_capabilities(row, record, self.run_capabilities);
        row
    }

    /// Inserts one raw record into its absolute zero-based request slot.
    ///
    /// # Panics
    ///
    /// Panics when the slot was already populated.
    pub fn insert_record_at(&mut self, row: usize, record: &RecordIngest) {
        self.insert_record_at_with_run_capabilities(row, record, self.run_capabilities);
    }

    /// [`Self::insert_record_at`] under explicit run-level capabilities for
    /// this row's insert. Record-level capability bits still derive from the
    /// record itself via [`Capabilities::of_record`]; only the run-level
    /// component is caller-supplied, and the store's configured capabilities
    /// are unchanged (the override is an argument, never stored).
    /// Crate-internal: the accumulator is the only caller.
    pub(crate) fn insert_record_at_with_run_capabilities(
        &mut self,
        row: usize,
        record: &RecordIngest,
        run_capabilities: Capabilities,
    ) {
        self.ensure_row_count(row.saturating_add(1));
        assert!(
            !self.occupied[row],
            "request slot {row} was already populated"
        );
        self.occupied_count += 1;
        // Monotonic total surviving `clear_rows` (sketch mode's per-record fold-and-clear).
        // Every ingest path (`push_record_*`, `insert_record_at*`) funnels through here.
        self.ingested_total += 1;
        self.plan_fidelity.observe(record);
        let caps = Capabilities::of_record(run_capabilities, record);
        self.populate_dimensions(row, record);
        self.populate_raw_metrics(row, caps, record);
        for (tag, value) in &record.metric_overrides {
            // These are classification inputs, not endpoint-supplied metrics.
            // Replacing one would let a row carry contradictory success/error
            // counts or change its outcome after the raw metrics were gated.
            if matches!(
                *tag,
                MetricTagId::RequestCount
                    | MetricTagId::ErrorRequestCount
                    | MetricTagId::RequestedOutputSequenceLength
            ) {
                continue;
            }
            self.set_metric_value(row, caps, *tag, *value);
        }
    }

    /// Appends every row and allocated metric column from another worker store.
    ///
    /// Categorical codes are re-interned in append order, numeric absence remains
    /// index-aligned, and list-valued record indices are shifted exactly once.
    pub fn append_store(&mut self, other: &Self) {
        self.merge_run_state(other);
        self.append_rows(other);
    }

    fn merge_run_state(&mut self, other: &Self) {
        // Carry the true record total across the merge (it is the only surviving count
        // on the sketch path, where both stores retain no rows).
        self.ingested_total = self.ingested_total.saturating_add(other.ingested_total);
        self.plan_fidelity.merge(&other.plan_fidelity);
        for &(phase, phase_index, count) in &other.skipped_context_overflow {
            self.add_skipped_context_overflow(phase, phase_index, count);
        }
        for &(phase, phase_index, start_ns, end_ns) in &other.record_spans {
            self.widen_record_span(phase, phase_index, start_ns, end_ns);
        }
        for &(phase, phase_index, start_ns, end_ns) in &other.successful_record_spans {
            self.widen_successful_record_span(phase, phase_index, start_ns, end_ns);
        }
        for &(phase, phase_index, lane, start_ns, end_ns) in &other.slice_spans {
            self.slice_span(phase, phase_index, lane, start_ns, end_ns);
        }
        // Sketch partitions fold approximately; a sketch-mode store retains no
        // rows, so this is the whole merge on that path.
        if let (Some(sketch), Some(other_sketch)) = (self.sketch.as_mut(), other.sketch.as_ref()) {
            sketch.merge(other_sketch);
        }
        for (key, histogram) in &other.spec_decode_histograms {
            let pooled = self.spec_decode_histograms.entry(*key).or_default();
            for (bucket, count) in histogram {
                *pooled.entry(*bucket).or_default() += *count;
            }
        }
    }

    fn append_rows(&mut self, other: &Self) {
        let row_offset = self.row_count();
        let other_rows = other.row_count();
        if other_rows == 0 {
            return;
        }
        // A cancelled exact-fold request has an assigned dispatch slot but no
        // terminal record, so its worker store is sparse. Preserve those holes: all
        // consumers gate row reads through `occupied`, and retaining the slot order
        // keeps the completed records in dispatch order for the next merge.
        self.occupied_count += other.occupied_count;
        self.phase_indices.resize(row_offset, None);
        self.spec_decode_acceptance.resize(row_offset, None);
        self.network_rtt_ns.resize(row_offset, f64::NAN);

        // Remap each categorical column's dense codes once per unique value.
        // `values()` is in dense first-appearance order, which matches the
        // row-walk first-appearance order, so interning it up front yields the
        // same self codes as per-row interning would — but at one clone/lookup
        // per unique value instead of per row (~1M clones for low-cardinality
        // columns over 1M rows).
        let phase_remap: Vec<u32> = other
            .phases
            .values()
            .iter()
            .map(|phase| self.phases.intern_ref(phase))
            .collect();
        let correlation_remap: Vec<u32> = other
            .correlations
            .values()
            .iter()
            .map(|correlation| self.correlations.intern_ref(correlation))
            .collect();
        let dimension_remap: Vec<u32> = other
            .dimensions
            .values()
            .iter()
            .map(|dimensions| self.dimensions.intern_ref(dimensions))
            .collect();
        let worker_remap: Vec<u32> = other
            .workers
            .values()
            .iter()
            .map(|worker| self.workers.intern_ref(worker))
            .collect();
        let conversation_remap: Vec<u32> = other
            .conversations
            .values()
            .iter()
            .map(|conversation| self.conversations.intern_ref(conversation))
            .collect();

        for row in 0..other_rows {
            self.occupied.push(other.occupied[row]);
            self.start_ns.push(other.start_ns[row]);
            self.end_ns.push(other.end_ns[row]);
            self.response_end_ns.push(other.response_end_ns[row]);
            self.agentx_effective_latency
                .push_f64(other.agentx_effective_latency.values[row]);
            self.generation_start_ns
                .push(other.generation_start_ns[row]);
            self.observed_output_sequence_length
                .push(other.observed_output_sequence_length[row]);
            self.session_nums.push(other.session_nums[row]);
            self.turn_indices.push(other.turn_indices[row]);
            self.phase_indices
                .push(other.phase_indices.get(row).copied().flatten());
            self.spec_decode_acceptance
                .push(other.spec_decode_acceptance.get(row).cloned().flatten());
            self.network_rtt_ns
                .push(other.network_rtt_ns.get(row).copied().unwrap_or(f64::NAN));
            self.errored.push(other.errored[row]);
            self.canceled.push(other.canceled[row]);
            self.content_present.push(other.content_present[row]);

            if other.occupied[row] {
                self.phase_codes
                    .push(phase_remap[other.phase_codes[row] as usize]);
                self.correlation_codes
                    .push(correlation_remap[other.correlation_codes[row] as usize]);
                self.dimension_codes
                    .push(dimension_remap[other.dimension_codes[row] as usize]);
                self.worker_codes
                    .push(other.worker_codes[row].map(|code| worker_remap[code as usize]));
                self.conversation_codes.push(
                    other.conversation_codes[row].map(|code| conversation_remap[code as usize]),
                );
            } else {
                self.phase_codes.push(0);
                self.correlation_codes.push(0);
                self.dimension_codes.push(0);
                self.worker_codes.push(None);
                self.conversation_codes.push(None);
            }
        }

        for column in self.numeric.iter_mut().flatten() {
            for _ in 0..other_rows {
                column.push_absent();
            }
        }
        for &tag in &other.numeric_present {
            let Some(other_column) = &other.numeric[tag.index()] else {
                continue;
            };
            let column = self.numeric_column_or_insert(tag, row_offset + other_rows);
            for (row, value) in other_column.values().iter().copied().enumerate() {
                if !value.is_nan() {
                    column.set_f64(row_offset + row, value);
                }
            }
        }
        for &tag in &other.ragged_present {
            let Some(other_backend) = &other.ragged[tag.index()] else {
                continue;
            };
            self.ragged_backend_or_insert(tag).append_shifted(
                other_backend,
                row_offset,
                other_rows,
            );
        }
    }

    /// Returns the numeric column for `tag`, allocating an absent-filled column
    /// (and recording the tag as present) on first use.
    fn numeric_column_or_insert(&mut self, tag: MetricTagId, rows: usize) -> &mut NumericColumn {
        let index = tag.index();
        let slot = &mut self.numeric[index];
        if slot.is_none() {
            self.numeric_present.push(tag);
        }
        slot.get_or_insert_with(|| NumericColumn::with_absent_rows(rows))
    }

    /// Returns the ragged backend for `tag`, allocating a default (and recording
    /// the tag as present) on first use.
    fn ragged_backend_or_insert(&mut self, tag: MetricTagId) -> &mut B {
        let index = tag.index();
        let slot = &mut self.ragged[index];
        if slot.is_none() {
            self.ragged_present.push(tag);
        }
        slot.get_or_insert_with(B::default)
    }

    /// Like [`Self::ragged_backend_or_insert`] but sizes a freshly created
    /// backend to the current row span — the live-ingest set path, where a new
    /// column must already cover the rows inserted before it first appeared.
    fn ragged_backend_prepared(&mut self, tag: MetricTagId, rows: usize) -> &mut B {
        let index = tag.index();
        let slot = &mut self.ragged[index];
        if slot.is_none() {
            self.ragged_present.push(tag);
        }
        slot.get_or_insert_with(|| {
            let mut backend = B::default();
            backend.prepare_rows(rows);
            backend
        })
    }

    /// Returns the absolute slot span, including any not-yet-populated holes.
    pub fn row_count(&self) -> usize {
        self.start_ns.len()
    }

    /// Returns the number of populated request slots.
    pub fn record_count(&self) -> usize {
        self.occupied_count
    }

    /// Returns the monotonic total of every record ever ingested. Unlike
    /// [`Self::record_count`] this survives [`Self::clear_rows`] (sketch mode's
    /// per-record fold-and-clear) and is summed across [`Self::append_store`], so it is
    /// the true record total even when the store retains no rows. Equals
    /// [`Self::record_count`] for exact/exact-fold stores.
    pub fn ingested_count(&self) -> u64 {
        self.ingested_total
    }

    /// Plan-fidelity tally over every ingested record carrying agent facts,
    /// summed across merges.
    pub fn plan_fidelity(&self) -> aiperf_core::model::metrics::ingest::PlanFidelityTally {
        self.plan_fidelity
    }

    /// Successful/unsuccessful benchmark return totals across both phases, from
    /// the same two metric populations in either storage mode.
    /// Prewarm and context-overflow skips never enter the store. Sketch counts
    /// survive row clearing without converting integer tallies through floating sums.
    ///
    /// Both modes count the `RequestCount` and `ErrorRequestCount` populations,
    /// not the classified outcome. A fired planned abort is `Failed` but carries
    /// no `UNSUCCESSFUL` capability, so it writes neither metric and is excluded
    /// from the error count in both modes
    /// (the `aiperf_core` metrics capabilities, `Capabilities::of_record`).
    /// Classifying the stored outcome instead would count it as an error here and
    /// not under sketch storage, making the terminal `errored`/`issued` counters
    /// depend on `--sketch-metrics`.
    pub fn benchmark_outcome_counts(&self) -> (u64, u64) {
        if let Some(sketch) = self.sketch() {
            let count = |tag| {
                [Phase::Warmup, Phase::Profiling]
                    .into_iter()
                    .fold(0_u64, |total, phase| {
                        total.saturating_add(sketch.tag(phase, tag).map_or(0, TagSketch::count))
                    })
            };
            return (
                count(MetricTagId::RequestCount),
                count(MetricTagId::ErrorRequestCount),
            );
        }
        let count = |tag| {
            self.occupied
                .iter()
                .enumerate()
                .filter(|(row, occupied)| **occupied && self.metric_f64(*row, tag).is_some())
                .count() as u64
        };
        (
            count(MetricTagId::RequestCount),
            count(MetricTagId::ErrorRequestCount),
        )
    }

    /// Counts one skip-path record (see [`RecordIngest::context_overflow_skip`]).
    pub fn record_skipped_context_overflow(&mut self, phase: Phase, phase_index: Option<usize>) {
        self.add_skipped_context_overflow(phase, phase_index, 1);
    }

    fn add_skipped_context_overflow(&mut self, phase: Phase, phase_index: Option<usize>, n: u64) {
        match self
            .skipped_context_overflow
            .iter_mut()
            .find(|(p, index, _)| *p == phase && *index == phase_index)
        {
            Some((_, _, count)) => *count = count.saturating_add(n),
            None => self.skipped_context_overflow.push((phase, phase_index, n)),
        }
    }

    /// Skip-path context-overflow records selected by a phase context. A
    /// wall-clock-bounded context selects none: the side channel carries
    /// per-phase totals, not timestamps.
    pub fn skipped_context_overflow_count(&self, context: &ExportContext) -> u64 {
        if context.start_ns.is_some() || context.end_ns.is_some() {
            return 0;
        }
        self.skipped_context_overflow
            .iter()
            .filter(|(phase, phase_index, _)| {
                context.phase.is_none_or(|selected| selected == *phase)
                    && context
                        .phase_index
                        .is_none_or(|selected| Some(selected) == *phase_index)
            })
            .fold(0u64, |total, (_, _, count)| total.saturating_add(*count))
    }

    /// Widens the `(phase, phase_index)` span with one ingested record.
    pub fn record_span(
        &mut self,
        phase: Phase,
        phase_index: Option<usize>,
        start_ns: i64,
        end_ns: i64,
    ) {
        self.widen_record_span(phase, phase_index, start_ns, end_ns.max(start_ns));
    }

    fn widen_record_span(
        &mut self,
        phase: Phase,
        phase_index: Option<usize>,
        start_ns: i64,
        end_ns: i64,
    ) {
        Self::widen_span(&mut self.record_spans, phase, phase_index, start_ns, end_ns);
    }

    /// Widens the successful-request span, independent of unsuccessful records.
    pub fn successful_record_span(
        &mut self,
        phase: Phase,
        phase_index: Option<usize>,
        start_ns: i64,
        end_ns: i64,
    ) {
        self.widen_successful_record_span(phase, phase_index, start_ns, end_ns.max(start_ns));
    }

    fn widen_successful_record_span(
        &mut self,
        phase: Phase,
        phase_index: Option<usize>,
        start_ns: i64,
        end_ns: i64,
    ) {
        Self::widen_span(
            &mut self.successful_record_spans,
            phase,
            phase_index,
            start_ns,
            end_ns,
        );
    }

    fn widen_span(
        spans: &mut Vec<(Phase, Option<usize>, i64, i64)>,
        phase: Phase,
        phase_index: Option<usize>,
        start_ns: i64,
        end_ns: i64,
    ) {
        match spans
            .iter_mut()
            .find(|(p, index, _, _)| *p == phase && *index == phase_index)
        {
            Some((_, _, start, end)) => {
                *start = (*start).min(start_ns);
                *end = (*end).max(end_ns);
            }
            None => spans.push((phase, phase_index, start_ns, end_ns)),
        }
    }

    /// Widens one loop lane's measured-slice span with a slice request.
    pub fn slice_span(
        &mut self,
        phase: Phase,
        phase_index: Option<usize>,
        lane: u32,
        start_ns: i64,
        end_ns: i64,
    ) {
        let end_ns = end_ns.max(start_ns);
        if self.slice_span_index.len() != self.slice_spans.len() {
            // The first occurrence of a lane is the one that widens, as a
            // first-match scan would pick.
            let mut index = FxHashMap::default();
            for (position, &(p, i, l, _, _)) in self.slice_spans.iter().enumerate() {
                index.entry((p, i, l)).or_insert(position);
            }
            self.slice_span_index = index;
        }
        match self.slice_span_index.entry((phase, phase_index, lane)) {
            std::collections::hash_map::Entry::Occupied(entry) => {
                let (_, _, _, start, end) = &mut self.slice_spans[*entry.get()];
                *start = (*start).min(start_ns);
                *end = (*end).max(end_ns);
            }
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert(self.slice_spans.len());
                self.slice_spans
                    .push((phase, phase_index, lane, start_ns, end_ns));
            }
        }
    }

    /// Mean length, in nanoseconds, of the loop lanes' measured slices the
    /// phase context selects (oracle `MetricsAccumulator._slice_spans_ns`).
    ///
    /// Slices overlap without lining up, so aggregate rates divide by one
    /// slice's mean length instead of the phase's wall span. `None` when no
    /// slice request was ingested, and for a wall-clock-bounded context (the
    /// spans are per-phase totals, like [`Self::record_span_ns`]).
    pub fn mean_slice_span_ns(&self, context: &ExportContext) -> Option<i64> {
        if context.selects_rows_by_time() {
            return None;
        }
        let (count, total) = self
            .slice_spans
            .iter()
            .filter(|(phase, phase_index, _, _, _)| {
                context.phase.is_none_or(|selected| selected == *phase)
                    && context
                        .phase_index
                        .is_none_or(|selected| Some(selected) == *phase_index)
            })
            .fold((0i128, 0i128), |(count, total), (_, _, _, start, end)| {
                (count + 1, total + i128::from(end - start))
            });
        (count > 0).then(|| i64::try_from(total / count).unwrap_or(i64::MAX))
    }

    /// `(min start_ns, max end_ns)` over every ingested record the phase context
    /// selects, errored and cancelled included. `None` for a wall-clock-bounded
    /// context (the span is a per-phase total) or when no record was ingested.
    pub fn record_span_ns(&self, context: &ExportContext) -> Option<(i64, i64)> {
        Self::span_ns(&self.record_spans, context)
    }

    /// Success-only integer timestamp span for a phase, retained even when
    /// sketch mode has cleared every row. Absent when no request succeeded.
    pub fn successful_record_span_ns(&self, context: &ExportContext) -> Option<(i64, i64)> {
        Self::span_ns(&self.successful_record_spans, context)
    }

    fn span_ns(
        spans: &[(Phase, Option<usize>, i64, i64)],
        context: &ExportContext,
    ) -> Option<(i64, i64)> {
        if context.selects_rows_by_time() {
            return None;
        }
        spans
            .iter()
            .filter(|(phase, phase_index, _, _)| {
                context.phase.is_none_or(|selected| selected == *phase)
                    && context
                        .phase_index
                        .is_none_or(|selected| Some(selected) == *phase_index)
            })
            .map(|&(_, _, start, end)| (start, end))
            .reduce(|(a_start, a_end), (b_start, b_end)| (a_start.min(b_start), a_end.max(b_end)))
    }

    /// Returns true when no request slot has been populated.
    pub fn is_empty(&self) -> bool {
        self.occupied_count == 0
    }

    /// Returns request start timestamps as f64 nanoseconds.
    pub fn start_ns(&self) -> &[f64] {
        &self.start_ns
    }

    /// Returns request end timestamps as f64 nanoseconds.
    pub fn end_ns(&self) -> &[f64] {
        &self.end_ns
    }

    /// Returns the last retained response boundary, falling back to last
    /// content and then the transport terminal when no raw response is known.
    pub(crate) fn response_end_ns(&self) -> &[f64] {
        &self.response_end_ns
    }

    pub(crate) fn agentx_effective_latency_column(&self) -> &NumericColumn {
        &self.agentx_effective_latency
    }

    /// Returns first-token timestamps, with NaN for absent values.
    pub fn generation_start_ns(&self) -> &[f64] {
        &self.generation_start_ns
    }

    /// Returns the network RTT (ns) stamped on `row`, or `None` when the row is
    /// out of range or carries no RTT.
    ///
    /// Every writer validates, but a store decoded off the distributed wire is
    /// untrusted, so a non-finite or non-positive stamp reads as absent and
    /// the row is excluded from adjustment rather than distorting it.
    #[inline]
    pub fn network_rtt_ns(&self, row: usize) -> Option<f64> {
        self.network_rtt_ns
            .get(row)
            .copied()
            .filter(|value| is_valid_network_rtt(*value))
    }

    /// Stamps `rtt_ns` on every occupied row that carries no RTT yet.
    ///
    /// Rows already stamped keep their value, so a store holding rows appended
    /// from several worker groups retains each group's own RTT. Holes stay
    /// unstamped: a record later inserted into one starts unstamped. A
    /// non-finite or non-positive RTT is a no-op.
    pub fn stamp_network_rtt(&mut self, rtt_ns: f64) {
        if !is_valid_network_rtt(rtt_ns) {
            return;
        }
        let rows = self.row_count();
        self.network_rtt_ns.resize(rows, f64::NAN);
        for (slot, occupied) in self.network_rtt_ns.iter_mut().zip(&self.occupied) {
            if *occupied && slot.is_nan() {
                *slot = rtt_ns;
            }
        }
    }

    /// Sets `row`'s network RTT, replacing any earlier stamp.
    ///
    /// For merges that interleave several worker groups' records by request
    /// index: each row is stamped with its own group's RTT. A no-op for an
    /// out-of-range or unoccupied row (including every row of a sketch-mode
    /// store, which retains none) and for a non-finite or non-positive RTT.
    pub fn stamp_row_network_rtt(&mut self, row: usize, rtt_ns: f64) {
        self.stamp_rows_network_rtt(row..row.saturating_add(1), rtt_ns);
    }

    /// Sets the network RTT of every occupied row in `rows`, replacing any
    /// earlier stamp.
    ///
    /// For merges that concatenate worker groups' stores: each group's rows
    /// form one contiguous range. Holes and rows past the end are skipped (so
    /// every row of a sketch-mode store is), and a non-finite or non-positive
    /// RTT is a no-op.
    pub fn stamp_rows_network_rtt(&mut self, rows: std::ops::Range<usize>, rtt_ns: f64) {
        let end = rows.end.min(self.row_count());
        if !is_valid_network_rtt(rtt_ns) || rows.start >= end {
            return;
        }
        self.network_rtt_ns.resize(self.row_count(), f64::NAN);
        for row in rows.start..end {
            if self.occupied.get(row).copied().unwrap_or(false) {
                self.network_rtt_ns[row] = rtt_ns;
            }
        }
    }

    /// Returns locally observed OSL before endpoint-usage reconciliation.
    ///
    /// This private measurement plane preserves the client/server discrepancy
    /// diagnostic after the public OSL column becomes authoritative server
    /// usage. It is never used to fabricate token-arrival timestamps.
    pub fn observed_output_sequence_length(&self, row: usize) -> Option<f64> {
        self.observed_output_sequence_length
            .get(row)
            .copied()
            .filter(|value| value.is_finite())
    }

    /// Returns session sequence numbers by row.
    pub fn session_nums(&self) -> &[u64] {
        &self.session_nums
    }

    /// Returns zero-based turn indices by row.
    pub fn turn_indices(&self) -> &[u32] {
        &self.turn_indices
    }

    /// Returns error markers by row.
    pub fn errored(&self) -> &[bool] {
        &self.errored
    }

    /// Classify one row's terminal state.
    ///
    /// Derived from the stored columns rather than stored itself: `errored` and
    /// `canceled` are `Vec<bool>` on the serialized partition, and adding a
    /// column would change the worker-group wire for information already
    /// present.
    ///
    /// Must agree with [`Outcome::of_record`] on the same record. It cannot
    /// simply call it, because a merged partition carries columns and no
    /// `RecordIngest`; `outcome_matches_record_classification` ingests one
    /// record per terminal state and asserts the two agree.
    ///
    /// The output count comes from the ungated `observed_output_sequence_length`
    /// column rather than the `OutputSequenceLength` metric, which the
    /// capability gate can suppress. `RequestedOutputSequenceLength` is gated on
    /// `RECORD_PRODUCED_TOKENS`, so no-token content cannot be Truncated.
    /// The ungated `RequestCount` column distinguishes content-bearing
    /// non-token endpoints from empty responses when there is no first-token
    /// timestamp. Server usage can report output tokens without delivering
    /// content, so its count is not proof of success. `RequestCount` is written
    /// using `Outcome::of_record` before any consumer calls this on the stored
    /// row; no new wire column is needed solely for content presence.
    ///
    /// # Panics
    ///
    /// Panics when `row` is out of range.
    pub fn outcome(&self, row: usize) -> Outcome {
        if self.canceled[row] {
            return Outcome::Canceled;
        }
        if self.errored[row] {
            return Outcome::Failed;
        }
        let produced = self.observed_output_sequence_length[row];
        if self.is_empty_response(row) {
            return Outcome::Empty;
        }
        if let Some(requested) = self.metric_f64(row, MetricTagId::RequestedOutputSequenceLength)
            && produced > 0.0
            && produced < requested
        {
            return Outcome::Truncated;
        }
        Outcome::Complete
    }

    /// Whether the row carried no content at all, from the record-level
    /// content-presence column written at ingest — independent of the
    /// collapsed outcome (a cancelled content-bearing record reports
    /// `Canceled` from [`Self::outcome`]) and of the success-gated
    /// `RequestCount` metric (suppressed for every cancellation). The pinned
    /// oracle converts no-content records into errors before aggregation
    /// (the `create_error_from_invalid` helper), so masks on raw
    /// facts need this separately.
    ///
    /// # Panics
    ///
    /// Panics when `row` is out of range.
    pub fn is_empty_response(&self, row: usize) -> bool {
        !self.content_present[row]
    }

    /// Returns cancellation markers by row.
    pub fn canceled(&self) -> &[bool] {
        &self.canceled
    }

    /// Returns a numeric metric column.
    pub fn numeric_column(&self, tag: MetricTagId) -> Option<&NumericColumn> {
        self.numeric[tag.index()].as_ref()
    }

    /// Returns one present numeric value by row and tag.
    pub fn metric_f64(&self, row: usize, tag: MetricTagId) -> Option<f64> {
        self.numeric_column(tag)?.get(row)
    }

    /// Returns a list-valued metric backend.
    pub fn ragged_column(&self, tag: MetricTagId) -> Option<&B> {
        self.ragged[tag.index()].as_ref()
    }

    /// Returns all numeric metric tags currently allocated.
    pub fn numeric_tags(&self) -> impl Iterator<Item = MetricTagId> + '_ {
        self.numeric_present.iter().copied()
    }

    /// Returns the dense code for a phase when it has appeared.
    pub fn phase_code(&self, phase: Phase) -> Option<u32> {
        self.phases.code(&phase)
    }

    /// Returns the canonical speculative-decoding value retained for an exact row.
    pub fn spec_decode_acceptance(&self, row: usize) -> Option<&ObservedSpecDecodeAcceptance> {
        self.spec_decode_acceptance.get(row)?.as_deref()
    }

    /// Resolves the exact pooled speculative-decoding histogram for a non-time context.
    pub fn pooled_spec_decode_acceptance_histogram(
        &self,
        context: &ExportContext,
    ) -> Option<BTreeMap<u64, u128>> {
        if context.selects_rows_by_time() {
            return None;
        }
        let mut pooled = BTreeMap::new();
        for ((phase, phase_index), histogram) in &self.spec_decode_histograms {
            if context.phase.is_some_and(|expected| expected != *phase)
                || context
                    .phase_index
                    .is_some_and(|expected| Some(expected) != *phase_index)
            {
                continue;
            }
            for (bucket, count) in histogram {
                *pooled.entry(*bucket).or_default() += *count;
            }
        }
        (!pooled.is_empty()).then_some(pooled)
    }

    /// Returns correlation ids in first-appearance order.
    pub fn correlation_ids(&self) -> &[String] {
        self.correlations.values()
    }

    /// Returns model/endpoint dimension pairs in first-appearance order.
    pub fn inference_dimensions(&self) -> &[ModelEndpoint] {
        self.dimensions.values()
    }

    /// Returns worker ids in first-appearance order.
    pub fn worker_ids(&self) -> &[String] {
        self.workers.values()
    }

    /// Returns conversation ids in first-appearance order.
    pub fn conversation_ids(&self) -> &[String] {
        self.conversations.values()
    }

    /// Fixes the run-level capabilities records inherit except for explicit
    /// request-local narrowing.
    pub fn set_run_capabilities(&mut self, capabilities: Capabilities) {
        self.run_capabilities = capabilities;
    }

    /// The capabilities one record writes under: the run's, plus its own, with
    /// `produces_tokens == Some(false)` removing inherited OUTPUT_TOKENS.
    ///
    /// Callers that write derived per-record metrics after ingest pass this to
    /// the gated setters, so the gate is a visible argument rather than state
    /// left behind by whichever record was ingested last.
    pub fn record_capabilities(&self, record: &RecordIngest) -> Capabilities {
        Capabilities::of_record(self.run_capabilities, record)
    }

    /// Sets one numeric metric value on an existing row, unconditionally.
    ///
    /// New metric columns are backfilled with NaN so every column remains aligned.
    ///
    /// # Panics
    ///
    /// Panics when `row` does not exist or is unoccupied.
    pub fn set_metric_f64(&mut self, row: usize, tag: MetricTagId, value: f64) {
        assert!(row < self.row_count() && self.occupied[row]);
        let rows = self.row_count();
        self.numeric_column_or_insert(tag, rows).set_f64(row, value);
    }

    /// Sets one numeric metric value only when `caps` satisfies the metric's
    /// declared `applies:`.
    ///
    /// A metric whose requirement the run or the record does not meet is absent
    /// rather than written with whatever value the surrounding `if let Some(..)`
    /// happened to admit.
    pub fn set_metric_f64_when_applicable(
        &mut self,
        row: usize,
        caps: Capabilities,
        tag: MetricTagId,
        value: f64,
    ) {
        if !applies(caps, tag) {
            return;
        }
        self.set_metric_f64(row, tag, value);
    }

    /// Sets one boundary-safe metric value, subject to the same capability gate.
    fn set_metric_value(
        &mut self,
        row: usize,
        caps: Capabilities,
        tag: MetricTagId,
        value: MetricValue,
    ) {
        self.set_metric_f64_when_applicable(
            row,
            caps,
            tag,
            value
                .as_f64()
                .filter(|value| value.is_finite())
                .unwrap_or(f64::NAN),
        );
    }

    /// Appends list values for a metric on an existing row.
    pub fn set_ragged_values(&mut self, row: usize, tag: MetricTagId, values: &[f64]) {
        assert!(row < self.row_count() && self.occupied[row]);
        let rows = self.row_count();
        self.ragged_backend_prepared(tag, rows)
            .add_for_record(row, values);
    }

    /// Appends generated list values for a metric on an existing row, subject to
    /// the same capability gate as [`Self::set_metric_f64_when_applicable`].
    pub fn set_ragged_values_iter_when_applicable(
        &mut self,
        row: usize,
        caps: Capabilities,
        tag: MetricTagId,
        values: impl IntoIterator<Item = f64>,
    ) {
        assert!(row < self.row_count() && self.occupied[row]);
        if !applies(caps, tag) {
            return;
        }
        let rows = self.row_count();
        let mut values = values.into_iter();
        self.ragged_backend_prepared(tag, rows)
            .add_for_record_iter(row, &mut values);
    }

    /// Builds the phase-authoritative or phase-less half-open start-time mask.
    pub fn mask_for(&self, context: &ExportContext) -> Vec<bool> {
        if context.phase.is_some() || context.phase_index.is_some() {
            let expected_phase = match context.phase {
                Some(phase) => match self.phase_code(phase) {
                    Some(code) => Some(code),
                    None => return vec![false; self.row_count()],
                },
                None => None,
            };
            return self
                .phase_codes
                .iter()
                .zip(&self.occupied)
                .enumerate()
                .map(|(row, (code, occupied))| {
                    *occupied
                        && expected_phase.is_none_or(|expected| *code == expected)
                        && context.phase_index.is_none_or(|expected| {
                            self.phase_indices.get(row).copied().flatten() == Some(expected)
                        })
                })
                .collect();
        }
        self.mask_started_in(context.start_ns, context.end_ns)
    }

    /// Selects records whose start timestamp is in the half-open optional bounds.
    pub fn mask_started_in(&self, start_ns: Option<i64>, end_ns: Option<i64>) -> Vec<bool> {
        self.start_ns
            .iter()
            .map(|timestamp| {
                !timestamp.is_nan()
                    && start_ns.is_none_or(|start| *timestamp >= start as f64)
                    && end_ns.is_none_or(|end| *timestamp < end as f64)
            })
            .collect()
    }

    /// Selects records overlapping inclusive `[start_ns, end_ns]` bounds.
    pub fn mask_overlaps(&self, start_ns: i64, end_ns: i64) -> Vec<bool> {
        self.start_ns
            .iter()
            .zip(&self.end_ns)
            .map(|(record_start, record_end)| {
                !record_start.is_nan()
                    && !record_end.is_nan()
                    && *record_start <= end_ns as f64
                    && *record_end >= start_ns as f64
            })
            .collect()
    }

    /// Measures how far required latency signals extend into a profiling
    /// phase (Python `MetricsAccumulator.profile_metric_duration_coverage`).
    ///
    /// TTFT is observed when the first token arrives (`generation_start_ns`).
    /// Inter-token latency is observed only on a record that has a finite
    /// [`MetricTagId::InterTokenLatency`] value, so its signal is the record's
    /// `end_ns` (a multi-token streamed response's completion). For each
    /// signal, the ratio is `clamp01((max(observed ns among masked records) -
    /// start_ns) / (expected_duration_seconds * 1e9))` — 0.0 when no record
    /// carries that signal at all.
    ///
    /// Returns `None` when `context.start_ns` is absent or
    /// `expected_duration_seconds` is not finite and positive. The scenario
    /// post-run check diagnoses missing actual phase starts before calling this
    /// method; unsupported measurements are omitted, not emitted as passing ratios.
    pub fn profile_metric_duration_coverage(
        &self,
        context: &ExportContext,
        expected_duration_seconds: f64,
        required_ratio: f64,
    ) -> Option<ProfileMetricDurationCoverage> {
        let start_ns = context.start_ns?;
        if !(expected_duration_seconds.is_finite() && expected_duration_seconds > 0.0) {
            return None;
        }
        let duration_ns = expected_duration_seconds * 1_000_000_000.0;
        let mask = self.mask_for(context);

        let coverage_ratio = |timestamps: &[f64], signal_mask: &dyn Fn(usize) -> bool| -> f64 {
            let max_ns = mask
                .iter()
                .enumerate()
                .filter(|&(row, &selected)| selected && signal_mask(row))
                .filter_map(|(row, _)| {
                    let ts = timestamps[row];
                    ts.is_finite().then_some(ts)
                })
                .fold(f64::NEG_INFINITY, f64::max);
            if !max_ns.is_finite() {
                return 0.0;
            }
            ((max_ns - start_ns as f64) / duration_ns).clamp(0.0, 1.0)
        };

        let ttft_ratio = coverage_ratio(&self.generation_start_ns, &|_| true);
        let inter_token_latency_ratio = coverage_ratio(&self.end_ns, &|row| {
            self.metric_f64(row, MetricTagId::InterTokenLatency)
                .is_some()
        });

        Some(ProfileMetricDurationCoverage {
            phase_name: match context.phase {
                Some(Phase::Profiling) => "profiling",
                Some(Phase::Warmup) => "warmup",
                None => "",
            }
            .to_owned(),
            expected_duration_seconds,
            required_ratio,
            ttft_ratio,
            inter_token_latency_ratio,
        })
    }

    /// Selects rows for one exact model/endpoint pair.
    pub fn mask_for_inference_dimensions(&self, dimensions: &ModelEndpoint) -> Vec<bool> {
        let expected = self.dimensions.code(dimensions);
        self.dimension_codes
            .iter()
            .zip(&self.occupied)
            .map(|(code, occupied)| *occupied && Some(*code) == expected)
            .collect()
    }

    /// Selects all rows belonging to one session number.
    pub fn mask_for_session(&self, session_num: u64) -> Vec<bool> {
        self.session_nums
            .iter()
            .zip(&self.occupied)
            .map(|(value, occupied)| *occupied && *value == session_num)
            .collect()
    }

    /// Selects all rows with one zero-based turn index.
    pub fn mask_for_turn(&self, turn_index: u32) -> Vec<bool> {
        self.turn_indices
            .iter()
            .zip(&self.occupied)
            .map(|(value, occupied)| *occupied && *value == turn_index)
            .collect()
    }

    /// Selects all rows for a worker id; an unknown id returns all false.
    pub fn mask_for_worker(&self, worker_id: &str) -> Vec<bool> {
        let expected = self.workers.code(worker_id);
        self.worker_codes
            .iter()
            .map(|code| code.is_some() && *code == expected)
            .collect()
    }

    /// Selects all rows for a conversation id; an unknown id returns all false.
    pub fn mask_for_conversation(&self, conversation_id: &str) -> Vec<bool> {
        let expected = self.conversations.code(conversation_id);
        self.conversation_codes
            .iter()
            .map(|code| code.is_some() && *code == expected)
            .collect()
    }

    fn ensure_row_count(&mut self, rows: usize) {
        if self.row_count() >= rows {
            return;
        }
        self.occupied.resize(rows, false);
        self.start_ns.resize(rows, f64::NAN);
        self.end_ns.resize(rows, f64::NAN);
        self.response_end_ns.resize(rows, f64::NAN);
        self.agentx_effective_latency.values.resize(rows, f64::NAN);
        self.generation_start_ns.resize(rows, f64::NAN);
        self.content_present.resize(rows, false);
        self.observed_output_sequence_length.resize(rows, f64::NAN);
        self.session_nums.resize(rows, 0);
        self.turn_indices.resize(rows, 0);
        self.phase_codes.resize(rows, u32::MAX);
        self.phase_indices.resize(rows, None);
        self.spec_decode_acceptance.resize(rows, None);
        self.network_rtt_ns.resize(rows, f64::NAN);
        self.correlation_codes.resize(rows, u32::MAX);
        self.dimension_codes.resize(rows, u32::MAX);
        self.worker_codes.resize(rows, None);
        self.conversation_codes.resize(rows, None);
        self.errored.resize(rows, false);
        self.canceled.resize(rows, false);
        for column in self.numeric.iter_mut().flatten() {
            column.resize_absent(rows);
        }
    }

    fn populate_dimensions(&mut self, row: usize, record: &RecordIngest) {
        self.occupied[row] = true;
        self.start_ns[row] = record.start_ns as f64;
        self.end_ns[row] = record.end_ns as f64;
        self.response_end_ns[row] = record.last_response_end_ns() as f64;
        self.generation_start_ns[row] =
            record.first_token_ns.map_or(f64::NAN, |value| value as f64);
        self.content_present[row] = record.answered();
        self.observed_output_sequence_length[row] = record
            .tokens
            .output_sequence_length()
            .map_or(f64::NAN, |value| value as f64);
        self.session_nums[row] = record.session_num;
        self.turn_indices[row] = record.turn_index;
        let phase = self.phases.intern(record.phase);
        self.phase_codes[row] = phase;
        self.phase_indices[row] = record.phase_index;
        let correlation = self.correlations.intern_ref(&record.correlation_id);
        self.correlation_codes[row] = correlation;
        let dimensions = self.dimensions.intern_ref(&record.dimensions);
        self.dimension_codes[row] = dimensions;
        self.worker_codes[row] = record
            .worker_id
            .as_ref()
            .map(|worker| self.workers.intern_ref(worker));
        self.conversation_codes[row] = record
            .conversation_id
            .as_ref()
            .map(|conversation| self.conversations.intern_ref(conversation));
        // An invalid-timestamp record is an error row: the accumulator and the
        // record exports synthesize `InvalidInferenceResultError` for it, and
        // `Outcome::of_record` classifies it `Failed`. Fold the full validity
        // decision in here so merged partitions, which have no `RecordIngest`,
        // classify the row identically and success-only consumers drop it.
        self.errored[row] = record.errored || !record.has_valid_timestamps();
        self.canceled[row] = record.canceled;
        // A freshly ingested record has no RTT until its worker group stamps it;
        // a slot that was stamped while still a hole must not leak that value.
        if let Some(rtt) = self.network_rtt_ns.get_mut(row) {
            *rtt = f64::NAN;
        }
    }

    fn populate_raw_metrics(&mut self, row: usize, caps: Capabilities, record: &RecordIngest) {
        let valid = Outcome::of_record(record).is_success();
        if valid {
            self.populate_spec_decode_metrics(row, caps, record);
            self.set_metric_f64_when_applicable(row, caps, MetricTagId::RequestCount, 1.0);
            self.set_metric_f64_when_applicable(
                row,
                caps,
                MetricTagId::MinRequestTimestamp,
                record.start_ns as f64,
            );
            if record.end_ns >= record.start_ns {
                // MaxResponseTimestamp and RequestLatency both read the last
                // content-bearing frame (falling back to end_ns only when no
                // frame ever carried content), matching Python's
                // content-bounded latency. A trailing usage-only chunk or
                // `[DONE]` frame must not push BenchmarkDuration -- and every
                // rate metric dividing by it -- past what the response
                // actually delivered. The raw transport terminal (end_ns)
                // remains available separately for anyone who wants it.
                self.set_metric_f64_when_applicable(
                    row,
                    caps,
                    MetricTagId::MaxResponseTimestamp,
                    (record.start_ns + record.latency_ns()) as f64,
                );
                self.set_metric_f64_when_applicable(
                    row,
                    caps,
                    MetricTagId::RequestLatency,
                    record.latency_ns() as f64,
                );
            }
            self.set_nonnegative_i64(
                row,
                caps,
                MetricTagId::TimeToFirstToken,
                record
                    .first_token_ns
                    .map(|timestamp| timestamp - record.start_ns),
            );
            self.set_nonnegative_i64(
                row,
                caps,
                MetricTagId::TimeToSecondToken,
                record
                    .second_token_ns
                    .zip(record.first_token_ns)
                    .map(|(second, first)| second - first),
            );
            self.set_nonnegative_i64(
                row,
                caps,
                MetricTagId::TimeToFirstOutputToken,
                record
                    .first_output_token_ns
                    .map(|timestamp| timestamp - record.start_ns),
            );
            // OSL, output-token, and reasoning counts are pure passthroughs of the
            // per-mode-reconciled `token_counts` (client tokenization by default;
            // server `usage` under `use_server_token_count`, reconciled in
            // `metrics.rs`), byte-exact with the Python `output_sequence_length` /
            // `output_token_count` / `reasoning_token_count` record metrics.
            // Endpoint `usage` stays on the record for the `usage_*` metrics and the
            // client/server discrepancy diagnostics (`observed_output_sequence_length`)
            // only; it is NOT authoritative for these visible counts.
            self.set_optional_u64(
                row,
                caps,
                MetricTagId::OutputSequenceLength,
                record.tokens.output_sequence_length(),
            );
            self.set_optional_u64(
                row,
                caps,
                MetricTagId::InputSequenceLength,
                record.tokens.input,
            );
            if record.tokens.output.is_some_and(|tokens| tokens > 0) {
                self.set_optional_u64(
                    row,
                    caps,
                    MetricTagId::OutputTokenCount,
                    record.tokens.output,
                );
            }
            self.set_optional_u64(
                row,
                caps,
                MetricTagId::ReasoningTokenCount,
                record.tokens.reasoning,
            );
            // ICL remains an observed content-chunk metric. Endpoint usage may
            // change OSL/TPOT/throughput but never pads this series; ICL is
            // defined by adjacent content responses. `gaps_ns` arrives already
            // monotonicity-checked from the frame walk, so there is nothing to
            // re-validate here.
            if !record.gaps_ns.is_empty() {
                self.set_ragged_values_iter_when_applicable(
                    row,
                    caps,
                    MetricTagId::InterChunkLatency,
                    record.gaps_ns.iter().map(|gap| *gap as f64),
                );
            }
            self.populate_usage_metrics(row, caps, record.usage);
            self.populate_http_metrics(row, caps, record.http);
            self.set_optional_u64(
                row,
                caps,
                MetricTagId::RequestedOutputSequenceLength,
                record.tokens.requested_output,
            );
            self.set_optional_f64(
                row,
                caps,
                MetricTagId::AudioDuration,
                record.audio_duration_s.filter(|value| *value > 0.0),
            );
            self.set_optional_u64(row, caps, MetricTagId::NumImages, record.num_images);
            self.set_optional_f64(
                row,
                caps,
                MetricTagId::VideoInferenceTime,
                record.video_inference_seconds,
            );
            self.set_optional_f64(
                row,
                caps,
                MetricTagId::VideoPeakMemory,
                record.video_peak_memory_mb,
            );
            self.set_optional_u64(
                row,
                caps,
                MetricTagId::ToolCallCount,
                record.tool_call_count,
            );
            self.set_optional_u64(
                row,
                caps,
                MetricTagId::ToolPayloadTokens,
                record.tool_payload_tokens,
            );
        } else {
            // A fired planned abort reaches this branch -- it is `Failed` -- but
            // carries no `UNSUCCESSFUL` capability, so none of these three
            // writes lands for it and the row contributes no error count. See
            // `Capabilities::of_record`.
            self.set_metric_f64_when_applicable(row, caps, MetricTagId::ErrorRequestCount, 1.0);
            // Python's `ContextOverflowCountMetric` (BaseAggregateCounterMetric,
            // ERROR_ONLY|NO_INDIVIDUAL_RECORDS): `Sum(1 if record.context_overflow else 0)`.
            // `record.context_overflow` is patched onto the ingest from the transport's
            // captured error text before this store call (see
            // `RunCapture::record_http_exchange` in the runtime crate); absent capture
            // leaves it `false`, contributing 0 rather than a fabricated count.
            self.set_metric_f64_when_applicable(
                row,
                caps,
                MetricTagId::ContextOverflowCount,
                if record.context_overflow { 1.0 } else { 0.0 },
            );
            // Server-count errors need explicit producer-authorized usage.
            // Ordinary input/usage can survive transport failures, so neither
            // is an implicit fallback for failed-request accounting.
            self.set_optional_u64(
                row,
                caps,
                MetricTagId::ErrorInputSequenceLength,
                record
                    .tokens
                    .client_input
                    .or(record.tokens.server_error_input),
            );
        }

        self.agentx_effective_latency.set_f64(row, f64::NAN);
        if let Some(credit_ns) = record.admit_ns {
            let reference_end_ns = record.agentx_metadata_end_ns();
            if applies(caps, MetricTagId::EffectiveLatency)
                && let Some(duration_ns) =
                    reference_end_ns.and_then(|end| end.checked_sub(credit_ns))
            {
                self.agentx_effective_latency
                    .set_f64(row, duration_ns.max(0) as f64 / 1_000_000.0);
            }
            let queue_ns = (record.start_ns - credit_ns).max(0);
            let queue_ms = queue_ns as f64 / 1_000_000.0;
            let effective_ms =
                ((record.last_response_end_ns() - credit_ns).max(0) as f64) / 1_000_000.0;
            self.set_metric_f64_when_applicable(
                row,
                caps,
                MetricTagId::CreditToStartLatency,
                queue_ms,
            );
            // Keep the canonical Native end and its downstream success mask.
            // The selected reference view uses the separate producer end above;
            // neither end is the cancellation-observed timestamp.
            self.set_metric_f64_when_applicable(
                row,
                caps,
                MetricTagId::EffectiveLatency,
                effective_ms,
            );
        }

        // CreditDropLatency measures a distinct, later hop than
        // CreditToStartLatency: the worker-local scheduling/dispatch instant
        // (`credit_drop_ns`, from `RequestObserver::on_admit`), not the
        // credit-issuance instant (`admit_ns`). `admit_ns` names the rate
        // limiter's issue instant — under controller-owned routing that is the
        // controller's routing tick, mapped into the executing worker group's
        // timeline through the estimated cross-host clock offset; it is not the
        // worker group's own admission tick.
        // Matches Python's `credit_drop_latency`, which reads a worker-local
        // `drop_perf_ns` captured only on the first turn of a conversation and
        // is not clamped to non-negative.
        if record.turn_index == 0
            && let Some(drop_ns) = record.credit_drop_ns
        {
            self.set_metric_f64_when_applicable(
                row,
                caps,
                MetricTagId::CreditDropLatency,
                (record.start_ns - drop_ns) as f64,
            );
        }
    }

    fn populate_usage_metrics(&mut self, row: usize, caps: Capabilities, usage: UsageMetrics) {
        self.set_optional_u64(
            row,
            caps,
            MetricTagId::UsagePromptTokens,
            usage.prompt_tokens,
        );
        self.set_optional_u64(
            row,
            caps,
            MetricTagId::UsageCompletionTokens,
            usage.completion_tokens,
        );
        self.set_optional_u64(row, caps, MetricTagId::UsageTotalTokens, usage.total_tokens);
        self.set_optional_u64(
            row,
            caps,
            MetricTagId::UsageReasoningTokens,
            usage.reasoning_tokens,
        );
        self.set_optional_u64(
            row,
            caps,
            MetricTagId::UsagePromptAudioTokens,
            usage.prompt_audio_tokens,
        );
        self.set_optional_u64(
            row,
            caps,
            MetricTagId::UsageCompletionAudioTokens,
            usage.completion_audio_tokens,
        );
        self.set_optional_u64(
            row,
            caps,
            MetricTagId::UsageAcceptedPredictionTokens,
            usage.accepted_prediction_tokens,
        );
        self.set_optional_u64(
            row,
            caps,
            MetricTagId::UsageRejectedPredictionTokens,
            usage.rejected_prediction_tokens,
        );
        self.set_optional_u64(
            row,
            caps,
            MetricTagId::UsagePromptCacheReadTokens,
            usage.prompt_cache_read_tokens,
        );
        self.set_optional_u64(
            row,
            caps,
            MetricTagId::UsagePromptCacheWriteTokens,
            usage.prompt_cache_write_tokens,
        );
        self.set_optional_u64(
            row,
            caps,
            MetricTagId::UsagePromptCacheMissTokens,
            usage.prompt_cache_miss_tokens,
        );
        self.set_optional_u64(
            row,
            caps,
            MetricTagId::UsageToolUsePromptTokens,
            usage.tool_use_prompt_tokens,
        );
        self.set_optional_f64(
            row,
            caps,
            MetricTagId::UsagePromptAudioSeconds,
            usage.prompt_audio_seconds,
        );
    }

    fn populate_spec_decode_metrics(
        &mut self,
        row: usize,
        caps: Capabilities,
        record: &RecordIngest,
    ) {
        if record.spec_decode_zero_step {
            self.set_metric_f64_when_applicable(
                row,
                caps,
                MetricTagId::SpecDecodeZeroStepRequests,
                1.0,
            );
        }
        let Some(acceptance) = record.spec_decode_acceptance.as_ref() else {
            return;
        };
        self.set_optional_f64(
            row,
            caps,
            MetricTagId::SpecDecodeAcceptanceLength,
            Some(acceptance.mean_acceptance_length),
        );
        self.set_optional_f64(
            row,
            caps,
            MetricTagId::SpecDecodeDraftAcceptanceRate,
            Some(acceptance.draft_acceptance_rate * 100.0),
        );
        let verified = acceptance.num_draft_tokens as f64 + acceptance.num_spec_steps as f64;
        if verified > 0.0 {
            let emitted =
                acceptance.num_accepted_draft_tokens as f64 + acceptance.num_spec_steps as f64;
            self.set_metric_f64_when_applicable(
                row,
                caps,
                MetricTagId::SpecDecodeAcceptedPerVerified,
                emitted / verified,
            );
        }
        self.set_metric_f64_when_applicable(
            row,
            caps,
            MetricTagId::SpecDecodeSteps,
            acceptance.num_spec_steps as f64,
        );
        self.set_metric_f64_when_applicable(
            row,
            caps,
            MetricTagId::SpecDecodeAcceptedDraftTokens,
            acceptance.num_accepted_draft_tokens as f64,
        );
        self.set_metric_f64_when_applicable(
            row,
            caps,
            MetricTagId::SpecDecodeDraftTokens,
            acceptance.num_draft_tokens as f64,
        );
        // The per-row copy exists for the exact wire partition. A sketch store's
        // row is scratch that `clear_rows` discards right after the harvest, so
        // this deep clone (engine string, histogram map, box) would be allocated
        // and dropped unread on every record of the pass.
        if self.sketch.is_none() {
            self.spec_decode_acceptance[row] = Some(Box::new(acceptance.clone()));
        }
        if !acceptance.acceptance_histogram.is_empty() {
            let pooled = self
                .spec_decode_histograms
                .entry((record.phase, record.phase_index))
                .or_default();
            for (bucket, count) in &acceptance.acceptance_histogram {
                *pooled.entry(*bucket).or_default() += u128::from(*count);
            }
        }
    }

    fn populate_http_metrics(&mut self, row: usize, caps: Capabilities, trace: RequestTrace) {
        self.set_nonnegative_i64(
            row,
            caps,
            MetricTagId::StreamSetupLatency,
            trace.stream_setup_ns,
        );
        // On a known reused connection the pool-wait/DNS/connect phases
        // genuinely never ran, and are zero-filled rather than left absent so
        // aggregate mean/percentile rollups aren't skewed toward the
        // non-reused minority. `connection_reused` is only `Some(true)` when
        // the transport actually classified the connection as reused; a
        // request that never got far enough to know (e.g. a dropped/failed
        // connection before any phase timing was captured) leaves it `None`
        // and the phases stay genuinely absent below.
        let reused = trace.connection_reused == Some(true);
        self.set_nonnegative_i64(
            row,
            caps,
            MetricTagId::HttpReqBlocked,
            zero_fill_if_reused(trace.blocked_ns, reused),
        );
        self.set_nonnegative_i64(
            row,
            caps,
            MetricTagId::HttpReqDnsLookup,
            // Cache-hit and no-lookup zeros are resolved by the producer while
            // raw DNS flags still exist. Reuse takes precedence over any stamp.
            if reused { Some(0) } else { trace.dns_lookup_ns },
        );
        self.set_nonnegative_i64(
            row,
            caps,
            MetricTagId::HttpReqConnecting,
            zero_fill_if_reused(trace.connecting_ns, reused),
        );
        self.set_nonnegative_i64(row, caps, MetricTagId::HttpReqSending, trace.sending_ns);
        self.set_nonnegative_i64(row, caps, MetricTagId::HttpReqWaiting, trace.waiting_ns);
        self.set_nonnegative_i64(row, caps, MetricTagId::HttpReqReceiving, trace.receiving_ns);
        self.set_nonnegative_i64(row, caps, MetricTagId::HttpReqDuration, trace.duration_ns);
        self.set_optional_bool(
            row,
            caps,
            MetricTagId::HttpReqConnectionReused,
            trace.connection_reused,
        );
        self.set_optional_u64(
            row,
            caps,
            MetricTagId::HttpReqDataSent,
            trace.data_sent_bytes,
        );
        self.set_optional_u64(
            row,
            caps,
            MetricTagId::HttpReqDataReceived,
            trace.data_received_bytes,
        );
        self.set_optional_u64(row, caps, MetricTagId::HttpReqChunksSent, trace.chunks_sent);
        self.set_optional_u64(
            row,
            caps,
            MetricTagId::HttpReqChunksReceived,
            trace.chunks_received,
        );
    }

    fn set_optional_f64(
        &mut self,
        row: usize,
        caps: Capabilities,
        tag: MetricTagId,
        value: Option<f64>,
    ) {
        if let Some(value) = value.filter(|value| value.is_finite()) {
            self.set_metric_f64_when_applicable(row, caps, tag, value);
        }
    }

    fn set_optional_i64(
        &mut self,
        row: usize,
        caps: Capabilities,
        tag: MetricTagId,
        value: Option<i64>,
    ) {
        self.set_optional_f64(row, caps, tag, value.map(|value| value as f64));
    }

    fn set_nonnegative_i64(
        &mut self,
        row: usize,
        caps: Capabilities,
        tag: MetricTagId,
        value: Option<i64>,
    ) {
        self.set_optional_i64(row, caps, tag, value.filter(|value| *value >= 0));
    }

    fn set_optional_u64(
        &mut self,
        row: usize,
        caps: Capabilities,
        tag: MetricTagId,
        value: Option<u64>,
    ) {
        self.set_optional_f64(row, caps, tag, value.map(|value| value as f64));
    }

    fn set_optional_bool(
        &mut self,
        row: usize,
        caps: Capabilities,
        tag: MetricTagId,
        value: Option<bool>,
    ) {
        self.set_optional_f64(row, caps, tag, value.map(f64::from));
    }
}

/// Whether `rtt_ns` can adjust a latency: finite and positive.
///
/// The single validity rule for a worker group's network RTT, shared by the
/// store's per-row stamps, the accumulator's per-group map, and distributed
/// partition admission.
#[inline]
pub fn is_valid_network_rtt(rtt_ns: f64) -> bool {
    rtt_ns.is_finite() && rtt_ns > 0.0
}

/// Zero-fills a connection-establishment phase that genuinely never ran on a
/// known-reused connection, leaving every other case (measured value, or
/// reuse status itself unknown) untouched.
#[inline]
fn zero_fill_if_reused(value: Option<i64>, reused: bool) -> Option<i64> {
    match value {
        Some(value) => Some(value),
        None if reused => Some(0),
        None => None,
    }
}

/// Whether a record writing under `caps` may carry `tag`.
///
/// The single capability gate: a metric declares what it needs in the catalog's
/// `applies:`, and a record that does not provide it leaves the metric absent.
#[inline]
fn applies(caps: Capabilities, tag: MetricTagId) -> bool {
    caps.contains(aiperf_core::model::metrics::catalog::spec_for(tag).applies)
}

impl ColumnStore<RaggedSeries> {
    /// Validates an exact ordinal merge without changing either input.
    pub fn validate_ordinal_merge(&self, other: &Self) -> Result<(), OrdinalMergeError> {
        if self.sketch.is_some() || other.sketch.is_some() {
            return Err(OrdinalMergeError::SketchStorage);
        }
        if let Some(ordinal) = self
            .occupied
            .iter()
            .zip(&other.occupied)
            .position(|(left, right)| *left && *right)
        {
            return Err(OrdinalMergeError::Overlap { ordinal });
        }
        Ok(())
    }

    /// Fills disjoint absolute ordinals without shifting sparse request slots.
    ///
    /// Validation precedes every mutation. Numeric absence and infinity retain
    /// their bit representation; categorical codes are local to the merged store.
    pub fn merge_ordinals(&mut self, other: &Self) -> Result<(), OrdinalMergeError> {
        self.validate_ordinal_merge(other)?;
        let rows = other
            .occupied
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(row, occupied)| occupied.then_some((row, row)))
            .collect::<Vec<_>>();
        self.merge_mapped_rows(other, &rows, other.row_count());
        Ok(())
    }

    /// Merges a dense exact delta without allocating absolute slots in the source.
    /// Invalid maps and occupied destinations leave both stores unchanged.
    pub fn merge_rows_at_ordinals(
        &mut self,
        other: &Self,
        ordinals: &[usize],
    ) -> Result<(), OrdinalMergeError> {
        if self.sketch.is_some() || other.sketch.is_some() {
            return Err(OrdinalMergeError::SketchStorage);
        }
        if ordinals.len() != other.row_count() || other.occupied.iter().any(|occupied| !occupied) {
            return Err(OrdinalMergeError::InvalidMap);
        }
        let mut seen = std::collections::HashSet::with_capacity(ordinals.len());
        let mut required_rows = self.row_count();
        for &ordinal in ordinals {
            if !seen.insert(ordinal) || self.occupied.get(ordinal).copied().unwrap_or(false) {
                return Err(OrdinalMergeError::Overlap { ordinal });
            }
            required_rows = required_rows.max(
                ordinal
                    .checked_add(1)
                    .ok_or(OrdinalMergeError::InvalidMap)?,
            );
        }
        let rows = ordinals.iter().copied().enumerate().collect::<Vec<_>>();
        self.merge_mapped_rows(other, &rows, required_rows);
        Ok(())
    }

    fn merge_mapped_rows(&mut self, other: &Self, mapping: &[(usize, usize)], rows: usize) {
        // A later processor may end at a lower absolute slot. Its merge must
        // not truncate the ragged offsets of already accepted higher rows.
        let rows = rows.max(self.row_count());
        self.ensure_row_count(rows);
        self.merge_run_state(other);
        for &(source, row) in mapping {
            self.occupied[row] = true;
            self.occupied_count += 1;
            self.start_ns[row] = other.start_ns[source];
            self.end_ns[row] = other.end_ns[source];
            self.response_end_ns[row] = other.response_end_ns[source];
            self.agentx_effective_latency.values[row] =
                other.agentx_effective_latency.values[source];
            self.generation_start_ns[row] = other.generation_start_ns[source];
            self.observed_output_sequence_length[row] =
                other.observed_output_sequence_length[source];
            self.session_nums[row] = other.session_nums[source];
            self.turn_indices[row] = other.turn_indices[source];
            self.phase_indices[row] = other.phase_indices.get(source).copied().flatten();
            self.spec_decode_acceptance[row] =
                other.spec_decode_acceptance.get(source).cloned().flatten();
            self.network_rtt_ns[row] = other
                .network_rtt_ns
                .get(source)
                .copied()
                .unwrap_or(f64::NAN);
            self.errored[row] = other.errored[source];
            self.canceled[row] = other.canceled[source];
            self.content_present[row] = other.content_present[source];
            self.phase_codes[row] = self
                .phases
                .intern_ref(&other.phases.values()[other.phase_codes[source] as usize]);
            self.correlation_codes[row] = self
                .correlations
                .intern_ref(&other.correlations.values()[other.correlation_codes[source] as usize]);
            self.dimension_codes[row] = self
                .dimensions
                .intern_ref(&other.dimensions.values()[other.dimension_codes[source] as usize]);
            self.worker_codes[row] = other.worker_codes[source].map(|code| {
                self.workers
                    .intern_ref(&other.workers.values()[code as usize])
            });
            self.conversation_codes[row] = other.conversation_codes[source].map(|code| {
                self.conversations
                    .intern_ref(&other.conversations.values()[code as usize])
            });
        }
        for &tag in &other.numeric_present {
            let Some(column) = &other.numeric[tag.index()] else {
                continue;
            };
            let target = self.numeric_column_or_insert(tag, rows);
            for &(source, row) in mapping {
                target.values[row] = column.values[source];
            }
        }
        for &tag in &other.ragged_present {
            let Some(column) = &other.ragged[tag.index()] else {
                continue;
            };
            let target = self.ragged_backend_or_insert(tag);
            for &(source, row) in mapping {
                if let Some(values) = column.values_for_record(source) {
                    target.add_for_record(row, values);
                }
            }
            target.prepare_rows(rows);
        }
    }

    /// Builds an empty column store using exact ragged list storage.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns exact ICL replay arrays when the metric has been ingested.
    pub fn inter_chunk_latency_replay(&self) -> Option<RaggedReplay<'_>> {
        self.ragged_column(MetricTagId::InterChunkLatency)?.replay()
    }
}

fn raw_metric_value(value: MetricValue) -> f64 {
    match value {
        MetricValue::Finite(value) => value,
        MetricValue::PosInf => f64::INFINITY,
        MetricValue::Absent => f64::NAN,
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn tag_sketch_std_clamps_roundoff_scale_negative_m2_to_zero() {
        // A constant series: the true M2 is exactly zero, so a tiny negative is
        // pure roundoff.
        let mut sketch = TagSketch::with_compression(100.0);
        sketch.add(1.0);
        sketch.add(1.0);
        sketch.m2 = -f64::EPSILON;
        assert_eq!(sketch.std(0), Some(0.0));

        // A spread series where a roundoff-scale negative is still rounding.
        let mut spread = TagSketch::with_compression(100.0);
        spread.add(0.0);
        spread.add(1.0);
        spread.m2 = -1e-18;
        assert_eq!(spread.std(0), Some(0.0));
    }

    #[test]
    fn tag_sketch_std_reports_overflowed_m2_as_absent() {
        // Legal finite samples whose squared deviations overflow f64: the second
        // Welford update yields `m2 = -inf`. Reporting `0.0` here would be
        // indistinguishable from a constant series.
        let mut sketch = TagSketch::with_compression(100.0);
        sketch.add(f64::MAX);
        sketch.add(-f64::MAX);
        assert_eq!(sketch.count(), 2);
        assert!(sketch.m2.is_infinite(), "m2 overflowed: {}", sketch.m2);

        assert_eq!(sketch.std(0), None);
        let stats = sketch
            .distribution_stats("latency", 0)
            .expect("two samples");
        assert_eq!(stats.std, None);
    }

    #[test]
    fn tag_sketch_std_reports_a_negative_beyond_roundoff_as_absent() {
        let mut sketch = TagSketch::with_compression(100.0);
        sketch.add(0.0);
        sketch.add(1.0);
        sketch.m2 = -1.0;
        assert_eq!(sketch.std(0), None);
    }

    #[test]
    fn tag_sketch_and_exact_kernel_agree_on_infinite_present_values() {
        let values = [f64::NEG_INFINITY, 2.0, f64::INFINITY];
        let mut sketch = TagSketch::with_compression(100.0);
        for value in values {
            sketch.add(value);
        }
        let exact = aiperf_core::model::metrics::kernel::linear_distribution(
            "latency",
            values.to_vec(),
            values.iter().sum(),
            0,
        )
        .expect("three present values");
        let sketched = sketch
            .distribution_stats("latency", 0)
            .expect("three present values");

        assert_eq!(sketch.count(), exact.count as u64);
        assert_eq!(sketch.sum().to_bits(), values.iter().sum::<f64>().to_bits());
        assert_eq!(sketch.min(), f64::NEG_INFINITY);
        assert_eq!(sketch.max(), f64::INFINITY);
        assert_eq!(sketched.count, exact.count);
        assert_eq!(sketched.sum, exact.sum);
        assert_eq!(sketched.min, exact.min);
        assert_eq!(sketched.max, exact.max);
        assert_eq!(sketched.std, exact.std);
        // A non-finite sum/endpoint is published as absence, never as a
        // substituted number.
        assert_eq!(sketched.sum, MetricValue::Absent);
        assert_eq!(sketched.avg, MetricValue::Absent);
        assert_eq!(sketched.min, MetricValue::Absent);
        assert_eq!(sketched.max, MetricValue::Absent);
        assert_eq!(sketched.std, None);
    }

    #[test]
    fn tag_sketch_percentiles_describe_the_finite_subpopulation() {
        let mut sketch = TagSketch::with_compression(100.0);
        for value in [2.0, f64::INFINITY, 4.0] {
            sketch.add(value);
        }
        let sketched = sketch
            .distribution_stats("latency", 0)
            .expect("three present values");

        assert_eq!(sketched.count, 3);
        assert_eq!(sketched.min, MetricValue::Finite(2.0));
        // `+inf` is the maximum here, so the endpoint is not published; the
        // exact path reports the same absence for this input.
        assert_eq!(sketched.max, MetricValue::Absent);
        assert_eq!(sketched.sum, MetricValue::Absent);
        assert_eq!(sketched.avg, MetricValue::Absent);
        assert_eq!(sketched.std, None);
        // The digest is finite-only, so the band tracks `[2, 4]` instead of
        // being pulled to an infinite endpoint.
        assert!(!sketched.percentiles.is_empty());
        for (percentile, value) in &sketched.percentiles {
            match value {
                MetricValue::Finite(quantile) => assert!(
                    (2.0..=4.0).contains(quantile),
                    "p{percentile} = {quantile} escaped the finite band"
                ),
                other => panic!("p{percentile} is not a finite value: {other:?}"),
            }
        }
    }

    #[test]
    fn tag_sketch_publishes_no_scalars_for_an_infinity_only_population() {
        let mut sketch = TagSketch::with_compression(100.0);
        sketch.add(f64::INFINITY);
        sketch.add(f64::NEG_INFINITY);
        assert_eq!(sketch.count(), 2);
        let sketched = sketch
            .distribution_stats("latency", 0)
            .expect("two present values");

        assert_eq!(sketched.count, 2);
        assert_eq!(sketched.sum, MetricValue::Absent);
        assert_eq!(sketched.avg, MetricValue::Absent);
        assert_eq!(sketched.min, MetricValue::Absent);
        assert_eq!(sketched.max, MetricValue::Absent);
        assert_eq!(sketched.std, None);
        assert!(
            sketched.percentiles.is_empty(),
            "an infinite-only population has no finite percentile: {:?}",
            sketched.percentiles
        );
    }

    #[test]
    fn tag_sketch_keeps_the_finite_max_below_a_negative_infinity() {
        let mut sketch = TagSketch::with_compression(100.0);
        for value in [f64::NEG_INFINITY, 2.0, 4.0] {
            sketch.add(value);
        }
        let sketched = sketch
            .distribution_stats("latency", 0)
            .expect("three present values");

        assert_eq!(sketched.count, 3);
        assert_eq!(sketched.min, MetricValue::Absent);
        assert_eq!(sketched.max, MetricValue::Finite(4.0));
        assert_eq!(sketched.sum, MetricValue::Absent);
        assert_eq!(sketched.avg, MetricValue::Absent);
        assert_eq!(sketched.std, None);
        for value in sketched.percentiles.values() {
            assert!(
                matches!(value, MetricValue::Finite(_)),
                "a negative infinity must not reach a percentile: {value:?}"
            );
        }
    }

    #[test]
    fn tag_sketch_reports_std_absent_for_one_infinite_value() {
        let mut sketch = TagSketch::with_compression(100.0);
        sketch.add(f64::INFINITY);
        assert_eq!(sketch.count(), 1);
        assert_eq!(sketch.std(0), None);
    }

    #[test]
    fn phase_observation_bounds_preserve_spans_and_histogram_pool() {
        let mut store: ColumnStore = ColumnStore::default();
        store.record_span(Phase::Profiling, Some(0), 10, 30);
        store.successful_record_span(Phase::Profiling, Some(0), 12, 25);
        store
            .spec_decode_histograms
            .insert((Phase::Profiling, Some(0)), [(2, 7)].into_iter().collect());
        let mut context = ExportContext::phase(Phase::Profiling);
        context.phase_index = Some(0);
        context.start_ns = Some(0);
        context.end_ns = Some(40);
        assert_eq!(store.record_span_ns(&context), Some((10, 30)));
        assert_eq!(store.successful_record_span_ns(&context), Some((12, 25)));
        assert_eq!(
            store.pooled_spec_decode_acceptance_histogram(&context),
            Some([(2, 7)].into_iter().collect())
        );
        context.phase = None;
        context.phase_index = None;
        assert!(store.record_span_ns(&context).is_none());
        assert!(
            store
                .pooled_spec_decode_acceptance_histogram(&context)
                .is_none()
        );
    }

    #[test]
    fn shift_timeline_moves_exact_and_sketch_spans_without_changing_durations() {
        use crate::metrics::accumulator::MetricsAccumulator;
        use aiperf_core::model::metrics::accumulator::MetricsConfig;
        for storage_mode in [
            MetricsStorageMode::Exact,
            MetricsStorageMode::Sketch { compression: 100.0 },
        ] {
            let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
                storage_mode,
                ..MetricsConfig::default()
            });
            let mut record = RecordIngest::minimal(10, 100, Phase::Profiling);
            record.first_token_ns = Some(20);
            record.last_content_ns = Some(90);
            record.tokens.output = Some(2);
            accumulator.process_record(&record);
            let mut store = accumulator.column_store().clone();
            store.shift_timeline(500).unwrap();
            let context = ExportContext::phase(Phase::Profiling);
            assert_eq!(store.record_span_ns(&context), Some((510, 600)));
            assert_eq!(store.successful_record_span_ns(&context), Some((510, 590)));
            match storage_mode {
                MetricsStorageMode::Exact => {
                    assert_eq!(store.start_ns(), &[510.0]);
                    assert_eq!(store.end_ns(), &[600.0]);
                    assert_eq!(
                        store
                            .numeric_column(MetricTagId::MinRequestTimestamp)
                            .unwrap()
                            .get(0),
                        Some(510.0)
                    );
                    assert_eq!(
                        store
                            .numeric_column(MetricTagId::MaxResponseTimestamp)
                            .unwrap()
                            .get(0),
                        Some(590.0)
                    );
                    assert_eq!(
                        store
                            .numeric_column(MetricTagId::RequestLatency)
                            .unwrap()
                            .get(0),
                        Some(80.0)
                    );
                }
                MetricsStorageMode::Sketch { .. } => {
                    let sketches = store.sketch.as_ref().unwrap();
                    assert_eq!(
                        sketches
                            .tag(Phase::Profiling, MetricTagId::MinRequestTimestamp)
                            .unwrap()
                            .min(),
                        510.0
                    );
                    assert_eq!(
                        sketches
                            .tag(Phase::Profiling, MetricTagId::MaxResponseTimestamp)
                            .unwrap()
                            .max(),
                        590.0
                    );
                    assert_eq!(
                        sketches
                            .tag(Phase::Profiling, MetricTagId::RequestLatency)
                            .unwrap()
                            .sum(),
                        80.0
                    );
                }
            }
            let before = store.clone();
            assert_eq!(store.shift_timeline(i64::MAX), None);
            assert_eq!(
                rmp_serde::to_vec(&store).unwrap(),
                rmp_serde::to_vec(&before).unwrap()
            );
        }
    }

    // The repeat memo must be a pure fast path: same codes, same values, and a
    // value seen before the previous one must still resolve. A memo that
    // shadowed the map would silently collapse distinct categories into one —
    // every grouped metric would then be attributed to the wrong bucket while
    // still looking well-formed.
    #[test]
    fn interning_a_repeated_value_agrees_with_the_map() {
        let mut interner: CategoryInterner<String> = CategoryInterner::default();
        let profiling = interner.intern("profiling".to_string());
        let warmup = interner.intern("warmup".to_string());
        assert_ne!(profiling, warmup);

        // A run of one value (the shape the memo exists for).
        for _ in 0..8 {
            assert_eq!(interner.intern_ref(&"warmup".to_string()), warmup);
        }
        // Then back to an older value, which only the map can answer.
        assert_eq!(interner.intern_ref(&"profiling".to_string()), profiling);
        assert_eq!(interner.intern_ref(&"warmup".to_string()), warmup);
        // And a new value still gets a fresh code after a memo hit.
        let fresh = interner.intern("sweep".to_string());
        assert_ne!(fresh, profiling);
        assert_ne!(fresh, warmup);
        assert_eq!(interner.code(&"sweep".to_string()), Some(fresh));
        assert_eq!(interner.code(&"profiling".to_string()), Some(profiling));
    }
    use super::*;
    use aiperf_core::model::metrics::catalog::CATALOG;

    /// A fold must weight each shard by its population, not by its centroid
    /// count: `TDigest::merge` re-adds the other shard's centroids with their
    /// weights, so the merged percentiles track the exact band over the union
    /// (`linear_distribution`), count/sum/extrema stay exact, and the identity
    /// is a two-sided no-op.
    ///
    /// The topology is deliberately weight-sensitive: 1000 values at 1.0 plus
    /// 100 at 100.0 (n = 1100), so the union's p90 (rank 989.1) lies inside the
    /// large shard's 1.0 mass while its p95 (rank 1044.05) lies inside the small
    /// shard's 100.0 mass. That splits the two failure directions:
    ///
    /// - **Over-weighting the small shard** inflates its 9.1% share, pulls
    ///   rank 989.1 across the 1.0/100.0 boundary, and p90 becomes 100.0
    ///   where the exact path reports 1.0.
    /// - **Under-weighting it** (for example halving the weights of the shard
    ///   merged *in*) shrinks its share, drops rank 1044.05 back into the 1.0
    ///   mass, and p95 becomes 1.0 where the exact path reports 100.0. A
    ///   centroid-count merge under-weights whichever shard carries multi-weight
    ///   centroids; here that is the large shard merged into the small one, which
    ///   over-weights the small shard and surfaces as p90 in the small-then-big
    ///   order.
    ///
    /// Both shards use the production default compression, the regime
    /// [`DIGEST_QUANTILE_REL_EPSILON`] was measured in.
    #[test]
    fn merged_sketch_tracks_the_exact_union_band() {
        let mut union = vec![1.0_f64; 1000];
        union.extend(std::iter::repeat_n(100.0, 100));
        let exact = aiperf_core::model::metrics::linear_distribution(
            "sample",
            union.clone(),
            union.iter().sum(),
            0,
        )
        .expect("non-empty exact distribution");
        // The topology only exercises weighting if these two anchors are inside
        // the two different shards' masses. p90 (rank 989.1) is the
        // over-weighting probe; p95 (rank 1044.05) is the under-weighting one.
        assert_eq!(
            exact.percentiles.get(&90).unwrap().as_f64(),
            Some(1.0),
            "p90 must sit in the large shard's mass: over-weighting the small shard moves it to 100.0"
        );
        assert_eq!(
            exact.percentiles.get(&95).unwrap().as_f64(),
            Some(100.0),
            "p95 must sit in the small shard's mass: under-weighting it drops p95 to 1.0"
        );

        let sketch_of = |values: &[f64]| {
            let mut sketch = TagSketch::identity();
            for value in values {
                sketch.add(*value);
            }
            sketch
        };
        let big = sketch_of(&[1.0; 1000]);
        let small = sketch_of(&[100.0; 100]);

        let big_then_small = {
            let mut merged = big.clone();
            merged.merge(&small);
            merged
        };
        let small_then_big = {
            let mut merged = small.clone();
            merged.merge(&big);
            merged
        };

        for (label, merged) in [
            ("big-then-small", &big_then_small),
            ("small-then-big", &small_then_big),
        ] {
            let stats = merged.distribution_stats("sample", 0).unwrap();
            assert_eq!(stats.count, exact.count, "{label}: count is exact");
            assert_eq!(stats.count, 1100);
            assert_eq!(stats.min.as_f64(), exact.min.as_f64(), "{label}: min");
            assert_eq!(stats.max.as_f64(), exact.max.as_f64(), "{label}: max");
            assert!(
                agrees_within(
                    stats.sum.as_f64().unwrap(),
                    exact.sum.as_f64().unwrap(),
                    SUM_REL_EPSILON
                ),
                "{label}: sum drifted beyond the exact-fold band"
            );
            // Same ddof (0) as the exact path, so the deviation is comparable.
            // Population std of this topology is exactly sqrt(810) = 28.46...
            let (Some(sketch_std), Some(exact_std)) = (stats.std, exact.std) else {
                panic!("{label}: std presence differs from the exact path");
            };
            assert!(
                agrees_within(sketch_std, exact_std, SUM_REL_EPSILON),
                "{label}: std {sketch_std} drifted from the exact {exact_std}"
            );
            for (percentile, expected) in &exact.percentiles {
                let expected = expected.as_f64().unwrap();
                let actual = stats
                    .percentiles
                    .get(percentile)
                    .and_then(|value| value.as_f64())
                    .unwrap();
                assert!(
                    agrees_within(actual, expected, DIGEST_QUANTILE_REL_EPSILON),
                    "{label}: p{percentile} {actual} is outside the declared band \
                     ({DIGEST_QUANTILE_REL_EPSILON}) around the exact {expected}"
                );
            }

            // `Fold::identity` is a true two-sided identity for this quantity.
            let mut identity_on_the_right = merged.clone();
            identity_on_the_right.merge(&TagSketch::identity());
            assert!(
                identity_on_the_right.agrees(merged),
                "{label}: identity on the right changed the fold"
            );
            let mut identity_on_the_left = TagSketch::identity();
            identity_on_the_left.merge(merged);
            assert!(
                identity_on_the_left.agrees(merged),
                "{label}: identity on the left changed the fold"
            );
        }

        // The identity is a property of the merge, not of one compression
        // setting: repeat it at a non-default compression in both directions.
        // `agrees` does not compare compression, so the compression each side
        // keeps is asserted explicitly below.
        let mut off_default = TagSketch::with_compression(137.0);
        for value in &union {
            off_default.add(*value);
        }
        let mut off_default_identity_on_the_right = off_default.clone();
        off_default_identity_on_the_right.merge(&TagSketch::identity());
        assert!(
            off_default_identity_on_the_right.agrees(&off_default),
            "compression 137: identity on the right changed the fold"
        );
        let mut off_default_identity_on_the_left = TagSketch::identity();
        off_default_identity_on_the_left.merge(&off_default);
        assert!(
            off_default_identity_on_the_left.agrees(&off_default),
            "compression 137: identity on the left changed the fold"
        );
        assert_eq!(
            off_default_identity_on_the_left.digest.compression(),
            aiperf_core::model::report::sketch::DEFAULT_COMPRESSION,
            "an empty accumulator keeps its own compression when it adopts a shard's values"
        );
        assert_eq!(
            off_default_identity_on_the_right.digest.compression(),
            137.0,
            "merging the identity in must keep the shard's compression"
        );
    }

    /// The sketch path reuses one store as a single-record scratch and resets it
    /// in place after each harvest. That reset keeps the interner and list
    /// allocations, so it must still drop every row-addressed value: a record
    /// whose categorical or list columns survived into the next record would
    /// silently re-attribute that record's dimensions.
    #[test]
    fn sketch_scratch_reset_drops_every_row_addressed_value() {
        let mut store: ColumnStore =
            ColumnStore::with_storage_mode(MetricsStorageMode::Sketch { compression: 100.0 });
        let mut record = RecordIngest::minimal(0, 10, Phase::Profiling);
        record.phase_index = Some(0);
        record.worker_id = Some("worker-0".to_owned());
        record.conversation_id = Some("conversation-0".to_owned());
        record.first_token_ns = Some(5);
        record.gaps_ns = vec![1, 2, 3];
        store.prepare_request_slots(1);
        store.insert_record_at(0, &record);
        store.harvest_row_to_sketch(0, Phase::Profiling, Some(0));
        store.clear_rows();

        assert_eq!(store.row_count(), 0);
        assert_eq!(store.record_count(), 0);
        assert!(store.start_ns().is_empty());
        assert!(store.end_ns().is_empty());
        assert!(store.phase_code(Phase::Profiling).is_none());
        assert!(store.correlation_ids().is_empty());
        assert!(store.worker_ids().is_empty());
        assert!(store.conversation_ids().is_empty());
        assert!(store.inference_dimensions().is_empty());
        for tag in store.numeric_tags().collect::<Vec<_>>() {
            assert!(
                store
                    .numeric_column(tag)
                    .is_some_and(NumericColumn::is_empty),
                "{tag:?} retained rows across the sketch scratch reset"
            );
        }
        let ragged = store
            .ragged_column(MetricTagId::InterChunkLatency)
            .expect("the record carried inter-chunk gaps");
        assert!(ragged.values().is_empty());
        assert!(ragged.lengths().is_empty());
    }

    /// `tool_call_count` is gated on the record's actual transport
    /// route, so it is written only for WebSocket-delivered records and never
    /// presented as a blank column on HTTP or gRPC runs.
    #[test]
    fn tool_call_count_is_written_only_for_websocket_delivered_records() {
        use crate::metrics::accumulator::MetricsAccumulator;
        use aiperf_core::model::exchange::dispatch::TransportRoute;
        use aiperf_core::model::metrics::accumulator::MetricsConfig;

        for (route, expected) in [
            (Some(TransportRoute::Websocket), true),
            (Some(TransportRoute::HttpSse), false),
            (None, false),
        ] {
            let mut accumulator = MetricsAccumulator::with_config(MetricsConfig::default());
            let mut record = RecordIngest::minimal(10, 100, Phase::Profiling);
            // A record with no content boundary is `Empty`, which takes the
            // store's unsuccessful branch where no per-record metric is written.
            record.last_content_ns = Some(90);
            record.transport.actual_route = route;
            record.tool_call_count = Some(2);
            accumulator.process_record(&record);
            let written = accumulator
                .column_store()
                .numeric_column(MetricTagId::ToolCallCount)
                .and_then(|column| column.get(0))
                .is_some();
            assert_eq!(written, expected, "route {route:?}");
        }
    }

    // `ColumnStore::outcome` and `Outcome::of_record` classify the same request
    // from different inputs -- stored columns versus the record itself -- because
    // a merged partition has no `RecordIngest` to re-read. Nothing but this test
    // holds them together.
    #[test]
    fn outcome_matches_record_classification_for_every_terminal_state() {
        use aiperf_core::model::metrics::ingest::RecordIngest;
        use aiperf_core::model::metrics::window::Phase;

        let complete = || {
            let mut record = RecordIngest::minimal(0, 100, Phase::Profiling);
            record.first_token_ns = Some(10);
            record.tokens.output = Some(4);
            record.tokens.requested_output = Some(4);
            record
        };
        let mut empty = complete();
        empty.first_token_ns = None;
        empty.tokens.output = None;
        let mut truncated = complete();
        truncated.tokens.requested_output = Some(16);
        let mut failed = complete();
        failed.errored = true;
        let mut canceled = complete();
        canceled.canceled = true;
        let mut primer = complete();
        primer.first_token_ns = None;
        primer.tokens.output = None;
        primer.asked_for_one_token = true;
        // A negative first-token timestamp is outside the measurement domain
        // even when the retained response end (last content) is positive.
        let mut negative_first_token = RecordIngest::minimal(0, 10, Phase::Profiling);
        negative_first_token.first_token_ns = Some(-1);
        negative_first_token.last_content_ns = Some(5);
        negative_first_token.tokens.output = Some(4);
        let mut reversed = complete();
        reversed.start_ns = 100;
        reversed.end_ns = 50;

        let records = [
            complete(),
            empty,
            truncated,
            failed,
            canceled,
            primer,
            negative_first_token,
            reversed,
        ];
        let mut store = ColumnStore::<RaggedSeries>::new();
        for record in &records {
            let row = store.push_record(record);
            assert_eq!(
                store.outcome(row),
                Outcome::of_record(record),
                "row {row} disagrees with the record classification"
            );
        }
        // The inputs really do reach five distinct states, so the assertion
        // above is not trivially satisfied by everything being `Complete`.
        let seen = (0..records.len())
            .map(|row| store.outcome(row))
            .collect::<Vec<_>>();
        assert_eq!(
            seen,
            vec![
                Outcome::Complete,
                Outcome::Empty,
                Outcome::Truncated,
                Outcome::Failed,
                Outcome::Canceled,
                Outcome::Complete,
                Outcome::Failed,
                Outcome::Failed,
            ]
        );
        assert!(
            !store.is_empty_response(5),
            "a one-token primer is answered"
        );
    }

    // OutputTokenCount and OutputSequenceLength look inconsistent about a
    // literal zero (one suppresses it, one keeps it), but this is a verified
    // byte-exact port of Python's own asymmetric guards, not a bug --
    // `OutputTokenCountMetric._parse_record` raises `NoMetricValue` on
    // `not record.token_counts.output` (falsy: `None` *or* `0`), while
    // `OutputSequenceLengthMetric._parse_record` only raises when *both*
    // `output` and `reasoning` are `None`, treating an explicit `0` as a real
    // value once either field is present. This test pins that asymmetry so a
    // future "fix" doesn't quietly break Python parity.
    #[test]
    fn output_token_count_suppresses_zero_but_output_sequence_length_keeps_it() {
        use aiperf_core::model::metrics::ingest::RecordIngest;
        use aiperf_core::model::metrics::window::Phase;

        let mut record = RecordIngest::minimal(0, 100, Phase::Profiling);
        record.first_token_ns = Some(10);
        record.tokens.output = Some(0);
        record.tokens.requested_output = Some(0);

        let mut store = ColumnStore::<RaggedSeries>::new();
        let row = store.push_record(&record);

        assert_eq!(store.metric_f64(row, MetricTagId::OutputTokenCount), None);
        assert_eq!(
            store.metric_f64(row, MetricTagId::OutputSequenceLength),
            Some(0.0)
        );
    }

    // The outcome eligibility decision also governs raw count/latency values;
    // an empty HTTP 200 is an error just like the Python oracle, even when the
    // transport itself did not set an error marker. Cancellation keeps the
    // same classification. Effective latency is exempt from this gate: it
    // follows issuer-tick availability (every fixture here sets `admit_ns`),
    // so every outcome carries it.
    #[test]
    fn raw_metrics_eligibility_matches_every_outcome() {
        use aiperf_core::model::metrics::ingest::RecordIngest;
        use aiperf_core::model::metrics::window::Phase;

        let complete = || {
            let mut record = RecordIngest::minimal(100, 200, Phase::Profiling);
            record.admit_ns = Some(50);
            record.first_token_ns = Some(110);
            record.tokens.output = Some(4);
            record.tokens.requested_output = Some(4);
            record
        };
        let mut empty = complete();
        empty.first_token_ns = None;
        empty.tokens.output = None;
        let mut usage_only = empty.clone();
        usage_only.tokens.output = Some(5);
        let mut non_token_content = empty.clone();
        non_token_content.last_content_ns = Some(150);
        non_token_content.tokens.requested_output = None;
        let mut non_token_zero_output = non_token_content.clone();
        non_token_zero_output.tokens.output = Some(0);
        non_token_zero_output.tokens.requested_output = Some(4);
        let mut truncated = complete();
        truncated.tokens.requested_output = Some(16);
        let mut failed = complete();
        failed.errored = true;
        let mut canceled = complete();
        canceled.canceled = true;

        for (record, outcome, is_success) in [
            (complete(), Outcome::Complete, true),
            (non_token_content, Outcome::Complete, true),
            (non_token_zero_output, Outcome::Complete, true),
            (empty, Outcome::Empty, false),
            (usage_only, Outcome::Empty, false),
            (truncated, Outcome::Truncated, true),
            (failed, Outcome::Failed, false),
            (canceled, Outcome::Canceled, false),
        ] {
            let mut store = ColumnStore::<RaggedSeries>::new();
            let row = store.push_record(&record);
            assert_eq!(Outcome::of_record(&record), outcome);
            assert_eq!(store.outcome(row), outcome);
            assert_eq!(outcome.is_success(), is_success);
            assert_eq!(
                store.metric_f64(row, MetricTagId::RequestCount),
                is_success.then_some(1.0),
                "{outcome:?}"
            );
            assert_eq!(
                store.metric_f64(row, MetricTagId::ErrorRequestCount),
                (!is_success).then_some(1.0),
                "{outcome:?}"
            );
            assert_eq!(
                store.metric_f64(row, MetricTagId::RequestLatency).is_some(),
                is_success,
                "{outcome:?}"
            );
            assert!(
                store
                    .metric_f64(row, MetricTagId::EffectiveLatency)
                    .is_some(),
                "{outcome:?}"
            );
        }
    }

    #[test]
    fn effective_latency_follows_last_response_not_transport_terminal() {
        let mut record = RecordIngest::minimal(1_000_000, 20_000_000, Phase::Profiling);
        record.admit_ns = Some(0);
        record.first_token_ns = Some(5_000_000);
        record.last_content_ns = Some(8_000_000);
        record.http.last_response_ns = Some(11_000_000);
        for (raw_end, content_end, expected_ms) in [
            (Some(11_000_000), Some(8_000_000), 12.0),
            (None, Some(8_000_000), 8.0),
            (None, None, 20.0),
        ] {
            record.http.last_response_ns = raw_end;
            record.last_content_ns = content_end;
            let mut store = ColumnStore::<RaggedSeries>::new();
            let row = store.push_record(&record);
            assert_eq!(
                store.metric_f64(row, MetricTagId::CreditToStartLatency),
                Some(1.0)
            );
            assert_eq!(
                store.metric_f64(row, MetricTagId::EffectiveLatency),
                Some(expected_ms)
            );
            assert_eq!(record.end_ns, 20_000_000);
        }
    }

    /// The pinned oracle derives effective latency without a validity filter.
    /// With no response or content frame, error completion is the end witness.
    #[test]
    fn error_outcomes_contribute_effective_latency_at_their_end() {
        // Failed, Canceled, and Empty (no content frames): all non-success.
        for (errored, canceled) in [(true, false), (false, true), (false, false)] {
            let mut record = RecordIngest::minimal(1_000_000, 20_000_000, Phase::Profiling);
            record.admit_ns = Some(0);
            record.errored = errored;
            record.canceled = canceled;
            let mut store = ColumnStore::<RaggedSeries>::new();
            let row = store.push_record(&record);
            assert_eq!(
                store.metric_f64(row, MetricTagId::CreditToStartLatency),
                Some(1.0),
                "credit-to-start already covers non-success rows"
            );
            assert_eq!(
                store.metric_f64(row, MetricTagId::EffectiveLatency),
                Some(20.0),
                "oracle includes non-success rows at their end: errored={errored} canceled={canceled}"
            );
        }
    }

    #[test]
    fn metric_overrides_cannot_change_outcome_or_request_counts() {
        use aiperf_core::model::metrics::ingest::RecordIngest;
        use aiperf_core::model::metrics::window::Phase;

        let mut empty = RecordIngest::minimal(100, 200, Phase::Profiling);
        empty.metric_overrides = vec![
            (MetricTagId::RequestCount, MetricValue::Finite(1.0)),
            (MetricTagId::ErrorRequestCount, MetricValue::Absent),
        ];
        let mut store = ColumnStore::<RaggedSeries>::new();
        let empty_row = store.push_record(&empty);
        assert_eq!(store.outcome(empty_row), Outcome::Empty);
        assert_eq!(store.metric_f64(empty_row, MetricTagId::RequestCount), None);
        assert_eq!(
            store.metric_f64(empty_row, MetricTagId::ErrorRequestCount),
            Some(1.0)
        );

        let mut non_token_content = RecordIngest::minimal(300, 400, Phase::Profiling);
        non_token_content.last_content_ns = Some(350);
        non_token_content.metric_overrides = vec![
            (MetricTagId::RequestCount, MetricValue::Absent),
            (MetricTagId::ErrorRequestCount, MetricValue::Finite(1.0)),
        ];
        let content_row = store.push_record(&non_token_content);
        assert_eq!(store.outcome(content_row), Outcome::Complete);
        assert_eq!(
            store.metric_f64(content_row, MetricTagId::RequestCount),
            Some(1.0)
        );
        assert_eq!(
            store.metric_f64(content_row, MetricTagId::ErrorRequestCount),
            None
        );

        let mut complete = RecordIngest::minimal(500, 600, Phase::Profiling);
        complete.first_token_ns = Some(510);
        complete.tokens.output = Some(4);
        complete.tokens.requested_output = Some(4);
        complete.metric_overrides = vec![(
            MetricTagId::RequestedOutputSequenceLength,
            MetricValue::Finite(10.0),
        )];
        let complete_row = store.push_record(&complete);
        assert_eq!(store.outcome(complete_row), Outcome::Complete);
        assert_eq!(
            store.metric_f64(complete_row, MetricTagId::RequestedOutputSequenceLength),
            Some(4.0)
        );
    }

    #[derive(Serialize)]
    struct PositionalColumnStore<'a> {
        occupied: &'a Vec<bool>,
        occupied_count: usize,
        start_ns: &'a Vec<f64>,
        end_ns: &'a Vec<f64>,
        generation_start_ns: &'a Vec<f64>,
        observed_output_sequence_length: &'a Vec<f64>,
        session_nums: &'a Vec<u64>,
        turn_indices: &'a Vec<u32>,
        phase_codes: &'a Vec<u32>,
        correlation_codes: &'a Vec<u32>,
        dimension_codes: &'a Vec<u32>,
        worker_codes: &'a Vec<Option<u32>>,
        conversation_codes: &'a Vec<Option<u32>>,
        errored: &'a Vec<bool>,
        canceled: &'a Vec<bool>,
        phases: &'a CategoryInterner<Phase>,
        correlations: &'a CategoryInterner<String>,
        dimensions: &'a CategoryInterner<ModelEndpoint>,
        workers: &'a CategoryInterner<String>,
        conversations: &'a CategoryInterner<String>,
        numeric: &'a Vec<Option<NumericColumn>>,
        numeric_present: &'a Vec<MetricTagId>,
        ragged: &'a Vec<Option<RaggedSeries>>,
        ragged_present: &'a Vec<MetricTagId>,
        sketch: &'a Option<SketchColumns>,
        ingested_total: u64,
    }

    impl<'a> From<&'a ColumnStore> for PositionalColumnStore<'a> {
        fn from(store: &'a ColumnStore) -> Self {
            Self {
                occupied: &store.occupied,
                occupied_count: store.occupied_count,
                start_ns: &store.start_ns,
                end_ns: &store.end_ns,
                generation_start_ns: &store.generation_start_ns,
                observed_output_sequence_length: &store.observed_output_sequence_length,
                session_nums: &store.session_nums,
                turn_indices: &store.turn_indices,
                phase_codes: &store.phase_codes,
                correlation_codes: &store.correlation_codes,
                dimension_codes: &store.dimension_codes,
                worker_codes: &store.worker_codes,
                conversation_codes: &store.conversation_codes,
                errored: &store.errored,
                canceled: &store.canceled,
                phases: &store.phases,
                correlations: &store.correlations,
                dimensions: &store.dimensions,
                workers: &store.workers,
                conversations: &store.conversations,
                numeric: &store.numeric,
                numeric_present: &store.numeric_present,
                ragged: &store.ragged,
                ragged_present: &store.ragged_present,
                sketch: &store.sketch,
                ingested_total: store.ingested_total,
            }
        }
    }

    #[test]
    fn positional_messagepack_without_response_end_is_rejected() {
        let mut store = ColumnStore::new();
        store.push_record(&RecordIngest::minimal(10, 20, Phase::Profiling));
        let bytes = rmp_serde::to_vec(&PositionalColumnStore::from(&store))
            .expect("encode positional shape");

        // Same-version partitions must carry the actual response boundary.
        // A positional shape without it cannot silently substitute the terminal.
        assert!(rmp_serde::from_slice::<ColumnStore>(&bytes).is_err());
    }

    #[test]
    fn reference_effective_column_survives_sparse_partition_append_and_shift() {
        let mut record = RecordIngest::minimal(10_000_000, 50_000_000, Phase::Profiling);
        record.admit_ns = Some(7_000_000);
        record.errored = true;
        record.http.agentx_metadata_end_offset_ns = Some(0);
        let mut source = ColumnStore::new();
        source.insert_record_at(2, &record);
        assert_eq!(source.agentx_effective_latency_column().get(0), None);
        assert_eq!(source.agentx_effective_latency_column().get(2), Some(3.0));
        assert_eq!(
            source
                .numeric_column(MetricTagId::EffectiveLatency)
                .unwrap()
                .get(2),
            Some(43.0)
        );

        let bytes = rmp_serde::to_vec(&source).unwrap();
        let decoded: ColumnStore = rmp_serde::from_slice(&bytes).unwrap();
        let mut appended = ColumnStore::new();
        appended.append_store(&decoded);
        appended.append_store(&decoded);
        assert_eq!(appended.row_count(), 6);
        for row in [0, 1, 3, 4] {
            assert_eq!(appended.agentx_effective_latency_column().get(row), None);
        }
        for row in [2, 5] {
            assert_eq!(
                appended.agentx_effective_latency_column().get(row),
                Some(3.0)
            );
        }
        appended.shift_timeline(1_000_000).unwrap();
        assert_eq!(appended.agentx_effective_latency_column().get(5), Some(3.0));
        assert_eq!(
            appended
                .numeric_column(MetricTagId::EffectiveLatency)
                .unwrap()
                .get(5),
            Some(43.0)
        );
        appended.clear_rows();
        assert!(
            appended
                .agentx_effective_latency_column()
                .values()
                .is_empty()
        );
        record.admit_ns = None;
        appended.push_record(&record);
        assert_eq!(appended.agentx_effective_latency_column().get(0), None);
    }

    #[test]
    fn reference_effective_sketch_survives_clear_merge_and_partition() {
        let mode = MetricsStorageMode::Sketch { compression: 100.0 };
        let mut left: ColumnStore = ColumnStore::with_storage_mode(mode);
        let mut right = ColumnStore::with_storage_mode(mode);
        for (store, offset, phase_index) in [(&mut left, 0, 2), (&mut right, 20_000_000, 7)] {
            let mut record = RecordIngest::minimal(10_000_000, 50_000_000, Phase::Profiling);
            record.admit_ns = Some(7_000_000);
            record.errored = true;
            record.http.agentx_metadata_end_offset_ns = Some(offset);
            let row = store.push_record(&record);
            store.harvest_row_to_sketch(row, Phase::Profiling, Some(phase_index));
            store.clear_rows();
        }
        left.append_store(&right);
        left.compress_sketches();
        let bytes = rmp_serde::to_vec(&left).unwrap();
        let decoded: ColumnStore = rmp_serde::from_slice(&bytes).unwrap();
        let sketches = decoded.sketch().unwrap();
        let reference = sketches
            .resolve_agentx_effective_latency(Some(Phase::Profiling), None)
            .unwrap();
        assert_eq!(reference.count, 2);
        assert_eq!(reference.sum, 26.0);
        assert_eq!(reference.min, 3.0);
        assert_eq!(reference.max, 23.0);
        assert_eq!(
            sketches
                .resolve_agentx_effective_latency(None, None)
                .unwrap()
                .sum,
            26.0
        );
        assert_eq!(
            sketches
                .resolve_agentx_effective_latency(Some(Phase::Profiling), Some(2))
                .unwrap()
                .sum,
            3.0
        );
        assert_eq!(
            sketches
                .resolve_agentx_effective_latency(Some(Phase::Profiling), Some(7))
                .unwrap()
                .sum,
            23.0
        );
        let native = sketches
            .resolve(Some(Phase::Profiling), None, MetricTagId::EffectiveLatency)
            .unwrap();
        assert_eq!(native.count, 2);
        assert_eq!(native.sum, 86.0);
    }

    #[test]
    fn coverage_ratio_reflects_the_latest_signal_relative_to_phase_start() {
        let mut store = ColumnStore::new();
        // Phase starts at t=0ns, duration 10s (10e9 ns). A record's first
        // token arrives at t=8s -> ttft_ratio = 8/10 = 0.8.
        let mut early = RecordIngest::minimal(0, 9_000_000_000, Phase::Profiling);
        early.first_token_ns = Some(8_000_000_000);
        store.push_record(&early);

        let ctx = ExportContext::time_range(0, 10_000_000_000);
        let coverage = store
            .profile_metric_duration_coverage(&ctx, 10.0, 0.95)
            .expect("phase start and positive duration are present");
        assert!((coverage.ttft_ratio - 0.8).abs() < 1e-9);
        assert_eq!(coverage.inter_token_latency_ratio, 0.0, "no ITL signal yet");
        assert!(!coverage.passed());
    }

    #[test]
    fn coverage_ratio_passes_when_a_signal_reaches_the_required_ratio() {
        let mut store = ColumnStore::new();
        let mut late = RecordIngest::minimal(0, 9_800_000_000, Phase::Profiling);
        late.first_token_ns = Some(9_800_000_000);
        let row = store.push_record(&late);
        store.set_metric_f64(row, MetricTagId::InterTokenLatency, 20.0);

        let ctx = ExportContext::time_range(0, 10_000_000_000);
        let coverage = store
            .profile_metric_duration_coverage(&ctx, 10.0, 0.95)
            .unwrap();
        assert!(coverage.ttft_ratio >= 0.95);
        assert!(coverage.inter_token_latency_ratio >= 0.95, "{coverage:?}");
        assert!(coverage.passed());
    }

    #[test]
    fn coverage_ratio_ignores_records_outside_the_masked_window() {
        let mut store = ColumnStore::new();
        // This record's start (t=20s) falls outside the [0, 10s) window, so it
        // must not count toward the window's coverage even though its own
        // first-token timestamp would otherwise read as "late".
        let mut outside = RecordIngest::minimal(20_000_000_000, 29_000_000_000, Phase::Profiling);
        outside.first_token_ns = Some(29_000_000_000);
        store.push_record(&outside);

        let ctx = ExportContext::time_range(0, 10_000_000_000);
        let coverage = store
            .profile_metric_duration_coverage(&ctx, 10.0, 0.95)
            .unwrap();
        assert_eq!(coverage.ttft_ratio, 0.0);
    }

    #[test]
    fn coverage_ratio_none_without_a_measurable_window_or_duration() {
        let store = ColumnStore::new();
        // No start_ns on the context -> unmeasurable.
        assert!(
            store
                .profile_metric_duration_coverage(
                    &ExportContext::phase(Phase::Profiling),
                    10.0,
                    0.95
                )
                .is_none()
        );
        // Non-positive duration -> unmeasurable.
        assert!(
            store
                .profile_metric_duration_coverage(
                    &ExportContext::time_range(0, 10_000_000_000),
                    0.0,
                    0.95
                )
                .is_none()
        );
    }

    #[test]
    fn numeric_column_preserves_running_sum_in_row_order() {
        let mut column = NumericColumn::new();
        column.push_f64(1.0);
        column.push_absent();
        column.push_f64(3.5);
        assert_eq!(column.running_sum(), 4.5);
        assert_eq!(column.present_count(), 2);
        assert_eq!(column.get(1), None);
    }

    #[test]
    fn numeric_column_get_and_masked_values_keep_infinite_present_values() {
        // `push_f64`'s own contract: "NaN denotes absence while infinity
        // remains present." `get`/`masked_values`/`masked_sum_count` must
        // therefore filter NaN only, matching `running_sum`/`present_count`, so
        // an infinite value counts as present.
        let mut column = NumericColumn::new();
        column.push_f64(1.0);
        column.push_absent();
        column.push_f64(f64::INFINITY);
        assert_eq!(column.get(2), Some(f64::INFINITY));
        assert_eq!(
            column.masked_values(&[true, true, true]),
            vec![1.0, f64::INFINITY]
        );
        assert_eq!(
            column.masked_sum_count(&[true, true, true]),
            (f64::INFINITY, 2)
        );
    }

    #[test]
    fn replacing_a_value_updates_running_aggregates() {
        let mut column = NumericColumn::new();
        column.push_f64(1.0);
        column.push_absent();
        column.set_f64(0, 4.0);
        column.set_f64(1, 2.0);
        assert_eq!(column.running_sum(), 6.0);
        assert_eq!(column.present_count(), 2);
    }

    #[test]
    fn ragged_series_resets_grouped_cumsum_at_record_boundaries() {
        let mut series = RaggedSeries::new();
        series.add_for_record(0, &[1.0, 2.0, 3.0]);
        series.add_for_record(1, &[10.0, 20.0]);
        assert_eq!(series.grouped_cumsum(), vec![1.0, 3.0, 6.0, 10.0, 30.0]);
        assert_eq!(series.values_for_record(1), Some(&[10.0, 20.0][..]));
    }

    #[test]
    fn ragged_series_preserves_out_of_order_rows_masks_and_shifted_merge() {
        let mut series = RaggedSeries::new();
        series.prepare_rows(3);
        series.add_for_record(2, &[20.0, 21.0]);
        series.add_for_record(0, &[1.0]);

        assert_eq!(series.values(), &[20.0, 21.0, 1.0]);
        assert_eq!(series.values_for_record(0), Some(&[1.0][..]));
        assert_eq!(series.values_for_record(1), None);
        assert_eq!(series.values_for_record(2), Some(&[20.0, 21.0][..]));
        // Consumption is ascending by slot, not by insertion. Row 2 was added
        // before row 0 -- completion order within one worker -- but a merged
        // series re-adds rows `0..n` and so would have walked them the other
        // way, giving a different float sum for the same records depending only
        // on the worker-group topology.
        assert_eq!(series.record_indices().collect::<Vec<_>>(), vec![0, 2, 2]);
        assert_eq!(
            series.values_for_mask(&[true, false, true]),
            vec![1.0, 20.0, 21.0]
        );
        // Storage is unchanged: `values` stays in insertion order and
        // `append_order` remains the insertion record. Only consumption is
        // canonical.
        assert_eq!(series.values(), &[20.0, 21.0, 1.0]);
        let replay = series.replay().unwrap();
        assert_eq!(replay.offsets, &[2, 0, 0]);
        assert_eq!(replay.lengths, &[1, 0, 2]);
        assert_eq!(replay.append_order, &[2, 0]);

        let mut merged = RaggedSeries::new();
        merged.add_for_record(0, &[7.0]);
        merged.append_shifted(&series, 1, 3);
        assert_eq!(merged.values_for_record(1), Some(&[1.0][..]));
        assert_eq!(merged.values_for_record(2), None);
        assert_eq!(merged.values_for_record(3), Some(&[20.0, 21.0][..]));
        assert_eq!(
            merged.record_indices().collect::<Vec<_>>(),
            vec![0, 1, 3, 3]
        );
    }

    #[test]
    #[should_panic(expected = "range end index")]
    fn ragged_mask_gather_checks_restored_slices_before_reserving() {
        let mut series = RaggedSeries::new();
        series.add_for_record(0, &[1.0]);
        let mut encoded = serde_json::to_value(&series).unwrap();
        encoded["lengths"][0] = serde_json::json!(usize::MAX);
        let restored: RaggedSeries = serde_json::from_value(encoded).unwrap();

        // An unchecked reservation would panic with "capacity overflow" instead.
        // Use that safe boundary rather than attempting an enormous allocation.
        restored.values_for_mask(&[true]);
    }

    #[test]
    fn ragged_mask_gather_skips_excluded_inconsistent_restored_rows() {
        let mut series = RaggedSeries::new();
        series.add_for_record(0, &[1.0, 2.0]);
        series.add_for_record(1, &[3.0]);
        series.add_for_record(2, &[4.0]);
        let mut encoded = serde_json::to_value(&series).unwrap();
        // Row 1 now points far outside `values`; slicing it would panic.
        encoded["offsets"][1] = serde_json::json!(1_000);
        encoded["lengths"][1] = serde_json::json!(usize::MAX);
        let restored: RaggedSeries = serde_json::from_value(encoded).unwrap();

        assert_eq!(
            restored.values_for_mask(&[true, false, true]),
            vec![1.0, 2.0, 4.0]
        );
        assert!(restored.values_for_mask(&[false, false, false]).is_empty());
    }

    #[test]
    #[should_panic(expected = "range start index 2 out of range for slice of length 1")]
    fn ragged_mask_gather_checks_restored_empty_slices_before_returning() {
        let mut series = RaggedSeries::new();
        series.add_for_record(0, &[1.0]);
        let mut encoded = serde_json::to_value(&series).unwrap();
        encoded["lengths"][0] = serde_json::json!(0);
        encoded["offsets"][0] = serde_json::json!(2);
        let restored: RaggedSeries = serde_json::from_value(encoded).unwrap();

        restored.values_for_mask(&[true]);
    }

    #[cfg(target_pointer_width = "32")]
    #[test]
    #[should_panic(expected = "selected ragged values exceed addressable capacity")]
    fn ragged_mask_gather_rejects_restored_alias_count_overflow() {
        let rows = 1 << 12;
        let width = 1 << 20;
        // All slices are valid aliases of only 8 MiB of backing values, but
        // their combined element count overflows usize on a 32-bit target.
        let encoded = serde_json::to_vec(&RaggedSeries {
            values: vec![1.0; width],
            offsets: vec![0; rows],
            lengths: vec![width; rows],
            append_order: (0..rows).collect(),
            present: vec![true; rows],
        })
        .unwrap();
        let restored: RaggedSeries = serde_json::from_slice(&encoded).unwrap();

        restored.values_for_mask(&vec![true; rows]);
    }

    #[test]
    fn ragged_mask_gather_preserves_bits_for_sparse_short_and_long_masks() {
        let mut series = RaggedSeries::new();
        series.prepare_rows(6);
        series.add_for_record(5, &[f64::NEG_INFINITY, f64::INFINITY]);
        series.add_for_record(2, &[f64::from_bits(0x7ff8_0000_0000_0042), -0.0, 0.0]);
        series.add_for_record(0, &[1.0, -1.0]);
        series.add_for_record(3, &[]);
        let original: Vec<_> = series
            .values()
            .iter()
            .map(|value| value.to_bits())
            .collect();

        for mask_len in 0..=8 {
            for selected_rows in 0_u16..(1 << mask_len) {
                let mask: Vec<_> = (0..mask_len)
                    .map(|row| selected_rows & (1 << row) != 0)
                    .collect();
                let expected: Vec<_> = (0..mask_len)
                    .filter(|&row| mask[row])
                    .filter_map(|row| series.values_for_record(row))
                    .flatten()
                    .map(|value| value.to_bits())
                    .collect();
                let actual: Vec<_> = series
                    .values_for_mask(&mask)
                    .iter()
                    .map(|value| value.to_bits())
                    .collect();
                assert_eq!(actual, expected, "mask {mask:?}");
            }
        }
        assert_eq!(
            series
                .values()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            original
        );
    }

    // The same records give the same masked value sequence whether they were
    // ingested in completion order by one worker or appended slot-by-slot from
    // a merge. Companion to the sketch fold's key-ordered iteration: fixing
    // either path alone leaves the other order-unstable.
    #[test]
    fn masked_values_are_identical_under_both_ingest_topologies() {
        let rows: [(usize, &[f64]); 4] = [
            (3, &[30.0, 31.0]),
            (0, &[1.0]),
            (2, &[20.0]),
            (1, &[10.0, 11.0, 12.0]),
        ];

        // One worker, completion order.
        let mut single = RaggedSeries::new();
        single.prepare_rows(4);
        for (row, values) in rows {
            single.add_for_record(row, values);
        }

        // Four shards merged, each contributing its own row.
        let mut merged = RaggedSeries::new();
        merged.prepare_rows(4);
        for (row, values) in rows {
            let mut shard = RaggedSeries::new();
            shard.prepare_rows(1);
            shard.add_for_record(0, values);
            merged.append_shifted(&shard, row, 1);
        }

        let mask = [true; 4];
        assert_eq!(single.values_for_mask(&mask), merged.values_for_mask(&mask));
        assert_eq!(
            single.values_for_mask(&mask).iter().sum::<f64>(),
            merged.values_for_mask(&mask).iter().sum::<f64>()
        );
        assert_eq!(
            single.record_indices().collect::<Vec<_>>(),
            merged.record_indices().collect::<Vec<_>>()
        );
        assert_eq!(single.grouped_cumsum(), merged.grouped_cumsum());
    }

    #[test]
    fn categorical_codes_follow_first_appearance() {
        let mut interner = CategoryInterner::default();
        assert_eq!(interner.intern("b".to_string()), 0);
        assert_eq!(interner.intern("a".to_string()), 1);
        assert_eq!(interner.intern("b".to_string()), 0);
        assert_eq!(interner.values(), &["b".to_string(), "a".to_string()]);
    }

    #[test]
    fn borrowed_interning_clones_new_values_once_and_existing_values_never() {
        #[derive(Debug)]
        struct CloneCounted {
            identity: &'static str,
            clones: std::rc::Rc<std::cell::Cell<usize>>,
        }

        impl Clone for CloneCounted {
            fn clone(&self) -> Self {
                self.clones.set(self.clones.get() + 1);
                Self {
                    identity: self.identity,
                    clones: std::rc::Rc::clone(&self.clones),
                }
            }
        }

        impl PartialEq for CloneCounted {
            fn eq(&self, other: &Self) -> bool {
                self.identity == other.identity
            }
        }

        impl Eq for CloneCounted {}

        impl Hash for CloneCounted {
            fn hash<H: Hasher>(&self, state: &mut H) {
                0_u8.hash(state);
            }
        }

        let existing_clones = std::rc::Rc::new(std::cell::Cell::new(0));
        let existing = CloneCounted {
            identity: "existing",
            clones: std::rc::Rc::clone(&existing_clones),
        };
        let new_clones = std::rc::Rc::new(std::cell::Cell::new(0));
        let new = CloneCounted {
            identity: "new",
            clones: std::rc::Rc::clone(&new_clones),
        };
        let mut interner = CategoryInterner::default();

        assert_eq!(interner.intern_ref(&existing), 0);
        assert_eq!(existing_clones.get(), 1);
        assert_eq!(interner.intern_ref(&existing), 0);
        assert_eq!(existing_clones.get(), 1);
        assert_eq!(interner.intern_ref(&new), 1);
        assert_eq!(new_clones.get(), 1);
        assert_eq!(interner.intern_ref(&existing), 0);
        assert_eq!(interner.intern_ref(&new), 1);
        assert_eq!((existing_clones.get(), new_clones.get()), (1, 1));
    }

    #[test]
    fn record_metadata_dimensions_are_row_aligned_and_queryable() {
        let mut store = ColumnStore::new();
        let mut first = RecordIngest::minimal(10, 30, Phase::Profiling);
        first.session_num = 7;
        first.turn_index = 0;
        first.worker_id = Some("worker-b".to_string());
        first.conversation_id = Some("conversation-1".to_string());
        first.dimensions = ModelEndpoint {
            endpoint_url: Some("https://endpoint-b/v1/chat/completions".to_string()),
            model: Some("model-b".to_string()),
        };
        let mut second = RecordIngest::minimal(40, 60, Phase::Profiling);
        second.session_num = 7;
        second.turn_index = 1;
        second.worker_id = Some("worker-a".to_string());
        second.conversation_id = Some("conversation-1".to_string());
        let third = RecordIngest::minimal(70, 90, Phase::Warmup);
        store.push_record(&first);
        store.push_record(&second);
        store.push_record(&third);

        assert_eq!(store.session_nums(), &[7, 7, 0]);
        assert_eq!(store.turn_indices(), &[0, 1, 0]);
        assert_eq!(store.worker_ids(), &["worker-b", "worker-a"]);
        assert_eq!(store.conversation_ids(), &["conversation-1"]);
        assert_eq!(store.inference_dimensions()[0], first.dimensions);
        assert_eq!(
            store.mask_for_inference_dimensions(&first.dimensions),
            vec![true, false, false]
        );
        assert_eq!(store.mask_for_session(7), vec![true, true, false]);
        assert_eq!(store.mask_for_turn(1), vec![false, true, false]);
        assert_eq!(store.mask_for_worker("worker-a"), vec![false, true, false]);
        assert_eq!(
            store.mask_for_conversation("conversation-1"),
            vec![true, true, false]
        );
        assert_eq!(store.mask_for_worker("missing"), vec![false, false, false]);
    }

    #[test]
    fn absolute_request_indices_select_column_slots_without_append_order() {
        let mut store = ColumnStore::new();
        let late = RecordIngest::minimal(30, 40, Phase::Profiling);
        let early = RecordIngest::minimal(10, 20, Phase::Profiling);
        store.insert_record_at(2, &late);
        store.insert_record_at(0, &early);

        assert_eq!(store.row_count(), 3);
        assert_eq!(store.record_count(), 2);
        assert_eq!(store.start_ns()[0], 10.0);
        assert!(store.start_ns()[1].is_nan());
        assert_eq!(store.start_ns()[2], 30.0);
        assert_eq!(
            store.mask_for(&ExportContext::phase(Phase::Profiling)),
            vec![true, false, true]
        );
    }

    #[test]
    fn records_are_append_only_and_columns_stay_aligned() {
        let mut store = ColumnStore::new();
        let first = store.push_record(&RecordIngest::minimal(10, 30, Phase::Warmup));
        let second = store.push_record(&RecordIngest::minimal(40, 60, Phase::Profiling));
        assert_eq!((first, second), (0, 1));
        assert!(store.numeric_tags().all(|tag| {
            store
                .numeric_column(tag)
                .is_some_and(|column| column.len() == 2)
        }));
    }

    #[test]
    fn ordinal_merge_preserves_sparse_slots_categories_and_ragged_values() {
        let mut left = ColumnStore::new();
        let mut right = ColumnStore::new();
        left.prepare_request_slots(9);
        right.prepare_request_slots(12);
        let mut first = RecordIngest::minimal(10, 30, Phase::Warmup);
        first.worker_id = Some("left".into());
        first.set_token_arrivals(&[15, 20]);
        left.insert_record_at(7, &first);
        let mut second = RecordIngest::minimal(40, 70, Phase::Profiling);
        second.worker_id = Some("right".into());
        second.correlation_id = "second".into();
        second.turn_index = 3;
        second.set_token_arrivals(&[45, 55, 65]);
        right.insert_record_at(2, &second);
        right
            .numeric_column_or_insert(MetricTagId::RequestLatency, 12)
            .set_f64(2, f64::INFINITY);
        left.merge_ordinals(&right).unwrap();
        assert_eq!(left.row_count(), 12);
        assert_eq!(left.record_count(), 2);
        assert_eq!(left.ingested_count(), 2);
        assert_eq!(left.start_ns()[2], 40.0);
        assert_eq!(left.start_ns()[7], 10.0);
        assert!(left.start_ns()[0].is_nan());
        assert!(left.start_ns()[11].is_nan());
        assert_eq!(left.turn_indices()[2], 3);
        assert_eq!(
            left.mask_for_worker("right").iter().filter(|v| **v).count(),
            1
        );
        assert!(left.mask_for_worker("right")[2]);
        assert_eq!(
            left.numeric_column(MetricTagId::RequestLatency)
                .unwrap()
                .get(2),
            Some(f64::INFINITY)
        );
        assert!(
            left.numeric_tags()
                .all(|tag| left.numeric_column(tag).unwrap().len() == 12)
        );
        let ragged = left.ragged_column(MetricTagId::InterChunkLatency).unwrap();
        assert_eq!(ragged.values_for_record(2), Some([10.0, 10.0].as_slice()));
        assert_eq!(ragged.values_for_record(7), Some([5.0].as_slice()));
        assert_eq!(ragged.record_indices().collect::<Vec<_>>(), vec![2, 2, 7]);
        let before = rmp_serde::to_vec(&left).unwrap();
        assert_eq!(
            left.merge_ordinals(&right),
            Err(OrdinalMergeError::Overlap { ordinal: 2 })
        );
        assert_eq!(rmp_serde::to_vec(&left).unwrap(), before);
    }

    #[test]
    fn ordinal_merge_keeps_ragged_replay_when_later_partition_is_shorter() {
        let mut merged = ColumnStore::new();
        for row in [7, 2, 5] {
            let mut partition = ColumnStore::new();
            let mut record = RecordIngest::minimal(10, 30, Phase::Profiling);
            record.set_token_arrivals(&[15, 20, 25]);
            partition.insert_record_at(row, &record);
            merged.merge_ordinals(&partition).unwrap();
        }
        let replay = merged.inter_chunk_latency_replay().unwrap();
        assert_eq!(replay.offsets.len(), 8);
        assert_eq!(replay.lengths.len(), 8);
        let mut cursor = 0;
        for &row in replay.append_order {
            assert_eq!(replay.offsets[row], cursor);
            cursor += replay.lengths[row];
            assert_eq!(replay.lengths[row], 2);
        }
        assert_eq!(cursor, replay.values.len());
        assert_eq!(merged.record_count(), 3);
    }

    #[test]
    fn ordinal_merge_rejects_sketches_without_mutation() {
        let mut exact = ColumnStore::new();
        let sketch =
            ColumnStore::with_storage_mode(MetricsStorageMode::Sketch { compression: 100.0 });
        let before = rmp_serde::to_vec(&exact).unwrap();
        assert_eq!(
            exact.merge_ordinals(&sketch),
            Err(OrdinalMergeError::SketchStorage)
        );
        assert_eq!(rmp_serde::to_vec(&exact).unwrap(), before);
    }

    #[test]
    fn worker_stores_merge_with_numeric_categorical_and_ragged_alignment() {
        let mut left = ColumnStore::new();
        let mut left_record = RecordIngest::minimal(10, 30, Phase::Warmup);
        left_record.worker_id = Some("worker-0".to_string());
        left_record.set_token_arrivals(&[20, 25]);
        left.push_record(&left_record);

        let mut right = ColumnStore::new();
        let mut right_record = RecordIngest::minimal(40, 70, Phase::Profiling);
        right_record.worker_id = Some("worker-1".to_string());
        right_record.dimensions = ModelEndpoint {
            endpoint_url: Some("https://endpoint-a/v1/chat/completions".to_string()),
            model: Some("model-a".to_string()),
        };
        right_record.turn_index = 2;
        right_record.set_token_arrivals(&[50, 55, 63]);
        right.push_record(&right_record);

        left.append_store(&right);
        assert_eq!(left.row_count(), 2);
        assert_eq!(left.mask_for_worker("worker-1"), vec![false, true]);
        assert_eq!(
            left.mask_for_inference_dimensions(&right_record.dimensions),
            vec![false, true]
        );
        assert_eq!(left.turn_indices(), &[0, 2]);
        assert!(left.numeric_tags().all(|tag| {
            left.numeric_column(tag)
                .is_some_and(|column| column.len() == 2)
        }));
        let replay = left.inter_chunk_latency_replay().unwrap();
        assert_eq!(replay.values, &[5.0, 5.0, 8.0]);
        assert_eq!(replay.record_indices().collect::<Vec<_>>(), vec![0, 1, 1]);
        assert_eq!(replay.offsets, &[0, 1]);
    }

    #[test]
    fn worker_store_append_preserves_cancelled_exact_fold_holes() {
        let mut left = ColumnStore::new();
        left.push_record(&RecordIngest::minimal(10, 20, Phase::Profiling));

        let mut right = ColumnStore::new();
        right.insert_record_at(1, &RecordIngest::minimal(30, 40, Phase::Profiling));

        left.append_store(&right);

        assert_eq!(left.row_count(), 3);
        assert_eq!(left.record_count(), 2);
        assert_eq!(
            left.mask_for(&ExportContext::phase(Phase::Profiling)),
            vec![true, false, true]
        );
        assert_eq!(left.start_ns()[2], 30.0);
    }

    #[test]
    fn appended_rows_keep_their_own_network_rtt_and_holes_stay_unstamped() {
        let mut left = ColumnStore::new();
        left.push_record(&RecordIngest::minimal(10, 20, Phase::Profiling));
        left.stamp_network_rtt(100_000.0);

        // Slot 0 is a hole (a cancelled exact-fold dispatch).
        let mut right = ColumnStore::new();
        right.insert_record_at(1, &RecordIngest::minimal(30, 40, Phase::Profiling));
        right.stamp_network_rtt(40_000_000.0);
        assert_eq!(right.network_rtt_ns(0), None);
        assert_eq!(right.network_rtt_ns(1), Some(40_000_000.0));

        let mut unstamped = ColumnStore::new();
        unstamped.push_record(&RecordIngest::minimal(50, 60, Phase::Profiling));

        left.append_store(&right);
        left.append_store(&unstamped);
        assert_eq!(left.row_count(), 4);
        assert_eq!(left.network_rtt_ns(0), Some(100_000.0));
        assert_eq!(left.network_rtt_ns(1), None, "hole stays unstamped");
        assert_eq!(left.network_rtt_ns(2), Some(40_000_000.0));
        assert_eq!(left.network_rtt_ns(3), None);

        // A later stamp fills only the unstamped occupied row.
        left.stamp_network_rtt(7.0);
        assert_eq!(left.network_rtt_ns(0), Some(100_000.0));
        assert_eq!(left.network_rtt_ns(1), None);
        assert_eq!(left.network_rtt_ns(2), Some(40_000_000.0));
        assert_eq!(left.network_rtt_ns(3), Some(7.0));

        // The column survives the binary wire form.
        let bytes = rmp_serde::to_vec(&left).expect("encode");
        let restored: ColumnStore = rmp_serde::from_slice(&bytes).expect("decode");
        assert_eq!(restored.network_rtt_ns(2), Some(40_000_000.0));
        assert_eq!(restored.network_rtt_ns(1), None);

        left.clear_rows();
        assert_eq!(left.network_rtt_ns(0), None);
    }

    #[test]
    fn row_scoped_stamp_skips_holes_and_invalid_rtts() {
        let mut store = ColumnStore::new();
        store.insert_record_at(0, &RecordIngest::minimal(10, 20, Phase::Profiling));
        store.insert_record_at(2, &RecordIngest::minimal(30, 40, Phase::Profiling));
        store.insert_record_at(3, &RecordIngest::minimal(50, 60, Phase::Profiling));
        store.stamp_row_network_rtt(0, 5.0);
        store.stamp_row_network_rtt(1, 5.0);
        store.stamp_row_network_rtt(9, 5.0);
        store.stamp_row_network_rtt(2, 6.0);
        store.stamp_row_network_rtt(3, f64::NAN);
        store.stamp_row_network_rtt(3, 0.0);
        assert_eq!(store.network_rtt_ns(0), Some(5.0));
        assert_eq!(store.network_rtt_ns(1), None, "holes are not stamped");
        assert_eq!(store.network_rtt_ns(2), Some(6.0));
        assert_eq!(store.network_rtt_ns(3), None, "invalid RTTs are ignored");

        store.stamp_network_rtt(-1.0);
        assert_eq!(store.network_rtt_ns(3), None);
        store.stamp_network_rtt(8.0);
        assert_eq!(store.network_rtt_ns(0), Some(5.0));
        assert_eq!(store.network_rtt_ns(3), Some(8.0));

        // Filling a hole later starts unstamped.
        store.insert_record_at(1, &RecordIngest::minimal(70, 80, Phase::Profiling));
        assert_eq!(store.network_rtt_ns(1), None);

        // An invalid stamp decoded off the wire reads as absent.
        for invalid in [f64::NEG_INFINITY, f64::INFINITY, -1.0, 0.0] {
            store.network_rtt_ns[0] = invalid;
            assert_eq!(store.network_rtt_ns(0), None, "{invalid}");
        }
    }

    #[test]
    fn range_stamp_overwrites_occupied_rows_and_clamps_to_the_store() {
        let mut store = ColumnStore::new();
        store.insert_record_at(0, &RecordIngest::minimal(10, 20, Phase::Profiling));
        store.insert_record_at(2, &RecordIngest::minimal(30, 40, Phase::Profiling));
        store.insert_record_at(3, &RecordIngest::minimal(50, 60, Phase::Profiling));
        store.stamp_rows_network_rtt(0..4, 5.0);
        store.stamp_rows_network_rtt(2..99, 7.0);
        store.stamp_rows_network_rtt(0..1, f64::NAN);
        // A reversed range is deliberately exercised: it must stamp nothing.
        #[allow(clippy::reversed_empty_ranges)]
        store.stamp_rows_network_rtt(3..2, 9.0);
        store.stamp_rows_network_rtt(10..20, 9.0);
        assert_eq!(store.network_rtt_ns(0), Some(5.0));
        assert_eq!(store.network_rtt_ns(1), None, "holes are not stamped");
        assert_eq!(store.network_rtt_ns(2), Some(7.0));
        assert_eq!(store.network_rtt_ns(3), Some(7.0));
    }
    #[test]
    fn clean_and_error_counters_preserve_zero_error_absence() {
        let mut store = ColumnStore::new();
        let mut clean = RecordIngest::minimal(10, 30, Phase::Profiling);
        clean.first_token_ns = Some(20);
        store.push_record(&clean);
        assert_eq!(
            store
                .numeric_column(MetricTagId::RequestCount)
                .and_then(|column| column.get(0)),
            Some(1.0)
        );
        assert!(
            store
                .numeric_column(MetricTagId::ErrorRequestCount)
                .is_none()
        );

        let mut failed = RecordIngest::minimal(40, 60, Phase::Profiling);
        failed.errored = true;
        store.push_record(&failed);
        assert_eq!(
            store
                .numeric_column(MetricTagId::ErrorRequestCount)
                .and_then(|column| column.get(1)),
            Some(1.0)
        );
    }

    /// A fired planned abort is `Failed` at the transport but is the plan's own
    /// outcome, so it is not an error count. Exact mode reads the stored metric
    /// population and sketch mode reads the harvested one; the two must agree,
    /// or the terminal `errored`/`issued` counters depend on `--sketch-metrics`.
    #[test]
    fn planned_abort_is_not_errored_in_either_storage_mode() {
        use aiperf_core::model::metrics::ingest::AgentRecordFields;
        use aiperf_core::model::metrics::window::Phase;

        let complete = || {
            let mut record = RecordIngest::minimal(10, 100, Phase::Profiling);
            record.first_token_ns = Some(20);
            record.last_content_ns = Some(90);
            record
        };
        let failed = || {
            let mut record = RecordIngest::minimal(10, 100, Phase::Profiling);
            record.errored = true;
            record
        };
        let planned_abort = || {
            let mut record = RecordIngest::minimal(10, 100, Phase::Profiling);
            record.errored = true;
            record.canceled = true;
            record.agent = Some(Box::new(AgentRecordFields {
                compaction_expected_effect: Some("no_mutation_aborted".into()),
                ..AgentRecordFields::default()
            }));
            assert!(record.planned_abort_fired());
            record
        };

        let mut exact = ColumnStore::new();
        for record in [complete(), failed(), planned_abort()] {
            exact.push_record(&record);
        }
        assert_eq!(exact.benchmark_outcome_counts(), (1, 1));

        let mut sketch: ColumnStore = ColumnStore::with_storage_mode(MetricsStorageMode::Sketch {
            compression: aiperf_core::model::report::sketch::DEFAULT_COMPRESSION,
        });
        for record in [complete(), failed(), planned_abort()] {
            let row = sketch.push_record(&record);
            sketch.harvest_row_to_sketch(row, record.phase, record.phase_index);
            sketch.clear_rows();
        }
        assert_eq!(sketch.benchmark_outcome_counts(), (1, 1));
    }

    #[test]
    fn context_overflow_count_only_set_true_on_classified_error() {
        let mut store = ColumnStore::new();
        // Successful record: absent, not zero.
        let mut clean = RecordIngest::minimal(10, 30, Phase::Profiling);
        clean.first_token_ns = Some(20);
        store.push_record(&clean);
        assert!(
            store
                .numeric_column(MetricTagId::ContextOverflowCount)
                .is_none()
        );

        // Errored but not classified as context-overflow: 0.
        let mut plain_error = RecordIngest::minimal(40, 60, Phase::Profiling);
        plain_error.errored = true;
        store.push_record(&plain_error);
        assert_eq!(
            store
                .numeric_column(MetricTagId::ContextOverflowCount)
                .and_then(|column| column.get(1)),
            Some(0.0)
        );

        // Errored and classified as context-overflow: 1.
        let mut overflow = RecordIngest::minimal(70, 90, Phase::Profiling);
        overflow.errored = true;
        overflow.context_overflow = true;
        store.push_record(&overflow);
        assert_eq!(
            store
                .numeric_column(MetricTagId::ContextOverflowCount)
                .and_then(|column| column.get(2)),
            Some(1.0)
        );
    }

    #[test]
    fn phase_mask_is_authoritative_over_time_bounds() {
        let mut store = ColumnStore::new();
        store.push_record(&RecordIngest::minimal(100, 200, Phase::Warmup));
        let context = ExportContext {
            start_ns: Some(500),
            end_ns: Some(600),
            phase: Some(Phase::Warmup),
            phase_index: None,
        };
        assert_eq!(store.mask_for(&context), vec![true]);
    }

    #[test]
    fn started_in_and_overlap_masks_have_distinct_boundaries() {
        let mut store = ColumnStore::new();
        store.push_record(&RecordIngest::minimal(100, 250, Phase::Warmup));
        store.push_record(&RecordIngest::minimal(200, 300, Phase::Profiling));
        assert_eq!(
            store.mask_started_in(Some(100), Some(200)),
            vec![true, false]
        );
        assert_eq!(store.mask_overlaps(200, 210), vec![true, true]);
    }

    #[test]
    fn ttst_is_second_minus_first_not_second_minus_start() {
        let mut store = ColumnStore::new();
        let mut record = RecordIngest::minimal(10, 50, Phase::Profiling);
        record.first_token_ns = Some(20);
        record.second_token_ns = Some(27);
        store.push_record(&record);
        assert_eq!(
            store
                .numeric_column(MetricTagId::TimeToSecondToken)
                .and_then(|column| column.get(0)),
            Some(7.0)
        );
    }

    #[test]
    fn inter_chunk_latency_is_retained_for_exact_replay() {
        let mut store = ColumnStore::new();
        let mut record = RecordIngest::minimal(10, 50, Phase::Profiling);
        record.set_token_arrivals(&[20, 25, 33]);
        store.push_record(&record);
        let replay = store.inter_chunk_latency_replay().unwrap();
        assert_eq!(replay.values, &[5.0, 8.0]);
        assert_eq!(replay.record_indices().collect::<Vec<_>>(), vec![0, 0]);
        assert_eq!(replay.offsets, &[0]);
    }

    #[test]
    fn explicit_override_replaces_builtin_without_corrupting_sum() {
        let mut store = ColumnStore::new();
        let mut record = RecordIngest::minimal(10, 30, Phase::Profiling);
        record
            .metric_overrides
            .push((MetricTagId::RequestLatency, MetricValue::Finite(123.0)));
        store.push_record(&record);
        let column = store.numeric_column(MetricTagId::RequestLatency).unwrap();
        assert_eq!(column.get(0), Some(123.0));
        assert_eq!(column.running_sum(), 123.0);
        assert_eq!(column.present_count(), 1);
    }

    #[test]
    fn non_finite_ingest_values_are_absent_from_metric_accessors() {
        let mut store = ColumnStore::new();
        let mut record = RecordIngest::minimal(10, 30, Phase::Profiling);
        record.usage.prompt_audio_seconds = Some(f64::NAN);
        record
            .metric_overrides
            .push((MetricTagId::AudioDuration, MetricValue::PosInf));
        store.push_record(&record);
        assert!(
            store
                .metric_f64(0, MetricTagId::UsagePromptAudioSeconds)
                .is_none()
        );
        assert!(store.metric_f64(0, MetricTagId::AudioDuration).is_none());
    }

    #[test]
    fn catalog_rows_are_not_eagerly_allocated() {
        let store = ColumnStore::<RaggedSeries>::new();
        assert_eq!(store.numeric_tags().count(), 0);
        assert!(!CATALOG.is_empty());
    }
}

/// `TagSketch` folds as a [`FoldClass::Bounded`] quantity.
///
/// The exact aggregates it carries (`count`, `sum`, `min`, `max`) would each be
/// `Strict` alone, but the sketch is a single quantity and its weakest member
/// sets the class: the digest's greedy re-clustering makes the percentiles only
/// approximately order-independent. Declaring the whole sketch `Strict` because
/// most of its fields are exact is precisely the overclaim `FoldClass` exists to
/// prevent.
impl Fold for TagSketch {
    const CLASS: FoldClass = FoldClass::Bounded {
        relative_epsilon: DIGEST_QUANTILE_REL_EPSILON,
    };

    fn identity() -> Self {
        Self::with_compression(aiperf_core::model::report::sketch::DEFAULT_COMPRESSION)
    }

    fn fold(&mut self, other: &Self) {
        TagSketch::merge(self, other);
    }

    fn agrees(&self, other: &Self) -> bool {
        // Counts are exact and must match bit-for-bit; a count that drifted
        // would mean the fold lost or duplicated a record, which no tolerance
        // should absorb.
        if self.count != other.count {
            return false;
        }
        if !agrees_within(self.sum, other.sum, SUM_REL_EPSILON)
            || !agrees_within(self.mean, other.mean, SUM_REL_EPSILON)
        {
            return false;
        }
        // min/max are lattice operations: exactly associative, so they are
        // compared exactly even though the enclosing quantity is Bounded.
        if self.min != other.min || self.max != other.max {
            return false;
        }
        aiperf_core::model::metrics::kernel::PERCENTILES
            .iter()
            .all(|percentile| {
                let q = f64::from(*percentile) / 100.0;
                match (self.digest.quantile(q), other.digest.quantile(q)) {
                    (Some(left), Some(right)) => {
                        agrees_within(left, right, DIGEST_QUANTILE_REL_EPSILON)
                    }
                    (None, None) => true,
                    _ => false,
                }
            })
    }
}

#[cfg(test)]
mod slice_span_tests {
    use super::*;

    fn spans(store: &ColumnStore) -> Vec<(Phase, Option<usize>, u32, i64, i64)> {
        store.slice_spans.clone()
    }

    /// The lane index widens in place, keeps first-seen order for the
    /// positional wire, survives a decode (where it is rebuilt), and merges
    /// and shifts exactly as the spans alone would.
    #[test]
    fn slice_spans_widen_by_lane_in_first_seen_order_across_decode_merge_and_shift() {
        let mut store = ColumnStore::new();
        store.slice_span(Phase::Profiling, Some(1), 7, 100, 200);
        store.slice_span(Phase::Profiling, Some(1), 3, 50, 60);
        store.slice_span(Phase::Warmup, None, 7, 10, 20);
        store.slice_span(Phase::Profiling, Some(1), 7, 90, 150);
        store.slice_span(Phase::Profiling, Some(1), 3, 55, 80);
        // A reversed request collapses to its start, as before.
        store.slice_span(Phase::Profiling, Some(2), 7, 400, 300);
        let expected = vec![
            (Phase::Profiling, Some(1), 7, 90, 200),
            (Phase::Profiling, Some(1), 3, 50, 80),
            (Phase::Warmup, None, 7, 10, 20),
            (Phase::Profiling, Some(2), 7, 400, 400),
        ];
        assert_eq!(spans(&store), expected);

        let bytes = rmp_serde::to_vec(&store).unwrap();
        let mut decoded: ColumnStore = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(spans(&decoded), expected);
        decoded.slice_span(Phase::Profiling, Some(1), 3, 40, 45);
        decoded.slice_span(Phase::Profiling, Some(1), 9, 1, 2);
        assert_eq!(
            decoded.slice_spans[1],
            (Phase::Profiling, Some(1), 3, 40, 80)
        );
        assert_eq!(decoded.slice_spans[4], (Phase::Profiling, Some(1), 9, 1, 2));
        assert_eq!(decoded.slice_spans.len(), 5);

        let mut merged = ColumnStore::new();
        merged.slice_span(Phase::Profiling, Some(1), 9, 0, 5);
        merged.append_store(&decoded);
        assert_eq!(
            spans(&merged),
            vec![
                (Phase::Profiling, Some(1), 9, 0, 5),
                (Phase::Profiling, Some(1), 7, 90, 200),
                (Phase::Profiling, Some(1), 3, 40, 80),
                (Phase::Warmup, None, 7, 10, 20),
                (Phase::Profiling, Some(2), 7, 400, 400),
            ]
        );

        let mut shifted = merged.clone();
        shifted.shift_timeline(1_000).unwrap();
        shifted.slice_span(Phase::Profiling, Some(1), 9, 1_003, 1_010);
        assert_eq!(
            shifted.slice_spans[0],
            (Phase::Profiling, Some(1), 9, 1_000, 1_010)
        );
        assert_eq!(shifted.slice_spans.len(), 5);
    }
}

#[cfg(test)]
mod fold_law_tests {
    use super::*;
    use crate::metrics::fold::laws;

    /// Deterministic LCG, so the measured bound is reproducible run to run.
    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (*seed >> 11) as f64 / (1u64 << 53) as f64
    }

    fn sketch_from(values: &[f64]) -> TagSketch {
        let mut sketch =
            TagSketch::with_compression(aiperf_core::model::report::sketch::DEFAULT_COMPRESSION);
        for value in values {
            sketch.add(*value);
        }
        sketch
    }

    /// Three shards over a heavy-tailed latency-shaped distribution.
    fn three_shards(seed: u64, n: usize) -> (TagSketch, TagSketch, TagSketch) {
        let mut state = seed;
        let mut shard = |count: usize| {
            let values: Vec<f64> = (0..count)
                .map(|_| {
                    // Log-uniform over ~4 decades: the shape TTFT and latency
                    // actually take, and the one that stresses K1's tail
                    // resolution hardest.
                    10f64.powf(1.0 + 4.0 * lcg(&mut state))
                })
                .collect();
            sketch_from(&values)
        };
        (shard(n), shard(n * 2), shard(n / 2 + 1))
    }

    #[test]
    fn tag_sketch_satisfies_every_fold_law_within_its_bound() {
        let (a, b, c) = three_shards(0x5EED_1234, 500);
        assert_eq!(laws::all_laws_hold(&a, &b, &c), Ok(()));
    }

    /// Measures the order-to-order percentile spread and asserts the declared
    /// constant actually covers it.
    ///
    /// This is the test `DIGEST_QUANTILE_REL_EPSILON`'s doc comment names as the
    /// source of that number. It reports the worst observed deviation so a
    /// future re-derivation has the measurement in front of it rather than
    /// having to reconstruct the experiment.
    #[test]
    fn digest_quantile_bound_holds_across_association_orders() {
        let mut worst = 0.0f64;
        let mut worst_at = (0u32, 0u64);

        for (seed, n) in [
            (0x0000_0001u64, 97usize),
            (0xDEAD_BEEF, 500),
            (0x1234_5678, 1500),
            (0xFFFF_0000, 4000),
            (0x0BAD_F00D, 250),
            (0xC0FF_EE00, 800),
            (0xAAAA_5555, 2500),
            (0x9E37_79B9, 6000),
            (0x7777_1111, 120),
            (0x3141_5926, 10000),
        ] {
            let (a, b, c) = three_shards(seed, n);

            let orders: [[&TagSketch; 3]; 6] = [
                [&a, &b, &c],
                [&a, &c, &b],
                [&b, &a, &c],
                [&b, &c, &a],
                [&c, &a, &b],
                [&c, &b, &a],
            ];
            let folded: Vec<TagSketch> = orders
                .iter()
                .map(|order| {
                    let mut acc = TagSketch::identity();
                    for item in order {
                        acc.fold(item);
                    }
                    acc
                })
                .collect();

            // Every order must agree on the exact aggregates outright.
            for other in &folded[1..] {
                assert_eq!(
                    folded[0].count, other.count,
                    "count must be exact across association orders"
                );
                assert_eq!(folded[0].min, other.min, "min must be exact");
                assert_eq!(folded[0].max, other.max, "max must be exact");
            }

            for percentile in aiperf_core::model::metrics::kernel::PERCENTILES {
                let q = f64::from(percentile) / 100.0;
                let reference = folded[0].digest.quantile(q).expect("non-empty digest");
                for other in &folded[1..] {
                    let value = other.digest.quantile(q).expect("non-empty digest");
                    let scale = reference.abs().max(value.abs());
                    let relative = if scale == 0.0 {
                        0.0
                    } else {
                        (reference - value).abs() / scale
                    };
                    if relative > worst {
                        worst = relative;
                        worst_at = (percentile, seed);
                    }
                }
            }
        }

        println!(
            "worst order-to-order percentile spread: {worst:e} at p{} (seed {:#x})",
            worst_at.0, worst_at.1
        );
        assert!(
            worst <= DIGEST_QUANTILE_REL_EPSILON,
            "worst order-to-order percentile spread {worst:e} exceeds the declared \
             DIGEST_QUANTILE_REL_EPSILON {DIGEST_QUANTILE_REL_EPSILON:e} \
             (at p{}, seed {:#x}); re-derive the constant from this measurement \
             rather than loosening it blindly",
            worst_at.0,
            worst_at.1,
        );
        // Pinned measurement for the buffered re-add merge (the crick port);
        // re-measure on any algorithm change.
        assert!(
            (worst - 0.00734351792772384).abs() <= 1e-10,
            "default-500 association measurement changed: {worst}"
        );
        assert_eq!(worst_at.0, 50);
    }
}
