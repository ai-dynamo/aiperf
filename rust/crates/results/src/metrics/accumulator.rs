// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Columnar inference-metric accumulation, derivation, windowing, and timeslicing.
//!
//! The dispatch order, authoritative phase masks, sweep injection, and half-open
//! timeslicing are implemented in this module; the Rust runtime supplies the
//! transport-neutral [`RecordIngest`] facts consumed here.

use crate::metrics::store::{ColumnStore, ListMetricBackend, SketchColumns};
use crate::metrics::sweepline::{IclSeries, StepFn, SweepLineCurves, SweepMetricResult};
use aiperf_core::model::metrics::accumulator::{
    Accumulator, AccumulatorSummary, DiagnosticEntry, DiagnosticScope, ErrorSummaryEntry,
    ErrorSummaryKey, InferenceMetricSeriesSummary, MetricResult, MetricResultData, MetricTimeslice,
    MetricsConfig, MetricsMergeError, RecordMetricValues, check_worker_group_rtt,
    convert_metric_value, dedup_diagnostics, diagnostic_keys, diagnostics_beyond,
};
use aiperf_core::model::metrics::capabilities::Capabilities;
use aiperf_core::model::metrics::catalog::{
    AggregationKind, CATALOG, MetricFlags, MetricType, spec_for, validate_catalog,
};
use aiperf_core::model::metrics::ingest::RecordIngest;
use aiperf_core::model::metrics::itl::decode_tokens_after_explicit_empty_first_chunk;
use aiperf_core::model::metrics::itl::decode_tokens_after_first_chunk;
use aiperf_core::model::metrics::kernel::{linear_distribution, nearest_distribution};
use aiperf_core::model::metrics::value::MetricValue;
use aiperf_core::model::metrics::window::{ExportContext, Phase, ProfileMetricDurationCoverage};
use aiperf_core::model::report::metric_tag::MetricTagId;
use indexmap::IndexMap;
use rustc_hash::FxHashMap;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

const NANOS_PER_SECOND: f64 = 1_000_000_000.0;
const NANOS_PER_MILLISECOND: f64 = 1_000_000.0;
/// Nanoseconds-to-seconds factor. Rates convert the nanosecond operand to
/// seconds first and then divide (`count / (ns * 1e-9)`), matching the Python
/// reference's `convert_to` + divide so the result rounds identically.
const SECONDS_PER_NANO: f64 = 1e-9;
/// Nanoseconds-to-milliseconds factor (see [`SECONDS_PER_NANO`]).
const MILLIS_PER_NANO: f64 = 1e-6;
/// Anchored send-lag p99 (ms) above which a replay run is flagged degraded.
/// Mirrors Python's `REPLAY_SCHED_DEGRADED_THRESHOLD_MS`.
const REPLAY_SCHED_DEGRADED_THRESHOLD_MS: f64 = 500.0;
const PARALLEL_SUMMARY_MIN_ROWS: usize = 4_096;

/// Derived-metric topological order over the immutable catalog.
///
/// `validate_catalog` builds a petgraph `DiGraphMap` and toposorts it. The
/// catalog is static, so that graph construction runs once here rather than on
/// every `compute_result_map` call — which fans out per export, per
/// inference-series dimension, and per timeslice. The `expect` also fail-fasts
/// on a malformed catalog at first accumulator construction, preserving the
/// prior `with_config` validation contract.
#[expect(
    clippy::expect_used,
    reason = "invariant: the metric catalog is static program data that the catalog \
              unit tests validate"
)]
static DERIVED_TOPO_ORDER: LazyLock<Vec<MetricTagId>> =
    LazyLock::new(|| validate_catalog().expect("the static metric catalog must be valid"));

/// Keeps only an RTT that can adjust a latency: finite and positive.
fn valid_network_rtt(rtt_ns: Option<f64>) -> Option<f64> {
    rtt_ns.filter(|value| crate::metrics::store::is_valid_network_rtt(*value))
}

/// Native columnar metrics accumulator.
#[derive(Debug)]
pub struct MetricsAccumulator {
    store: ColumnStore,
    // Processor-local rows stay dense until the final absolute-slot merge.
    // Only inserted rows enter this map; prewarm and skipped overflow do not.
    dense_ordinals: Option<Vec<usize>>,
    config: MetricsConfig,
    network_rtt_by_worker_group: BTreeMap<u32, f64>,
    injected_scalars: FxHashMap<MetricTagId, MetricValue>,
    error_summary: IndexMap<ErrorSummaryKey, ErrorSummaryEntry>,
    warns_osl_mismatch: bool,
    #[cfg(test)]
    dense_timeslice_reference: bool,
}

impl Default for MetricsAccumulator {
    fn default() -> Self {
        Self::with_config(MetricsConfig::default())
    }
}

impl MetricsAccumulator {
    /// Builds an accumulator with default thresholds and no timeslicing.
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds an accumulator with explicit runtime-independent configuration.
    pub fn with_config(config: MetricsConfig) -> Self {
        // Forces one-time catalog validation; the topo order is cached for reuse.
        LazyLock::force(&DERIVED_TOPO_ORDER);
        let mut store = ColumnStore::with_storage_mode(config.storage_mode);
        store.set_run_capabilities(config.run_capabilities);
        Self {
            store,
            dense_ordinals: None,
            config,
            network_rtt_by_worker_group: BTreeMap::new(),
            injected_scalars: FxHashMap::default(),
            error_summary: IndexMap::new(),
            warns_osl_mismatch: false,
            #[cfg(test)]
            dense_timeslice_reference: false,
        }
    }

    /// Builds an empty accumulator with the same metric and storage policy.
    pub fn empty_like(&self) -> Self {
        Self::with_config(self.config.clone())
    }

    /// Builds an accumulator that owns a pre-populated column store.
    ///
    /// The distributed controller uses this at export to wrap the merge of every
    /// worker group's `ColumnStorePartition` into one accumulator for
    /// summarization, without replaying records. The rows already carry their
    /// worker group's stamped RTT; the per-group RTT map and injected
    /// side-channel scalars are installed afterward via
    /// [`record_worker_group_network_rtt`](Self::record_worker_group_network_rtt) /
    /// [`inject_scalar`](Self::inject_scalar).
    pub fn from_column_store(config: MetricsConfig, store: ColumnStore) -> Self {
        LazyLock::force(&DERIVED_TOPO_ORDER);
        let mut store = store;
        store.set_run_capabilities(config.run_capabilities);
        Self {
            store,
            dense_ordinals: None,
            config,
            network_rtt_by_worker_group: BTreeMap::new(),
            injected_scalars: FxHashMap::default(),
            error_summary: IndexMap::new(),
            warns_osl_mismatch: false,
            #[cfg(test)]
            dense_timeslice_reference: false,
        }
    }

    /// Returns the underlying read-only column store for analyzers.
    pub fn column_store(&self) -> &ColumnStore {
        &self.store
    }

    /// Builds the in-flight request-concurrency step function over `mask`.
    ///
    /// Reuses the shared sweep-line curve bundle so steady-state detection reads
    /// the same concurrency-over-time signal every other windowed summary is
    /// derived from, rather than re-deriving it from raw start/end timestamps.
    pub(crate) fn concurrency_curve(&self, mask: &[bool]) -> StepFn {
        self.compute_sweep_curves(mask).concurrency
    }

    /// Returns the number of populated request slots.
    pub fn record_count(&self) -> usize {
        self.store.record_count()
    }

    /// Total records ever ingested (monotonic; survives sketch mode's fold-and-clear,
    /// is summed on [`ColumnStore::append_store`], and travels with the shipped store).
    /// Use this — not [`Self::record_count`] — for a distributed worker group's ship counters and
    /// the merged sketch outcome, since a sketch store retains no rows and reports
    /// `record_count() == 0`.
    pub fn ingested_count(&self) -> u64 {
        self.store.ingested_count()
    }

    /// Plan-fidelity tally over every ingested record carrying planned agent
    /// facts; the `--plan-fidelity-gate` verdict reads it.
    pub fn plan_fidelity(&self) -> aiperf_core::model::metrics::ingest::PlanFidelityTally {
        self.store.plan_fidelity()
    }

    /// Skip-path context-overflow records across every phase.
    pub fn skipped_context_overflow_count(&self) -> u64 {
        self.store
            .skipped_context_overflow_count(&ExportContext::all())
    }

    /// Log the oracle's per-record `OSL mismatch` WARNING for each record this
    /// accumulator counts as a mismatch.
    ///
    /// Off by default: only the accumulator that processes each run record
    /// exactly once enables it, so live, replay, and merge accumulators never
    /// repeat the warning.
    pub fn set_warns_osl_mismatch(&mut self, enabled: bool) {
        self.warns_osl_mismatch = enabled;
    }

    /// Whether [`Self::set_warns_osl_mismatch`] is enabled.
    pub fn warns_osl_mismatch(&self) -> bool {
        self.warns_osl_mismatch
    }

    /// Prepares absolute request slots without marking any slot occupied.
    pub fn prepare_request_slots(&mut self, rows: usize) {
        self.store.prepare_request_slots(rows);
    }

    /// Ingests one record and computes all record/aggregate inputs available from it.
    pub fn process_record(&mut self, record: &RecordIngest) {
        let _ = self.process(record, record.request_index, None);
    }

    /// Ingests once and projects the inserted exact row for per-record artifacts.
    ///
    /// `None` means prewarm, skipped overflow, or sketch storage retained no row.
    /// An exact row with no applicable values returns `Some` with an empty vector.
    /// Run-level scalar injections and later network RTT adjustments are excluded.
    pub fn process_record_and_project_values(
        &mut self,
        record: &RecordIngest,
    ) -> Option<RecordMetricValues> {
        let row = self.process(record, record.request_index, None)?;
        Some(self.record_values_at(row))
    }

    /// Folds an exact processor record into a dense local row while retaining its
    /// absolute dispatch ordinal for [`Self::merge_ordinals`]. Artifact identity
    /// on `record` is unchanged. Only inserted rows enter the ordinal map.
    ///
    /// A processor partition must start empty and must not mix positional ingest
    /// with this path. Duplicate absolute ordinals are rejected by the final merge
    /// before any destination state changes; the issue owner validates admission.
    pub fn process_record_at_ordinal(
        &mut self,
        record: &RecordIngest,
        ordinal: usize,
        project_values: bool,
    ) -> Result<Option<RecordMetricValues>, MetricsMergeError> {
        if self.store.sketch().is_some() {
            return Err(
                aiperf_core::model::metrics::storage::OrdinalMergeError::SketchStorage.into(),
            );
        }
        if self.dense_ordinals.as_ref().map_or(0, Vec::len) != self.store.row_count()
            || ordinal == usize::MAX
        {
            return Err(aiperf_core::model::metrics::storage::OrdinalMergeError::InvalidMap.into());
        }
        let row = self.process(record, None, None);
        let ordinals = self.dense_ordinals.get_or_insert_with(Vec::new);
        if let Some(row) = row {
            ordinals.push(ordinal);
            return Ok(project_values.then(|| self.record_values_at(row)));
        }
        Ok(None)
    }

    /// [`Self::process_record`] appending the record in arrival order,
    /// ignoring its `request_index`: for live summaries, where completion
    /// order is not a stable run-global identity.
    pub fn process_record_unindexed(&mut self, record: &RecordIngest) {
        let _ = self.process(record, None, None);
    }

    /// [`Self::process_record_unindexed`] under explicit run-level capabilities
    /// for this record only, for harnesses replaying records captured under
    /// heterogeneous endpoint configurations (e.g. pinned per-case inputs whose
    /// runs differ in `endpoint.streaming`). The override covers only the
    /// run-level capability bits at this record's insert; record-level bits
    /// still derive from the record itself, and the accumulator's own config
    /// (including merge equality) is unchanged.
    pub fn process_record_unindexed_with_run_capabilities(
        &mut self,
        record: &RecordIngest,
        run_capabilities: Capabilities,
    ) {
        let _ = self.process(record, None, Some(run_capabilities));
    }

    fn process(
        &mut self,
        record: &RecordIngest,
        request_index: Option<usize>,
        run_capabilities: Option<Capabilities>,
    ) -> Option<usize> {
        // A prewarm performs no inference and must not change any aggregate:
        // request counts, percentiles, throughput, or token totals.
        if record.is_prewarm {
            return None;
        }
        if record.context_overflow_skip {
            self.store
                .record_skipped_context_overflow(record.phase, record.phase_index);
            return None;
        }
        self.store.record_span(
            record.phase,
            record.phase_index,
            record.start_ns,
            record.end_ns,
        );
        if let Some((key, classified)) = Self::classify_error_summary_record(record) {
            // First-seen record's cause/cause_chain ride with the group, like
            // the oracle's first-`ErrorDetails`-keyed tracker.
            self.error_summary
                .entry(key)
                .and_modify(|entry| entry.count += 1)
                .or_insert(classified);
        }
        // A loop scenario's load request (sent outside its lane's measured
        // slice) still dates the phase and reaches the error summary, as the
        // oracle's records-side tracker counts it, but no metric row: the
        // oracle accumulator drops it before ingestion.
        if record.outside_slice {
            return None;
        }
        if let Some(lane) = record.slice_lane {
            self.store.slice_span(
                record.phase,
                record.phase_index,
                lane,
                record.start_ns,
                record.end_ns,
            );
        }
        // Sketch mode ignores the authored absolute request index: it processes each
        // record into a fresh row-0 scratch, harvests it into the phase-keyed
        // sketch, then clears the row so memory stays O(1) in the record count.
        let sketch_mode = self.store.sketch().is_some();
        let insert =
            |store: &mut ColumnStore, row: usize, record: &RecordIngest| match run_capabilities {
                Some(caps) => store.insert_record_at_with_run_capabilities(row, record, caps),
                None => store.insert_record_at(row, record),
            };
        let row = if sketch_mode {
            // The override gates the scratch row's insert identically, before
            // the fold below harvests it.
            let row = self.store.row_count();
            insert(&mut self.store, row, record);
            row
        } else {
            match request_index {
                Some(row) => {
                    insert(&mut self.store, row, record);
                    row
                }
                None => {
                    let row = self.store.row_count();
                    insert(&mut self.store, row, record);
                    row
                }
            }
        };
        // Per-record metrics describe what a request delivered, so they are
        // computed only for records that delivered something.
        if self.store.outcome(row).is_success() && !record.is_prewarm {
            self.store.successful_record_span(
                record.phase,
                record.phase_index,
                record.start_ns,
                record.last_content_ns.unwrap_or(record.end_ns),
            );
            // The same capabilities the store ingested this record under. Passing
            // them explicitly keeps the derived writes gated on *this* record.
            let caps = match run_capabilities {
                Some(run) => Capabilities::of_record(run, record),
                None => self.store.record_capabilities(record),
            };
            self.compute_record_metrics(
                row,
                caps,
                record.tokens.first_content_chunk_tokens,
                record.tokens.first_content_chunk_explicit_empty,
                record.tokens.uses_server_counts,
            );
            self.compute_good_request(row, caps);
        }
        if sketch_mode {
            self.store
                .harvest_row_to_sketch(row, record.phase, record.phase_index);
            self.store.clear_rows();
            None
        } else {
            Some(row)
        }
    }

    /// Each worker group's network RTT (ns), keyed by worker-group id.
    ///
    /// Exposed so a distributed partition can carry the map across the
    /// worker-group boundary: `from_column_store` rebuilds an accumulator from
    /// columns alone and cannot recover it. The per-row stamps travel inside
    /// the column store itself.
    pub fn network_rtt_by_worker_group(&self) -> &BTreeMap<u32, f64> {
        &self.network_rtt_by_worker_group
    }

    /// Run-level scalars injected from outside the accumulator (GPU energy and
    /// friends), for the same boundary-crossing reason as
    /// [`network_rtt_by_worker_group`](Self::network_rtt_by_worker_group).
    pub fn injected_scalars(&self) -> impl Iterator<Item = (MetricTagId, MetricValue)> + '_ {
        self.injected_scalars
            .iter()
            .map(|(tag, value)| (*tag, *value))
    }

    /// Applies `worker_group_id`'s network RTT to every record this accumulator
    /// holds that is not yet stamped, and records the group's entry.
    ///
    /// Call it only on one worker group's own accumulator, before any merge:
    /// the stamp has no notion of group and fills every unstamped row, so on a
    /// merged accumulator it would adjust other groups' records by this
    /// group's RTT. Merges use
    /// [`stamp_row_network_rtt`](Self::stamp_row_network_rtt) and
    /// [`record_worker_group_network_rtt`](Self::record_worker_group_network_rtt)
    /// instead. A single-process run is worker group 0.
    ///
    /// Only a finite, positive RTT is applied; `None` or an invalid value
    /// leaves the accumulator unchanged, so no network-adjusted metric is
    /// emitted for those rows. Re-applying the group's same RTT is a no-op.
    ///
    /// # Errors
    ///
    /// [`MetricsMergeError::DuplicateWorkerGroupNetworkRtt`] when the group
    /// already carries a different RTT; nothing is stamped in that case.
    pub fn apply_worker_group_network_rtt(
        &mut self,
        worker_group_id: u32,
        rtt_ns: Option<f64>,
    ) -> Result<(), MetricsMergeError> {
        let Some(rtt_ns) = valid_network_rtt(rtt_ns) else {
            return Ok(());
        };
        check_worker_group_rtt(&self.network_rtt_by_worker_group, worker_group_id, rtt_ns)?;
        debug_assert!(
            self.network_rtt_by_worker_group
                .keys()
                .all(|group| *group == worker_group_id),
            "apply_worker_group_network_rtt stamps every unstamped row, so it must run \
             on one worker group's accumulator before any merge"
        );
        self.store.stamp_network_rtt(rtt_ns);
        self.network_rtt_by_worker_group
            .insert(worker_group_id, rtt_ns);
        Ok(())
    }

    /// Sets `row`'s network RTT without touching the per-group map.
    ///
    /// For the scheduled records merge, which replays interleaved worker
    /// groups by request index (`row == request_index`); pair it with
    /// [`record_worker_group_network_rtt`](Self::record_worker_group_network_rtt).
    /// A no-op for an out-of-range or unoccupied row, in sketch mode, and for
    /// a non-finite or non-positive RTT.
    pub fn stamp_row_network_rtt(&mut self, row: usize, rtt_ns: f64) {
        self.store.stamp_row_network_rtt(row, rtt_ns);
    }

    /// Records `worker_group_id`'s network RTT in the per-group map without
    /// stamping any row.
    ///
    /// For the distributed controller, whose merged rows already carry their
    /// stamps. A non-finite or non-positive RTT is ignored.
    ///
    /// # Errors
    ///
    /// [`MetricsMergeError::DuplicateWorkerGroupNetworkRtt`] when the group
    /// already carries a different RTT; the map is left unchanged.
    pub fn record_worker_group_network_rtt(
        &mut self,
        worker_group_id: u32,
        rtt_ns: f64,
    ) -> Result<(), MetricsMergeError> {
        let Some(rtt_ns) = valid_network_rtt(Some(rtt_ns)) else {
            return Ok(());
        };
        check_worker_group_rtt(&self.network_rtt_by_worker_group, worker_group_id, rtt_ns)?;
        self.network_rtt_by_worker_group
            .insert(worker_group_id, rtt_ns);
        Ok(())
    }

    /// Injects a run-level scalar owned by another accumulator, such as GPU energy.
    pub fn inject_scalar(&mut self, tag: MetricTagId, value: MetricValue) {
        if self.run_metric_applicable(tag) {
            self.injected_scalars.insert(tag, value);
        }
    }

    /// Summary/injection admission checks only run requirements. Record-level
    /// observations have already been checked by the column-store write gate.
    fn run_metric_applicable(&self, tag: MetricTagId) -> bool {
        if self.config.slos.is_empty() && spec_for(tag).requires_slos() {
            return false;
        }
        // The oracle's `DISABLE_ON_ACCURACY` filter: an accuracy run never
        // computes these metrics, so no summary surface may report them even
        // when a column happens to exist (a merged partition, an injected
        // scalar). `compute_osl_mismatch` already skips the per-record write.
        if self.config.disable_on_accuracy
            && spec_for(tag)
                .flags
                .contains(MetricFlags::DISABLE_ON_ACCURACY)
        {
            return false;
        }
        self.config
            .run_capabilities
            .contains(spec_for(tag).applies.difference(Capabilities::RECORD_LEVEL))
    }

    /// Grouped profiling-phase terminal errors, keyed by `(code, type name, message)`.
    ///
    /// Populated incrementally by [`process_record`](Self::process_record) so a
    /// distributed partition can carry it across the worker-group boundary the
    /// same way [`network_rtt_by_worker_group`](Self::network_rtt_by_worker_group)
    /// does -- the pre-fold
    /// `RecordIngest`s a `ColumnStorePartition` ships are gone by the time a
    /// merged accumulator exists.
    pub fn error_summary(&self) -> &IndexMap<ErrorSummaryKey, ErrorSummaryEntry> {
        &self.error_summary
    }

    /// Project exactly the population included by the incremental error summary.
    /// Detail-only errors are included even when terminal error flags are false.
    pub fn classify_error_summary_record(
        record: &RecordIngest,
    ) -> Option<(ErrorSummaryKey, ErrorSummaryEntry)> {
        if record.is_prewarm || record.context_overflow_skip || record.phase != Phase::Profiling {
            return None;
        }
        // A planned abort's client cancellation is an expected plan outcome,
        // not a failure: that row is excluded from error counts and counted
        // separately by `PlanFidelityTally`. Without this, every abort attempt
        // lands in the error summary as a 499 `RequestCancellationError`.
        //
        // Only the cancellation itself is excused. An abort-bearing attempt
        // that failed for any other reason -- a 500, a connection reset, a
        // timeout that beat the deadline -- is a real failure and stays
        // classified. Keying the exclusion on authored intent alone would drop
        // it silently, which is the measurement corruption this whole
        // exclusion exists to avoid.
        if record.planned_abort_fired() {
            return None;
        }
        let classified = classify_ingest_error(record)?;
        Some((
            classified.key,
            ErrorSummaryEntry {
                count: 1,
                cause: classified.cause,
                cause_chain: classified.cause_chain,
            },
        ))
    }

    /// Replace only first-seen error ordering and representatives from ordered
    /// classified evidence. Counts and keys must match the already-folded summary;
    /// rejection leaves all state unchanged. Metric rows and sketches are untouched.
    pub fn replace_error_summary(
        &mut self,
        ordered: impl IntoIterator<Item = (ErrorSummaryKey, ErrorSummaryEntry)>,
    ) -> Result<(), MetricsMergeError> {
        let mut replacement: IndexMap<ErrorSummaryKey, ErrorSummaryEntry> = IndexMap::new();
        for (key, entry) in ordered {
            if let Some(existing) = replacement.get_mut(&key) {
                existing.count = existing
                    .count
                    .checked_add(entry.count)
                    .ok_or(MetricsMergeError::ErrorSummaryPopulationMismatch)?;
            } else {
                replacement.insert(key, entry);
            }
        }
        if replacement.len() != self.error_summary.len()
            || replacement.iter().any(|(key, entry)| {
                self.error_summary
                    .get(key)
                    .is_none_or(|old| old.count != entry.count)
            })
        {
            return Err(MetricsMergeError::ErrorSummaryPopulationMismatch);
        }
        self.error_summary = replacement;
        Ok(())
    }

    /// Sums another worker group's grouped error counts into this one's, key-wise.
    ///
    /// The `sum_by_key` fold declared for `grouped_error_detail`: exact and
    /// order-independent in counts because the merge is addition. Key order
    /// and representative cause metadata are first-seen (the oracle's
    /// `ErrorTracker` dict order), so both depend on merge order.
    /// The controller folds in pinned worker-group order; a key first folded
    /// in pins its position and retains that group's first-seen cause metadata.
    pub fn merge_error_summary(&mut self, other: &IndexMap<ErrorSummaryKey, ErrorSummaryEntry>) {
        for (key, other_entry) in other {
            let entry =
                self.error_summary
                    .entry(key.clone())
                    .or_insert_with(|| ErrorSummaryEntry {
                        count: 0,
                        cause: other_entry.cause.clone(),
                        cause_chain: other_entry.cause_chain.clone(),
                    });
            entry.count += other_entry.count;
        }
    }

    /// Merges append-only state from another worker without replaying records.
    pub fn merge(&mut self, other: &Self) -> Result<(), MetricsMergeError> {
        self.validate_merge(other)?;
        if self.dense_ordinals.is_some() || other.dense_ordinals.is_some() {
            return Err(aiperf_core::model::metrics::storage::OrdinalMergeError::InvalidMap.into());
        }
        self.merge_metadata(other);
        self.store.append_store(&other.store);
        Ok(())
    }

    /// Merges exact processor state at its original absolute request ordinals.
    ///
    /// Dense processor partitions expand only into the positional destination;
    /// the source remains dense. Metadata initially follows merge order. A caller
    /// preserving a separate observation order can replace the error summary after
    /// all merges, without replaying metrics. Conflicts leave all state unchanged.
    pub fn merge_ordinals(&mut self, other: &Self) -> Result<(), MetricsMergeError> {
        self.validate_merge(other)?;
        if self.dense_ordinals.is_some() {
            return Err(aiperf_core::model::metrics::storage::OrdinalMergeError::InvalidMap.into());
        }
        if let Some(ordinals) = &other.dense_ordinals {
            self.store.merge_rows_at_ordinals(&other.store, ordinals)?;
        } else {
            self.store.merge_ordinals(&other.store)?;
        }
        self.merge_metadata(other);
        Ok(())
    }

    /// Merges a dense exact live delta at explicitly carried absolute ordinals.
    /// The delta stays proportional to its own records, not the run's largest slot.
    pub fn merge_rows_at_ordinals(
        &mut self,
        other: &Self,
        ordinals: &[usize],
    ) -> Result<(), MetricsMergeError> {
        self.validate_merge(other)?;
        if self.dense_ordinals.is_some() || other.dense_ordinals.is_some() {
            return Err(aiperf_core::model::metrics::storage::OrdinalMergeError::InvalidMap.into());
        }
        self.store.merge_rows_at_ordinals(&other.store, ordinals)?;
        self.merge_metadata(other);
        Ok(())
    }

    fn validate_merge(&self, other: &Self) -> Result<(), MetricsMergeError> {
        if self.config != other.config {
            return Err(MetricsMergeError::ConfigMismatch);
        }
        for (&worker_group_id, &rtt_ns) in &other.network_rtt_by_worker_group {
            check_worker_group_rtt(&self.network_rtt_by_worker_group, worker_group_id, rtt_ns)?;
        }
        for (tag, value) in &other.injected_scalars {
            if self
                .injected_scalars
                .get(tag)
                .is_some_and(|existing| existing != value)
            {
                return Err(MetricsMergeError::InjectedScalarConflict(*tag));
            }
        }

        Ok(())
    }

    fn merge_metadata(&mut self, other: &Self) {
        self.network_rtt_by_worker_group
            .extend(&other.network_rtt_by_worker_group);
        self.injected_scalars.extend(
            other
                .injected_scalars
                .iter()
                .map(|(tag, value)| (*tag, *value)),
        );
        self.merge_error_summary(&other.error_summary);
    }

    /// Selects rows by half-open start timestamp.
    pub fn query_time_range(&self, start_ns: i64, end_ns: i64) -> Vec<bool> {
        self.store.mask_started_in(Some(start_ns), Some(end_ns))
    }

    /// Measures how far required latency signals extend into a profiling
    /// phase, for a scenario's `minimum_profile_metric_coverage_ratio` post-run
    /// check (Python `profile_metric_duration_coverage`). See
    /// [`ColumnStore::profile_metric_duration_coverage`] for the formula.
    pub fn profile_metric_duration_coverage(
        &self,
        context: &ExportContext,
        expected_duration_seconds: f64,
        required_ratio: f64,
    ) -> Option<ProfileMetricDurationCoverage> {
        self.store.profile_metric_duration_coverage(
            context,
            expected_duration_seconds,
            required_ratio,
        )
    }

    /// Summarizes all records.
    pub fn summarize(&self) -> AccumulatorSummary {
        self.export_results(&ExportContext::all())
    }

    /// Summarizes a phase or time context, including sweeps and configured timeslices.
    pub fn export_results(&self, context: &ExportContext) -> AccumulatorSummary {
        self.export_summary(context, true, true)
    }

    /// Projects the exact result map without constructing timeslices or inference series.
    ///
    /// Live presentation consumes every scalar and distribution, plus sweep
    /// results only for the dashboard ([`MetricsConfig::live_sweeps`]). Other
    /// runs skip the sweep reduction, including API-port browser subscribers,
    /// whose table renders the rows they receive. It never consumes either
    /// series payload.
    /// Final report exporters use [`Self::export_results`].
    pub fn export_metric_results(&self, context: &ExportContext) -> AccumulatorSummary {
        self.export_summary(context, false, self.config.live_sweeps)
    }

    /// Projects canonical record-kind results without aggregate sweep or series work.
    ///
    /// Per-record exporters use a single-row accumulator and consume only these
    /// values and units. The same reduction retains error, capability and absence
    /// handling; only unconsumed aggregate computations are omitted.
    pub fn export_record_results(&self) -> BTreeMap<String, MetricResult> {
        // Only `MetricType::Record` results survive the retain below, so the
        // reduction restricts its catalog scan to that tier and skips the
        // aggregate, derived and error-adjusted passes outright. Computing them
        // and discarding them dominated every per-record artifact projection.
        let (mut results, _) = if let Some(sketch) = self.store.sketch() {
            self.compute_result_map_sketch(
                sketch,
                None,
                None,
                window_duration(None, None),
                Some(MetricType::Record),
            )
        } else {
            let mask = self.store.mask_for(&ExportContext::all());
            if !mask.iter().any(|selected| *selected) {
                return BTreeMap::new();
            }
            self.compute_result_map_for_rows(&mask, None, None, None, Some(MetricType::Record))
        };
        results.retain(|key, result| {
            result
                .source_tag
                .is_some_and(|tag| key == tag.as_str() && spec_for(tag).kind == MetricType::Record)
        });
        results
    }

    fn record_representative_value(values: &[f64]) -> Option<MetricValue> {
        let sum = values.iter().sum::<f64>();
        if sum.is_finite() && !values.is_empty() {
            Some(MetricValue::from_f64(sum / values.len() as f64, false))
        } else {
            linear_distribution("", values.to_vec(), sum, 0).map(|stats| stats.avg)
        }
    }

    fn record_values_at(&self, row: usize) -> RecordMetricValues {
        CATALOG
            .iter()
            .filter(|spec| spec.is_per_record() && self.run_metric_applicable(spec.tag))
            .filter_map(|spec| {
                let value = if spec.tag == MetricTagId::InterChunkLatency {
                    self.store
                        .ragged_column(spec.tag)
                        .and_then(|column| column.values_for_record(row))
                        .and_then(Self::record_representative_value)
                } else {
                    self.store
                        .numeric_column(spec.tag)
                        .and_then(|column| column.get(row))
                        .and_then(|value| Self::record_representative_value(&[value]))
                }?;
                let display_unit = spec.display_unit().unwrap_or(spec.unit());
                Some((
                    spec.tag,
                    convert_metric_value(value, spec.unit(), display_unit),
                ))
            })
            .collect()
    }

    fn export_summary(
        &self,
        context: &ExportContext,
        include_series: bool,
        include_sweeps: bool,
    ) -> AccumulatorSummary {
        let mut summary = if let Some(sketch) = self.store.sketch() {
            self.export_results_sketch(sketch, context)
        } else {
            self.export_results_exact(context, include_series, include_sweeps)
        };
        // Native image throughput keeps its documented benchmark-duration
        // denominator for whole-phase summaries. Lifecycle observation bounds
        // still divide the oracle-owned rates; true row-selecting windows keep
        // their explicit duration for image rates too.
        if !context.selects_rows_by_time()
            && summary
                .results
                .contains_key(MetricTagId::ImageSamplesPerSecond.as_str())
            && let (Some(images), Some(duration)) = (
                summary.finite_value(MetricTagId::TotalNumImages),
                summary.finite_value(MetricTagId::BenchmarkDuration),
            )
            && duration > 0.0
        {
            summary.results.insert(
                MetricTagId::ImageSamplesPerSecond.as_str().to_owned(),
                MetricResult::finite(MetricTagId::ImageSamplesPerSecond, images / duration),
            );
        }
        // A client profile can contribute diagnostics under a server-count
        // default. Keep those observed keys in the reference summary order.
        let has_usage_differences = [
            MetricTagId::UsagePromptTokensDiffPct,
            MetricTagId::UsageCompletionTokensDiffPct,
            MetricTagId::UsageReasoningTokensDiffPct,
            MetricTagId::UsageDiscrepancyCount,
        ]
        .into_iter()
        .any(|tag| summary.result(tag).is_some());
        summary.reference_metric_filters = Some(
            aiperf_core::model::metrics::export_order::reference_record_metric_filters(
                &self.config,
                self.config.use_server_token_count && !has_usage_differences,
            ),
        );
        summary.agentx_effective_latency = self.agentx_effective_latency(context);
        summary
    }

    fn agentx_effective_latency(&self, context: &ExportContext) -> Option<MetricResult> {
        let spec = spec_for(MetricTagId::EffectiveLatency);
        if !self.run_metric_applicable(spec.tag) {
            return None;
        }
        let stats = if let Some(sketch) = self.store.sketch() {
            if context.selects_rows_by_time() {
                return None;
            }
            let values =
                sketch.resolve_agentx_effective_latency(context.phase, context.phase_index)?;
            values.distribution_stats(spec.tag.as_str(), 0)?
        } else {
            let column = self.store.agentx_effective_latency_column();
            let values: Vec<_> = self
                .store
                .mask_for(context)
                .iter()
                .enumerate()
                .filter(|(_, selected)| **selected)
                .filter_map(|(row, _)| column.get(row))
                .collect();
            let sum = values.iter().sum();
            linear_distribution(spec.tag.as_str(), values, sum, 0)?
        };
        Some(MetricResult::distribution_from_spec(spec, stats))
    }

    /// Finalizes a whole phase while bounding ordinary metrics to its lifecycle
    /// window. Skipped overflows carry no metric row or timestamp, so their
    /// phase-wide sidechannel total must not be filtered by that window.
    pub fn export_phase_results(
        &self,
        phase: Phase,
        start_ns: Option<i64>,
        end_ns: Option<i64>,
    ) -> AccumulatorSummary {
        let mut summary = self.export_results(&ExportContext {
            start_ns,
            end_ns,
            phase: Some(phase),
            phase_index: None,
        });
        summary.skipped_context_overflow_count = self
            .store
            .skipped_context_overflow_count(&ExportContext::phase(phase));
        summary
    }

    /// The observation bounds an aggregate (non-timeslice) export's rate
    /// metrics divide by.
    ///
    /// A loop scenario's measured slices overlap without lining up, so when any
    /// slice request was ingested the window is `(0, mean slice length)`: a rate
    /// is over one slice's length (oracle `_compute_results` slice override).
    /// Otherwise the context's own bounds stand. Timeslices never come through
    /// here; they keep their own windows.
    fn rate_window(&self, context: &ExportContext) -> (Option<i64>, Option<i64>) {
        match self.store.mean_slice_span_ns(context) {
            Some(mean_ns) => (Some(0), Some(mean_ns)),
            None => (context.start_ns, context.end_ns),
        }
    }

    fn export_results_exact(
        &self,
        context: &ExportContext,
        include_series: bool,
        include_sweeps: bool,
    ) -> AccumulatorSummary {
        // Timeslices and inference series are built from the sweep curves, so a
        // run that consumes them always needs the sweep reduction.
        debug_assert!(
            include_sweeps || !include_series,
            "a series-bearing export requires the sweep curves it is built from"
        );
        let skipped_context_overflow_count = self.store.skipped_context_overflow_count(context);
        let record_span_ns = self.store.record_span_ns(context);
        let mask = self.store.mask_for(context);
        if !mask.iter().any(|selected| *selected) {
            return AccumulatorSummary {
                skipped_context_overflow_count,
                record_span_ns,
                ..AccumulatorSummary::new()
            };
        }
        // A live projection that does not render sweep metrics skips the
        // sweep-line reduction outright: `compute_sweep_curves` builds the full
        // inter-chunk-latency replay series and sorts it, none of which the
        // progress log reads. The empty bundle makes `inject_sweep_results` a
        // no-op, so the result map simply lacks the sweep family.
        // Rates divide by the rate window; sweeps keep the context's own bounds.
        let (rate_start_ns, rate_end_ns) = self.rate_window(context);
        let (mut results, curves, mut diagnostics) = if include_sweeps {
            self.compute_results_and_curves(&mask, rate_start_ns, rate_end_ns)
        } else {
            let (results, diagnostics) = self.compute_result_map(&mask, rate_start_ns, rate_end_ns);
            (results, SweepLineCurves::default(), diagnostics)
        };
        self.inject_replay_sched_lag(&mask, &mut results);
        self.inject_e2e_normalized_interactivity(&mask, &mut results);
        self.inject_sweep_results(
            &mut results,
            &curves,
            &mask,
            context.start_ns.map(|value| value as f64),
            context.end_ns.map(|value| value as f64),
        );
        let (timeslices, timeslice_diagnostics) = if include_series {
            self.compute_timeslices(&mask, &curves)
        } else {
            (Vec::new(), Vec::new())
        };
        // Built before the aggregate's own slice entries are appended so the
        // series see exactly the aggregate's result-map absences as explained.
        let inference_series = if include_series {
            self.compute_inference_series(&mask, context, &results, &timeslices, &diagnostics)
        } else {
            Vec::new()
        };
        let explained = diagnostic_keys(&diagnostics);
        diagnostics.extend(diagnostics_beyond(
            timeslice_diagnostics,
            &explained,
            DiagnosticScope::Timeslices,
        ));
        AccumulatorSummary {
            results,
            timeslices,
            inference_series,
            sidecar_metrics: BTreeMap::new(),
            pooled_spec_decode_acceptance_histogram: self
                .store
                .pooled_spec_decode_acceptance_histogram(context),
            diagnostics,
            skipped_context_overflow_count,
            record_span_ns,
            reference_metric_filters: None,
            agentx_effective_latency: None,
        }
    }

    /// Summarizes a context from the bounded-memory sketch columns.
    ///
    /// Only phase separation survives a merged sketch, so per-row-only outputs are
    /// dropped: no timeslices (they need per-record timestamps), no inference series
    /// (they need per-record model/endpoint partitioning), no sweep curves, no
    /// error-adjusted (`adj_*`) bands, and no per-record network-adjusted
    /// distributions. Counts, sums, averages, min/max, and rate derivations stay
    /// exact; percentiles are t-digest approximations.
    ///
    /// A sketch keeps no per-row timestamps, so a context whose bounds select
    /// rows ([`ExportContext::selects_rows_by_time`]) has nothing it can honestly
    /// report. A phase context's bounds are observation bounds only: the phase
    /// selects the sketch partition and the bounds set the duration the rate
    /// metrics divide by, exactly as on the exact path.
    fn export_results_sketch(
        &self,
        sketch: &SketchColumns,
        context: &ExportContext,
    ) -> AccumulatorSummary {
        if context.selects_rows_by_time() {
            return AccumulatorSummary::new();
        }
        let (rate_start_ns, rate_end_ns) = self.rate_window(context);
        let (results, diagnostics) = self.compute_result_map_sketch(
            sketch,
            context.phase,
            context.phase_index,
            window_duration(rate_start_ns, rate_end_ns),
            None,
        );
        AccumulatorSummary {
            results,
            timeslices: Vec::new(),
            inference_series: Vec::new(),
            sidecar_metrics: BTreeMap::new(),
            pooled_spec_decode_acceptance_histogram: self
                .store
                .pooled_spec_decode_acceptance_histogram(context),
            diagnostics,
            skipped_context_overflow_count: self.store.skipped_context_overflow_count(context),
            record_span_ns: self.store.record_span_ns(context),
            reference_metric_filters: None,
            agentx_effective_latency: None,
        }
    }

    fn compute_result_map_sketch(
        &self,
        sketch: &SketchColumns,
        phase: Option<Phase>,
        phase_index: Option<usize>,
        observation: Observation,
        only_kind: Option<MetricType>,
    ) -> (BTreeMap<String, MetricResult>, Vec<DiagnosticEntry>) {
        let mut scalars = FxHashMap::<MetricTagId, f64>::default();
        let mut results = BTreeMap::new();
        let mut diagnostics = Vec::new();

        for spec in CATALOG.iter().filter(|spec| {
            spec.kind != MetricType::Derived
                && only_kind.is_none_or(|kind| spec.kind == kind)
                && self.run_metric_applicable(spec.tag)
        }) {
            let Some(tag_sketch) = sketch.resolve(phase, phase_index, spec.tag) else {
                continue;
            };
            if tag_sketch.count() == 0 {
                continue;
            }
            match spec.kind {
                MetricType::Record => {
                    scalars.insert(spec.tag, tag_sketch.sum());
                    if let Some(stats) = tag_sketch.distribution_stats(spec.tag.as_str(), 0) {
                        let result = MetricResult::distribution_from_spec(spec, stats);
                        results.insert(result.tag.clone(), result);
                    }
                }
                MetricType::Aggregate => {
                    let scalar = aggregate_from_sketch(
                        &tag_sketch,
                        spec.aggregation.unwrap_or(AggregationKind::Sum),
                    );
                    scalars.insert(spec.tag, scalar);
                    let result =
                        MetricResult::scalar_from_spec(spec, MetricValue::from_f64(scalar, false));
                    results.insert(result.tag.clone(), result);
                }
                // Excluded by the filter above; derived metrics are computed
                // from these scalars afterwards.
                MetricType::Derived => continue,
            }
        }

        for (tag, value) in &self.injected_scalars {
            if !self.run_metric_applicable(*tag) {
                continue;
            }
            if let Some(value) = value.as_f64() {
                scalars.insert(*tag, value);
            }
            let result = MetricResult::scalar(*tag, *value);
            results.insert(result.tag.clone(), result);
        }

        // Without observation bounds the rate derivations use the exact benchmark
        // duration derived from the min/max timestamp aggregates. A `only_kind`
        // caller consumes no derived result, so the whole pass is skipped.
        if only_kind.is_none() {
            for &tag in DERIVED_TOPO_ORDER.iter() {
                let spec = spec_for(tag);
                if spec.kind != MetricType::Derived
                    || scalars.contains_key(&tag)
                    || spec.source.is_injected()
                    || !self.run_metric_applicable(tag)
                {
                    continue;
                }
                match derive_scalar(tag, &scalars, observation) {
                    aiperf_core::model::metrics::sample::Sample::Value(value) => {
                        scalars.insert(tag, value);
                        let result = MetricResult::scalar_from_spec(
                            spec,
                            MetricValue::from_f64(value, false),
                        );
                        results.insert(result.tag.clone(), result);
                    }
                    aiperf_core::model::metrics::sample::Sample::Absent(why) => {
                        diagnostics.push(DiagnosticEntry {
                            metric: tag.as_str(),
                            reason: why.as_str(),
                            scope: DiagnosticScope::Run,
                        });
                    }
                }
            }
        }

        // The per-record network-adjusted distributions cannot be reconstructed
        // from a merged sketch, but the per-group RTTs still stand.
        if only_kind.is_none()
            && let Some(result) = self.network_rtt_result()
        {
            results.insert(result.tag.clone(), result);
        }
        (results, diagnostics)
    }

    fn compute_results_and_curves(
        &self,
        mask: &[bool],
        window_start_ns: Option<i64>,
        window_end_ns: Option<i64>,
    ) -> (
        BTreeMap<String, MetricResult>,
        SweepLineCurves,
        Vec<DiagnosticEntry>,
    ) {
        let use_parallel_reduction = self.store.record_count() >= PARALLEL_SUMMARY_MIN_ROWS
            && rayon::current_num_threads() > 1;
        if !use_parallel_reduction {
            let (results, diagnostics) =
                self.compute_result_map(mask, window_start_ns, window_end_ns);
            return (results, self.compute_sweep_curves(mask), diagnostics);
        }

        // Both branches read the frozen column store. Joining before any result
        // injection preserves the same deterministic reduction and map order.
        let ((results, diagnostics), curves) = rayon::join(
            || self.compute_result_map(mask, window_start_ns, window_end_ns),
            || self.compute_sweep_curves(mask),
        );
        (results, curves, diagnostics)
    }

    /// Per-inference-dimension result/timeslice breakdown for the report.
    ///
    /// Each dimension reduces its own row population; percentiles and sums
    /// cannot be recovered by filtering already-reduced aggregate scalars.
    /// The single-dimension case reuses the aggregate verbatim. Timeslices
    /// gather numeric and ragged values by their canonical start-cohort rows,
    /// but still construct dense masks and use full-context overlapping sweep
    /// sources. Dimension masking, slice bucketing and those mask consumers
    /// therefore retain run-sized scans; this is not a sparse sweep engine.
    fn compute_inference_series(
        &self,
        base_mask: &[bool],
        context: &ExportContext,
        aggregate_results: &BTreeMap<String, MetricResult>,
        aggregate_timeslices: &[MetricTimeslice],
        aggregate_diagnostics: &[DiagnosticEntry],
    ) -> Vec<InferenceMetricSeriesSummary> {
        // Categorical dimensions stay separate from numeric metrics so grouped
        // analysis can mask the selected model/endpoint pair exactly.
        let dimensions = self
            .store
            .inference_dimensions()
            .iter()
            .filter(|dimensions| {
                self.store
                    .mask_for_inference_dimensions(dimensions)
                    .iter()
                    .zip(base_mask)
                    .any(|(dimension, base)| *dimension && *base)
            })
            .cloned()
            .collect::<BTreeSet<_>>();

        if dimensions.len() == 1
            && let Some(only) = dimensions.first()
        {
            let dimensions = only.clone();
            let dimension_mask = self.store.mask_for_inference_dimensions(&dimensions);
            if base_mask
                .iter()
                .zip(&dimension_mask)
                .all(|(base, dimension)| !*base || *dimension)
            {
                let mut results = aggregate_results.clone();
                self.remove_unpartitioned_results(&mut results);
                let mut timeslices = aggregate_timeslices.to_vec();
                for timeslice in &mut timeslices {
                    self.remove_unpartitioned_results(&mut timeslice.metrics);
                }
                // This branch reuses the aggregate results and slices verbatim
                // because the single dimension pair covers every selected row.
                // Its absences are therefore exactly the aggregate's, which the
                // summary already lists; re-emitting them under a series scope
                // would duplicate every entry of a single-model run.
                let diagnostics = Vec::new();
                return (!results.is_empty())
                    .then_some(InferenceMetricSeriesSummary {
                        dimensions,
                        results,
                        timeslices,
                        diagnostics,
                    })
                    .into_iter()
                    .collect();
            }
        }

        dimensions
            .into_iter()
            .filter_map(|dimensions| {
                let dimension_mask = self.store.mask_for_inference_dimensions(&dimensions);
                let mask = base_mask
                    .iter()
                    .zip(dimension_mask)
                    .map(|(base, dimension)| *base && dimension)
                    .collect::<Vec<_>>();
                // A per-dimension slice re-derives the same closures over a
                // narrower population, so it can lack a metric the aggregate
                // has. Those absences are carried on the series that observed
                // them, scoped, so a reader can tell "this run has no such
                // metric" from "one model/endpoint series does not".
                let (rate_start_ns, rate_end_ns) = self.rate_window(context);
                let (mut results, per_dimension_diagnostics) =
                    self.compute_result_map(&mask, rate_start_ns, rate_end_ns);
                self.remove_unpartitioned_results(&mut results);
                let curves = self.compute_sweep_curves(&mask);
                self.inject_sweep_results(
                    &mut results,
                    &curves,
                    &mask,
                    context.start_ns.map(|value| value as f64),
                    context.end_ns.map(|value| value as f64),
                );
                let (mut timeslices, timeslice_diagnostics) =
                    self.compute_timeslices(&mask, &curves);
                for timeslice in &mut timeslices {
                    self.remove_unpartitioned_results(&mut timeslice.metrics);
                }
                let explained = diagnostic_keys(aggregate_diagnostics);
                let mut diagnostics = diagnostics_beyond(
                    per_dimension_diagnostics.iter().copied(),
                    &explained,
                    DiagnosticScope::InferenceSeries,
                );
                let explained = explained
                    .into_iter()
                    .chain(diagnostic_keys(&per_dimension_diagnostics))
                    .collect::<BTreeSet<_>>();
                diagnostics.extend(diagnostics_beyond(
                    timeslice_diagnostics,
                    &explained,
                    DiagnosticScope::Timeslices,
                ));
                (!results.is_empty()).then_some(InferenceMetricSeriesSummary {
                    dimensions,
                    results,
                    timeslices,
                    diagnostics,
                })
            })
            .collect()
    }

    fn remove_unpartitioned_results(&self, results: &mut BTreeMap<String, MetricResult>) {
        // Externally injected scalars describe the run/phase as a whole. Copying
        // total GPU energy, for example, into every endpoint/model series would
        // imply a partition the telemetry producer never measured.
        for tag in self.injected_scalars.keys() {
            results.remove(tag.as_str());
        }
        results.remove(MetricTagId::NetworkRtt.as_str());
        results.remove(MetricTagId::E2eNormalizedInteractivityP75.as_str());
        results.remove(MetricTagId::E2eNormalizedInteractivityP90.as_str());
    }

    fn compute_record_metrics(
        &mut self,
        row: usize,
        caps: Capabilities,
        first_content_chunk_tokens: Option<u64>,
        first_content_chunk_explicit_empty: bool,
        uses_server_counts: bool,
    ) {
        let latency = self.store.metric_f64(row, MetricTagId::RequestLatency);
        let ttft = self.store.metric_f64(row, MetricTagId::TimeToFirstToken);
        let osl = self
            .store
            .metric_f64(row, MetricTagId::OutputSequenceLength);
        let isl = self.store.metric_f64(row, MetricTagId::InputSequenceLength);
        let wall_ns = self.store.end_ns()[row] - self.store.start_ns()[row];

        // The ITL-family divisor. An explicit empty first content chunk set TTFT
        // without delivering a token, so the oracle divides by the whole OSL;
        // every other shape uses the first-chunk-aware `OSL - 1` fallback.
        let decode_tokens = |osl: u64| {
            if first_content_chunk_explicit_empty {
                decode_tokens_after_explicit_empty_first_chunk(osl)
            } else {
                decode_tokens_after_first_chunk(osl, first_content_chunk_tokens)
            }
        };

        if let (Some(latency), Some(ttft), Some(osl)) = (latency, ttft, osl)
            && let Some(decode_tokens) = decode_tokens(osl as u64)
        {
            self.set_finite_record(
                row,
                caps,
                MetricTagId::InterTokenLatency,
                (latency - ttft) / decode_tokens as f64,
            );
        }
        // Client-observed interval from the first to final content response.
        // `ttft` is only populated for streaming records, so this naturally
        // limits to streaming (matching the STREAMING_TOKENS_ONLY catalog flag).
        // `latency < ttft` should be impossible under a correct transport, but
        // guard it explicitly: Python raises and drops the record metric in
        // that case, so Rust must go absent too rather than silently storing
        // a negative duration.
        if let (Some(latency), Some(ttft)) = (latency, ttft)
            && latency >= ttft
        {
            self.set_finite_record(row, caps, MetricTagId::DecodeDuration, latency - ttft);
        }
        // Decode measured through the transport terminal rather than the last
        // content response. `latency` stops at `last_content_ns`, so a trailing
        // usage-only chunk or `[DONE]` frame is invisible to `DecodeDuration`
        // but is included here.
        if let Some(ttft) = ttft
            && wall_ns >= ttft
        {
            let full_decode = wall_ns - ttft;
            self.set_finite_record(row, caps, MetricTagId::FullDecodeDuration, full_decode);
            if let Some(osl) = osl
                && let Some(decode_tokens) = decode_tokens(osl as u64)
            {
                let full_itl = full_decode / decode_tokens as f64;
                self.set_finite_record(
                    row,
                    caps,
                    MetricTagId::FullResponseInterTokenLatency,
                    full_itl,
                );
                if full_itl != 0.0 {
                    self.set_finite_record(
                        row,
                        caps,
                        MetricTagId::FullResponseOutputTokenThroughputPerUser,
                        1.0 / (full_itl * SECONDS_PER_NANO),
                    );
                }
            }
        }
        if let Some(itl) = self.store.metric_f64(row, MetricTagId::InterTokenLatency)
            && itl != 0.0
        {
            self.set_finite_record(
                row,
                caps,
                MetricTagId::OutputTokenThroughputPerUser,
                1.0 / (itl * SECONDS_PER_NANO),
            );
        }
        if let (Some(osl), Some(latency)) = (osl, latency)
            && latency != 0.0
        {
            self.set_finite_record(
                row,
                caps,
                MetricTagId::E2eOutputTokenThroughput,
                osl / (latency * SECONDS_PER_NANO),
            );
        }
        if let (Some(isl), Some(ttft)) = (isl, ttft)
            && ttft != 0.0
        {
            self.set_finite_record(
                row,
                caps,
                MetricTagId::PrefillThroughputPerUser,
                isl / (ttft * SECONDS_PER_NANO),
            );
        }
        if let (Some(audio_seconds), Some(latency)) = (
            self.store.metric_f64(row, MetricTagId::AudioDuration),
            latency,
        ) && latency > 0.0
        {
            self.set_finite_record(
                row,
                caps,
                MetricTagId::Rtfx,
                audio_seconds / (latency * SECONDS_PER_NANO),
            );
        }

        // A promoted continuation has no independent client count to compare,
        // even when the rest of this run uses client tokenization.
        if !uses_server_counts {
            self.compute_usage_differences(row, caps);
        }
        self.compute_osl_mismatch(row, caps);

        if let (Some(reasoning), Some(output)) = (
            self.store.metric_f64(row, MetricTagId::ReasoningTokenCount),
            self.store.metric_f64(row, MetricTagId::OutputTokenCount),
        ) && output != 0.0
        {
            self.set_finite_record(
                row,
                caps,
                MetricTagId::ThinkingEfficiency,
                reasoning / output,
            );
        }

        if let (Some(images), Some(latency)) =
            (self.store.metric_f64(row, MetricTagId::NumImages), latency)
        {
            if latency != 0.0 {
                self.set_finite_record(
                    row,
                    caps,
                    MetricTagId::ImageThroughput,
                    images / (latency * SECONDS_PER_NANO),
                );
            }
            if images != 0.0 {
                self.set_finite_record(
                    row,
                    caps,
                    MetricTagId::ImageLatency,
                    latency * MILLIS_PER_NANO / images,
                );
            }
        }

        self.sum_record_metrics(
            row,
            caps,
            MetricTagId::HttpReqConnectionOverhead,
            &[
                MetricTagId::HttpReqBlocked,
                MetricTagId::HttpReqDnsLookup,
                MetricTagId::HttpReqConnecting,
            ],
        );
        self.sum_record_metrics(
            row,
            caps,
            MetricTagId::HttpReqTotal,
            &[
                MetricTagId::HttpReqBlocked,
                MetricTagId::HttpReqDnsLookup,
                MetricTagId::HttpReqConnecting,
                MetricTagId::HttpReqSending,
                MetricTagId::HttpReqWaiting,
                MetricTagId::HttpReqReceiving,
            ],
        );
        if let (Some(ttft), Some(setup)) = (
            ttft,
            self.store.metric_f64(row, MetricTagId::StreamSetupLatency),
        ) {
            self.set_finite_record(row, caps, MetricTagId::StreamPrefillLatency, ttft - setup);
        }
    }

    fn compute_usage_differences(&mut self, row: usize, caps: Capabilities) {
        // The caller admits only client-count records. A mixed-profile run's
        // default mode cannot suppress a client profile's independent counts.
        let prompt = percent_difference(
            self.store.metric_f64(row, MetricTagId::UsagePromptTokens),
            self.store.metric_f64(row, MetricTagId::InputSequenceLength),
        );
        let completion = percent_difference(
            self.store
                .metric_f64(row, MetricTagId::UsageCompletionTokens),
            self.store.observed_output_sequence_length(row),
        );
        let reasoning = percent_difference(
            self.store
                .metric_f64(row, MetricTagId::UsageReasoningTokens),
            self.store.metric_f64(row, MetricTagId::ReasoningTokenCount),
        );
        if let Some(value) = prompt {
            self.set_finite_record(row, caps, MetricTagId::UsagePromptTokensDiffPct, value);
        }
        if let Some(value) = completion {
            self.set_finite_record(row, caps, MetricTagId::UsageCompletionTokensDiffPct, value);
        }
        if let Some(value) = reasoning {
            self.set_finite_record(row, caps, MetricTagId::UsageReasoningTokensDiffPct, value);
        }
        if let (Some(prompt), Some(completion)) = (prompt, completion) {
            let discrepant = prompt > self.config.usage_diff_threshold_pct
                || completion > self.config.usage_diff_threshold_pct
                || reasoning.is_some_and(|value| value > self.config.usage_diff_threshold_pct);
            self.store.set_metric_f64_when_applicable(
                row,
                caps,
                MetricTagId::UsageDiscrepancyCount,
                f64::from(discrepant),
            );
        }
    }

    fn compute_osl_mismatch(&mut self, row: usize, caps: Capabilities) {
        // The oracle's `MetricFlags.DISABLE_ON_ACCURACY` filter removes this
        // family from an accuracy run's metric set entirely, so neither the
        // per-record columns nor the mismatch warning exist there.
        if self.config.disable_on_accuracy {
            return;
        }
        let requested = self
            .store
            .metric_f64(row, MetricTagId::RequestedOutputSequenceLength);
        let actual = self
            .store
            .metric_f64(row, MetricTagId::OutputSequenceLength);
        let (Some(requested), Some(actual)) = (requested, actual) else {
            return;
        };
        if requested == 0.0 {
            return;
        }
        let diff_pct = (actual - requested) / requested * 100.0;
        self.set_finite_record(row, caps, MetricTagId::OslMismatchDiffPct, diff_pct);
        let threshold = (requested * self.config.osl_mismatch_threshold_pct / 100.0)
            .min(self.config.osl_mismatch_max_tokens);
        let is_mismatch = (actual - requested).abs() > threshold;
        self.store.set_metric_f64_when_applicable(
            row,
            caps,
            MetricTagId::OslMismatchCount,
            f64::from(is_mismatch),
        );
        // The oracle warns where its counter increments: a counted mismatch
        // under the same capability gate.
        if self.warns_osl_mismatch
            && is_mismatch
            && self.store.metric_f64(row, MetricTagId::OslMismatchCount) == Some(1.0)
        {
            aiperf_core::oracle_log!(
                aiperf_core::model::report::oracle_log::records::OslMismatch {
                    actual,
                    requested,
                    diff_pct,
                }
            );
        }
    }

    fn compute_good_request(&mut self, row: usize, caps: Capabilities) {
        // The pinned processor excludes the GOODPUT family without SLOs,
        // regardless of the metric class's standalone zero fallback.
        if self.config.slos.is_empty() {
            return;
        }
        let passes = self.config.slos.iter().all(|slo| {
            let Some(value) = self.store.metric_f64(row, slo.tag) else {
                return false;
            };
            // Direction logic is the shared `Definition::passes_threshold`;
            // `slo.definition` was captured at construction, so this
            // per-record path performs no registry lookup.
            slo.passes(value)
        });
        self.store.set_metric_f64_when_applicable(
            row,
            caps,
            MetricTagId::GoodRequestCount,
            f64::from(passes),
        );
    }

    fn sum_record_metrics(
        &mut self,
        row: usize,
        caps: Capabilities,
        output: MetricTagId,
        inputs: &[MetricTagId],
    ) {
        // Every component is a required metric in the oracle. A partial sum
        // would report a measured total for an incompletely measured request.
        let sum = inputs.iter().try_fold(0.0, |sum, tag| {
            self.store.metric_f64(row, *tag).map(|value| sum + value)
        });
        if let Some(sum) = sum {
            self.set_finite_record(row, caps, output, sum);
        }
    }

    fn set_finite_record(&mut self, row: usize, caps: Capabilities, tag: MetricTagId, value: f64) {
        if value.is_finite() {
            self.store
                .set_metric_f64_when_applicable(row, caps, tag, value);
        }
    }

    fn compute_result_map(
        &self,
        mask: &[bool],
        window_start_ns: Option<i64>,
        window_end_ns: Option<i64>,
    ) -> (BTreeMap<String, MetricResult>, Vec<DiagnosticEntry>) {
        self.compute_result_map_for_rows(mask, None, window_start_ns, window_end_ns, None)
    }

    // Timeslices already know their start-cohort rows in absolute-slot order.
    // Keep their dense mask for the remaining mask consumers, but do not scan
    // every run-sized numeric/ragged column again to materialize that cohort.
    //
    // `only_kind` restricts the catalog scan to one metric tier and skips the
    // passes whose results that tier's consumers never read (the derived pass,
    // the error-adjusted bands, and the network-adjusted injections). `None`
    // computes the full map.
    fn compute_result_map_for_rows(
        &self,
        mask: &[bool],
        selected_rows: Option<&[usize]>,
        window_start_ns: Option<i64>,
        window_end_ns: Option<i64>,
        only_kind: Option<MetricType>,
    ) -> (BTreeMap<String, MetricResult>, Vec<DiagnosticEntry>) {
        let mut scalars = FxHashMap::<MetricTagId, f64>::default();
        let mut record_arrays = FxHashMap::<MetricTagId, (Vec<f64>, f64)>::default();
        let mut results = BTreeMap::new();
        let mut diagnostics = Vec::new();
        // The count the `adj_*` bands inflate against, read from the stored
        // `ErrorRequestCount` column rather than from the classified outcome.
        //
        // The two populations are the same except for one row: a fired planned
        // abort is `Failed` at the transport but carries no `UNSUCCESSFUL`
        // capability, so it has no `ErrorRequestCount` and is not an error for
        // accounting. Reading the outcome here would count it anyway and append
        // an `+inf` sample to every failure-inflated band, which is a latency
        // claim about a row the plan asked to abort. The column is stored per row and copied by
        // `merge_mapped_rows`, so it carries across a worker-group merge.
        //
        // It is still not `errored` alone: a cancelled request delivered
        // nothing either, and it does carry the column, so it keeps inflating.
        let error_count = match selected_rows {
            Some(rows) => rows
                .iter()
                .filter(|&&row| {
                    self.store
                        .metric_f64(row, MetricTagId::ErrorRequestCount)
                        .is_some()
                })
                .count(),
            None => mask
                .iter()
                .enumerate()
                .filter(|(row, selected)| {
                    **selected
                        && self
                            .store
                            .metric_f64(*row, MetricTagId::ErrorRequestCount)
                            .is_some()
                })
                .count(),
        };
        // `adj_effective_latency` uses the narrower canonical population:
        // an unsuccessful record only inflates the band when it carried
        // admission metadata.
        let effective_error_count = self
            .store
            .numeric_column(MetricTagId::CreditToStartLatency)
            .map_or(0, |credit_to_start| match selected_rows {
                Some(rows) => rows
                    .iter()
                    .filter(|&&row| {
                        self.store
                            .metric_f64(row, MetricTagId::ErrorRequestCount)
                            .is_some()
                            && credit_to_start.get(row).is_some()
                    })
                    .count(),
                None => mask
                    .iter()
                    .enumerate()
                    .filter(|(row, selected)| {
                        **selected
                            && self
                                .store
                                .metric_f64(*row, MetricTagId::ErrorRequestCount)
                                .is_some()
                            && credit_to_start.get(*row).is_some()
                    })
                    .count(),
            });

        for spec in CATALOG.iter().filter(|spec| {
            spec.kind != MetricType::Derived
                && only_kind.is_none_or(|kind| spec.kind == kind)
                && self.run_metric_applicable(spec.tag)
        }) {
            if spec.tag == MetricTagId::InterChunkLatency {
                let Some(backend) = self.store.ragged_column(spec.tag) else {
                    continue;
                };
                let values = match selected_rows {
                    Some(rows) => rows
                        .iter()
                        .filter_map(|row| backend.values_for_record(*row))
                        .flat_map(|values| values.iter().copied())
                        .collect(),
                    None => backend.values_for_mask(mask),
                };
                if values.is_empty() {
                    continue;
                }
                let sum = values.iter().sum::<f64>();
                scalars.insert(spec.tag, sum);
                if error_count > 0
                    && spec
                        .flags
                        .contains(MetricFlags::PERCENTILE_INCLUDES_FAILED_REQUESTS)
                {
                    record_arrays.insert(spec.tag, (values.clone(), sum));
                }
                if let Some(stats) = linear_distribution(spec.tag.as_str(), values, sum, 0) {
                    let result = MetricResult::distribution_from_spec(spec, stats);
                    results.insert(result.tag.clone(), result);
                }
                continue;
            }

            let Some(column) = self.store.numeric_column(spec.tag) else {
                continue;
            };
            // The pin success-masks the effective-latency base
            // distribution (`_success_mask`) on RAW
            // facts, not the collapsed outcome — a cancelled-with-error
            // record classifies as `Outcome::Canceled` yet carries
            // `RequestCancellationError`, and the oracle converts no-content
            // records (including cancelled-empty ones) into errors before
            // aggregation. Mask on the store's raw `errored` column plus the
            // content-presence column written at ingest (RequestCount cannot
            // carry it — it is suppressed for every cancellation);
            // cancelled-without-error records with content stay, as the
            // oracle's `has_error` mask keeps them. The stored per-record
            // value column still carries every admitted row's value; the
            // mask applies here, at aggregation.
            let keep_for_base = |row: usize| {
                spec.tag != MetricTagId::EffectiveLatency
                    || (!self.store.errored()[row] && !self.store.is_empty_response(row))
            };
            let values: Vec<f64> = match selected_rows {
                Some(rows) => {
                    assert_eq!(column.values().len(), mask.len());
                    rows.iter()
                        .filter(|row| keep_for_base(**row))
                        .filter_map(|row| column.get(*row))
                        .collect()
                }
                None => mask
                    .iter()
                    .enumerate()
                    .filter(|(row, selected)| **selected && keep_for_base(*row))
                    .filter_map(|(row, _)| column.get(row))
                    .collect(),
            };
            if values.is_empty() {
                continue;
            }
            match spec.kind {
                MetricType::Record => {
                    // Both selectors preserve absolute request-slot order.
                    let sum = values.iter().sum();
                    scalars.insert(spec.tag, sum);
                    if error_count > 0
                        && spec
                            .flags
                            .contains(MetricFlags::PERCENTILE_INCLUDES_FAILED_REQUESTS)
                    {
                        record_arrays.insert(spec.tag, (values.clone(), sum));
                    }
                    if let Some(stats) = linear_distribution(spec.tag.as_str(), values, sum, 0) {
                        let result = MetricResult::distribution_from_spec(spec, stats);
                        results.insert(result.tag.clone(), result);
                    }
                }
                MetricType::Aggregate => {
                    let scalar =
                        aggregate_values(&values, spec.aggregation.unwrap_or(AggregationKind::Sum));
                    scalars.insert(spec.tag, scalar);
                    let result =
                        MetricResult::scalar_from_spec(spec, MetricValue::from_f64(scalar, false));
                    results.insert(result.tag.clone(), result);
                }
                // Excluded by the filter above; derived metrics are computed
                // from these scalars afterwards.
                MetricType::Derived => continue,
            }
        }

        for (tag, value) in &self.injected_scalars {
            if !self.run_metric_applicable(*tag) {
                continue;
            }
            if let Some(value) = value.as_f64() {
                scalars.insert(*tag, value);
            }
            let result = MetricResult::scalar(*tag, *value);
            results.insert(result.tag.clone(), result);
        }

        let observation = window_duration(window_start_ns, window_end_ns);
        // A `only_kind` caller consumes no derived result, so the whole pass is
        // skipped rather than computed and discarded.
        if only_kind.is_none() {
            for &tag in DERIVED_TOPO_ORDER.iter() {
                let spec = spec_for(tag);
                if spec.kind != MetricType::Derived
                    || scalars.contains_key(&tag)
                    || spec.source.is_injected()
                    || !self.run_metric_applicable(tag)
                {
                    continue;
                }
                match derive_scalar(tag, &scalars, observation) {
                    aiperf_core::model::metrics::sample::Sample::Value(value) => {
                        scalars.insert(tag, value);
                        let result = MetricResult::scalar_from_spec(
                            spec,
                            MetricValue::from_f64(value, false),
                        );
                        results.insert(result.tag.clone(), result);
                    }
                    aiperf_core::model::metrics::sample::Sample::Absent(why) => {
                        diagnostics.push(DiagnosticEntry {
                            metric: tag.as_str(),
                            reason: why.as_str(),
                            scope: DiagnosticScope::Run,
                        });
                    }
                }
            }
        }

        // The `adj_*` bands are derived results; a `only_kind` caller discards
        // them, so the pass is skipped.
        if only_kind.is_none() && error_count > 0 {
            for (tag, (values, sum)) in &record_arrays {
                let spec = spec_for(*tag);
                if !spec
                    .flags
                    .contains(MetricFlags::PERCENTILE_INCLUDES_FAILED_REQUESTS)
                {
                    continue;
                }
                let mut inflated = values.clone();
                inflated.extend(std::iter::repeat_n(f64::INFINITY, error_count));
                if let Some(stats) =
                    nearest_distribution(format!("adj_{}", tag.as_str()), inflated, *sum, true)
                {
                    let result = MetricResult::adjusted_from_parent(spec, stats);
                    results.insert(result.tag.clone(), result);
                }
            }
        }
        if only_kind.is_none()
            && effective_error_count > 0
            && let Some(effective) = self.store.numeric_column(MetricTagId::EffectiveLatency)
        {
            // `effective_latency`'s stored column carries unsuccessful
            // admitted rows at their own end; the pin success-masks the base
            // distribution (applied at aggregation, above). The adjusted band
            // keeps its canonical population — successful finite values plus
            // one +inf per unsuccessful admitted record — so restrict the
            // finite population back to successes before appending.
            let values: Vec<f64> = match selected_rows {
                Some(rows) => rows
                    .iter()
                    .filter(|&&row| self.store.outcome(row).is_success())
                    .filter_map(|&row| effective.get(row))
                    .collect(),
                None => mask
                    .iter()
                    .enumerate()
                    .filter(|(row, selected)| **selected && self.store.outcome(*row).is_success())
                    .filter_map(|(row, _)| effective.get(row))
                    .collect(),
            };
            if !values.is_empty() {
                let sum = values.iter().sum();
                let mut inflated = values;
                inflated.extend(std::iter::repeat_n(f64::INFINITY, effective_error_count));
                if let Some(stats) =
                    nearest_distribution("adj_effective_latency", inflated, sum, true)
                {
                    let result = MetricResult::adjusted_from_parent(
                        spec_for(MetricTagId::EffectiveLatency),
                        stats,
                    );
                    results.insert(result.tag.clone(), result);
                }
            }
        }

        // The network-adjusted family is derived; a `only_kind` caller discards
        // it, so the injection is skipped.
        if only_kind.is_none() {
            self.inject_network_adjusted(mask, &mut results);
        }
        (results, diagnostics)
    }

    /// Injects the run-scoped E2E normalized-interactivity p75/p90 values.
    ///
    /// The slow-tail convention percentiles seconds-per-output-token first and
    /// then inverts the selected percentile.  It intentionally runs only for
    /// the aggregate export: values are not a per-model or timeslice family.
    fn inject_e2e_normalized_interactivity(
        &self,
        mask: &[bool],
        results: &mut BTreeMap<String, MetricResult>,
    ) {
        let (Some(latency), Some(output)) = (
            self.store.numeric_column(MetricTagId::RequestLatency),
            self.store.numeric_column(MetricTagId::OutputSequenceLength),
        ) else {
            return;
        };
        let ttft = self.store.numeric_column(MetricTagId::TimeToFirstToken);
        let input = self.store.numeric_column(MetricTagId::InputSequenceLength);
        let mut ratios = Vec::new();
        for (row, selected) in mask.iter().enumerate() {
            if !selected {
                continue;
            }
            let (Some(latency_ns), Some(output_tokens)) = (latency.get(row), output.get(row))
            else {
                continue;
            };
            if !(latency_ns.is_finite()
                && latency_ns > 0.0
                && output_tokens.is_finite()
                && output_tokens > 0.0)
            {
                continue;
            }
            if ttft.is_some_and(|column| {
                !column
                    .get(row)
                    .is_some_and(|value| value.is_finite() && value > 0.0)
            }) || input.is_some_and(|column| {
                !column
                    .get(row)
                    .is_some_and(|value| value.is_finite() && value > 0.0)
            }) {
                continue;
            }
            let ratio = (latency_ns / NANOS_PER_SECOND) / output_tokens;
            if ratio.is_finite() && ratio > 0.0 {
                ratios.push(ratio);
            }
        }
        let sum = ratios.iter().sum();
        let Some(stats) = linear_distribution("e2e_normalized_interactivity", ratios, sum, 0)
        else {
            return;
        };
        for (tag, percentile) in [
            (MetricTagId::E2eNormalizedInteractivityP75, 75),
            (MetricTagId::E2eNormalizedInteractivityP90, 90),
        ] {
            let Some(ratio) = stats
                .percentiles
                .get(&percentile)
                .and_then(|value| value.as_f64())
            else {
                continue;
            };
            let value = 1.0 / ratio;
            if value.is_finite() {
                let result = MetricResult::finite(tag, value);
                results.insert(result.tag.clone(), result);
            }
        }
    }

    /// Injects the three network-adjusted latency distributions, the
    /// clamped-record count, and `network_rtt`.
    ///
    /// Each selected row is adjusted by the RTT stamped on that row -- its own
    /// worker group's -- and rows without an RTT are excluded. A record clamps
    /// when any of its adjusted values would go negative; that count is
    /// surfaced rather than absorbed so a sub-RTT latency stays visible.
    fn inject_network_adjusted(&self, mask: &[bool], results: &mut BTreeMap<String, MetricResult>) {
        if self.network_rtt_by_worker_group.is_empty() {
            return;
        }
        let mut clamped = vec![false; mask.len()];
        let mut any_adjusted = false;
        for (target, source) in [
            (
                MetricTagId::NetworkAdjustedRequestLatency,
                MetricTagId::RequestLatency,
            ),
            (
                MetricTagId::NetworkAdjustedTimeToFirstToken,
                MetricTagId::TimeToFirstToken,
            ),
            (
                MetricTagId::NetworkAdjustedTimeToFirstOutputToken,
                MetricTagId::TimeToFirstOutputToken,
            ),
        ] {
            let Some(column) = self.store.numeric_column(source) else {
                continue;
            };
            debug_assert_eq!(
                column.values().len(),
                mask.len(),
                "{source:?} column is misaligned with the export mask"
            );
            let mut adjusted = Vec::new();
            for (row, value) in column.values().iter().copied().enumerate() {
                if !mask[row] || value.is_nan() {
                    continue;
                }
                let Some(rtt_ns) = self.store.network_rtt_ns(row) else {
                    continue;
                };
                if value < rtt_ns {
                    clamped[row] = true;
                }
                adjusted.push((value - rtt_ns).max(0.0));
            }
            let sum = adjusted.iter().sum::<f64>();
            let Some(stats) = linear_distribution(target.as_str(), adjusted, sum, 0) else {
                continue;
            };
            any_adjusted = true;
            let result = MetricResult::distribution_from_spec(spec_for(target), stats);
            results.insert(result.tag.clone(), result);
        }
        if any_adjusted {
            let count = clamped.iter().filter(|clamped| **clamped).count();
            let result =
                MetricResult::finite(MetricTagId::NetworkAdjustedClampedRecords, count as f64);
            results.insert(result.tag.clone(), result);
        }
        if let Some(result) = self.network_rtt_result() {
            results.insert(result.tag.clone(), result);
        }
    }

    /// Builds `network_rtt` as the run-level mean RTT's degenerate band.
    ///
    /// Oracle parity: the analyzer's
    /// `_network_rtt_result` takes ONE run-level mean RTT and always
    /// constructs the full statistics band over that single value —
    /// `avg`/`sum`/`min`/`max` and all nine percentiles equal to the mean,
    /// `std` 0, count 1 (dropped at export as a DERIVED metric). The band
    /// therefore never scales with the worker-group count: the per-group
    /// effective RTTs pool to their mean before the band is built. The
    /// distributed controller already sample-weight-pools groups that share
    /// a host before recording them here; across distinct hosts this
    /// mean-of-group-means weights each group equally rather than each probe
    /// sample, the same disclosed multi-host policy divergence as the
    /// per-row adjustment (journal-only). Rows do not record their group id,
    /// so every export context -- aggregate, timeslice, or masked -- reports
    /// the whole-run value.
    fn network_rtt_result(&self) -> Option<MetricResult> {
        let values = self
            .network_rtt_by_worker_group
            .values()
            .copied()
            .collect::<Vec<_>>();
        if values.is_empty() {
            return None;
        }
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let stats = linear_distribution(MetricTagId::NetworkRtt.as_str(), vec![mean], mean, 0)?;
        Some(MetricResult::distribution_from_spec(
            spec_for(MetricTagId::NetworkRtt),
            stats,
        ))
    }

    /// Injects the anchored replay send-lag family from the raw
    /// `replay_send_schedule_offset` record column.
    ///
    /// The wall-clock instant of the fixed-schedule zero is not itself
    /// recorded, so the raw per-request offset (actual send time minus
    /// intended send time) is only meaningful as a difference. Lag is
    /// therefore reported relative to the least-late request of the run:
    /// `lag_i = offset_i - min(offset)`. Percentiles are shift-equivariant
    /// (`percentile(X - c) = percentile(X) - c`), so the anchored p50/p90/p99
    /// are derived from the already-computed offset distribution's min and
    /// percentiles rather than re-sorting a shifted copy.
    ///
    /// Deliberately called once from [`Self::export_results`] on the
    /// aggregate mask, not from [`Self::compute_result_map`]: this mirrors
    /// Python's `timeslice_derivable = False`, which has no equivalent
    /// catalog field in Rust. Re-anchoring each timeslice or inference-series
    /// dimension at its own least-late request would erase the cumulative
    /// schedule drift this family exists to expose.
    fn inject_replay_sched_lag(&self, mask: &[bool], results: &mut BTreeMap<String, MetricResult>) {
        let Some(column) = self
            .store
            .numeric_column(MetricTagId::ReplaySendScheduleOffset)
        else {
            return;
        };
        let offsets = column
            .masked_values(mask)
            .into_iter()
            .filter(|value| value.is_finite())
            .collect::<Vec<_>>();
        if offsets.is_empty() {
            return;
        }
        let min_offset_ns = offsets.iter().copied().fold(f64::INFINITY, f64::min);
        let sum = offsets.iter().sum::<f64>();
        let Some(stats) = linear_distribution("replay_send_schedule_offset", offsets, sum, 0)
        else {
            return;
        };
        let lag_ns_at = |percentile: u32| -> Option<f64> {
            stats
                .percentiles
                .get(&percentile)
                .and_then(|value| value.as_f64())
                .map(|value| value - min_offset_ns)
        };
        let (Some(p50_ns), Some(p90_ns), Some(p99_ns)) =
            (lag_ns_at(50), lag_ns_at(90), lag_ns_at(99))
        else {
            return;
        };
        for (tag, lag_ns) in [
            (MetricTagId::ReplaySchedLagP50, p50_ns),
            (MetricTagId::ReplaySchedLagP90, p90_ns),
            (MetricTagId::ReplaySchedLagP99, p99_ns),
        ] {
            // `p(offset - min) / NANOS_PER_MILLIS`, the reference analyzer's
            // single division.
            let result = MetricResult::finite(tag, lag_ns / NANOS_PER_MILLISECOND);
            results.insert(result.tag.clone(), result);
        }

        let p99_ms = p99_ns / NANOS_PER_MILLISECOND;
        let degraded = p99_ms > REPLAY_SCHED_DEGRADED_THRESHOLD_MS;
        let result = MetricResult::finite(
            MetricTagId::ReplaySchedDegraded,
            if degraded { 1.0 } else { 0.0 },
        );
        results.insert(result.tag.clone(), result);
        if degraded {
            tracing::warn!(
                p50_ms = p50_ns / NANOS_PER_MILLISECOND,
                p90_ms = p90_ns / NANOS_PER_MILLISECOND,
                p99_ms = p99_ms,
                threshold_ms = REPLAY_SCHED_DEGRADED_THRESHOLD_MS,
                "fixed-schedule replay send timing degraded: anchored send-lag p99 exceeded threshold"
            );
        }
    }

    fn compute_sweep_curves(&self, mask: &[bool]) -> SweepLineCurves {
        let all_selected = mask.iter().all(|selected| *selected);
        let start = masked_values(self.store.start_ns(), mask, all_selected);
        // Request sweeps end at the retained response, not transport closure.
        // Raw transport and first-token observations remain separate dimensions.
        let end = masked_values(self.store.response_end_ns(), mask, all_selected);
        // Aggregate image throughput divides by content-bounded benchmark
        // duration. Keep the image sweep-line on that same boundary rather
        // than extending it across transport-only trailing frames.
        let sample_end = self
            .store
            .numeric_column(MetricTagId::MaxResponseTimestamp)
            .map_or_else(
                || Cow::Owned(vec![f64::NAN; mask.len()]),
                |column| masked_values(column.values(), mask, all_selected),
            );
        let numeric = |tag| {
            self.store.numeric_column(tag).map_or_else(
                || Cow::Owned(vec![f64::NAN; mask.len()]),
                |column| masked_values(column.values(), mask, all_selected),
            )
        };
        // Only an admitted TTFT establishes a generation boundary; a raw
        // first-token observation cannot bypass capability or outcome gates.
        let ttft = numeric(MetricTagId::TimeToFirstToken);
        let generation_start: Vec<f64> = start
            .iter()
            .zip(ttft.iter())
            .map(|(&start, &ttft)| start + ttft)
            .collect();
        let input = numeric(MetricTagId::InputSequenceLength);
        let output = numeric(MetricTagId::OutputSequenceLength);
        let num_images = numeric(MetricTagId::NumImages);

        if let Some(replay) = self.store.inter_chunk_latency_replay()
            && !replay.values.is_empty()
        {
            let mut offsets = replay.offsets.to_vec();
            offsets.resize(mask.len(), 0);
            let mut lengths = replay.lengths.to_vec();
            lengths.resize(mask.len(), 0);
            let icl = IclSeries::new(replay.values, &offsets, &lengths, replay.append_order);
            return SweepLineCurves::compute(
                start.as_ref(),
                generation_start.as_ref(),
                end.as_ref(),
                sample_end.as_ref(),
                input.as_ref(),
                output.as_ref(),
                num_images.as_ref(),
                Some(icl),
            );
        }
        SweepLineCurves::compute(
            start.as_ref(),
            generation_start.as_ref(),
            end.as_ref(),
            sample_end.as_ref(),
            input.as_ref(),
            output.as_ref(),
            num_images.as_ref(),
            None,
        )
    }

    fn inject_sweep_results(
        &self,
        results: &mut BTreeMap<String, MetricResult>,
        curves: &SweepLineCurves,
        source_mask: &[bool],
        window_start_ns: Option<f64>,
        window_end_ns: Option<f64>,
    ) {
        if curves.concurrency.is_empty() {
            return;
        }
        let start = window_start_ns.unwrap_or(curves.concurrency.timestamps_ns()[0]);
        let end = window_end_ns
            .unwrap_or_else(|| *curves.concurrency.timestamps_ns().last().unwrap_or(&start));
        // Sweeps window the context's curves, not the slice's start cohort.
        // A request started earlier can still contribute in this window. Use
        // admitted source presence on overlapping context rows, never curve
        // magnitude: empty inputs fabricate zero but observed zero is valid.
        let has_source_value = |tag| {
            // Request sources share the response-bounded curve lifetime.
            // Keep image admission independent of the request sweep change.
            let source_end = if tag == MetricTagId::NumImages {
                self.store.end_ns()
            } else {
                self.store.response_end_ns()
            };
            self.store.numeric_column(tag).is_some_and(|column| {
                source_mask.iter().enumerate().any(|(row, selected)| {
                    *selected
                        && self.store.start_ns()[row] < end
                        && source_end[row] > start
                        && column.get(row).is_some_and(f64::is_finite)
                })
            })
        };
        let presence = [
            has_source_value(MetricTagId::NumImages),
            has_source_value(MetricTagId::InputSequenceLength),
            has_source_value(MetricTagId::OutputSequenceLength),
            has_source_value(MetricTagId::TimeToFirstToken),
        ];
        self.inject_sweep_results_with_presence(
            results,
            curves,
            start,
            end,
            window_end_ns,
            presence,
        );
    }

    fn inject_sweep_results_with_presence(
        &self,
        results: &mut BTreeMap<String, MetricResult>,
        curves: &SweepLineCurves,
        start: f64,
        end: f64,
        window_end_ns: Option<f64>,
        [
            has_image_value,
            has_input_value,
            has_output_value,
            has_token_timing,
        ]: [bool; 4],
    ) {
        // Whole-run image metrics use the same content-bounded end timestamp as
        // `BenchmarkDuration` and `ImageSamplesPerSecond`. Explicit caller
        // windows remain authoritative for every metric family.
        let sample_end = window_end_ns.unwrap_or_else(|| {
            results
                .get(MetricTagId::MaxResponseTimestamp.as_str())
                .and_then(MetricResult::finite_value)
                .unwrap_or(end)
        });
        for sweep in curves.compute_metrics(start, end, sample_end) {
            if let Some(result) = metric_result_from_sweep(sweep) {
                let Some(tag) = result.source_tag else {
                    continue;
                };
                let applies = spec_for(tag).applies;
                // Decode concurrency measures the first-token-to-end interval;
                // observed TTFT establishes it even when OSL is unavailable.
                // Token throughput still requires an admitted output count.
                if !self.run_metric_applicable(tag)
                    || (applies.contains(Capabilities::IMAGE_INPUT) && !has_image_value)
                    || (applies.contains(Capabilities::TOKENIZES_INPUT) && !has_input_value)
                    || (applies.contains(Capabilities::OUTPUT_TOKENS)
                        && !has_output_value
                        && !(tag == MetricTagId::EffectiveDecodeConcurrency && has_token_timing))
                {
                    continue;
                }
                results.insert(result.tag.clone(), result);
            }
        }
    }

    /// Precomputes per-slice overlapping source presence in O(N + S) via a
    /// difference array, matching the exact `start_ns[row] < end && source_end[row] > start`
    /// overlap predicate for every slice.
    fn precompute_slice_source_presence(
        &self,
        base_mask: &[bool],
        tag: MetricTagId,
        min_start: f64,
        slice_duration: f64,
        run_end: f64,
        slice_count: usize,
    ) -> Vec<bool> {
        let Some(column) = self.store.numeric_column(tag) else {
            return vec![false; slice_count];
        };
        let source_start = self.store.start_ns();
        let source_end = if tag == MetricTagId::NumImages {
            self.store.end_ns()
        } else {
            self.store.response_end_ns()
        };
        let slice_start = |idx: usize| min_start + idx as f64 * slice_duration;
        let slice_end = |idx: usize| {
            let raw_end = min_start + idx as f64 * slice_duration + slice_duration;
            if raw_end <= run_end { raw_end } else { run_end }
        };

        let mut diff = vec![0i32; slice_count + 1];
        for (row, &selected) in base_mask.iter().enumerate() {
            if !selected || !column.get(row).is_some_and(f64::is_finite) {
                continue;
            }
            let r_start = source_start[row];
            let r_end = source_end[row];
            if r_start.is_nan() || r_end.is_nan() {
                continue;
            }
            // Find smallest idx in 0..slice_count such that r_start < slice_end(idx).
            let est_lo = ((r_start - min_start) / slice_duration).floor();
            let mut idx_lo = if est_lo <= 0.0 {
                0
            } else if est_lo >= slice_count as f64 {
                slice_count - 1
            } else {
                est_lo as usize
            };
            while idx_lo > 0 && r_start < slice_end(idx_lo - 1) {
                idx_lo -= 1;
            }
            while idx_lo < slice_count && r_start >= slice_end(idx_lo) {
                idx_lo += 1;
            }
            if idx_lo >= slice_count {
                continue;
            }
            // Find largest idx in idx_lo..slice_count such that r_end > slice_start(idx).
            let est_hi = ((r_end - min_start) / slice_duration).floor();
            let mut idx_hi = if est_hi <= 0.0 {
                0
            } else if est_hi >= slice_count as f64 {
                slice_count - 1
            } else {
                est_hi as usize
            };
            while idx_hi + 1 < slice_count && r_end > slice_start(idx_hi + 1) {
                idx_hi += 1;
            }
            while idx_hi > idx_lo && r_end <= slice_start(idx_hi) {
                idx_hi -= 1;
            }
            if r_end <= slice_start(idx_hi) || idx_lo > idx_hi {
                continue;
            }
            diff[idx_lo] += 1;
            diff[idx_hi + 1] -= 1;
        }

        let mut present = Vec::with_capacity(slice_count);
        let mut running = 0i32;
        for &delta in &diff[..slice_count] {
            running += delta;
            present.push(running > 0);
        }
        present
    }

    /// Builds the configured timeslices and the absences they observed.
    ///
    /// The returned diagnostics are **deduplicated across the whole series**,
    /// not carried per slice, and are left at [`DiagnosticScope::Run`] for the
    /// caller to scope and filter against what it has already explained. A rate derivation that cannot be supported by a
    /// slice thin enough to hold one record fails identically in every such
    /// slice, so per-slice entries would emit one row per rate metric per slice
    /// -- hundreds of identical rows for a long run -- while saying nothing a
    /// single entry does not. Deduplicating by `(metric, reason)` keeps the
    /// answer to "why is this metric missing from the timeslice series" without
    /// that volume. What it deliberately gives up is *which* slices were
    /// affected; a reader needing that reads the slices, which are all present.
    fn compute_timeslices(
        &self,
        base_mask: &[bool],
        curves: &SweepLineCurves,
    ) -> (Vec<MetricTimeslice>, Vec<DiagnosticEntry>) {
        let Some(slice_duration_ns) = self.config.slice_duration_ns.filter(|value| *value > 0)
        else {
            return (Vec::new(), Vec::new());
        };
        let selected = self
            .store
            .start_ns()
            .iter()
            .zip(self.store.end_ns())
            .zip(base_mask)
            .enumerate()
            .filter_map(|(row, ((start, end), selected))| {
                (*selected && !start.is_nan()).then_some((row, *start, *end))
            })
            .collect::<Vec<_>>();
        let starts = || selected.iter().map(|(_, start, _)| *start);
        let (Some(min_start), Some(max_start)) = (
            starts().min_by(f64::total_cmp),
            starts().max_by(f64::total_cmp),
        ) else {
            return (Vec::new(), Vec::new());
        };
        let max_end = selected
            .iter()
            .filter_map(|(_, _, end)| (!end.is_nan()).then_some(*end))
            .max_by(f64::total_cmp)
            .unwrap_or(max_start);
        let run_end = max_start.max(max_end);
        let slice_duration = slice_duration_ns as f64;
        let slice_count = ((run_end - min_start) / slice_duration) as usize + 1;

        // Bucket the selected rows into their start-cohort slices in one pass,
        // keeping row order within each slice. A row belongs to every slice
        // with `start <= record_start < start + slice_duration`. On epoch
        // timestamps the rounded end of a slice can pass the start of the next
        // one, so a record on that boundary belongs to both.
        let slice_start = |index: usize| min_start + index as f64 * slice_duration;
        let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); slice_count];
        for &(row, record_start, _) in &selected {
            let mut index =
                (((record_start - min_start) / slice_duration) as usize).min(slice_count - 1);
            while index + 1 < slice_count && record_start >= slice_start(index + 1) {
                index += 1;
            }
            while index > 0 && record_start < slice_start(index) {
                index -= 1;
            }
            while record_start >= slice_start(index)
                && record_start < slice_start(index) + slice_duration
            {
                buckets[index].push(row);
                let Some(previous) = index.checked_sub(1) else {
                    break;
                };
                index = previous;
            }
        }

        let has_sweeps = !curves.concurrency.is_empty();
        let (has_image, has_input, has_output, has_token_timing) = if has_sweeps {
            (
                self.precompute_slice_source_presence(
                    base_mask,
                    MetricTagId::NumImages,
                    min_start,
                    slice_duration,
                    run_end,
                    slice_count,
                ),
                self.precompute_slice_source_presence(
                    base_mask,
                    MetricTagId::InputSequenceLength,
                    min_start,
                    slice_duration,
                    run_end,
                    slice_count,
                ),
                self.precompute_slice_source_presence(
                    base_mask,
                    MetricTagId::OutputSequenceLength,
                    min_start,
                    slice_duration,
                    run_end,
                    slice_count,
                ),
                self.precompute_slice_source_presence(
                    base_mask,
                    MetricTagId::TimeToFirstToken,
                    min_start,
                    slice_duration,
                    run_end,
                    slice_count,
                ),
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };

        let mut timeslices = Vec::new();
        let mut diagnostics = Vec::new();
        let mut mask = vec![false; base_mask.len()];
        for (index, rows) in buckets.into_iter().enumerate() {
            if rows.is_empty() {
                continue;
            }
            let start = min_start + index as f64 * slice_duration;
            let raw_end = start + slice_duration;
            for &row in &rows {
                mask[row] = true;
            }
            let complete = raw_end <= run_end;
            let end = if complete { raw_end } else { run_end };
            let selected_rows = Some(rows.as_slice());
            // The reference changes only materialization, retaining the full
            // export pipeline and shared kernels for byte-exact comparison.
            #[cfg(test)]
            let selected_rows = if self.dense_timeslice_reference {
                None
            } else {
                selected_rows
            };
            let (mut metrics, per_timeslice_diagnostics) = self.compute_result_map_for_rows(
                &mask,
                selected_rows,
                Some(start as i64),
                Some(end as i64),
                None,
            );
            for &row in &rows {
                mask[row] = false;
            }
            diagnostics.extend(per_timeslice_diagnostics);
            if has_sweeps {
                self.inject_sweep_results_with_presence(
                    &mut metrics,
                    curves,
                    start,
                    end,
                    Some(end),
                    [
                        has_image[index],
                        has_input[index],
                        has_output[index],
                        has_token_timing[index],
                    ],
                );
            }
            timeslices.push(MetricTimeslice {
                start_ns: start as i64,
                end_ns: end as i64,
                complete: (!complete).then_some(false),
                metrics,
            });
        }
        (timeslices, dedup_diagnostics(diagnostics))
    }
}

fn masked_values<'a>(values: &'a [f64], mask: &[bool], all_selected: bool) -> Cow<'a, [f64]> {
    assert_eq!(values.len(), mask.len());
    if all_selected {
        return Cow::Borrowed(values);
    }

    let mut output = Vec::with_capacity(values.len());
    let (value_chunks, value_remainder) = values.as_chunks::<8>();
    let (mask_chunks, mask_remainder) = mask.as_chunks::<8>();
    for (values, mask) in value_chunks.iter().zip(mask_chunks) {
        output.extend_from_slice(&[
            masked_value(values[0], mask[0]),
            masked_value(values[1], mask[1]),
            masked_value(values[2], mask[2]),
            masked_value(values[3], mask[3]),
            masked_value(values[4], mask[4]),
            masked_value(values[5], mask[5]),
            masked_value(values[6], mask[6]),
            masked_value(values[7], mask[7]),
        ]);
    }
    output.extend(
        value_remainder
            .iter()
            .zip(mask_remainder)
            .map(|(&value, &selected)| masked_value(value, selected)),
    );
    Cow::Owned(output)
}

#[inline(always)]
fn masked_value(value: f64, selected: bool) -> f64 {
    let selected_bits = 0_u64.wrapping_sub(u64::from(selected));
    f64::from_bits((value.to_bits() & selected_bits) | (f64::NAN.to_bits() & !selected_bits))
}

impl Accumulator<RecordIngest> for MetricsAccumulator {
    type Summary = AccumulatorSummary;
    type MergeError = MetricsMergeError;

    fn process_record(&mut self, record: &RecordIngest) {
        MetricsAccumulator::process_record(self, record);
    }

    fn query_time_range(&self, start_ns: i64, end_ns: i64) -> Vec<bool> {
        MetricsAccumulator::query_time_range(self, start_ns, end_ns)
    }

    fn export_results(&self, context: &ExportContext) -> Self::Summary {
        MetricsAccumulator::export_results(self, context)
    }

    fn merge(&mut self, other: &Self) -> Result<(), Self::MergeError> {
        MetricsAccumulator::merge(self, other)
    }
}

fn aggregate_values(values: &[f64], kind: AggregationKind) -> f64 {
    match kind {
        AggregationKind::Sum => values.iter().sum(),
        AggregationKind::Max => values.iter().copied().max_by(f64::total_cmp).unwrap_or(0.0),
        AggregationKind::Min => values.iter().copied().min_by(f64::total_cmp).unwrap_or(0.0),
    }
}

/// Reduces one tag's sketch to its aggregate scalar, matching [`aggregate_values`]
/// but reading the sketch's exact running sum/min/max instead of a value vector.
fn aggregate_from_sketch(sketch: &crate::metrics::store::TagSketch, kind: AggregationKind) -> f64 {
    match kind {
        AggregationKind::Sum => sketch.sum(),
        AggregationKind::Max => sketch.max(),
        AggregationKind::Min => sketch.min(),
    }
}

/// Read side of the derived-metric closures.
///
/// `derive_scalar` reads only through this, so a probe implementation can
/// record exactly which metrics each closure touches and check that against
/// the row's declared `requires:`. Generic rather than `dyn`, so production
/// monomorphizes to the same map lookup it had before.
pub(crate) trait ScalarSource {
    /// One already-computed metric's value, or a named absence.
    fn scalar(&self, tag: MetricTagId) -> aiperf_core::model::metrics::sample::Sample<f64>;
}

impl ScalarSource for FxHashMap<MetricTagId, f64> {
    #[inline]
    fn scalar(&self, tag: MetricTagId) -> aiperf_core::model::metrics::sample::Sample<f64> {
        use aiperf_core::model::metrics::sample::Sample;
        match self.get(&tag) {
            Some(&v) => Sample::Value(v),
            None => Sample::Absent(aiperf_core::model::metrics::sample::Why::DependencyAbsent),
        }
    }
}

/// The explicit observation window a steady-state summary imposes on the rate
/// metrics, or `None` to use the run's own benchmark duration.
///
/// The rate closures read `BenchmarkDuration` itself when no window overrides
/// it, so the `BenchmarkDuration` dependency every rate metric declares (and
/// `validate_catalog` orders on) is the edge that actually carries the value.
fn window_duration(window_start_ns: Option<i64>, window_end_ns: Option<i64>) -> Observation {
    let (Some(start), Some(end)) = (window_start_ns, window_end_ns) else {
        return Observation::WholeRun;
    };
    let duration = (end - start) as f64;
    if duration > 0.0 {
        Observation::Window(duration)
    } else {
        Observation::InvalidWindow
    }
}

/// The span the rate metrics divide by.
///
/// The three cases must stay distinct. Collapsing `InvalidWindow` into
/// `WholeRun` would make an authored but reversed window silently report
/// whole-run rates under a steady-state heading.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Observation {
    /// No window was authored; divide by the run's `BenchmarkDuration`.
    WholeRun,
    /// An explicit window of this positive duration, in nanoseconds.
    Window(f64),
    /// A window was authored but does not span a positive duration, so every
    /// rate over it is undefined.
    InvalidWindow,
}

/// The classified group key plus the record's retained (and already-redacted)
/// causal metadata, which becomes the group's representative in the summary.
struct ClassifiedIngestError {
    key: ErrorSummaryKey,
    cause: Option<String>,
    cause_chain: Option<Vec<String>>,
}

/// Classifies one profiling-phase record's terminal error into an
/// [`ErrorSummaryKey`] with its representative causal metadata, mirroring the
/// `records` crate's single-process `classify_record_error` -- but sourced
/// from a [`RecordIngest`] rather than a `CapturedRecord`, since that is all a
/// worker group has by the time it ships a partition.
fn classify_ingest_error(record: &RecordIngest) -> Option<ClassifiedIngestError> {
    let classified = |error: aiperf_core::model::exchange::measure::ErrorDetails| {
        let error = error.into_redacted();
        ClassifiedIngestError {
            key: (
                error.code,
                error.report_type().to_owned(),
                error.message.clone(),
            ),
            cause: error.cause.clone(),
            cause_chain: error.cause_chain.clone(),
        }
    };
    if let Some(error) = record.error_details.clone() {
        return Some(classified(error));
    }
    if record.canceled {
        return Some(ClassifiedIngestError {
            key: (
                Some(499),
                "RequestCancellationError".to_string(),
                "request was cancelled by benchmark policy".to_string(),
            ),
            cause: None,
            cause_chain: None,
        });
    }
    // Cancellation takes precedence over a synthesized timestamp error, as in
    // the records crate's `classify_record_error`.
    if let Some(error) = record.invalid_timestamp_error() {
        return Some(classified(error));
    }
    if record.errored {
        return Some(ClassifiedIngestError {
            key: (
                None,
                "NativeRequestError".to_string(),
                aiperf_core::model::metrics::outcome::GENERIC_REQUEST_FAILURE_MESSAGE.to_owned(),
            ),
            cause: None,
            cause_chain: None,
        });
    }
    None
}

fn derive_scalar<S: ScalarSource + ?Sized>(
    tag: MetricTagId,
    values: &S,
    observation: Observation,
) -> aiperf_core::model::metrics::sample::Sample<f64> {
    use aiperf_core::model::metrics::sample::{Sample, Why};
    match derive_scalar_impl(tag, values, observation) {
        Some(v) => Sample::Value(v),
        None => Sample::Absent(Why::DependencyAbsent),
    }
}

/// Inner computation that stays `Option<f64>` so `?` works on the per-tag
/// closures.  The outer `derive_scalar` lifts the result into `Sample<f64>`.
fn derive_scalar_impl<S: ScalarSource + ?Sized>(
    tag: MetricTagId,
    values: &S,
    observation: Observation,
) -> Option<f64> {
    let get = |tag| values.scalar(tag).value();
    // An explicit window (steady state) overrides the run duration; otherwise
    // the rate divides by `BenchmarkDuration`, which the topological order
    // guarantees is already computed because every rate declares it.
    let rate = |numerator: f64| {
        let duration = match observation {
            Observation::Window(duration) => duration,
            Observation::WholeRun => get(MetricTagId::BenchmarkDuration)?,
            Observation::InvalidWindow => return None,
        };
        (duration > 0.0).then_some(numerator / (duration * SECONDS_PER_NANO))
    };
    match tag {
        MetricTagId::CompletedRequestCount => {
            // Both counters default to 0 when missing, so a 100%-error run still
            // reports the error count instead of going Absent; only a
            // genuinely-empty run (zero of either) is Absent.
            let completed = get(MetricTagId::RequestCount).unwrap_or(0.0)
                + get(MetricTagId::ErrorRequestCount).unwrap_or(0.0);
            (completed > 0.0).then_some(completed)
        }
        MetricTagId::RequestErrorRate => {
            // Python defaults both counters
            // to 0 rather than requiring RequestCount present, so a 100%
            // error run reports 100.0 instead of Absent.
            let successes = get(MetricTagId::RequestCount).unwrap_or(0.0);
            let errors = get(MetricTagId::ErrorRequestCount).unwrap_or(0.0);
            let total = successes + errors;
            (total > 0.0).then_some(100.0 * errors / total)
        }
        MetricTagId::Goodput => rate(get(MetricTagId::GoodRequestCount)?),
        MetricTagId::GoodRequestFraction => {
            // Python defaults all three
            // counters to 0 and always returns a value (0.0 when nothing was
            // attempted), never Absent.
            let good = get(MetricTagId::GoodRequestCount).unwrap_or(0.0);
            let attempted = get(MetricTagId::RequestCount).unwrap_or(0.0)
                + get(MetricTagId::ErrorRequestCount).unwrap_or(0.0);
            Some(if attempted == 0.0 {
                0.0
            } else {
                good / attempted
            })
        }
        MetricTagId::BenchmarkDuration => {
            let min = get(MetricTagId::MinRequestTimestamp)?;
            let max = get(MetricTagId::MaxResponseTimestamp)?;
            (min < max).then_some(max - min)
        }
        MetricTagId::TotalOutputSequenceLength => get(MetricTagId::OutputSequenceLength),
        MetricTagId::TotalInputSequenceLength => get(MetricTagId::InputSequenceLength),
        MetricTagId::TotalErrorInputSequenceLength => get(MetricTagId::ErrorInputSequenceLength),
        MetricTagId::TotalNumImages => get(MetricTagId::NumImages),
        MetricTagId::ImageSamplesPerSecond => rate(get(MetricTagId::TotalNumImages)?),
        MetricTagId::TotalOutputTokens => get(MetricTagId::OutputTokenCount),
        MetricTagId::TotalReasoningTokens => get(MetricTagId::ReasoningTokenCount),
        MetricTagId::TotalSpecDecodeSteps => get(MetricTagId::SpecDecodeSteps),
        MetricTagId::TotalAcceptedDraftTokens => get(MetricTagId::SpecDecodeAcceptedDraftTokens),
        MetricTagId::TotalDraftTokens => get(MetricTagId::SpecDecodeDraftTokens),
        MetricTagId::SpecDecodeTokenWeightedAcceptanceLength => {
            let steps = get(MetricTagId::TotalSpecDecodeSteps)?;
            (steps > 0.0).then_some(1.0 + get(MetricTagId::TotalAcceptedDraftTokens)? / steps)
        }
        MetricTagId::SpecDecodeOverallDraftAcceptanceRate => {
            let draft = get(MetricTagId::TotalDraftTokens)?;
            (draft > 0.0).then_some(100.0 * get(MetricTagId::TotalAcceptedDraftTokens)? / draft)
        }
        MetricTagId::RequestThroughput => rate(get(MetricTagId::RequestCount)?),
        MetricTagId::InputTokenThroughput => rate(get(MetricTagId::TotalInputSequenceLength)?),
        MetricTagId::OutputTokenThroughput => rate(get(MetricTagId::TotalOutputSequenceLength)?),
        MetricTagId::TotalTokenThroughput => rate(
            get(MetricTagId::TotalInputSequenceLength)?
                + get(MetricTagId::TotalOutputSequenceLength)?,
        ),
        MetricTagId::TotalUsagePromptTokens => get(MetricTagId::UsagePromptTokens),
        MetricTagId::TotalUsageCompletionTokens => get(MetricTagId::UsageCompletionTokens),
        MetricTagId::TotalUsageTotalTokens => get(MetricTagId::UsageTotalTokens),
        MetricTagId::TotalUsageReasoningTokens => get(MetricTagId::UsageReasoningTokens),
        MetricTagId::TotalUsagePromptCacheReadTokens => {
            get(MetricTagId::UsagePromptCacheReadTokens)
        }
        MetricTagId::TotalUsagePromptCacheWriteTokens => {
            get(MetricTagId::UsagePromptCacheWriteTokens)
        }
        MetricTagId::TotalUsagePromptCacheMissTokens => {
            get(MetricTagId::UsagePromptCacheMissTokens)
        }
        MetricTagId::TotalUsagePromptAudioTokens => get(MetricTagId::UsagePromptAudioTokens),
        MetricTagId::TotalUsageCompletionAudioTokens => {
            get(MetricTagId::UsageCompletionAudioTokens)
        }
        MetricTagId::TotalUsageAcceptedPredictionTokens => {
            get(MetricTagId::UsageAcceptedPredictionTokens)
        }
        MetricTagId::TotalUsageRejectedPredictionTokens => {
            get(MetricTagId::UsageRejectedPredictionTokens)
        }
        MetricTagId::TotalUsageToolUsePromptTokens => get(MetricTagId::UsageToolUsePromptTokens),
        MetricTagId::TotalUsagePromptAudioSeconds => get(MetricTagId::UsagePromptAudioSeconds),
        MetricTagId::OverallUsagePromptCacheReadPct => {
            let total = get(MetricTagId::TotalUsagePromptTokens)?;
            (total != 0.0)
                .then_some(get(MetricTagId::TotalUsagePromptCacheReadTokens)? / total * 100.0)
        }
        MetricTagId::OverallThinkingEfficiency => {
            let total = get(MetricTagId::TotalOutputTokens)?;
            (total != 0.0).then_some(get(MetricTagId::TotalReasoningTokens)? / total)
        }
        _ => None,
    }
}

fn percent_difference(server: Option<f64>, client: Option<f64>) -> Option<f64> {
    let (server, client) = (server?, client?);
    (client > 0.0).then_some((server - client).abs() / client * 100.0)
}

fn metric_result_from_sweep(sweep: SweepMetricResult) -> Option<MetricResult> {
    let tag = sweep_tag(sweep.tag)?;
    let spec = spec_for(tag);
    let mut percentiles = BTreeMap::new();
    percentiles.insert(50, sweep.p50);
    percentiles.insert(90, sweep.p90);
    percentiles.insert(95, sweep.p95);
    percentiles.insert(99, sweep.p99);
    let stats = aiperf_core::model::metrics::SweepStats {
        avg: sweep.avg,
        min: sweep.min,
        max: sweep.max,
        std: sweep.std,
        percentiles,
    };
    Some(MetricResult {
        tag: tag.as_str().to_string(),
        source_tag: Some(tag),
        header: sweep.header.to_string(),
        unit: sweep.unit.to_string(),
        console_group: spec.console_group,
        is_adjusted: false,
        data: MetricResultData::SweepCurve(stats),
    })
}

fn sweep_tag(tag: &str) -> Option<MetricTagId> {
    Some(match tag {
        "effective_concurrency" => MetricTagId::EffectiveConcurrency,
        "effective_decode_throughput" => MetricTagId::EffectiveDecodeThroughput,
        "effective_prefill_throughput" => MetricTagId::EffectivePrefillThroughput,
        "effective_decode_concurrency" => MetricTagId::EffectiveDecodeConcurrency,
        "effective_prefill_concurrency" => MetricTagId::EffectivePrefillConcurrency,
        "effective_total_throughput" => MetricTagId::EffectiveTotalThroughput,
        "effective_decode_throughput_per_user" => MetricTagId::EffectiveDecodeThroughputPerUser,
        "effective_prefill_throughput_per_user" => MetricTagId::EffectivePrefillThroughputPerUser,
        "effective_image_samples_per_second" => MetricTagId::EffectiveImageSamplesPerSecond,
        "tokens_in_flight" => MetricTagId::TokensInFlight,
        "active_decode_throughput" => MetricTagId::ActiveDecodeThroughput,
        "active_prefill_throughput" => MetricTagId::ActivePrefillThroughput,
        "active_decode_throughput_per_user" => MetricTagId::ActiveDecodeThroughputPerUser,
        "active_prefill_throughput_per_user" => MetricTagId::ActivePrefillThroughputPerUser,
        "active_image_samples_per_second" => MetricTagId::ActiveImageSamplesPerSecond,
        "effective_image_samples_per_second_per_user" => {
            MetricTagId::EffectiveImageSamplesPerSecondPerUser
        }
        "active_total_throughput" => MetricTagId::ActiveTotalThroughput,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::exchange::dispatch::ObservedSpecDecodeAcceptance;
    use aiperf_core::model::exchange::measure::RequestTrace;
    use aiperf_core::model::metrics::accumulator::SloThreshold;
    use aiperf_core::model::metrics::ingest::{
        AgentRecordFields, ModelEndpoint, PlanFidelityTally, TokenCounts, UsageMetrics,
    };
    use aiperf_core::model::metrics::kernel::DistributionStats;
    use aiperf_core::model::metrics::storage::MetricsStorageMode;

    /// The oracle's `MetricFlags.DISABLE_ON_ACCURACY`
    /// (`BaseMetricsProcessor._setup_metrics`): an accuracy run never computes
    /// the OSL-mismatch family, so neither the per-record columns nor any
    /// summary surface carries it. A run that does not set the mode still
    /// reports both.
    #[test]
    fn accuracy_mode_suppresses_the_osl_mismatch_family() {
        // Requested 10, produced 5: a counted mismatch under the defaults.
        let record = || {
            let mut record = successful_record(1_000, 2_000);
            record.tokens.output = Some(5);
            record
        };
        let run = |disable_on_accuracy: bool| {
            let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
                disable_on_accuracy,
                ..MetricsConfig::default()
            });
            accumulator.process_record(&record());
            accumulator
        };

        let normal = run(false);
        // `output_sequence_length` counts the record's reasoning token too, so
        // the exact percentage is not the point here: the metric must exist and
        // be negative (produced fewer than requested) when the flag is off.
        let diff = normal
            .column_store()
            .metric_f64(0, MetricTagId::OslMismatchDiffPct);
        assert!(
            diff.is_some_and(|value| value < 0.0),
            "the mismatch metric is computed outside accuracy mode, got {diff:?}"
        );
        let summary = normal.summarize();
        assert!(summary.result(MetricTagId::OslMismatchDiffPct).is_some());
        assert_eq!(
            summary.finite_value(MetricTagId::OslMismatchCount),
            Some(1.0)
        );

        let accuracy = run(true);
        assert_eq!(
            accuracy
                .column_store()
                .metric_f64(0, MetricTagId::OslMismatchDiffPct),
            None,
            "the per-record column must not be written in accuracy mode"
        );
        assert_eq!(
            accuracy
                .column_store()
                .metric_f64(0, MetricTagId::OslMismatchCount),
            None
        );
        let summary = accuracy.summarize();
        assert!(summary.result(MetricTagId::OslMismatchDiffPct).is_none());
        assert!(summary.result(MetricTagId::OslMismatchCount).is_none());
    }

    /// The oracle's `request_throughput` is
    /// `valid_request_count / benchmark_duration`
    /// (`src/aiperf/metrics/types/request_throughput_metric.py` at the pinned
    /// `62510dc2b`), and `request_count` is `Sum(Valid Requests)` — errored
    /// terminals are counted by `error_request_count`, never by
    /// `request_count`. A run whose returned requests were mostly errors must
    /// therefore publish the successful work rate, not the dispatch rate, and
    /// must keep the failure visible through `request_error_rate`.
    ///
    /// This is the error-heavy shape of a WEKA run: most
    /// returned requests failed (here 8 errors beside 1 success over a 2 s
    /// consumption window). Counting all completions would report 4.5 req/s
    /// (9 / 2 s); the valid-request rate is 0.5 req/s (1 / 2 s).
    #[test]
    fn request_throughput_counts_valid_requests_beside_errors() {
        let mut accumulator = MetricsAccumulator::new();
        // The only successful row: it alone owns the benchmark duration
        // (min request timestamp → max response timestamp).
        accumulator.process_record(&successful_record(0, 2_000_000_000));
        for index in 1..=8_i64 {
            let start = index * 100_000_000;
            let mut failed = RecordIngest::minimal(start, start + 50_000_000, Phase::Profiling);
            failed.errored = true;
            accumulator.process_record(&failed);
        }

        let summary = accumulator.export_results(&ExportContext::phase(Phase::Profiling));
        // Display units: the summary reports the duration in seconds.
        assert_eq!(
            summary.finite_value(MetricTagId::BenchmarkDuration),
            Some(2.0)
        );
        assert_eq!(summary.finite_value(MetricTagId::RequestCount), Some(1.0));
        assert_eq!(
            summary.finite_value(MetricTagId::ErrorRequestCount),
            Some(8.0)
        );
        assert_eq!(
            summary.finite_value(MetricTagId::CompletedRequestCount),
            Some(9.0)
        );
        assert_eq!(
            summary.finite_value(MetricTagId::RequestThroughput),
            Some(0.5),
            "throughput is the oracle's valid-request rate, not completed / duration"
        );
        let error_rate = summary
            .finite_value(MetricTagId::RequestErrorRate)
            .expect("error rate stays present");
        assert!(
            (error_rate - 100.0 * 8.0 / 9.0).abs() < 1e-12,
            "error rate keeps the failure visible: {error_rate}"
        );
        // Success-gated distributions carry only the valid population.
        assert_eq!(
            summary
                .result(MetricTagId::RequestLatency)
                .expect("latency result")
                .distribution()
                .expect("latency distribution")
                .count,
            1
        );
    }

    fn successful_record(start_ns: i64, end_ns: i64) -> RecordIngest {
        let mut record = RecordIngest::minimal(start_ns, end_ns, Phase::Profiling);
        record.admit_ns = Some(start_ns - 5_000_000);
        record.first_token_ns = Some(start_ns + 20_000_000);
        record.second_token_ns = Some(start_ns + 30_000_000);
        record.first_output_token_ns = record.first_token_ns;
        record.set_token_arrivals(&[
            start_ns + 20_000_000,
            start_ns + 30_000_000,
            start_ns + 40_000_000,
        ]);
        record.tokens = TokenCounts {
            input: Some(100),
            client_input: Some(100),
            output: Some(9),
            reasoning: Some(1),
            requested_output: Some(10),
            first_content_chunk_tokens: None,
            output_token_ids_count: None,
            server_error_input: None,
            uses_server_counts: false,
            first_content_chunk_explicit_empty: false,
        };
        record.usage = UsageMetrics {
            prompt_tokens: Some(100),
            completion_tokens: Some(10),
            total_tokens: Some(110),
            reasoning_tokens: Some(1),
            prompt_cache_read_tokens: Some(50),
            ..UsageMetrics::default()
        };
        record
    }

    fn streaming_gated_avg(summary: &AccumulatorSummary) -> Option<f64> {
        summary
            .result(MetricTagId::DecodeDuration)
            .and_then(|result| result.distribution())
            .and_then(|distribution| distribution.avg.as_f64())
    }

    /// Per-record run-capability override: a non-streaming record in the same
    /// accumulator as a streaming record contributes no streaming-gated metrics
    /// (TTFT/decode family), per phase and in the combined summary — the
    /// pinned oracle's endpoint-scope rule (e4bb2f83)
    /// applied per record at insert.
    #[test]
    fn per_record_run_capability_override_gates_streaming_metrics_per_phase() {
        let mut accumulator = MetricsAccumulator::with_config(MetricsConfig::default());
        let all = MetricsConfig::default().run_capabilities;
        let non_streaming_caps = all & !Capabilities::STREAMING;
        // Non-streaming profiling record: latency 100ms, first content at +20ms.
        accumulator.process_record_unindexed_with_run_capabilities(
            &successful_record(1_000_000_000, 1_100_000_000),
            non_streaming_caps,
        );
        // Streaming warmup record: latency 200ms, first content at +40ms.
        let mut streamed = successful_record(2_000_000_000, 2_200_000_000);
        streamed.phase = Phase::Warmup;
        streamed.first_token_ns = Some(2_040_000_000);
        accumulator.process_record_unindexed_with_run_capabilities(&streamed, all);
        // Phase partition: the profiling summary carries no streaming-gated
        // metric; the warmup summary carries the streaming record's values.
        let profiling = accumulator.export_results(&ExportContext::phase(Phase::Profiling));
        assert!(profiling.result(MetricTagId::TimeToFirstToken).is_none());
        assert!(profiling.result(MetricTagId::DecodeDuration).is_none());
        let warmup = accumulator.export_results(&ExportContext::phase(Phase::Warmup));
        let ttft = warmup
            .result(MetricTagId::TimeToFirstToken)
            .and_then(|result| result.distribution())
            .and_then(|distribution| distribution.avg.as_f64());
        assert_eq!(ttft, Some(40.0));
        // Combined summary: both rows ingested (latency avg over 100/200ms),
        // but decode duration comes only from the streaming row (200-40=160ms).
        let summary = accumulator.summarize();
        let latency = summary
            .result(MetricTagId::RequestLatency)
            .and_then(|result| result.distribution())
            .and_then(|distribution| distribution.avg.as_f64());
        assert_eq!(latency, Some(150.0));
        assert_eq!(streaming_gated_avg(&summary), Some(160.0));
    }

    /// Homogeneous neighbor: the unchanged default path keeps streaming-gated
    /// metrics for both records under default (all) run capabilities.
    #[test]
    fn per_record_run_capability_override_leaves_default_path_unchanged() {
        let mut accumulator = MetricsAccumulator::with_config(MetricsConfig::default());
        accumulator.process_record_unindexed(&successful_record(1_000_000_000, 1_100_000_000));
        accumulator.process_record_unindexed(&successful_record(2_000_000_000, 2_200_000_000));
        let summary = accumulator.summarize();
        // ttft 20ms for both; decode = ((100-20) + (200-20)) / 2 = 130ms.
        assert_eq!(streaming_gated_avg(&summary), Some(130.0));
    }

    /// The override is an insert argument, never stored: accumulator configs
    /// stay equal, so the merge guard admits the same unions as before.
    #[test]
    fn per_record_run_capability_override_preserves_merge_config_equality() {
        let mut overridden = MetricsAccumulator::with_config(MetricsConfig::default());
        overridden.process_record_unindexed_with_run_capabilities(
            &successful_record(1_000_000_000, 1_100_000_000),
            MetricsConfig::default().run_capabilities & !Capabilities::STREAMING,
        );
        let mut plain = MetricsAccumulator::with_config(MetricsConfig::default());
        plain.process_record_unindexed(&successful_record(2_000_000_000, 2_100_000_000));
        overridden.merge(&plain).unwrap();
        let summary = overridden.summarize();
        assert_eq!(summary.finite_value(MetricTagId::RequestCount), Some(2.0));
    }

    /// Sketch (fold-and-clear) mode: the override gates the scratch row's
    /// insert before harvest, so folded results carry streaming-gated metrics
    /// only from the streaming record.
    #[test]
    fn per_record_run_capability_override_flows_through_sketch_fold() {
        let config = MetricsConfig {
            storage_mode: MetricsStorageMode::Sketch { compression: 100.0 },
            ..MetricsConfig::default()
        };
        let all = config.run_capabilities;
        let mut accumulator = MetricsAccumulator::with_config(config);
        accumulator.process_record_unindexed_with_run_capabilities(
            &successful_record(1_000_000_000, 1_100_000_000),
            all & !Capabilities::STREAMING,
        );
        let mut streamed = successful_record(2_000_000_000, 2_200_000_000);
        streamed.first_token_ns = Some(2_040_000_000);
        accumulator.process_record_unindexed_with_run_capabilities(&streamed, all);
        assert_eq!(streaming_gated_avg(&accumulator.summarize()), Some(160.0));
    }

    #[test]
    fn sweep_inputs_use_per_record_capabilities_in_mixed_replay() {
        let mut accumulator = MetricsAccumulator::new();
        let all = MetricsConfig::default().run_capabilities;
        let nonstream = successful_record(1_000_000_000, 1_100_000_000);
        accumulator.process_record_unindexed_with_run_capabilities(
            &nonstream,
            all & !Capabilities::STREAMING,
        );
        let mut streaming = successful_record(2_000_000_000, 2_200_000_000);
        streaming.phase = Phase::Warmup;
        accumulator.process_record_unindexed_with_run_capabilities(&streaming, all);
        let mut failed = successful_record(3_000_000_000, 3_100_000_000);
        failed.canceled = true;
        accumulator.process_record_unindexed_with_run_capabilities(&failed, all);

        // Neither endpoint eligibility nor a stale raw observation may promote
        // a non-streaming or unsuccessful record into a decode measurement.
        assert_eq!(accumulator.store.generation_start_ns()[0], 1_020_000_000.0);
        assert_eq!(accumulator.store.generation_start_ns()[2], 3_020_000_000.0);
        assert!(
            accumulator
                .store
                .metric_f64(0, MetricTagId::TimeToFirstToken)
                .is_none()
        );
        assert!(
            accumulator
                .store
                .metric_f64(2, MetricTagId::TimeToFirstToken)
                .is_none()
        );
        let curves = accumulator.compute_sweep_curves(&[true, true, true]);
        for at in [1_050_000_000.0, 3_050_000_000.0] {
            assert_eq!(curves.concurrency.value_at(at), 1.0);
            assert_eq!(curves.decode_concurrency.value_at(at), 0.0);
            assert_eq!(curves.prefill_concurrency.value_at(at), 0.0);
            assert_eq!(curves.tokens_in_flight.value_at(at), 0.0);
        }
        assert_eq!(curves.decode_concurrency.value_at(2_050_000_000.0), 1.0);
        let warmup = accumulator
            .store
            .mask_for(&ExportContext::phase(Phase::Warmup));
        assert_eq!(
            accumulator
                .compute_sweep_curves(&warmup)
                .concurrency
                .value_at(1_050_000_000.0),
            0.0
        );
        assert_eq!(
            accumulator
                .compute_sweep_curves(&warmup)
                .decode_concurrency
                .value_at(2_050_000_000.0),
            1.0
        );
        assert_eq!(
            accumulator
                .summarize()
                .finite_value(MetricTagId::RequestCount),
            Some(2.0)
        );
        assert_eq!(nonstream.first_token_ns, Some(1_020_000_000));
    }

    #[test]
    fn sweep_inputs_use_admitted_ttft_not_raw_first_token() {
        for streaming in [false, true] {
            let all = MetricsConfig::default().run_capabilities;
            let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
                run_capabilities: if streaming {
                    all
                } else {
                    all & !Capabilities::STREAMING
                },
                ..MetricsConfig::default()
            });
            let record = successful_record(1_000_000_000, 1_100_000_000);
            accumulator.process_record_unindexed(&record);
            let mut warmup = successful_record(2_000_000_000, 2_200_000_000);
            warmup.phase = Phase::Warmup;
            accumulator.process_record_unindexed(&warmup);
            let mut failed = successful_record(3_000_000_000, 3_100_000_000);
            failed.canceled = true;
            accumulator.process_record_unindexed(&failed);

            assert_eq!(accumulator.store.generation_start_ns()[0], 1_020_000_000.0);
            assert_eq!(accumulator.store.generation_start_ns()[2], 3_020_000_000.0);
            assert_eq!(
                accumulator
                    .store
                    .metric_f64(0, MetricTagId::TimeToFirstToken)
                    .is_some(),
                streaming
            );
            assert!(
                accumulator
                    .store
                    .metric_f64(2, MetricTagId::TimeToFirstToken)
                    .is_none()
            );
            let curves = accumulator.compute_sweep_curves(&[true, true, true]);
            for at in [1_050_000_000.0, 2_050_000_000.0] {
                assert_eq!(curves.concurrency.value_at(at), 1.0);
                assert_eq!(
                    curves.decode_concurrency.value_at(at),
                    if streaming { 1.0 } else { 0.0 }
                );
                if !streaming {
                    assert_eq!(curves.prefill_concurrency.value_at(at), 0.0);
                    assert_eq!(curves.tokens_in_flight.value_at(at), 0.0);
                }
            }
            assert_eq!(curves.decode_concurrency.value_at(3_050_000_000.0), 0.0);
            assert_eq!(curves.prefill_concurrency.value_at(3_050_000_000.0), 0.0);
            assert_eq!(curves.tokens_in_flight.value_at(3_050_000_000.0), 0.0);
            let mask = accumulator
                .store
                .mask_for(&ExportContext::phase(Phase::Warmup));
            let curves = accumulator.compute_sweep_curves(&mask);
            assert_eq!(curves.concurrency.value_at(1_050_000_000.0), 0.0);
            assert_eq!(
                curves.decode_concurrency.value_at(2_050_000_000.0),
                if streaming { 1.0 } else { 0.0 }
            );
            assert_eq!(
                accumulator
                    .summarize()
                    .finite_value(MetricTagId::RequestCount),
                Some(2.0)
            );
            assert_eq!(record.first_token_ns, Some(1_020_000_000));
        }
    }

    #[test]
    fn sweep_inputs_end_at_retained_response_not_content_or_transport() {
        let mut record = successful_record(1_000_000_000, 1_100_000_000);
        record.last_content_ns = Some(1_040_000_000);
        // A retained usage/DONE frame follows content, before transport closure.
        record.http.last_response_ns = Some(70_000_000);
        let mut accumulator = MetricsAccumulator::new();
        accumulator.process_record_unindexed(&record);
        let curves = accumulator.compute_sweep_curves(&[true]);
        assert_eq!(curves.concurrency.value_at(1_060_000_000.0), 1.0);
        assert_eq!(curves.concurrency.value_at(1_080_000_000.0), 0.0);
        assert_eq!(accumulator.store.response_end_ns(), &[1_070_000_000.0]);
        assert_eq!(accumulator.store.end_ns(), &[1_100_000_000.0]);
        let summary = accumulator.summarize();
        let average = |tag| {
            summary
                .result(tag)
                .unwrap()
                .distribution()
                .unwrap()
                .avg
                .as_f64()
        };
        assert_eq!(average(MetricTagId::RequestLatency), Some(40.0));
        assert_eq!(average(MetricTagId::FullDecodeDuration), Some(80.0));
        assert_eq!(average(MetricTagId::EffectiveLatency), Some(75.0));
    }

    #[test]
    fn sweep_inputs_preserve_response_fallbacks_without_rewriting_terminal() {
        for (last_content, expected) in [
            (Some(1_040_000_000), 1_040_000_000.0),
            (None, 1_100_000_000.0),
        ] {
            let mut record = successful_record(1_000_000_000, 1_100_000_000);
            record.last_content_ns = last_content;
            let mut accumulator = MetricsAccumulator::new();
            accumulator.process_record_unindexed(&record);
            assert_eq!(accumulator.store.response_end_ns(), &[expected]);
            assert_eq!(accumulator.store.end_ns(), &[1_100_000_000.0]);
            let curves = accumulator.compute_sweep_curves(&[true]);
            assert_eq!(curves.concurrency.value_at(expected - 1.0), 1.0);
            assert_eq!(curves.concurrency.value_at(expected), 0.0);
        }
    }

    #[test]
    fn sweep_response_boundary_survives_shift_merge_messagepack_and_sparse_reuse() {
        let mut record = successful_record(1_000_000_000, 1_100_000_000);
        record.http.last_response_ns = Some(70_000_000);
        let mut left = MetricsAccumulator::new();
        left.process_record_unindexed(&record);
        let mut right = MetricsAccumulator::new();
        right.process_record_unindexed(&record);
        right.store.shift_timeline(2_000_000_000).unwrap();
        left.merge(&right).unwrap();
        assert_eq!(
            left.store.response_end_ns(),
            &[1_070_000_000.0, 3_070_000_000.0]
        );
        let bytes = rmp_serde::to_vec(&left.store).unwrap();
        let mut restored: ColumnStore = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(restored.response_end_ns(), left.store.response_end_ns());
        left.store = restored.clone();
        let curves = left.compute_sweep_curves(&[true, true]);
        assert_eq!(curves.concurrency.value_at(3_060_000_000.0), 1.0);
        assert_eq!(curves.concurrency.value_at(3_080_000_000.0), 0.0);
        restored.clear_rows();
        assert!(restored.response_end_ns().is_empty());
        restored.insert_record_at(2, &record);
        assert_eq!(restored.response_end_ns().len(), 3);
        assert!(restored.response_end_ns()[0].is_nan());
        assert!(restored.response_end_ns()[1].is_nan());
        assert_eq!(restored.response_end_ns()[2], 1_070_000_000.0);
    }

    #[test]
    fn sweep_input_column_does_not_invent_sketch_curve_retention() {
        let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
            storage_mode: MetricsStorageMode::Sketch { compression: 100.0 },
            ..MetricsConfig::default()
        });
        for _ in 0..2 {
            accumulator.process_record_unindexed(&successful_record(1_000_000_000, 1_100_000_000));
            assert!(accumulator.store.response_end_ns().is_empty());
        }
        let summary = accumulator.summarize();
        assert_eq!(summary.finite_value(MetricTagId::RequestCount), Some(2.0));
        assert!(summary.result_by_name("active_decode_throughput").is_none());
    }

    #[test]
    fn ingested_row_projection_matches_main_isolated_representative_bits() {
        let boundary_bits = |value: MetricValue| match value {
            MetricValue::Finite(value) => (0, Some(value.to_bits())),
            MetricValue::Absent => (1, None),
            MetricValue::PosInf => (2, None),
        };
        let consume = |results: BTreeMap<String, MetricResult>| {
            results
                .into_iter()
                .map(|(tag, result)| {
                    (
                        tag,
                        (
                            result.source_tag,
                            boundary_bits(result.representative_value()),
                            result.unit,
                        ),
                    )
                })
                .collect::<BTreeMap<_, _>>()
        };
        for caps in [
            Capabilities::empty(),
            Capabilities::all(),
            Capabilities::all() & !Capabilities::STREAMING,
        ] {
            for visibility in 0..8 {
                for value in [
                    MetricValue::Finite(0.0),
                    MetricValue::Finite(-0.0),
                    MetricValue::Finite(123.5),
                    MetricValue::Absent,
                    MetricValue::PosInf,
                ] {
                    for gaps in [0, 1, 650, 1000, 4000] {
                        let config = MetricsConfig {
                            run_capabilities: caps,
                            visibility:
                                aiperf_core::model::report::export_config::MetricVisibility {
                                    dev_mode: visibility & 1 != 0,
                                    show_internal_metrics: visibility & 2 != 0,
                                    show_experimental_metrics: visibility & 4 != 0,
                                },
                            ..MetricsConfig::default()
                        };
                        let mut projected = MetricsAccumulator::with_config(config.clone());
                        let mut control = MetricsAccumulator::with_config(config.clone());
                        projected.prepare_request_slots(12);
                        control.prepare_request_slots(12);
                        projected.inject_scalar(MetricTagId::RequestLatency, MetricValue::PosInf);
                        control.inject_scalar(MetricTagId::RequestLatency, MetricValue::PosInf);
                        for (case, row) in [Some(7), Some(1), Some(9), None].into_iter().enumerate()
                        {
                            let mut record = if case == 0 {
                                successful_record(1_000_000_000, 1_150_000_000)
                            } else {
                                RecordIngest::minimal(
                                    2_000_000_000,
                                    2_150_000_000,
                                    Phase::Profiling,
                                )
                            };
                            record.request_index = row;
                            record.errored = case == 1;
                            record.canceled = case == 2;
                            record
                                .metric_overrides
                                .push((MetricTagId::ReplaySendScheduleOffset, value));
                            if case == 0 {
                                let arrivals: Vec<_> = (0..=gaps)
                                    .map(|gap| 1_020_000_000 + gap as i64 * 10_003)
                                    .collect();
                                record.set_token_arrivals(&arrivals);
                            }
                            let values = projected
                                .process_record_and_project_values(&record)
                                .unwrap();
                            assert!(
                                values
                                    .windows(2)
                                    .all(|pair| pair[0].0.index() < pair[1].0.index()),
                                "snapshot tags must be unique and in catalog order"
                            );
                            control.process_record(&record);
                            let mut isolated = MetricsAccumulator::with_config(config.clone());
                            record.request_index = None;
                            isolated.process_record(&record);
                            assert_eq!(
                                values
                                    .into_iter()
                                    .map(|(tag, value)| {
                                        let spec = spec_for(tag);
                                        (
                                            tag.as_str().to_owned(),
                                            (
                                                Some(tag),
                                                boundary_bits(value),
                                                spec.display_unit()
                                                    .unwrap_or(spec.unit())
                                                    .as_str()
                                                    .to_owned(),
                                            ),
                                        )
                                    })
                                    .collect::<BTreeMap<_, _>>(),
                                consume(isolated.export_record_results()),
                                "caps={caps:?} visibility={visibility} value={value:?} gaps={gaps} case={case}"
                            );
                            if case == 0 {
                                projected
                                    .apply_worker_group_network_rtt(0, Some(250_000.0))
                                    .unwrap();
                                control
                                    .apply_worker_group_network_rtt(0, Some(250_000.0))
                                    .unwrap();
                            }
                        }
                        assert_eq!(projected.summarize(), control.summarize());
                    }
                }
            }
        }
    }

    #[test]
    fn ingested_row_projection_preserves_no_row_and_sketch_behavior() {
        for mode in [
            MetricsStorageMode::Exact,
            MetricsStorageMode::Sketch { compression: 100.0 },
        ] {
            let config = MetricsConfig {
                storage_mode: mode,
                ..MetricsConfig::default()
            };
            let mut projected = MetricsAccumulator::with_config(config.clone());
            let mut control = MetricsAccumulator::with_config(config);
            for case in 0..3 {
                let mut record = RecordIngest::minimal(0, 100, Phase::Profiling);
                record.is_prewarm = case == 0;
                record.context_overflow_skip = case == 1;
                let values = projected.process_record_and_project_values(&record);
                control.process_record(&record);
                assert_eq!(
                    values.is_some(),
                    case == 2 && matches!(mode, MetricsStorageMode::Exact)
                );
            }
            assert_eq!(projected.summarize(), control.summarize());
        }
    }

    #[test]
    fn record_representative_preserves_main_kernel_special_values_and_bits() {
        for values in [
            vec![],
            vec![0.0],
            vec![-0.0],
            vec![0.0, -0.0],
            vec![1.0, 2.0, 7.0],
            vec![f64::NAN],
            vec![f64::NAN, 5.0],
            vec![f64::INFINITY],
            vec![f64::NEG_INFINITY],
            vec![f64::MAX, f64::MAX],
            vec![f64::MAX, -f64::MAX, 1.0],
        ] {
            let expected = linear_distribution("", values.clone(), values.iter().sum(), 0)
                .map(|stats| stats.avg);
            let actual = MetricsAccumulator::record_representative_value(&values);
            assert_eq!(actual, expected, "{values:?}");
            assert_eq!(
                actual.and_then(MetricValue::as_f64).map(f64::to_bits),
                expected.and_then(MetricValue::as_f64).map(f64::to_bits),
                "{values:?}"
            );
        }
    }

    #[test]
    fn result_map_projection_matches_full_export_bytes_across_contexts() {
        for storage_mode in [
            MetricsStorageMode::Exact,
            MetricsStorageMode::Sketch { compression: 100.0 },
        ] {
            let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
                storage_mode,
                slice_duration_ns: Some(100_000_000),
                ..MetricsConfig::default()
            });
            for index in 0..12 {
                let start = index * 300_000_000;
                let mut record = successful_record(start, start + 150_000_000);
                record.phase = if index % 3 == 0 {
                    Phase::Warmup
                } else {
                    Phase::Profiling
                };
                record.phase_index = Some((index % 3) as usize);
                record.dimensions.model = Some(format!("model-{}", index % 2));
                record.errored = index % 5 == 0;
                record.canceled = index % 7 == 0;
                record.context_overflow_skip = index == 4;
                record.is_prewarm = index == 9;
                record.num_images = (index % 2 == 0).then_some((index % 3) as u64);
                record.tokens.uses_server_counts = index % 2 == 0;
                accumulator.process_record(&record);
            }
            for context in [
                ExportContext::all(),
                ExportContext::phase(Phase::Warmup),
                ExportContext::phase(Phase::Profiling),
                ExportContext::phase_index(Phase::Profiling, 1),
                ExportContext::time_range(600_000_000, 1_600_000_000),
                ExportContext::time_range(10_000_000_000, 11_000_000_000),
            ] {
                let full = accumulator.export_results(&context);
                let projected = accumulator.export_metric_results(&context);
                assert_eq!(
                    serde_json::to_vec(full.result_map()).unwrap(),
                    serde_json::to_vec(projected.result_map()).unwrap(),
                    "{storage_mode:?} {context:?}"
                );
                assert_eq!(
                    full.reference_metric_filters,
                    projected.reference_metric_filters
                );
                assert_eq!(full.record_span_ns, projected.record_span_ns);
                assert_eq!(
                    full.skipped_context_overflow_count,
                    projected.skipped_context_overflow_count
                );
                assert!(projected.timeslices().is_empty());
                assert!(projected.inference_series().is_empty());
                assert_eq!(full, accumulator.export_results(&context));
            }
        }
    }

    /// A run whose UI is not the dashboard never renders live sweep metrics, so
    /// its live projection must not compute the sweep family at all. The final
    /// export keeps it either way, and every non-sweep result is identical.
    #[test]
    fn live_projection_omits_sweeps_when_the_run_does_not_render_them() {
        let sweep_tags: BTreeSet<&str> = CATALOG
            .iter()
            .filter(|spec| {
                spec.source
                    == aiperf_core::model::metrics::capabilities::MetricSource::Injected(
                        aiperf_core::model::metrics::capabilities::Producer::SweepLine,
                    )
            })
            .map(|spec| spec.tag.as_str())
            .collect();
        assert!(!sweep_tags.is_empty(), "the catalog owns a sweep family");

        for live_sweeps in [false, true] {
            let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
                live_sweeps,
                ..MetricsConfig::default()
            });
            for index in 0..4 {
                let start = index * 300_000_000;
                let record = successful_record(start, start + 150_000_000);
                accumulator.process_record(&record);
            }
            let context = ExportContext::all();
            let full = accumulator.export_results(&context);
            let live = accumulator.export_metric_results(&context);

            let full_keys: BTreeSet<&str> = full.result_map().keys().map(String::as_str).collect();
            let live_keys: BTreeSet<&str> = live.result_map().keys().map(String::as_str).collect();
            let dropped: BTreeSet<&str> = full_keys.difference(&live_keys).copied().collect();

            if live_sweeps {
                assert!(dropped.is_empty(), "a dashboard run keeps the sweep family");
            } else {
                assert!(
                    !dropped.is_empty(),
                    "a non-dashboard live projection must drop the sweep family"
                );
                assert!(
                    dropped.is_subset(&sweep_tags),
                    "only sweep metrics may be dropped, got {dropped:?}"
                );
            }
            // The export always computes the sweep family, and the live
            // projection is never a superset of it.
            assert!(full_keys.iter().any(|tag| sweep_tags.contains(tag)));
            assert!(live_keys.is_subset(&full_keys));
            // Every retained result is byte-identical to the export's.
            for tag in &live_keys {
                assert_eq!(
                    live.result_map().get(*tag),
                    full.result_map().get(*tag),
                    "{tag}"
                );
            }
        }
    }

    #[test]
    fn record_projection_matches_full_record_values_and_units() {
        for storage_mode in [
            MetricsStorageMode::Exact,
            MetricsStorageMode::Sketch { compression: 100.0 },
        ] {
            for case in 0..12 {
                let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
                    storage_mode,
                    slice_duration_ns: Some(50_000_000),
                    use_server_token_count: case % 2 == 0,
                    ..MetricsConfig::default()
                });
                if case != 0 {
                    let mut record = successful_record(700_000_000_000, 700_150_000_000);
                    record.errored = case == 2;
                    record.canceled = case == 3;
                    record.context_overflow_skip = case == 4;
                    record.is_prewarm = case == 5;
                    record.num_images = (case == 6).then_some(0);
                    record.tokens.input = (case != 7).then_some(0);
                    record.tokens.output = (case != 8).then_some(0);
                    record.usage = if case == 9 {
                        UsageMetrics::default()
                    } else {
                        record.usage
                    };
                    accumulator.process_record(&record);
                }
                let summary = accumulator.summarize();
                let expected: BTreeMap<_, _> = CATALOG
                    .iter()
                    .filter(|spec| spec.kind == MetricType::Record)
                    .filter_map(|spec| {
                        summary
                            .result(spec.tag)
                            .cloned()
                            .map(|value| (spec.tag.as_str().to_owned(), value))
                    })
                    .collect();
                assert_eq!(
                    serde_json::to_vec(&expected).unwrap(),
                    serde_json::to_vec(&accumulator.export_record_results()).unwrap(),
                    "{storage_mode:?} case {case}"
                );
            }
        }
    }

    /// The record-tier export must equal the full reduction retained to
    /// `MetricType::Record`.
    ///
    /// [`MetricsAccumulator::export_record_results`] restricts its catalog scan
    /// to the record tier and skips the aggregate, derived and error-adjusted
    /// passes. That restriction is a work skip, not a semantics change: this
    /// pins the restricted result against the full reduction under the original
    /// retain, so a future divergence between the two paths fails here.
    #[test]
    fn record_export_equals_full_reduction_retained_to_record_kind() {
        for storage_mode in [
            MetricsStorageMode::Exact,
            MetricsStorageMode::Sketch { compression: 100.0 },
        ] {
            for case in 0..8 {
                let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
                    storage_mode,
                    use_server_token_count: case % 2 == 0,
                    ..MetricsConfig::default()
                });
                if case != 0 {
                    let mut record = successful_record(900_000_000, 900_400_000);
                    record.errored = case == 2;
                    record.canceled = case == 3;
                    record.context_overflow_skip = case == 4;
                    record.is_prewarm = case == 5;
                    record.tokens.output = (case != 6).then_some(0);
                    accumulator.process_record(&record);
                }
                let mask = accumulator.store.mask_for(&ExportContext::all());
                let mut expected = if let Some(sketch) = accumulator.store.sketch() {
                    accumulator
                        .compute_result_map_sketch(
                            sketch,
                            None,
                            None,
                            window_duration(None, None),
                            None,
                        )
                        .0
                } else if mask.iter().any(|selected| *selected) {
                    accumulator.compute_result_map(&mask, None, None).0
                } else {
                    BTreeMap::new()
                };
                expected.retain(|key, result| {
                    result.source_tag.is_some_and(|tag| {
                        key == tag.as_str() && spec_for(tag).kind == MetricType::Record
                    })
                });
                assert_eq!(
                    serde_json::to_vec(&expected).unwrap(),
                    serde_json::to_vec(&accumulator.export_record_results()).unwrap(),
                    "{storage_mode:?} case {case}"
                );
            }
        }
    }

    fn summarize_streaming_record(
        start_ns: i64,
        ttft_ns: i64,
        last_content_ns: i64,
        end_ns: i64,
        output_sequence_length: u64,
    ) -> AccumulatorSummary {
        let mut record = RecordIngest::minimal(start_ns, end_ns, Phase::Profiling);
        record.admit_ns = Some(start_ns - 5_000_000);
        record.first_token_ns = Some(start_ns + ttft_ns);
        record.second_token_ns = Some(start_ns + ttft_ns + 1);
        record.first_output_token_ns = record.first_token_ns;
        record.last_content_ns = Some(start_ns + last_content_ns);
        record.set_token_arrivals(&[start_ns + ttft_ns, start_ns + ttft_ns + 1]);
        record.tokens = TokenCounts {
            input: Some(100),
            client_input: Some(100),
            output: Some(output_sequence_length),
            reasoning: None,
            requested_output: Some(output_sequence_length),
            first_content_chunk_tokens: None,
            output_token_ids_count: None,
            server_error_input: None,
            uses_server_counts: false,
            first_content_chunk_explicit_empty: false,
        };
        let mut accumulator = MetricsAccumulator::new();
        accumulator.process_record(&record);
        accumulator.summarize()
    }

    fn spec_decode_record(
        start_ns: i64,
        phase: Phase,
        phase_index: Option<usize>,
        accepted_per_step: &[u64],
    ) -> RecordIngest {
        let mut record = RecordIngest::minimal(start_ns, start_ns + 10, phase);
        record.first_token_ns = Some(start_ns + 1);
        record.phase_index = phase_index;
        let steps = accepted_per_step.len() as u64;
        let accepted = accepted_per_step.iter().sum::<u64>();
        let drafted = steps * 4;
        let mut histogram = BTreeMap::new();
        for accepted in accepted_per_step {
            *histogram.entry(*accepted).or_insert(0) += 1;
        }
        record.spec_decode_acceptance = Some(ObservedSpecDecodeAcceptance {
            engine: "vllm".to_string(),
            mean_acceptance_length: 1.0 + accepted as f64 / steps as f64,
            draft_acceptance_rate: accepted as f64 / drafted as f64,
            acceptance_histogram: histogram,
            num_accepted_draft_tokens: accepted,
            num_draft_tokens: drafted,
            num_spec_steps: steps,
            num_spec_tokens: Some(4),
            completion_tokens: Some(accepted + steps),
            per_step_accepted: Some(accepted_per_step.to_vec()),
            per_step_drafted: Some(vec![4; accepted_per_step.len()]),
        });
        record
    }

    fn zero_acceptance_record(phase_index: usize, steps: u64) -> RecordIngest {
        let mut record =
            RecordIngest::minimal(phase_index as i64, phase_index as i64 + 1, Phase::Profiling);
        record.first_token_ns = Some(phase_index as i64 + 1);
        record.phase_index = Some(phase_index);
        record.spec_decode_acceptance = Some(ObservedSpecDecodeAcceptance {
            engine: "vllm".to_string(),
            mean_acceptance_length: 1.0,
            draft_acceptance_rate: 0.0,
            acceptance_histogram: BTreeMap::from([(0, steps)]),
            num_accepted_draft_tokens: 0,
            num_draft_tokens: steps,
            num_spec_steps: steps,
            num_spec_tokens: Some(1),
            completion_tokens: Some(steps),
            per_step_accepted: None,
            per_step_drafted: None,
        });
        record
    }

    fn assert_close(actual: Option<f64>, expected: f64) {
        let actual = actual.expect("metric is present");
        assert!(
            (actual - expected).abs() <= 1e-10,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn zero_step_counter_is_success_gated_and_absent_without_observations() {
        for (errored, canceled, expected) in [
            (false, false, Some(1.0)),
            (true, false, None),
            (false, true, None),
        ] {
            let mut accumulator = MetricsAccumulator::new();
            let mut record = RecordIngest::minimal(0, 10, Phase::Profiling);
            record.spec_decode_zero_step = true;
            record.first_token_ns = Some(1);
            record.errored = errored;
            record.canceled = canceled;
            accumulator.process_record(&record);
            let summary = accumulator.export_results(&ExportContext::phase(Phase::Profiling));
            assert_eq!(
                summary.finite_value(MetricTagId::SpecDecodeZeroStepRequests),
                expected
            );
            assert_eq!(
                summary.finite_value(MetricTagId::SpecDecodeAcceptanceLength),
                None
            );
            assert!(
                accumulator
                    .column_store()
                    .spec_decode_acceptance(0)
                    .is_none()
            );
            assert!(summary.pooled_spec_decode_acceptance_histogram().is_none());
        }
        let mut accumulator = MetricsAccumulator::new();
        accumulator.process_record(&zero_acceptance_record(0, 3));
        let summary = accumulator.export_results(&ExportContext::phase(Phase::Profiling));
        assert_eq!(
            summary.finite_value(MetricTagId::SpecDecodeZeroStepRequests),
            None
        );
        assert_eq!(
            summary.finite_value(MetricTagId::SpecDecodeAcceptanceLength),
            Some(1.0)
        );
    }

    #[test]
    fn spec_decode_worked_example_scopes_all_eleven_metrics_and_full_pool() {
        let mut accumulator = MetricsAccumulator::new();
        accumulator.process_record(&spec_decode_record(
            100,
            Phase::Profiling,
            Some(0),
            &[2, 3, 1, 4, 2, 0, 3, 3],
        ));
        accumulator.process_record(&spec_decode_record(
            200,
            Phase::Profiling,
            Some(1),
            &[1, 1, 0],
        ));
        accumulator.process_record(&spec_decode_record(300, Phase::Warmup, Some(0), &[4]));

        let profiling = accumulator.export_results(&ExportContext::phase(Phase::Profiling));
        assert_close(
            profiling.finite_value(MetricTagId::SpecDecodeAcceptanceLength),
            (3.25 + (1.0 + 2.0 / 3.0)) / 2.0,
        );
        assert_close(
            profiling.finite_value(MetricTagId::SpecDecodeDraftAcceptanceRate),
            (56.25 + (2.0 / 12.0 * 100.0)) / 2.0,
        );
        assert_close(
            profiling.finite_value(MetricTagId::SpecDecodeAcceptedPerVerified),
            (0.65 + (5.0 / 15.0)) / 2.0,
        );
        assert_close(profiling.finite_value(MetricTagId::SpecDecodeSteps), 5.5);
        assert_close(
            profiling.finite_value(MetricTagId::SpecDecodeAcceptedDraftTokens),
            10.0,
        );
        assert_close(
            profiling.finite_value(MetricTagId::SpecDecodeDraftTokens),
            22.0,
        );
        assert_close(
            profiling.finite_value(MetricTagId::TotalSpecDecodeSteps),
            11.0,
        );
        assert_close(
            profiling.finite_value(MetricTagId::TotalAcceptedDraftTokens),
            20.0,
        );
        assert_close(profiling.finite_value(MetricTagId::TotalDraftTokens), 44.0);
        assert_close(
            profiling.finite_value(MetricTagId::SpecDecodeTokenWeightedAcceptanceLength),
            1.0 + 20.0 / 11.0,
        );
        assert_close(
            profiling.finite_value(MetricTagId::SpecDecodeOverallDraftAcceptanceRate),
            20.0 / 44.0 * 100.0,
        );
        assert_eq!(
            profiling.pooled_spec_decode_acceptance_histogram(),
            Some(&BTreeMap::from([(0, 2), (1, 3), (2, 2), (3, 3), (4, 1)]))
        );

        let first = accumulator.export_results(&ExportContext::phase_index(Phase::Profiling, 0));
        assert_eq!(
            first.pooled_spec_decode_acceptance_histogram(),
            Some(&BTreeMap::from([(0, 1), (1, 1), (2, 2), (3, 3), (4, 1)]))
        );
        assert_close(first.finite_value(MetricTagId::TotalSpecDecodeSteps), 8.0);

        let second = accumulator.export_results(&ExportContext::phase_index(Phase::Profiling, 1));
        assert_eq!(
            second.pooled_spec_decode_acceptance_histogram(),
            Some(&BTreeMap::from([(0, 1), (1, 2)]))
        );
        assert_close(second.finite_value(MetricTagId::TotalSpecDecodeSteps), 3.0);

        let window = accumulator.export_results(&ExportContext::time_range(100, 150));
        assert!(window.result(MetricTagId::SpecDecodeSteps).is_some());
        assert!(window.pooled_spec_decode_acceptance_histogram().is_none());
    }

    #[test]
    fn spec_decode_absence_and_exact_sketch_append_are_consistent() {
        let records = [
            spec_decode_record(100, Phase::Profiling, Some(0), &[2, 3, 1, 4, 2, 0, 3, 3]),
            spec_decode_record(200, Phase::Profiling, Some(1), &[1, 1, 0]),
        ];
        let mut absent = MetricsAccumulator::new();
        absent.process_record(&RecordIngest::minimal(0, 1, Phase::Profiling));
        let absent = absent.summarize();
        assert!(
            absent
                .result(MetricTagId::SpecDecodeAcceptanceLength)
                .is_none()
        );
        assert!(absent.pooled_spec_decode_acceptance_histogram().is_none());

        for mode in [
            MetricsStorageMode::Exact,
            MetricsStorageMode::Sketch { compression: 100.0 },
        ] {
            let is_exact = matches!(mode, MetricsStorageMode::Exact);
            let config = MetricsConfig {
                storage_mode: mode,
                ..MetricsConfig::default()
            };
            let mut whole = MetricsAccumulator::with_config(config.clone());
            let mut left = MetricsAccumulator::with_config(config.clone());
            let mut right = MetricsAccumulator::with_config(config.clone());
            for record in &records {
                whole.process_record(record);
            }
            left.process_record(&records[0]);
            right.process_record(&records[1]);
            left.merge(&right).expect("compatible stores append");
            assert_eq!(
                left.column_store().spec_decode_acceptance(0).is_some(),
                is_exact
            );
            assert_eq!(
                left.column_store().spec_decode_acceptance(1).is_some(),
                is_exact
            );

            for context in [
                ExportContext::phase(Phase::Profiling),
                ExportContext::phase_index(Phase::Profiling, 0),
                ExportContext::phase_index(Phase::Profiling, 1),
            ] {
                let direct = whole.export_results(&context);
                let merged = left.export_results(&context);
                assert_eq!(
                    direct.pooled_spec_decode_acceptance_histogram(),
                    merged.pooled_spec_decode_acceptance_histogram()
                );
                for tag in [
                    MetricTagId::SpecDecodeAcceptanceLength,
                    MetricTagId::SpecDecodeTokenWeightedAcceptanceLength,
                    MetricTagId::SpecDecodeDraftAcceptanceRate,
                    MetricTagId::SpecDecodeOverallDraftAcceptanceRate,
                    MetricTagId::SpecDecodeAcceptedPerVerified,
                    MetricTagId::SpecDecodeSteps,
                    MetricTagId::SpecDecodeAcceptedDraftTokens,
                    MetricTagId::SpecDecodeDraftTokens,
                    MetricTagId::TotalSpecDecodeSteps,
                    MetricTagId::TotalAcceptedDraftTokens,
                    MetricTagId::TotalDraftTokens,
                ] {
                    assert_close(merged.finite_value(tag), direct.finite_value(tag).unwrap());
                }
            }
        }
    }

    #[test]
    fn spec_decode_histogram_ingest_remains_exact_past_u64_max() {
        let mut accumulator = MetricsAccumulator::new();
        accumulator.process_record(&zero_acceptance_record(0, u64::MAX));
        accumulator.process_record(&zero_acceptance_record(0, 1));

        let summary = accumulator.export_results(&ExportContext::phase_index(Phase::Profiling, 0));
        assert_eq!(
            summary
                .pooled_spec_decode_acceptance_histogram()
                .and_then(|histogram| histogram.get(&0))
                .copied(),
            Some(u64::MAX as u128 + 1)
        );
    }

    #[test]
    fn spec_decode_histogram_append_remains_exact_past_u64_max() {
        let mut left = MetricsAccumulator::new();
        left.process_record(&zero_acceptance_record(0, u64::MAX));
        let mut right = MetricsAccumulator::new();
        right.process_record(&zero_acceptance_record(0, 1));
        left.merge(&right).expect("compatible stores append");

        let summary = left.export_results(&ExportContext::phase_index(Phase::Profiling, 0));
        assert_eq!(
            summary
                .pooled_spec_decode_acceptance_histogram()
                .and_then(|histogram| histogram.get(&0))
                .copied(),
            Some(u64::MAX as u128 + 1)
        );
    }

    #[test]
    fn spec_decode_histogram_context_pool_remains_exact_past_u64_max() {
        let mut accumulator = MetricsAccumulator::new();
        accumulator.process_record(&zero_acceptance_record(0, u64::MAX));
        accumulator.process_record(&zero_acceptance_record(1, 1));

        let summary = accumulator.export_results(&ExportContext::phase(Phase::Profiling));
        assert_eq!(
            summary
                .pooled_spec_decode_acceptance_histogram()
                .and_then(|histogram| histogram.get(&0))
                .copied(),
            Some(u64::MAX as u128 + 1)
        );
    }

    #[test]
    fn spec_decode_accepted_per_verified_keeps_large_valid_counts() {
        let mut accumulator = MetricsAccumulator::new();
        accumulator.process_record(&zero_acceptance_record(0, u64::MAX));

        assert_close(
            accumulator
                .export_results(&ExportContext::phase(Phase::Profiling))
                .finite_value(MetricTagId::SpecDecodeAcceptedPerVerified),
            0.5,
        );
    }

    #[test]
    fn spec_decode_phase_index_without_phase_aligns_exact_sketch_and_histogram_selection() {
        let records = [
            spec_decode_record(100, Phase::Profiling, Some(0), &[2, 3]),
            spec_decode_record(200, Phase::Warmup, Some(0), &[1]),
            spec_decode_record(300, Phase::Profiling, Some(1), &[4]),
        ];
        let context = ExportContext {
            start_ns: None,
            end_ns: None,
            phase: None,
            phase_index: Some(0),
        };
        let mut summaries = Vec::new();
        for storage_mode in [
            MetricsStorageMode::Exact,
            MetricsStorageMode::Sketch { compression: 100.0 },
        ] {
            let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
                storage_mode,
                ..MetricsConfig::default()
            });
            for record in &records {
                accumulator.process_record(record);
            }
            summaries.push(accumulator.export_results(&context));
        }

        assert_eq!(
            summaries[0].finite_value(MetricTagId::TotalSpecDecodeSteps),
            Some(3.0)
        );
        assert_eq!(
            summaries[0].pooled_spec_decode_acceptance_histogram(),
            Some(&BTreeMap::from([(1, 1), (2, 1), (3, 1)]))
        );
        assert_eq!(
            summaries[1].finite_value(MetricTagId::TotalSpecDecodeSteps),
            summaries[0].finite_value(MetricTagId::TotalSpecDecodeSteps)
        );
        assert_eq!(
            summaries[1].pooled_spec_decode_acceptance_histogram(),
            summaries[0].pooled_spec_decode_acceptance_histogram()
        );
    }

    #[test]
    fn spec_decode_canonical_value_follows_exact_and_sketch_row_lifecycle() {
        let record = spec_decode_record(100, Phase::Profiling, Some(0), &[2, 3]);
        let expected = record.spec_decode_acceptance.as_ref().unwrap();

        let mut exact = MetricsAccumulator::new();
        exact.process_record(&record);
        assert_eq!(
            exact.column_store().spec_decode_acceptance(0),
            Some(expected)
        );

        let mut sketch = MetricsAccumulator::with_config(MetricsConfig {
            storage_mode: MetricsStorageMode::Sketch { compression: 100.0 },
            ..MetricsConfig::default()
        });
        sketch.process_record(&record);
        assert_eq!(sketch.record_count(), 0);
        assert!(sketch.column_store().spec_decode_acceptance(0).is_none());
        assert_eq!(
            sketch
                .export_results(&ExportContext::phase(Phase::Profiling))
                .pooled_spec_decode_acceptance_histogram(),
            Some(&BTreeMap::from([(2, 1), (3, 1)]))
        );
    }

    /// Deterministic pseudo-random unit values (a small LCG — no wall clock).
    fn lcg_stream(seed: u64) -> impl FnMut() -> f64 {
        let mut state = seed;
        move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    fn latency_record(index: i64, latency_ms: f64) -> RecordIngest {
        let start = 1_000_000_000 + index * 2_000_000;
        let end = start + (latency_ms * 1_000_000.0) as i64;
        successful_record(start, end)
    }

    fn sketch_accumulator() -> MetricsAccumulator {
        MetricsAccumulator::with_config(MetricsConfig {
            storage_mode: MetricsStorageMode::Sketch { compression: 100.0 },
            ..MetricsConfig::default()
        })
    }

    #[test]
    fn sketch_mode_refuses_row_selecting_time_contexts() {
        let mut accumulator = sketch_accumulator();
        accumulator.process_record(&latency_record(0, 20.0));

        let summary =
            accumulator.export_results(&ExportContext::time_range(1_000_000_000, 2_000_000_000));
        assert!(summary.result_map().is_empty());
        assert!(summary.timeslices().is_empty());
        assert!(summary.inference_series().is_empty());
        assert!(summary.pooled_spec_decode_acceptance_histogram().is_none());
    }

    /// A phase context's lifecycle bounds are observation bounds: a sketch
    /// keeps its counts and statistics and divides rates by the lifecycle
    /// duration, exactly like the exact store over the same records.
    #[test]
    fn sketch_mode_phase_lifecycle_bounds_set_the_rate_duration() {
        let mut exact = MetricsAccumulator::new();
        let mut sketch = sketch_accumulator();
        for index in 0..50 {
            let record = latency_record(index, 20.0);
            exact.process_record(&record);
            sketch.process_record(&record);
        }
        let lifecycle = ExportContext {
            start_ns: Some(900_000_000),
            end_ns: Some(1_400_000_000),
            phase: Some(Phase::Profiling),
            phase_index: None,
        };
        let exact_summary = exact.export_results(&lifecycle);
        let sketch_summary = sketch.export_results(&lifecycle);
        assert_eq!(
            sketch_summary.finite_value(MetricTagId::RequestCount),
            Some(50.0)
        );
        assert_eq!(
            sketch_summary.finite_value(MetricTagId::RequestThroughput),
            exact_summary.finite_value(MetricTagId::RequestThroughput)
        );
        assert_eq!(
            sketch_summary.finite_value(MetricTagId::RequestThroughput),
            Some(50.0 / 0.5),
            "50 requests over the 0.5 s lifecycle window"
        );
        assert_eq!(
            sketch_summary
                .result(MetricTagId::RequestLatency)
                .and_then(|result| result.distribution())
                .map(|stats| stats.count),
            Some(50)
        );
    }

    #[test]
    fn sketch_mode_keeps_counts_sums_extrema_exact_and_percentiles_close() {
        let mut next = lcg_stream(0xC0FFEE);
        let mut exact = MetricsAccumulator::new();
        let mut sketch = sketch_accumulator();
        for index in 0..20_000 {
            // Integer-nanosecond latencies keep the f64 running sum order-independent,
            // so the sketch's arrival-order sum is bitwise identical to the exact
            // absolute-row-order sum below 2^53.
            let record = latency_record(index, 50.0 + next() * 500.0);
            exact.process_record(&record);
            sketch.process_record(&record);
        }
        let exact_summary = exact.summarize();
        let sketch_summary = sketch.summarize();

        assert_eq!(
            exact_summary.finite_value(MetricTagId::RequestCount),
            sketch_summary.finite_value(MetricTagId::RequestCount)
        );
        assert_eq!(
            exact_summary.finite_value(MetricTagId::RequestThroughput),
            sketch_summary.finite_value(MetricTagId::RequestThroughput),
            "rate derivations stay exact from the exact min/max timestamp aggregates"
        );

        let exact_latency = exact_summary
            .result(MetricTagId::RequestLatency)
            .unwrap()
            .distribution()
            .unwrap();
        let sketch_latency = sketch_summary
            .result(MetricTagId::RequestLatency)
            .unwrap()
            .distribution()
            .unwrap();
        assert_eq!(exact_latency.count, sketch_latency.count);
        assert_eq!(exact_latency.sum, sketch_latency.sum);
        assert_eq!(exact_latency.avg, sketch_latency.avg);
        assert_eq!(exact_latency.min, sketch_latency.min);
        assert_eq!(exact_latency.max, sketch_latency.max);
        assert!(sketch_latency.std.is_some());

        // Percentiles are t-digest approximations; the latency band spans ~500 ms so
        // 1% of range is ~5 ms. Allow a small absolute + relative tolerance.
        for percentile in aiperf_core::model::metrics::PERCENTILES {
            let exact_value = exact_latency
                .percentiles
                .get(&percentile)
                .copied()
                .and_then(MetricValue::as_f64)
                .unwrap();
            let sketch_value = sketch_latency
                .percentiles
                .get(&percentile)
                .copied()
                .and_then(MetricValue::as_f64)
                .unwrap();
            assert!(
                (exact_value - sketch_value).abs() <= 5.0 + exact_value.abs() * 0.02,
                "p{percentile}: exact {exact_value:.4} vs sketch {sketch_value:.4}"
            );
        }
    }

    #[test]
    fn sketch_partitions_merge_within_five_ms_plus_four_percent_slack() {
        let mut next = lcg_stream(0xABCDEF);
        let mut whole = sketch_accumulator();
        let mut shards = [
            sketch_accumulator(),
            sketch_accumulator(),
            sketch_accumulator(),
        ];
        for index in 0..12_000i64 {
            let record = latency_record(index, 10.0 + next() * 200.0);
            whole.process_record(&record);
            shards[(index % 3) as usize].process_record(&record);
        }
        let mut merged = sketch_accumulator();
        for shard in &shards {
            merged.merge(shard).unwrap();
        }

        let whole_summary = whole.summarize();
        let merged_summary = merged.summarize();
        assert_eq!(
            whole_summary.finite_value(MetricTagId::RequestCount),
            merged_summary.finite_value(MetricTagId::RequestCount)
        );
        let whole_latency = whole_summary
            .result(MetricTagId::RequestLatency)
            .unwrap()
            .distribution()
            .unwrap();
        let merged_latency = merged_summary
            .result(MetricTagId::RequestLatency)
            .unwrap()
            .distribution()
            .unwrap();
        assert_eq!(whole_latency.count, merged_latency.count);
        assert_eq!(whole_latency.min, merged_latency.min);
        assert_eq!(whole_latency.max, merged_latency.max);
        assert_eq!(whole_latency.sum, merged_latency.sum);
        for percentile in aiperf_core::model::metrics::PERCENTILES {
            let whole_value = whole_latency
                .percentiles
                .get(&percentile)
                .copied()
                .and_then(MetricValue::as_f64)
                .unwrap();
            let merged_value = merged_latency
                .percentiles
                .get(&percentile)
                .copied()
                .and_then(MetricValue::as_f64)
                .unwrap();
            assert!(
                (whole_value - merged_value).abs() <= 5.0 + whole_value.abs() * 0.04,
                "p{percentile}: whole {whole_value:.4} vs merged {merged_value:.4}"
            );
        }
    }

    /// Tolerance for the in-process sharded exact-fold summary.
    ///
    /// Counts, min, max, and percentiles are order-independent set operations over the
    /// merged value multiset, so they must be BIT-EXACT after the append-only shard
    /// merge. Sums and derived means depend on f64 summation order — which the
    /// local-dense concat reorders relative to a single dispatch-order ingest — so they
    /// need match only within a tiny relative epsilon.
    const SHARD_MERGE_REL_EPSILON: f64 = 1e-9;

    fn assert_within_rel_epsilon(reference: f64, candidate: f64, label: &str) {
        let tolerance = SHARD_MERGE_REL_EPSILON * reference.abs().max(1.0);
        assert!(
            (reference - candidate).abs() <= tolerance,
            "{label}: reference {reference} vs merged {candidate} exceeds relative \
             epsilon {SHARD_MERGE_REL_EPSILON}"
        );
    }

    /// Reusable tolerance comparison for one distribution: counts/min/max/percentiles
    /// EXACT; sum/avg within [`SHARD_MERGE_REL_EPSILON`].
    fn assert_distribution_within_tolerance(
        reference: &aiperf_core::model::metrics::DistributionStats,
        merged: &aiperf_core::model::metrics::DistributionStats,
        tag: MetricTagId,
    ) {
        assert_eq!(reference.count, merged.count, "{tag:?} count must be exact");
        assert_eq!(reference.min, merged.min, "{tag:?} min must be exact");
        assert_eq!(reference.max, merged.max, "{tag:?} max must be exact");
        for percentile in aiperf_core::model::metrics::PERCENTILES {
            let r = reference.percentiles.get(&percentile).copied();
            let m = merged.percentiles.get(&percentile).copied();
            assert_eq!(r, m, "{tag:?} p{percentile} must be exact");
        }
        if let (Some(r), Some(m)) = (reference.sum.as_f64(), merged.sum.as_f64()) {
            assert_within_rel_epsilon(r, m, &format!("{tag:?} sum"));
        }
        if let (Some(r), Some(m)) = (reference.avg.as_f64(), merged.avg.as_f64()) {
            assert_within_rel_epsilon(r, m, &format!("{tag:?} avg"));
        }
    }

    // Several dense per-shard exact accumulators, each fed a disjoint set of
    // records at local-dense `request_index` slots, merged through
    // `MetricsAccumulator::merge` (`append_store`), yield a summary within tolerance of
    // a single accumulator fed every record in global order. Counts and percentiles
    // stay exact; sums/means fall within the relative epsilon.
    #[test]
    fn sharded_exact_fold_merge_is_within_tolerance_of_single_ingest() {
        let shard_count = 4usize;
        let total = 8_000i64;
        let mut next = lcg_stream(0x5EED_A11CE);

        // Reference: one exact accumulator fed every record in global order (each row
        // pushed to a dense global slot).
        let mut reference = MetricsAccumulator::new();
        // Per-shard EXACT accumulators, each stamped with a LOCAL-dense `0..N_shard`
        // request index so its store is dense and `append_store` accepts it.
        let mut shards: Vec<MetricsAccumulator> = (0..shard_count)
            .map(|_| MetricsAccumulator::new())
            .collect();
        let mut shard_next = vec![0usize; shard_count];

        for index in 0..total {
            let record = latency_record(index, 50.0 + next() * 500.0);
            reference.process_record(&record);
            let shard = (index as usize) % shard_count;
            let mut shard_record = record;
            shard_record.request_index = Some(shard_next[shard]);
            shard_next[shard] += 1;
            shards[shard].process_record(&shard_record);
        }

        let mut merged = MetricsAccumulator::new();
        for shard in &shards {
            merged.merge(shard).unwrap();
        }

        let reference_summary = reference.summarize();
        let merged_summary = merged.summarize();

        // Counts are the strict correctness invariant: a dropped or double-counted
        // record moves them.
        assert_eq!(
            reference_summary.finite_value(MetricTagId::RequestCount),
            Some(total as f64),
        );
        assert_eq!(
            reference_summary.finite_value(MetricTagId::RequestCount),
            merged_summary.finite_value(MetricTagId::RequestCount),
            "merged count must equal the single-ingest count exactly",
        );
        // Rates derive from the exact count and exact min/max timestamp aggregates, so
        // they stay exact across the reorder.
        assert_eq!(
            reference_summary.finite_value(MetricTagId::RequestThroughput),
            merged_summary.finite_value(MetricTagId::RequestThroughput),
            "throughput derives from exact aggregates and stays exact",
        );

        for tag in [
            MetricTagId::RequestLatency,
            MetricTagId::InterTokenLatency,
            MetricTagId::OutputSequenceLength,
        ] {
            let reference_distribution = reference_summary
                .result(tag)
                .unwrap()
                .distribution()
                .unwrap();
            let merged_distribution = merged_summary.result(tag).unwrap().distribution().unwrap();
            assert_distribution_within_tolerance(reference_distribution, merged_distribution, tag);
        }
    }

    #[test]
    fn summary_keeps_scalar_join_access_and_full_distributions() {
        let mut accumulator = MetricsAccumulator::new();
        accumulator.process_record(&successful_record(1_000_000_000, 1_100_000_000));
        let summary = accumulator.summarize();
        assert_eq!(summary.finite_value(MetricTagId::RequestCount), Some(1.0));
        assert_eq!(
            summary.finite_value(MetricTagId::RequestThroughput),
            Some(10.0),
            "whole-run rates must use the derived benchmark duration"
        );
        let latency = summary.result(MetricTagId::RequestLatency).unwrap();
        assert_eq!(latency.unit, "ms");
        assert_eq!(
            latency.distribution().unwrap().avg,
            MetricValue::Finite(100.0)
        );
    }

    #[test]
    fn accumulator_profile_metric_duration_coverage_delegates_to_the_store() {
        let mut accumulator = MetricsAccumulator::new();
        // A record whose TTFT (start + 20ms) and ITL-bearing response end
        // (start + 100ms, from successful_record's 3 token arrivals) both
        // land inside a phase window starting at t=0 with a 200ms duration.
        accumulator.process_record(&successful_record(0, 100_000_000));
        let ctx = ExportContext::time_range(0, 200_000_000);
        let coverage = accumulator
            .profile_metric_duration_coverage(&ctx, 0.2, 0.05)
            .expect("phase start and positive duration are present");
        assert!(coverage.ttft_ratio > 0.0);
        assert!(coverage.inter_token_latency_ratio > 0.0);
        assert!(coverage.passed());
    }

    #[test]
    fn request_index_is_the_absolute_column_slot_not_append_order() {
        let mut accumulator = MetricsAccumulator::new();
        let mut late = RecordIngest::minimal(30, 40, Phase::Profiling);
        late.request_index = Some(2);
        let mut early = RecordIngest::minimal(10, 20, Phase::Profiling);
        early.request_index = Some(0);

        accumulator.process_record(&late);
        accumulator.process_record(&early);

        assert_eq!(accumulator.record_count(), 2);
        assert_eq!(accumulator.column_store().row_count(), 3);
        assert_eq!(accumulator.column_store().start_ns()[0], 10.0);
        assert!(accumulator.column_store().start_ns()[1].is_nan());
        assert_eq!(accumulator.column_store().start_ns()[2], 30.0);
    }

    #[test]
    fn unindexed_ingest_appends_in_arrival_order_ignoring_request_index() {
        let mut accumulator = MetricsAccumulator::new();
        let mut late = RecordIngest::minimal(30, 40, Phase::Profiling);
        late.request_index = Some(2);
        let mut early = RecordIngest::minimal(10, 20, Phase::Profiling);
        early.request_index = Some(0);

        accumulator.process_record_unindexed(&late);
        accumulator.process_record_unindexed(&early);

        assert_eq!(accumulator.record_count(), 2);
        assert_eq!(accumulator.column_store().row_count(), 2);
        assert_eq!(accumulator.column_store().start_ns()[0], 30.0);
        assert_eq!(accumulator.column_store().start_ns()[1], 10.0);
    }

    /// Bit patterns generated from the pinned Python oracle's own metric
    /// classes: ns->ms display
    /// conversion is `v * 1e-6`, per-record rates divide by `ns * 1e-9`, and
    /// TPS/user is `1 / (itl_ns * 1e-9)`. Each row is
    /// `(start, ttft, latency, osl, isl, ttft_ms, latency_ms, itl_ms,
    /// tps_user, e2e_tps, prefill_tps)`.
    const ORACLE_RECORD_VECTORS: [(i64, i64, i64, u64, u64, [u64; 6]); 4] = [
        (
            1_000_000_007,
            13_371_337,
            123_456_789,
            31,
            127,
            [
                0x402abe1fe21d96e9,
                0x405edd3c07ee0b0b,
                0x400d5b2ab71c19cb,
                0x4071083fc92e63a7,
                0x406f633337fdf495,
                0x40c28cf6d2495b77,
            ],
        ),
        (
            1_050_000_011,
            15_123_457,
            101_234_567,
            32,
            128,
            [
                0x402e3f35c182ecaf,
                0x40594f03254e6e22,
                0x400638e389695b67,
                0x4076800004deed0f,
                0x4073c18f9f0c5d10,
                0x40c087d6306568d0,
            ],
        ),
        (
            1_090_000_003,
            17_000_001,
            77_777_777,
            7,
            129,
            [
                0x4031000010c6f7a0,
                0x405371c7192ea52f,
                0x4024425ec6a689b4,
                0x4058ae1951d838fb,
                0x4056800003c65e1e,
                0x40bda43c1efb719e,
            ],
        ),
        (
            1_130_000_019,
            9_999_991,
            333_333_333,
            29,
            131,
            [
                0x4023fffed20296b3,
                0x4074d55554fbdad7,
                0x40271861907b2b94,
                0x4055a644949d61ca,
                0x4055c000005d6a61,
                0x40c996018255c6fe,
            ],
        ),
    ];

    fn oracle_vector_record(
        start: i64,
        ttft: i64,
        latency: i64,
        osl: u64,
        isl: u64,
    ) -> RecordIngest {
        let mut record = RecordIngest::minimal(start, start + latency, Phase::Profiling);
        record.first_token_ns = Some(start + ttft);
        record.second_token_ns = Some(start + latency);
        record.first_output_token_ns = record.first_token_ns;
        record.last_content_ns = Some(start + latency);
        record.set_token_arrivals(&[start + ttft, start + latency]);
        record.tokens = TokenCounts {
            input: Some(isl),
            client_input: Some(isl),
            output: Some(osl),
            reasoning: None,
            requested_output: Some(osl),
            first_content_chunk_tokens: None,
            output_token_ids_count: None,
            server_error_input: None,
            uses_server_counts: false,
            first_content_chunk_explicit_empty: false,
        };
        record
    }

    #[test]
    fn record_rates_and_display_units_are_bit_exact_with_the_oracle() {
        let tags = [
            MetricTagId::TimeToFirstToken,
            MetricTagId::RequestLatency,
            MetricTagId::InterTokenLatency,
            MetricTagId::OutputTokenThroughputPerUser,
            MetricTagId::E2eOutputTokenThroughput,
            MetricTagId::PrefillThroughputPerUser,
        ];
        for (start, ttft, latency, osl, isl, expected) in ORACLE_RECORD_VECTORS {
            let mut accumulator = MetricsAccumulator::new();
            accumulator.process_record(&oracle_vector_record(start, ttft, latency, osl, isl));
            let summary = accumulator.summarize();
            for (tag, bits) in tags.iter().zip(expected) {
                let actual = summary.finite_value(*tag).unwrap_or(f64::NAN);
                assert_eq!(
                    actual.to_bits(),
                    bits,
                    "{tag:?} for record starting {start}: rust={actual:?} oracle={:?}",
                    f64::from_bits(bits)
                );
            }
        }
    }

    #[test]
    fn run_rates_are_bit_exact_with_the_oracle() {
        let mut accumulator = MetricsAccumulator::new();
        for (start, ttft, latency, osl, isl, _) in ORACLE_RECORD_VECTORS {
            accumulator.process_record(&oracle_vector_record(start, ttft, latency, osl, isl));
        }
        let summary = accumulator.summarize();
        for (tag, bits) in [
            (MetricTagId::RequestThroughput, 0x40214424ce58a21f_u64),
            (MetricTagId::OutputTokenThroughput, 0x406ab568ef311ac7),
            (MetricTagId::InputTokenThroughput, 0x40915e0b058e2712),
            (MetricTagId::TotalTokenThroughput, 0x4094b4b823744a6b),
        ] {
            let actual = summary.finite_value(tag).unwrap_or(f64::NAN);
            assert_eq!(
                actual.to_bits(),
                bits,
                "{tag:?}: rust={actual:?} oracle={:?}",
                f64::from_bits(bits)
            );
        }
    }

    /// TTFT admission governs curve inputs, not sweep emission. Like the
    /// oracle, a non-streaming run emits zero extrema for an empty active mask.
    #[test]
    fn non_streaming_sweeps_have_zero_max_without_an_admitted_ttft() {
        let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
            run_capabilities: MetricsConfig::default().run_capabilities & !Capabilities::STREAMING,
            ..MetricsConfig::default()
        });
        // Raw timing must not bypass non-streaming TTFT eligibility.
        let record = successful_record(1_000_000_000, 1_100_000_000);
        accumulator.process_record(&record);
        let summary = accumulator.summarize();
        for tag in [
            MetricTagId::TimeToFirstToken,
            MetricTagId::DecodeDuration,
            MetricTagId::FullDecodeDuration,
        ] {
            assert!(summary.result(tag).is_none(), "{tag:?}");
        }
        for tag in [
            MetricTagId::ActiveDecodeThroughput,
            MetricTagId::ActivePrefillThroughput,
            MetricTagId::EffectiveDecodeConcurrency,
            MetricTagId::TokensInFlight,
        ] {
            let max = summary.result(tag).and_then(|result| match &result.data {
                MetricResultData::SweepCurve(stats) => stats.max.as_f64(),
                _ => None,
            });
            assert_eq!(
                max,
                Some(0.0),
                "{tag:?} must emit an empty sweep's zero maximum"
            );
        }
    }

    /// An admitted generation interval with zero input tokens also reports
    /// zero prefill throughput, independently of the empty-mask case.
    #[test]
    fn observed_zero_prefill_throughput_is_still_reported() {
        let mut accumulator = MetricsAccumulator::new();
        let mut record = RecordIngest::minimal(0, 1_000_000_000, Phase::Profiling);
        record.first_token_ns = Some(200_000_000);
        record.first_output_token_ns = record.first_token_ns;
        record.last_content_ns = Some(1_000_000_000);
        record.tokens.input = Some(0);
        record.tokens.output = Some(50);
        accumulator.process_record(&record);
        let summary = accumulator.summarize();
        assert_eq!(
            summary.finite_value(MetricTagId::EffectivePrefillThroughput),
            Some(0.0),
            "an observed zero prefill rate is a measurement, not an absence"
        );
    }

    #[test]
    fn record_formulas_preserve_itl_minus_one_and_volume_totals() {
        let mut accumulator = MetricsAccumulator::new();
        accumulator.process_record(&successful_record(1_000_000_000, 1_100_000_000));
        let summary = accumulator.summarize();
        let itl_ms = summary
            .result(MetricTagId::InterTokenLatency)
            .unwrap()
            .distribution()
            .unwrap()
            .avg
            .as_f64()
            .unwrap();
        assert!((itl_ms - 80.0 / 9.0).abs() < 1e-12);
        // latency=100ms, ttft=20ms (derived above from itl=(latency-ttft)/9).
        let decode_duration_ms = summary
            .result(MetricTagId::DecodeDuration)
            .unwrap()
            .distribution()
            .unwrap()
            .avg
            .as_f64()
            .unwrap();
        assert!((decode_duration_ms - 80.0).abs() < 1e-9);
        assert_eq!(
            summary.finite_value(MetricTagId::TotalOutputSequenceLength),
            Some(10.0)
        );
        assert_eq!(
            summary.finite_value(MetricTagId::OverallUsagePromptCacheReadPct),
            Some(50.0)
        );
    }

    #[test]
    fn decode_duration_absent_when_latency_is_less_than_ttft() {
        // Python's DecodeDurationMetric raises ValueError("Request latency is
        // less than time to first token.") when latency < ttft, dropping the
        // record metric entirely. Rust's set_finite_record only rejects
        // non-finite values, so a negative-but-finite decode duration was
        // silently stored -- this should go absent instead, matching Python.
        let mut record = RecordIngest::minimal(0, 50_000_000, Phase::Profiling);
        record.admit_ns = Some(-5_000_000);
        // TTFT (80ms) exceeds RequestLatency (50ms): an impossible-in-practice
        // clock/transport anomaly, but the formula must not silently emit a
        // negative DecodeDuration for it.
        record.first_token_ns = Some(80_000_000);
        record.second_token_ns = Some(90_000_000);
        record.first_output_token_ns = record.first_token_ns;
        record.set_token_arrivals(&[80_000_000, 90_000_000]);
        record.tokens = TokenCounts {
            input: Some(100),
            client_input: Some(100),
            output: Some(2),
            reasoning: None,
            requested_output: Some(10),
            first_content_chunk_tokens: None,
            output_token_ids_count: None,
            server_error_input: None,
            uses_server_counts: false,
            first_content_chunk_explicit_empty: false,
        };

        let mut accumulator = MetricsAccumulator::new();
        accumulator.process_record(&record);
        let summary = accumulator.summarize();

        assert_eq!(summary.finite_value(MetricTagId::DecodeDuration), None);
    }

    #[test]
    fn full_decode_duration_measures_through_the_transport_terminal() {
        let summary = summarize_streaming_record(0, 20_000_000, 100_000_000, 130_000_000, 5);

        assert_eq!(
            summary.finite_value(MetricTagId::DecodeDuration),
            Some(80.0),
        );
        assert_eq!(
            summary.finite_value(MetricTagId::FullDecodeDuration),
            Some(110.0),
        );
    }

    #[test]
    fn full_response_itl_divides_by_one_fewer_token() {
        let summary = summarize_streaming_record(0, 20_000_000, 100_000_000, 130_000_000, 5);

        assert_eq!(
            summary.finite_value(MetricTagId::FullResponseInterTokenLatency),
            Some(27.5),
        );
        let tps = summary
            .finite_value(MetricTagId::FullResponseOutputTokenThroughputPerUser)
            .expect("throughput present");
        assert!((tps - 36.363_636_363_636_36).abs() < 1e-9, "{tps}");
    }

    #[test]
    fn full_response_itl_uses_decode_tokens_after_first_chunk() {
        for (first_chunk_tokens, divisor) in [(Some(3), 7.0), (None, 9.0), (Some(10), 9.0)] {
            let mut record = successful_record(0, 130_000_000);
            record.last_content_ns = Some(100_000_000);
            record.tokens.first_content_chunk_tokens = first_chunk_tokens;
            let mut accumulator = MetricsAccumulator::new();
            accumulator.process_record(&record);
            let summary = accumulator.summarize();
            assert_eq!(
                summary.finite_value(MetricTagId::OutputSequenceLength),
                Some(10.0)
            );
            assert_eq!(
                summary.finite_value(MetricTagId::FullDecodeDuration),
                Some(110.0)
            );
            let itl = summary
                .finite_value(MetricTagId::FullResponseInterTokenLatency)
                .expect("full-response ITL present");
            assert!(
                (itl - 110.0 / divisor).abs() < 1e-12,
                "{first_chunk_tokens:?}: {itl}"
            );
            let tps = summary
                .finite_value(MetricTagId::FullResponseOutputTokenThroughputPerUser)
                .expect("full-response throughput present");
            assert!(
                (tps - divisor / 0.11).abs() < 1e-9,
                "{first_chunk_tokens:?}: {tps}"
            );
        }
    }

    #[test]
    fn full_response_itl_absent_below_two_tokens() {
        let summary = summarize_streaming_record(0, 20_000_000, 100_000_000, 130_000_000, 1);

        assert_eq!(
            summary.finite_value(MetricTagId::FullDecodeDuration),
            Some(110.0),
        );
        assert_eq!(
            summary.finite_value(MetricTagId::FullResponseInterTokenLatency),
            None,
        );
        assert_eq!(
            summary.finite_value(MetricTagId::FullResponseOutputTokenThroughputPerUser),
            None,
        );
    }

    #[test]
    fn full_response_throughput_is_absent_when_itl_is_zero() {
        let summary = summarize_streaming_record(0, 20_000_000, 20_000_000, 20_000_000, 2);

        assert_eq!(
            summary.finite_value(MetricTagId::FullResponseInterTokenLatency),
            Some(0.0),
        );
        assert_eq!(
            summary.finite_value(MetricTagId::FullResponseOutputTokenThroughputPerUser),
            None,
        );
    }

    #[test]
    fn explicit_empty_first_chunk_uses_full_osl_as_itl_divisor() {
        // `--allow-empty-content` retained an explicit empty first chunk: it
        // anchored TTFT without delivering a token, so the oracle's
        // `_decode_token_count` divides the decode window by the whole OSL.
        // `successful_record` has OSL 10, TTFT 20ms, latency 100ms → decode
        // 80ms; the correct divisor is 10 (ITL 8ms), not the `OSL - 1` fallback
        // of 9 (8.889ms).
        let mut record = successful_record(1_000_000_000, 1_100_000_000);
        record.tokens.first_content_chunk_explicit_empty = true;
        let mut accumulator = MetricsAccumulator::new();
        accumulator.process_record(&record);
        let summary = accumulator.summarize();

        let itl_ms = summary
            .result(MetricTagId::InterTokenLatency)
            .unwrap()
            .distribution()
            .unwrap()
            .avg
            .as_f64()
            .unwrap();
        assert!((itl_ms - 80.0 / 10.0).abs() < 1e-12, "{itl_ms}");

        let full_itl_ms = summary
            .result(MetricTagId::FullResponseInterTokenLatency)
            .unwrap()
            .distribution()
            .unwrap()
            .avg
            .as_f64()
            .unwrap();
        assert!((full_itl_ms - 80.0 / 10.0).abs() < 1e-12, "{full_itl_ms}");
    }

    #[test]
    fn bundled_first_content_chunk_corrects_itl_and_tps_per_user() {
        let mut record = successful_record(1_000_000_000, 1_100_000_000);
        record.tokens.first_content_chunk_tokens = Some(4);
        let mut accumulator = MetricsAccumulator::new();
        accumulator.process_record(&record);
        let summary = accumulator.summarize();

        let itl_ms = summary
            .result(MetricTagId::InterTokenLatency)
            .unwrap()
            .distribution()
            .unwrap()
            .avg
            .as_f64()
            .unwrap();
        assert!((itl_ms - 80.0 / 6.0).abs() < 1e-12);
        assert_eq!(
            summary
                .result(MetricTagId::OutputTokenThroughputPerUser)
                .unwrap()
                .distribution()
                .unwrap()
                .avg,
            MetricValue::Finite(75.0)
        );
    }

    #[test]
    fn inconsistent_first_content_chunk_counts_fall_back_to_legacy_itl() {
        for first_content_chunk_tokens in [0, 10, 11] {
            let mut record = successful_record(1_000_000_000, 1_100_000_000);
            record.tokens.first_content_chunk_tokens = Some(first_content_chunk_tokens);
            let mut accumulator = MetricsAccumulator::new();
            accumulator.process_record(&record);
            let summary = accumulator.summarize();
            let itl_ms = summary
                .result(MetricTagId::InterTokenLatency)
                .unwrap()
                .distribution()
                .unwrap()
                .avg
                .as_f64()
                .unwrap();
            assert!((itl_ms - 80.0 / 9.0).abs() < 1e-12);
        }
    }

    #[test]
    fn default_mode_uses_client_token_counts_endpoint_usage_only_feeds_discrepancy() {
        let mut record = successful_record(1_000_000_000, 1_100_000_000);
        // Three observed chunks yield two exact ICL samples and a locally
        // tokenized OSL of ten (client `tokens.output=9` + `reasoning=1`). One
        // endpoint usage object reports twenty completion tokens (four reasoning).
        // In DEFAULT mode (no `use_server_token_count`) the visible token metrics
        // are byte-exact with the Python record metrics: they come from the CLIENT
        // `token_counts`, NOT from endpoint usage. Endpoint usage feeds only the
        // usage_* metrics and the client/server discrepancy diagnostic. Server
        // usage becomes authoritative only under `use_server_token_count`, which
        // the `metrics.rs` observer applies when building the ingest record.
        record.usage.completion_tokens = Some(20);
        record.usage.reasoning_tokens = Some(4);

        let mut accumulator = MetricsAccumulator::new();
        accumulator.process_record(&record);
        let summary = accumulator.summarize();

        // Client OSL (9 output + 1 reasoning), not server completion_tokens (20).
        assert_eq!(
            summary.finite_value(MetricTagId::TotalOutputSequenceLength),
            Some(10.0)
        );
        // Client output tokens (9), not server (20 - 4 = 16).
        assert_eq!(
            summary.finite_value(MetricTagId::TotalOutputTokens),
            Some(9.0)
        );
        // Client reasoning (1), not server (4).
        assert_eq!(
            summary.finite_value(MetricTagId::TotalReasoningTokens),
            Some(1.0)
        );
        // Throughput follows the client OSL of 10 over the 0.1s window.
        assert_eq!(
            summary.finite_value(MetricTagId::OutputTokenThroughput),
            Some(100.0)
        );
        let itl_ms = summary
            .result(MetricTagId::InterTokenLatency)
            .unwrap()
            .distribution()
            .unwrap()
            .avg
            .as_f64()
            .unwrap();
        // (100ms - 20ms) / (osl - 1) with client osl = 10.
        assert!((itl_ms - 80.0 / 9.0).abs() < 1e-12);
        assert_eq!(
            summary
                .result(MetricTagId::E2eOutputTokenThroughput)
                .unwrap()
                .distribution()
                .unwrap()
                .avg,
            MetricValue::Finite(100.0)
        );
        // The discrepancy still compares server usage (20) against the client
        // OSL (10): |20 - 10| / 10 * 100 = 100%.
        assert_eq!(
            summary
                .result(MetricTagId::UsageCompletionTokensDiffPct)
                .unwrap()
                .distribution()
                .unwrap()
                .avg,
            MetricValue::Finite(100.0),
            "usage discrepancy compares server usage against the client count"
        );
        let icl = accumulator
            .column_store()
            .inter_chunk_latency_replay()
            .unwrap();
        assert_eq!(icl.values, &[10_000_000.0, 10_000_000.0]);
        assert_eq!(icl.record_indices().collect::<Vec<_>>(), vec![0, 0]);
    }

    #[test]
    fn explicit_window_overrides_rate_denominator() {
        let mut accumulator = MetricsAccumulator::new();
        accumulator.process_record(&successful_record(1_000_000_000, 1_100_000_000));
        let summary =
            accumulator.export_results(&ExportContext::time_range(1_000_000_000, 2_000_000_000));
        assert_eq!(
            summary.finite_value(MetricTagId::RequestThroughput),
            Some(1.0)
        );
    }

    #[test]
    fn zero_error_run_does_not_emit_error_counter_or_adjusted_band() {
        let mut accumulator = MetricsAccumulator::new();
        accumulator.process_record(&successful_record(1_000_000_000, 1_100_000_000));
        let summary = accumulator.summarize();
        assert!(summary.result(MetricTagId::ErrorRequestCount).is_none());
        assert!(summary.result_by_name("adj_request_latency").is_none());
    }

    /// A fired planned abort is not an error for accounting, so it does not
    /// inflate the failure-adjusted bands either.
    ///
    /// The exclusion is attached to the `UNSUCCESSFUL` capability, which gates
    /// the per-record `ErrorRequestCount` write. The `adj_*` bands take their
    /// `+inf` samples from that same stored column, so a run whose only
    /// unsuccessful row is a planned abort emits no adjusted band at all. The
    /// plan asked for the cancellation, which is outside latency; a latency
    /// percentile reporting `+inf` for it would claim otherwise. Reading
    /// the classified outcome instead would count the row and re-introduce the
    /// defect the capability exclusion closes.
    #[test]
    fn a_planned_abort_does_not_inflate_the_adjusted_bands() {
        let fired_abort = |start_ns: i64| {
            let mut abort = RecordIngest::minimal(start_ns, start_ns + 1, Phase::Profiling);
            abort.errored = true;
            abort.cancellation_observed_ns = Some(50);
            abort.agent = Some(Box::new(AgentRecordFields {
                compaction_expected_effect: Some("no_mutation_aborted".into()),
                ..Default::default()
            }));
            abort
        };

        let mut accumulator = MetricsAccumulator::new();
        accumulator.process_record(&successful_record(1_000_000_000, 1_100_000_000));
        accumulator.process_record(&fired_abort(2_000_000_000));
        let summary = accumulator.summarize();
        assert!(summary.result(MetricTagId::ErrorRequestCount).is_none());
        assert!(
            summary.result_by_name("adj_request_latency").is_none(),
            "a planned abort alone emits no adjusted band: {:?}",
            summary.result_by_name("adj_request_latency")
        );
        assert!(summary.result_by_name("adj_effective_latency").is_none());

        // The exclusion is the abort's, not the run's: a genuine failure beside
        // it still inflates, and only by its own one sample.
        let mut accumulator = MetricsAccumulator::new();
        accumulator.process_record(&successful_record(1_000_000_000, 1_100_000_000));
        accumulator.process_record(&fired_abort(2_000_000_000));
        let mut failed = RecordIngest::minimal(3_000_000_000, 3_000_000_001, Phase::Profiling);
        failed.errored = true;
        accumulator.process_record(&failed);
        let summary = accumulator.summarize();
        assert_eq!(
            summary
                .result_by_name("adj_request_latency")
                .expect("a real failure still inflates the band")
                .distribution()
                .unwrap()
                .count,
            2,
            "the success plus the one real failure, and not the planned abort"
        );
    }

    #[test]
    fn one_error_in_ten_flips_adjusted_p95_to_infinity() {
        let mut accumulator = MetricsAccumulator::new();
        for index in 0..9 {
            accumulator.process_record(&successful_record(
                1_000_000_000 + index * 200_000_000,
                1_100_000_000 + index * 200_000_000,
            ));
        }
        let mut failed = RecordIngest::minimal(3_000_000_000, 3_000_000_001, Phase::Profiling);
        failed.errored = true;
        accumulator.process_record(&failed);
        let summary = accumulator.summarize();
        let adjusted = summary
            .result_by_name("adj_request_latency")
            .unwrap()
            .distribution()
            .unwrap();
        assert_eq!(adjusted.count, 10);
        assert_eq!(adjusted.std, None);
        assert_eq!(
            adjusted.percentiles.get(&90),
            Some(&MetricValue::Finite(100.0))
        );
        assert_eq!(adjusted.percentiles.get(&95), Some(&MetricValue::PosInf));
        assert_eq!(adjusted.percentiles.get(&99), Some(&MetricValue::PosInf));
    }

    #[test]
    fn effective_latency_base_excludes_errored_and_keeps_cancelled_records() {
        let mut accumulator = MetricsAccumulator::new();
        accumulator.process_record(&successful_record(1_000_000_000, 1_100_000_000));

        let mut failed = successful_record(1_200_000_000, 1_400_000_000);
        failed.errored = true;
        accumulator.process_record(&failed);

        let mut canceled = successful_record(1_500_000_000, 1_800_000_000);
        canceled.canceled = true;
        accumulator.process_record(&canceled);

        // Cancelled-WITH-error: the collapsed outcome is `Canceled` but the
        // raw error fact is set — the oracle's `has_error` mask excludes it
        // (gate round: the mask must read the raw fact, not the collapsed
        // outcome).
        let mut canceled_with_error = successful_record(1_900_000_000, 2_300_000_000);
        canceled_with_error.canceled = true;
        canceled_with_error.errored = true;
        accumulator.process_record(&canceled_with_error);

        // Cancelled and EMPTY (no content): cancellation wins the collapsed
        // outcome (`Canceled` before the emptiness test), but the oracle
        // converts no-content records into errors before aggregation, so the
        // empty→error fact must reach the mask independently.
        let mut canceled_empty =
            RecordIngest::minimal(2_500_000_000, 2_900_000_000, Phase::Profiling);
        canceled_empty.admit_ns = Some(2_500_000_000 - 5_000_000);
        canceled_empty.canceled = true;
        accumulator.process_record(&canceled_empty);

        // Cancelled, error-free, but CONTENT-BEARING via non-token content
        // (last_content without a first token): RequestCount is suppressed
        // for cancellations, so a RequestCount-based emptiness test would
        // wrongly exclude it — the content-presence column retains it.
        let mut canceled_content =
            RecordIngest::minimal(3_100_000_000, 3_500_000_000, Phase::Profiling);
        canceled_content.admit_ns = Some(3_100_000_000 - 5_000_000);
        canceled_content.last_content_ns = Some(3_400_000_000);
        canceled_content.canceled = true;
        accumulator.process_record(&canceled_content);

        let summary = accumulator.summarize();
        let effective = summary
            .result_by_name("effective_latency")
            .expect("effective latency present with error-free admitted rows")
            .distribution()
            .expect("effective latency is a distribution");
        // Pin success mask: the failed
        // record's 205ms end, the cancelled-with-error record's end, and the
        // cancelled-empty record's end are excluded from the base; the
        // cancelled-without-error records with content stay (the oracle's
        // `has_error` mask keeps them). Base = {105ms successful, 305ms
        // cancelled, 305ms cancelled-with-content (its projected end is its
        // last content, not the transport end)}.
        assert_eq!(effective.count, 3);
        assert_eq!(
            effective.avg,
            MetricValue::Finite((105.0 + 305.0 + 305.0) / 3.0)
        );

        let credit_to_start = summary
            .result(MetricTagId::CreditToStartLatency)
            .expect("credit-to-start remains available for every admitted record")
            .distribution()
            .expect("credit-to-start is a distribution");
        // All six admitted rows (the pin applies no outcome mask here).
        assert_eq!(credit_to_start.count, 6);
    }

    #[test]
    fn reference_effective_distribution_uses_its_own_end_in_exact_and_sketch_modes() {
        for storage_mode in [
            MetricsStorageMode::Exact,
            MetricsStorageMode::Sketch { compression: 100.0 },
        ] {
            let config = MetricsConfig {
                storage_mode,
                ..Default::default()
            };
            let mut observed = MetricsAccumulator::with_config(config.clone());
            let mut native_control = MetricsAccumulator::with_config(config);
            for phase in [Phase::Warmup, Phase::Profiling] {
                for (errored, canceled, offset) in [
                    (false, false, 40_000_000),
                    (true, false, 0),
                    (false, true, 20_000_000),
                ] {
                    let mut record = RecordIngest::minimal(10_000_000, 50_000_000, phase);
                    record.admit_ns = Some(7_000_000);
                    record.errored = errored;
                    record.canceled = canceled;
                    if errored {
                        record.end_ns = 49_000_000;
                    } else {
                        record.last_content_ns = Some(record.start_ns + offset);
                        record.first_token_ns = Some(11_000_000);
                        record.tokens.output = Some(1);
                        record.http.last_response_ns = Some(offset);
                    }
                    record.http.agentx_metadata_end_offset_ns = Some(offset);
                    observed.process_record(&record);
                    record.http.agentx_metadata_end_offset_ns = None;
                    native_control.process_record(&record);
                }
            }
            for context in [
                ExportContext::phase(Phase::Warmup),
                ExportContext::phase(Phase::Profiling),
                ExportContext::default(),
            ] {
                let summary = observed.export_results(&context);
                let reference = summary
                    .agentx_effective_latency()
                    .unwrap()
                    .distribution()
                    .unwrap();
                assert_eq!(reference.count, if context.phase.is_some() { 3 } else { 6 });
                assert_eq!(reference.avg, MetricValue::Finite(23.0));
                assert_eq!(reference.min, MetricValue::Finite(3.0));
                assert_eq!(reference.max, MetricValue::Finite(43.0));
                let control = native_control.export_results(&context);
                let fallback = control
                    .agentx_effective_latency()
                    .unwrap()
                    .distribution()
                    .unwrap();
                assert_eq!(fallback.count, reference.count);
                assert_eq!(fallback.avg, MetricValue::Finite(36.0));
                assert_eq!(fallback.min, MetricValue::Finite(23.0));
                assert_eq!(fallback.max, MetricValue::Finite(43.0));
                assert_eq!(
                    serde_json::to_value(&summary).unwrap(),
                    serde_json::to_value(&control).unwrap(),
                    "Native serialization changed for {storage_mode:?} {context:?}"
                );
            }
        }
    }

    #[test]
    fn adjusted_effective_latency_inflates_unsuccessful_admitted_records_only() {
        let mut accumulator = MetricsAccumulator::new();
        accumulator.process_record(&successful_record(1_000_000_000, 1_100_000_000));

        let mut failed = successful_record(1_200_000_000, 1_400_000_000);
        failed.errored = true;
        accumulator.process_record(&failed);

        let mut missing_admission = successful_record(1_500_000_000, 1_700_000_000);
        missing_admission.errored = true;
        missing_admission.admit_ns = None;
        accumulator.process_record(&missing_admission);

        let mut canceled = successful_record(1_800_000_000, 2_000_000_000);
        canceled.canceled = true;
        accumulator.process_record(&canceled);

        let summary = accumulator.summarize();
        assert_eq!(
            summary
                .result(MetricTagId::EffectiveLatency)
                .expect("effective latency is present for the successful record")
                .header,
            "Effective Latency (CO-aware)"
        );
        let adjusted_result = summary
            .result_by_name("adj_effective_latency")
            .expect("unsuccessful admitted records produce an adjusted companion");
        assert_eq!(
            adjusted_result.header,
            "Effective Latency (CO-aware) (error-adjusted)"
        );
        let adjusted = adjusted_result
            .distribution()
            .expect("adjusted effective latency is a distribution");
        assert_eq!(adjusted.count, 3);
        assert_eq!(adjusted.avg, MetricValue::PosInf);
        assert_eq!(adjusted.max, MetricValue::PosInf);
        assert_eq!(
            adjusted.percentiles.get(&25),
            Some(&MetricValue::Finite(105.0))
        );
        assert_eq!(adjusted.percentiles.get(&50), Some(&MetricValue::PosInf));
        assert_eq!(adjusted.percentiles.get(&75), Some(&MetricValue::PosInf));
    }

    #[test]
    fn e2e_normalized_interactivity_uses_filtered_ratio_percentiles_and_native_report_units() {
        fn record(
            start_ns: i64,
            latency_ns: i64,
            output_tokens: u64,
            input_tokens: u64,
            ttft_ns: i64,
        ) -> RecordIngest {
            let mut record =
                RecordIngest::minimal(start_ns, start_ns + latency_ns, Phase::Profiling);
            record.first_token_ns = Some(start_ns + ttft_ns);
            record.first_output_token_ns = record.first_token_ns;
            record.tokens = TokenCounts {
                input: Some(input_tokens),
                client_input: Some(input_tokens),
                output: Some(output_tokens),
                reasoning: None,
                requested_output: Some(output_tokens),
                first_content_chunk_tokens: None,
                output_token_ids_count: None,
                server_error_input: None,
                uses_server_counts: false,
                first_content_chunk_explicit_empty: false,
            };
            record
        }

        let mut accumulator = MetricsAccumulator::new();
        for (index, latency_ms) in [100_i64, 200, 400, 800].into_iter().enumerate() {
            accumulator.process_record(&record(
                index as i64 * 1_000_000_000,
                latency_ms * 1_000_000,
                1,
                1,
                1,
            ));
        }
        // These rows would change the ratio percentile if the filter did not
        // reject zero TTFT, zero ISL, absent failed metrics, and non-finite latency.
        accumulator.process_record(&record(5_000_000_000, 50_000_000, 1, 1, 0));
        accumulator.process_record(&record(6_000_000_000, 50_000_000, 1, 0, 1));
        let mut failed = record(7_000_000_000, 50_000_000, 1, 1, 1);
        failed.errored = true;
        accumulator.process_record(&failed);
        let mut non_finite = record(8_000_000_000, 50_000_000, 1, 1, 1);
        non_finite.metric_overrides = vec![(
            MetricTagId::RequestLatency,
            MetricValue::Finite(f64::INFINITY),
        )];
        accumulator.process_record(&non_finite);

        let summary = accumulator.summarize();
        let p75 = summary
            .result_by_name("e2e_normalized_interactivity_p75")
            .expect("p75 interactivity is injected")
            .finite_value()
            .expect("p75 interactivity is finite");
        let p90 = summary
            .result_by_name("e2e_normalized_interactivity_p90")
            .expect("p90 interactivity is injected")
            .finite_value()
            .expect("p90 interactivity is finite");
        assert!((p75 - 2.0).abs() < 1e-12, "p75 was {p75}");
        assert!(
            (p90 - 1.470_588_235_294_117_8).abs() < 1e-12,
            "p90 was {p90}"
        );

        let report = serde_json::to_value(aiperf_core::model::metrics::report::NativeReport::new(
            &summary, None,
        ))
        .unwrap();
        let p75_report = &report["metrics"]["e2e_normalized_interactivity_p75"];
        assert_eq!(p75_report["type"], "scalar");
        assert_eq!(p75_report["unit"], "tokens/sec/user");
        assert_eq!(p75_report["higher_is_better"], true);
        assert_eq!(p75_report["series"][0]["stats"]["value"], 2.0);
    }

    #[test]
    fn phase_context_ignores_conflicting_time_bounds() {
        let mut accumulator = MetricsAccumulator::new();
        accumulator.process_record(&successful_record(100, 200));
        let context = ExportContext {
            start_ns: Some(500),
            end_ns: Some(600),
            phase: Some(Phase::Profiling),
            phase_index: None,
        };
        assert_eq!(
            accumulator
                .export_results(&context)
                .finite_value(MetricTagId::RequestCount),
            Some(1.0)
        );
    }

    #[test]
    fn sparse_timeslice_selection_preserves_complete_dense_exports() {
        for slice_ns in [250_000_000, 1_000_000_000] {
            for streaming in [false, true] {
                for merged in [false, true] {
                    let mut config = MetricsConfig {
                        slice_duration_ns: Some(slice_ns),
                        slos: vec![SloThreshold::native(
                            MetricTagId::RequestLatency,
                            800_000_000.0,
                        )],
                        ..MetricsConfig::default()
                    };
                    if !streaming {
                        config.run_capabilities &= !Capabilities::STREAMING;
                    }
                    let mut accumulator = MetricsAccumulator::with_config(config.clone());
                    let mut shard = MetricsAccumulator::with_config(config);
                    accumulator.prepare_request_slots(32);
                    shard.prepare_request_slots(32);
                    // Slot, ingestion and timestamp order deliberately differ;
                    // prepared holes survive both the direct and merged paths.
                    let mut arrival_counts = BTreeSet::new();
                    for row in [19, 1, 13, 0, 23, 4, 17, 8, 29, 3, 11, 7, 6] {
                        let start = 1_000_000_000 + (row * 7 % 11) as i64 * 250_000_000;
                        let mut record = successful_record(start, start + 900_000_000);
                        record.request_index = Some(row);
                        record.phase = if row % 3 == 0 {
                            Phase::Warmup
                        } else {
                            Phase::Profiling
                        };
                        record.errored = row == 13;
                        record.canceled = row == 17;
                        if row == 23 {
                            record.admit_ns = None;
                        }
                        record.dimensions = ModelEndpoint {
                            endpoint_url: Some(format!("https://endpoint-{}/v1", row % 2)),
                            model: Some(format!("model-{}", row % 3)),
                        };
                        let count = [0, 1, 2, 651][row % 4];
                        arrival_counts.insert(count);
                        let arrivals: Vec<_> = (0..count)
                            .map(|index| start + 20_000_000 + index as i64 * 1_000_000)
                            .collect();
                        record.set_token_arrivals(&arrivals);
                        if merged && row % 2 == 1 {
                            shard.process_record(&record);
                        } else {
                            accumulator.process_record(&record);
                        }
                    }
                    accumulator
                        .apply_worker_group_network_rtt(0, Some(5_000_000.0))
                        .unwrap();
                    if merged {
                        shard
                            .apply_worker_group_network_rtt(1, Some(30_000_000.0))
                            .unwrap();
                        accumulator.merge(&shard).unwrap();
                    }
                    assert_eq!(arrival_counts, BTreeSet::from([0, 1, 2, 651]));
                    if streaming {
                        assert_eq!(
                            accumulator
                                .store
                                .ragged_column(MetricTagId::InterChunkLatency)
                                .and_then(|column| column.values_for_record(6))
                                .map(<[f64]>::len),
                            Some(1),
                            "the successful two-arrival row must retain one gap",
                        );
                    }
                    accumulator.inject_scalar(
                        MetricTagId::BenchmarkDuration,
                        MetricValue::Finite(4_000_000_000.0),
                    );
                    for context in [
                        ExportContext::default(),
                        ExportContext::phase(Phase::Warmup),
                        ExportContext::phase(Phase::Profiling),
                        ExportContext {
                            start_ns: Some(1_250_000_000),
                            end_ns: Some(3_000_000_000),
                            phase: None,
                            phase_index: None,
                        },
                    ] {
                        let sparse = accumulator.export_results(&context);
                        accumulator.dense_timeslice_reference = true;
                        let dense = accumulator.export_results(&context);
                        accumulator.dense_timeslice_reference = false;
                        assert!(!sparse.timeslices().is_empty());
                        assert_eq!(
                            serde_json::to_vec(&sparse).unwrap(),
                            serde_json::to_vec(&dense).unwrap(),
                            "slice={slice_ns}, streaming={streaming}, merged={merged}, context={context:?}"
                        );
                        assert_eq!(
                            serde_json::to_vec(
                                &aiperf_core::model::metrics::report::NativeReport::new(
                                    &sparse, None
                                )
                            )
                            .unwrap(),
                            serde_json::to_vec(
                                &aiperf_core::model::metrics::report::NativeReport::new(
                                    &dense, None
                                )
                            )
                            .unwrap(),
                        );
                    }
                }
            }
        }
    }

    /// Kernel-only controls retain signed zero, infinity and NaN absence;
    /// these synthetic values are not claimed to be live request timings.
    #[test]
    fn sparse_result_map_preserves_nonfinite_and_canonical_sum_order() {
        let mut accumulator = MetricsAccumulator::new();
        accumulator.prepare_request_slots(16);
        let values = [
            0.0,
            -0.0,
            1e300,
            1.0,
            -1e300,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for index in [7, 2, 5, 0, 6, 3, 1, 4] {
            let mut record = successful_record(1_000_000_000, 2_000_000_000);
            record.request_index = Some(index * 2);
            record.set_token_arrivals(&[]);
            accumulator.process_record(&record);
            accumulator
                .store
                .set_metric_f64(index * 2, MetricTagId::RequestLatency, values[index]);
            accumulator.store.set_ragged_values(
                index * 2,
                MetricTagId::InterChunkLatency,
                &[values[index], 1.0],
            );
        }
        for rows in [
            vec![],
            vec![0],
            vec![2],
            vec![0, 2, 4, 6, 8],
            vec![4, 10, 12, 14],
            (0..16).collect(),
        ] {
            let mut mask = vec![false; 16];
            for row in &rows {
                mask[*row] = true;
            }
            let dense = accumulator.compute_result_map(&mask, Some(0), Some(3_000_000_000));
            let sparse = accumulator.compute_result_map_for_rows(
                &mask,
                Some(&rows),
                Some(0),
                Some(3_000_000_000),
                None,
            );
            assert_eq!(
                serde_json::to_vec(&dense).unwrap(),
                serde_json::to_vec(&sparse).unwrap(),
                "rows={rows:?}"
            );
            let column = accumulator
                .store
                .numeric_column(MetricTagId::RequestLatency)
                .unwrap();
            let dense_bits: Vec<_> = column
                .masked_values(&mask)
                .iter()
                .map(|value| value.to_bits())
                .collect();
            let sparse_bits: Vec<_> = rows
                .iter()
                .filter_map(|row| column.get(*row))
                .map(f64::to_bits)
                .collect();
            assert_eq!(dense_bits, sparse_bits);
        }
    }

    #[test]
    fn timeslices_drop_empty_bins_and_clip_last_end() {
        let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
            slice_duration_ns: Some(1_000_000_000),
            ..MetricsConfig::default()
        });
        accumulator.process_record(&successful_record(500_000_000, 1_400_000_000));
        accumulator.process_record(&successful_record(1_500_000_000, 1_700_000_000));
        let summary = accumulator.summarize();
        assert_eq!(summary.timeslices().len(), 2);
        assert_eq!(summary.timeslices()[1].end_ns, 1_700_000_000);
        assert_eq!(summary.timeslices()[1].complete, Some(false));
    }

    #[test]
    fn timeslice_grid_ends_at_the_selected_phase_last_record() {
        const NS_PER_SECOND: i64 = 1_000_000_000;

        let assert_selected_grid =
            |context: ExportContext,
             selected_phase_index: Option<usize>,
             later_phase: Phase,
             later_phase_index: Option<usize>| {
                let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
                    slice_duration_ns: Some(10 * NS_PER_SECOND),
                    ..MetricsConfig::default()
                });
                for second in 0..15 {
                    let mut record =
                        successful_record(second * NS_PER_SECOND, (second + 1) * NS_PER_SECOND);
                    record.phase_index = selected_phase_index;
                    accumulator.process_record(&record);
                }
                for second in 15..40 {
                    let mut record =
                        successful_record(second * NS_PER_SECOND, (second + 1) * NS_PER_SECOND);
                    record.phase = later_phase;
                    record.phase_index = later_phase_index;
                    accumulator.process_record(&record);
                }

                let summary = accumulator.export_results(&context);
                let grid: Vec<_> = summary
                    .timeslices()
                    .iter()
                    .map(|slice| (slice.start_ns, slice.end_ns, slice.complete))
                    .collect();
                assert_eq!(
                    grid,
                    vec![
                        (0, 10 * NS_PER_SECOND, None),
                        (10 * NS_PER_SECOND, 15 * NS_PER_SECOND, Some(false)),
                    ],
                    "later records must not extend the selected grid: {context:?}"
                );
                assert_eq!(
                    summary.timeslices()[1]
                        .metrics
                        .get(MetricTagId::RequestThroughput.as_str())
                        .and_then(MetricResult::finite_value),
                    Some(1.0),
                    "five requests in the five-second final slice: {context:?}"
                );
            };

        assert_selected_grid(
            ExportContext::phase(Phase::Profiling),
            None,
            Phase::Warmup,
            None,
        );
        assert_selected_grid(
            ExportContext::phase_index(Phase::Profiling, 0),
            Some(0),
            Phase::Profiling,
            Some(1),
        );
    }

    #[test]
    fn slo_threshold_caches_catalog_direction() {
        // OutputSequenceLength is LARGER_IS_BETTER; RequestLatency is smaller-is-better.
        assert!(SloThreshold::native(MetricTagId::OutputSequenceLength, 1.0).larger_is_better);
        assert!(!SloThreshold::native(MetricTagId::RequestLatency, 1.0).larger_is_better);
        assert!(
            SloThreshold::from_display(MetricTagId::OutputSequenceLength, 1.0)
                .unwrap()
                .larger_is_better
        );
    }

    #[test]
    fn slo_threshold_passes_via_native_units_both_directions() {
        // Larger-is-better metric: passes when value >= threshold.
        let lib = SloThreshold::native(MetricTagId::OutputSequenceLength, 100.0);
        assert!(lib.passes(100.0));
        assert!(lib.passes(150.0));
        assert!(!lib.passes(99.0));

        // Smaller-is-better metric: passes when value <= threshold.
        let sib = SloThreshold::native(MetricTagId::RequestLatency, 150_000_000.0);
        assert!(sib.passes(150_000_000.0));
        assert!(sib.passes(100_000_000.0));
        assert!(!sib.passes(150_000_001.0));

        // Routed through the shared Definition::passes_threshold.
        assert_eq!(
            sib.passes(120_000_000.0),
            sib.definition
                .passes_threshold(120_000_000.0, sib.native_value)
        );
    }

    #[test]
    fn configured_slo_controls_goodput_direction() {
        let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
            slos: vec![SloThreshold::native(
                MetricTagId::RequestLatency,
                150_000_000.0,
            )],
            ..MetricsConfig::default()
        });
        accumulator.process_record(&successful_record(1_000_000_000, 1_100_000_000));
        accumulator.process_record(&successful_record(1_200_000_000, 1_400_000_000));
        let summary = accumulator.summarize();
        assert_eq!(
            summary.finite_value(MetricTagId::GoodRequestCount),
            Some(1.0)
        );
        assert_eq!(
            summary.finite_value(MetricTagId::GoodRequestFraction),
            Some(0.5)
        );
    }

    #[test]
    fn non_output_endpoint_omits_completion_usage_family() {
        let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
            run_capabilities: MetricsConfig::default().run_capabilities
                & !Capabilities::OUTPUT_TOKENS,
            ..MetricsConfig::default()
        });
        let mut record = successful_record(1_000_000_000, 1_100_000_000);
        record.first_token_ns = None;
        record.second_token_ns = None;
        record.first_output_token_ns = None;
        record.set_token_arrivals(&[]);
        record.tokens.output = None;
        record.tokens.reasoning = None;
        // Non-generative content keeps this a successful response whose usage
        // is ingested, rather than an empty record excluded from record metrics.
        record.last_content_ns = Some(1_100_000_000);
        accumulator.process_record(&record);
        let summary = accumulator.summarize();

        assert!(
            summary
                .finite_value(MetricTagId::UsagePromptTokens)
                .is_some(),
            "the response still exercises the usage ingestion path"
        );
        for tag in [
            MetricTagId::OutputSequenceLength,
            MetricTagId::UsageCompletionTokens,
            MetricTagId::TotalUsageCompletionTokens,
            MetricTagId::UsageCompletionTokensDiffPct,
            MetricTagId::UsageDiscrepancyCount,
        ] {
            assert!(
                summary.result(tag).is_none(),
                "a non-output endpoint omits {tag:?}"
            );
        }
        assert!(
            !summary
                .diagnostics
                .iter()
                .any(|entry| { entry.metric == MetricTagId::TotalUsageCompletionTokens.as_str() }),
            "an inapplicable total produces no dependency diagnostic: {:?}",
            summary.diagnostics
        );
    }

    #[test]
    fn completion_usage_metrics_require_output_token_capability() {
        for tag in [
            MetricTagId::UsageCompletionTokens,
            MetricTagId::TotalUsageCompletionTokens,
            MetricTagId::UsageDiscrepancyCount,
        ] {
            assert!(
                spec_for(tag).applies.contains(Capabilities::OUTPUT_TOKENS),
                "{tag:?} must be gated by endpoint capability, not response data"
            );
        }
    }

    #[test]
    fn prompt_usage_survives_without_tokenizes_input_capability() {
        // Audio transcription has no tokenized input, yet the pinned oracle
        // export tables (endpoint mask 27) still carry the server-reported
        // prompt usage and its total: server usage is authoritative on its own.
        let mut run_capabilities = MetricsConfig::default().run_capabilities;
        run_capabilities.remove(Capabilities::TOKENIZES_INPUT);
        assert!(run_capabilities.contains(Capabilities::AUDIO_INPUT));
        let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
            run_capabilities,
            ..MetricsConfig::default()
        });
        let mut record = successful_record(1_000_000_000, 1_100_000_000);
        record.usage.prompt_tokens = Some(100);
        accumulator.process_record(&record);
        let summary = accumulator.summarize();

        for tag in [
            MetricTagId::UsagePromptTokens,
            MetricTagId::TotalUsagePromptTokens,
        ] {
            assert!(
                summary.result(tag).is_some(),
                "{tag:?} must stay visible without input tokenization"
            );
        }
    }

    #[test]
    fn audio_usage_requires_audio_input_capability() {
        let mut run_capabilities = MetricsConfig::default().run_capabilities;
        run_capabilities.remove(Capabilities::AUDIO_INPUT);
        let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
            run_capabilities,
            ..MetricsConfig::default()
        });
        let mut record = successful_record(1_000_000_000, 1_100_000_000);
        record.usage.prompt_audio_tokens = Some(2);
        record.usage.completion_audio_tokens = Some(3);
        record.usage.prompt_audio_seconds = Some(1.25);
        accumulator.process_record(&record);
        let summary = accumulator.summarize();

        for tag in [
            MetricTagId::UsagePromptAudioTokens,
            MetricTagId::TotalUsagePromptAudioTokens,
            MetricTagId::UsageCompletionAudioTokens,
            MetricTagId::TotalUsageCompletionAudioTokens,
            MetricTagId::UsagePromptAudioSeconds,
            MetricTagId::TotalUsagePromptAudioSeconds,
        ] {
            assert!(
                summary.result(tag).is_none(),
                "{tag:?} requires audio-input capability: {:?}",
                summary.result(tag)
            );
        }
    }

    #[test]
    fn zero_latency_records_at_the_origin_stay_successful() {
        // A virtual-clock `dry_run` with `ttft_ms` and `itl_ms` of 0 completes
        // at its start, and a request issued at the run origin answers at 0.
        let mut record = RecordIngest::minimal(0, 0, Phase::Profiling);
        record.set_token_arrivals(&[0]);
        record.last_content_ns = Some(0);
        record.tokens.output = Some(1);
        assert!(record.has_valid_timestamps());
        let mut accumulator = MetricsAccumulator::new();
        accumulator.process_record(&record);
        let summary = accumulator.summarize();
        assert_eq!(summary.finite_value(MetricTagId::RequestCount), Some(1.0));
        assert!(accumulator.error_summary().is_empty());
    }

    #[test]
    fn invalid_record_timestamps_fail_closed_as_invalid_inference_results() {
        let mut reversed = RecordIngest::minimal(10, 5, Phase::Profiling);
        reversed.last_content_ns = Some(7);
        let mut negative_response = RecordIngest::minimal(0, 10, Phase::Profiling);
        negative_response.last_content_ns = Some(-1);

        for record in [reversed, negative_response] {
            let mut accumulator = MetricsAccumulator::new();
            accumulator.process_record(&record);
            let summary = accumulator.summarize();
            assert_eq!(
                summary.finite_value(MetricTagId::RequestCount),
                None,
                "invalid timestamps must not count as a successful request: {record:?}"
            );
            assert_eq!(
                summary.finite_value(MetricTagId::ErrorRequestCount),
                Some(1.0),
                "invalid timestamps must count as an invalid record: {record:?}"
            );
            let (key, entry) = accumulator
                .error_summary()
                .first()
                .expect("invalid timestamps must produce a grouped invalid-result error");
            assert_eq!(key.1, "InvalidInferenceResultError");
            assert_eq!(entry.count, 1);
        }
    }

    #[test]
    fn cancellation_groups_as_cancellation_not_invalid_timestamps() {
        // End stamped before start: outside the timestamp domain, yet the
        // cancellation decides the error type.
        let mut record = RecordIngest::minimal(10, 5, Phase::Profiling);
        record.canceled = true;
        assert!(record.invalid_timestamp_error().is_some());
        let classified = classify_ingest_error(&record).expect("cancellation is an error");
        assert_eq!(classified.key.0, Some(499));
        assert_eq!(classified.key.1, "RequestCancellationError");
    }

    #[test]
    fn usage_diff_metrics_follow_request_count_authority_not_run_default() {
        // Only server-count records lack an independent client measurement.
        for (run_server_counts, request_server_counts) in
            [(true, false), (false, true), (true, true), (false, false)]
        {
            let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
                use_server_token_count: run_server_counts,
                run_capabilities: Capabilities::STREAMING
                    | Capabilities::OUTPUT_TOKENS
                    | Capabilities::REASONING
                    | Capabilities::TOKENIZES_INPUT
                    | Capabilities::AUDIO_INPUT
                    | Capabilities::IMAGE_INPUT,
                ..MetricsConfig::default()
            });
            let mut record = successful_record(1_000_000_000, 1_100_000_000);
            // Equal client/server values still produce measured zero diagnostics
            // in client mode, but no diagnostic at all in server mode.
            record.tokens = TokenCounts {
                input: Some(100),
                client_input: Some(100),
                output: Some(9),
                reasoning: Some(1),
                requested_output: Some(10),
                first_content_chunk_tokens: None,
                output_token_ids_count: None,
                server_error_input: None,
                uses_server_counts: request_server_counts,
                first_content_chunk_explicit_empty: false,
            };
            record.usage = UsageMetrics {
                prompt_tokens: Some(100),
                completion_tokens: Some(10),
                reasoning_tokens: Some(1),
                ..UsageMetrics::default()
            };
            accumulator.process_record(&record);
            let summary = accumulator.summarize();

            let expected = (!request_server_counts).then_some(0.0);
            if !request_server_counts {
                let order =
                    aiperf_core::model::metrics::export_order::MetricExportOrder::summary_for(
                        summary.reference_metric_filters(),
                    );
                assert!(matches!(
                    order.rank("usage_prompt_tokens_diff_pct"),
                    aiperf_core::model::metrics::export_order::ExportRank::Reference(index) if index < usize::MAX
                ));
            }
            assert_eq!(
                summary.finite_value(MetricTagId::UsagePromptTokensDiffPct),
                expected
            );
            assert_eq!(
                summary.finite_value(MetricTagId::UsageCompletionTokensDiffPct),
                expected
            );
            assert_eq!(
                summary.finite_value(MetricTagId::UsageReasoningTokensDiffPct),
                expected
            );
            assert_eq!(
                summary.finite_value(MetricTagId::UsageDiscrepancyCount),
                expected
            );
        }
    }

    #[test]
    fn summary_replacement_preserves_exact_and_sketch_metrics_and_population() {
        for storage_mode in [
            MetricsStorageMode::Exact,
            MetricsStorageMode::Sketch { compression: 100.0 },
        ] {
            let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
                storage_mode,
                ..Default::default()
            });
            let mut evidence = Vec::new();
            for (index, message, cause) in [
                (0, "shared", "worker-zero"),
                (1, "other", "other"),
                (2, "shared", "observed-first"),
            ] {
                let mut record = RecordIngest::minimal(index, index + 10, Phase::Profiling);
                let mut error = aiperf_core::model::exchange::measure::ErrorDetails::other(message);
                error.cause = Some(cause.into());
                error.cause_chain = Some(vec![cause.into()]);
                record.error_details = Some(error);
                // Deliberately detail-only: no errored/canceled flags.
                evidence.push(MetricsAccumulator::classify_error_summary_record(&record).unwrap());
                accumulator.process_record(&record);
            }
            let before = accumulator.summarize();
            let count = accumulator.ingested_count();
            let original = accumulator.error_summary().clone();
            assert_eq!(
                accumulator.replace_error_summary(evidence[..2].iter().cloned()),
                Err(MetricsMergeError::ErrorSummaryPopulationMismatch)
            );
            assert_eq!(accumulator.error_summary(), &original);
            evidence.reverse();
            accumulator.replace_error_summary(evidence).unwrap();
            assert_eq!(accumulator.summarize(), before);
            assert_eq!(accumulator.ingested_count(), count);
            let first = accumulator.error_summary().first().unwrap();
            assert_eq!(first.0.2, "shared");
            assert_eq!(first.1.count, 2);
            assert_eq!(first.1.cause.as_deref(), Some("observed-first"));
            assert_eq!(first.1.cause_chain, Some(vec!["observed-first".into()]));
        }
    }

    #[test]
    fn summary_projection_matches_fold_population_and_redaction() {
        let mut base = RecordIngest::minimal(1, 10, Phase::Profiling);
        base.error_details = Some(aiperf_core::model::exchange::measure::ErrorDetails::other(
            "https://user:secret@host.test/path?token=private",
        ));
        for variant in 0..8 {
            let mut record = base.clone();
            match variant {
                1 => record.is_prewarm = true,
                2 => record.context_overflow_skip = true,
                3 => record.phase = Phase::Warmup,
                4 => {
                    record.error_details = None;
                    record.canceled = true;
                }
                5 => {
                    record.error_details = None;
                    record.errored = true;
                }
                6 => {
                    // A planned abort whose cancellation fired, in the shape
                    // the HTTP boundary actually produces: `Failed` with a 499,
                    // so `errored` is true and `canceled` is false, and the
                    // transport-observed instant is what proves it fired.
                    record.error_details = None;
                    record.errored = true;
                    record.cancellation_observed_ns = Some(50);
                    record.agent = Some(Box::new(AgentRecordFields {
                        compaction_expected_effect: Some("no_mutation_aborted".into()),
                        ..Default::default()
                    }));
                }
                7 => {
                    // An abort-bearing attempt that failed for some OTHER
                    // reason -- here a plain error with no cancellation
                    // observed. The planned-abort fact must not excuse it: this
                    // is a real failure and stays in the summary.
                    record.error_details = None;
                    record.errored = true;
                    record.agent = Some(Box::new(AgentRecordFields {
                        compaction_expected_effect: Some("no_mutation_aborted".into()),
                        ..Default::default()
                    }));
                }
                _ => {}
            }
            let projection = MetricsAccumulator::classify_error_summary_record(&record);
            let mut accumulator = MetricsAccumulator::new();
            accumulator.process_record(&record);
            assert_eq!(projection.is_some(), matches!(variant, 0 | 4 | 5 | 7));
            assert_eq!(
                accumulator.error_summary().len(),
                usize::from(projection.is_some())
            );
            if let Some((key, entry)) = projection {
                assert_eq!(accumulator.error_summary()[&key], entry);
                assert!(!key.2.contains("secret"));
                assert!(!key.2.contains("private"));
            }
        }
    }

    #[test]
    fn a_planned_abort_is_out_of_the_error_summary_and_counted_by_the_tally() {
        // The shape the HTTP boundary actually produces for a fired abort: a
        // post-send client cancellation settles as `Failed` (a 499), so
        // `errored` is true and `canceled` is false.
        let mut record = RecordIngest::minimal(1, 10, Phase::Profiling);
        record.errored = true;
        record.cancellation_observed_ns = Some(50);
        record.agent = Some(Box::new(AgentRecordFields {
            compaction_expected_effect: Some("no_mutation_aborted".into()),
            ..Default::default()
        }));
        assert!(MetricsAccumulator::classify_error_summary_record(&record).is_none());
        let mut accumulator = MetricsAccumulator::new();
        accumulator.process_record(&record);
        assert!(accumulator.error_summary().is_empty());

        // A task or phase abort settles as `Canceled` instead. Also excused.
        let mut canceled = record.clone();
        canceled.errored = false;
        canceled.canceled = true;
        canceled.cancellation_observed_ns = None;
        assert!(MetricsAccumulator::classify_error_summary_record(&canceled).is_none());

        // The same terminal state without the planned-abort fact is a real
        // cancellation and stays in the summary.
        let mut unplanned = record.clone();
        unplanned.agent = None;
        assert!(MetricsAccumulator::classify_error_summary_record(&unplanned).is_some());

        // An abort-bearing attempt that failed for some OTHER reason -- no
        // cancellation was ever observed -- is a real failure and must stay
        // classified. Excusing it on authored intent alone would drop a 500, a
        // reset or a timeout from the summary silently.
        let mut other_failure = record.clone();
        other_failure.cancellation_observed_ns = None;
        assert!(MetricsAccumulator::classify_error_summary_record(&other_failure).is_some());

        // "Counted separately": the tally still sees the abort, and still
        // reports it as aborted rather than failed.
        let mut tally = PlanFidelityTally::default();
        tally.observe(&record);
        assert_eq!(
            tally,
            PlanFidelityTally {
                planned_requests: 1,
                sessions_started: 1,
                ..Default::default()
            }
        );
    }

    /// The numeric error count honours the same exclusion as the summary.
    ///
    /// The summary exclusion alone left `ErrorRequestCount` counting a fired
    /// abort, so a run could report no grouped errors and pass the fidelity
    /// gate while still reporting its expected aborts as request errors. The
    /// excluded row carries no `UNSUCCESSFUL` capability, which is what keeps
    /// it out of the count and out of everything derived from it.
    #[test]
    fn a_planned_abort_is_out_of_the_numeric_error_count() {
        let fired = |record: &mut RecordIngest| {
            record.errored = true;
            record.cancellation_observed_ns = Some(50);
            record.agent = Some(Box::new(AgentRecordFields {
                compaction_expected_effect: Some("no_mutation_aborted".into()),
                ..Default::default()
            }));
        };

        let mut abort = RecordIngest::minimal(1, 10, Phase::Profiling);
        fired(&mut abort);
        // A task or phase abort settles as `Canceled`; also excused.
        let mut canceled = abort.clone();
        canceled.errored = false;
        canceled.canceled = true;
        canceled.cancellation_observed_ns = None;
        // The same terminal state without the planned-abort fact is a real
        // cancellation, and an abort-bearing attempt that failed for some other
        // reason (no cancellation ever observed) is a real failure. Both stay
        // counted, or the exclusion would swallow a 500, a reset or a timeout.
        let mut unplanned = abort.clone();
        unplanned.agent = None;
        let mut other_failure = abort.clone();
        other_failure.cancellation_observed_ns = None;

        let mut store = ColumnStore::new();
        let rows: Vec<usize> = [&abort, &canceled, &unplanned, &other_failure]
            .into_iter()
            .map(|record| store.push_record(record))
            .collect();

        for (label, row) in ["fired", "canceled", "unplanned", "other failure"]
            .into_iter()
            .zip(rows)
        {
            let expected = if label == "fired" || label == "canceled" {
                None
            } else {
                Some(1.0)
            };
            assert_eq!(
                store.metric_f64(row, MetricTagId::ErrorRequestCount),
                expected,
                "{label}: ErrorRequestCount"
            );
            // The row is outside latency and throughput either way: an excused
            // abort is errored, so it never carries a request count.
            assert_eq!(
                store.metric_f64(row, MetricTagId::RequestCount),
                None,
                "{label}: RequestCount"
            );
        }
    }

    #[test]
    fn merged_error_summary_counts_commute_but_causal_representatives_do_not() {
        let key = (
            None,
            "FixtureError".to_owned(),
            "fixture failure".to_owned(),
        );
        let group = |count, cause: &str| {
            IndexMap::from([(
                key.clone(),
                ErrorSummaryEntry {
                    count,
                    cause: Some(cause.to_owned()),
                    cause_chain: Some(vec![cause.to_owned()]),
                },
            )])
        };
        let first = group(2, "first cause");
        let second = group(3, "second cause");
        let mut forward = MetricsAccumulator::new();
        forward.merge_error_summary(&first);
        forward.merge_error_summary(&second);
        let mut reverse = MetricsAccumulator::new();
        reverse.merge_error_summary(&second);
        reverse.merge_error_summary(&first);
        let forward = &forward.error_summary()[&key];
        let reverse = &reverse.error_summary()[&key];
        assert_eq!((forward.count, reverse.count), (5, 5));
        assert_eq!(forward.cause.as_deref(), Some("first cause"));
        assert_eq!(reverse.cause.as_deref(), Some("second cause"));
        assert_eq!(forward.cause_chain, first[&key].cause_chain);
        assert_eq!(reverse.cause_chain, second[&key].cause_chain);
    }

    #[test]
    fn merged_error_summary_keeps_stage_neutral_fallback_and_producer_details() {
        let mut worker = MetricsAccumulator::new();
        let mut record = RecordIngest::minimal(2, 12, Phase::Profiling);
        record.errored = true;
        worker.process_record(&record);
        let message = "response content parsing produced no supported response content";
        record.error_details = Some(aiperf_core::model::exchange::measure::ErrorDetails::other(
            message,
        ));
        worker.process_record(&record);
        let mut merged = MetricsAccumulator::new();
        merged.merge_error_summary(worker.error_summary());
        assert_eq!(
            merged
                .error_summary()
                .get(&(
                    None,
                    "NativeRequestError".to_owned(),
                    aiperf_core::model::metrics::outcome::GENERIC_REQUEST_FAILURE_MESSAGE
                        .to_owned(),
                ))
                .map(|entry| entry.count),
            Some(1)
        );
        assert_eq!(
            merged
                .error_summary()
                .get(&(None, "TransportError".to_owned(), message.to_owned(),))
                .map(|entry| entry.count),
            Some(1)
        );
        assert_eq!(merged.error_summary().len(), 2);
    }

    #[test]
    fn error_summary_redacts_unsanitized_alternate_producer_details() {
        let mut accumulator = MetricsAccumulator::new();
        let error = aiperf_core::model::exchange::measure::ErrorDetails::http(
            503,
            concat!(
                "failed //private-user:private-credential'tail@host.test/http://other.test?next=https://other.test&opaque='private-query with quoted-query-tail' ",
                "https://split-user:private-prefix\nsplit-secret@host.test/v1 ",
                "?opaque='private-query\nmultiline-query-tail' ",
                "password=\"prefix\\\" escaped-secret-tail\" ",
                "Cookie: first=cookie-secret-a; second=cookie-secret-b\n",
                "Host: host.test",
            ),
        );
        let expected = error.clone().into_redacted();
        let mut record = RecordIngest::minimal(1_000_000, 2_000_000, Phase::Profiling);
        record.errored = true;
        record.error_details = Some(error);
        accumulator.process_record(&record);
        let grouped = accumulator
            .error_summary()
            .get(&(
                expected.code,
                expected.report_type().to_owned(),
                expected.message,
            ))
            .expect("classified terminal error is grouped");
        assert_eq!(grouped.count, 1);
        let groups: Vec<_> = accumulator.error_summary().keys().collect();
        let serialized = serde_json::to_string(&groups).unwrap();
        assert!(!serialized.contains("private-user"));
        assert!(!serialized.contains("private-credential"));
        assert!(!serialized.contains("private-query"));
        assert!(!serialized.contains("quoted-query-tail"));
        assert!(!serialized.contains("'tail"));
        for secret in [
            "split-user",
            "private-prefix",
            "split-secret",
            "multiline-query-tail",
            "escaped-secret-tail",
            "cookie-secret-a",
            "cookie-secret-b",
        ] {
            assert!(
                !serialized.contains(secret),
                "leaked {secret}: {serialized}"
            );
        }
    }

    #[test]
    fn all_error_run_still_reports_completed_count_error_rate_and_goodput() {
        // Matches Python's diagnostic-surface behavior: missing counters
        // default to 0 rather than propagating absence, so a 100%-error run
        // still reports a real error rate and completed count instead of
        // going silent.
        let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
            slos: vec![SloThreshold::native(
                MetricTagId::RequestLatency,
                200_000_000.0,
            )],
            ..MetricsConfig::default()
        });
        let mut failed = RecordIngest::minimal(1_000_000_000, 1_100_000_000, Phase::Profiling);
        failed.errored = true;
        accumulator.process_record(&failed);
        let summary = accumulator.summarize();
        assert!(summary.result(MetricTagId::RequestCount).is_none());
        assert_eq!(
            summary.finite_value(MetricTagId::CompletedRequestCount),
            Some(1.0)
        );
        assert_eq!(
            summary.finite_value(MetricTagId::RequestErrorRate),
            Some(100.0)
        );
        assert_eq!(
            summary.finite_value(MetricTagId::GoodRequestFraction),
            Some(0.0)
        );
    }

    #[test]
    fn no_slo_family_is_absent_in_exact_sketch_and_injection_paths() {
        for storage_mode in [
            MetricsStorageMode::Exact,
            MetricsStorageMode::Sketch { compression: 100.0 },
        ] {
            let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
                storage_mode,
                ..MetricsConfig::default()
            });
            accumulator.process_record(&successful_record(1_000_000_000, 1_100_000_000));
            for tag in [
                MetricTagId::GoodRequestCount,
                MetricTagId::GoodRequestFraction,
                MetricTagId::Goodput,
            ] {
                accumulator.inject_scalar(tag, MetricValue::from_f64(0.0, false));
                assert!(accumulator.summarize().result(tag).is_none());
            }
        }
    }

    #[test]
    fn audio_duration_preserves_oracle_positive_only_domain() {
        // Unlike NumImages, the pinned oracle explicitly treats zero/negative
        // durations as NoMetricValue.
        for (duration, expected) in [
            (None, None),
            (Some(0.0), None),
            (Some(-1.0), None),
            (Some(2.5), Some(2.5)),
        ] {
            let mut accumulator = MetricsAccumulator::new();
            let mut record = successful_record(0, 100_000_000);
            record.audio_duration_s = duration;
            accumulator.process_record(&record);
            assert_eq!(
                accumulator
                    .summarize()
                    .finite_value(MetricTagId::AudioDuration),
                expected
            );
        }
    }

    #[test]
    fn timeslice_sweeps_admit_overlapping_sources_not_only_started_requests() {
        let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
            slice_duration_ns: Some(1_000_000_000),
            ..MetricsConfig::default()
        });
        let mut active = RecordIngest::minimal(0, 1_800_000_000, Phase::Profiling);
        active.first_token_ns = Some(300_000_000);
        active.first_output_token_ns = active.first_token_ns;
        active.last_content_ns = Some(1_800_000_000);
        active.tokens.input = Some(100);
        active.tokens.output = Some(200);
        active.num_images = Some(0);
        active.phase_index = Some(0);
        active.dimensions.model = Some("active".to_owned());
        let mut failed = RecordIngest::minimal(1_100_000_000, 1_800_000_000, Phase::Profiling);
        failed.errored = true;
        failed.phase_index = Some(1);
        failed.dimensions.model = Some("failed".to_owned());
        accumulator.process_record(&active);
        accumulator.process_record(&failed);
        let summary = accumulator.summarize();
        let late = summary
            .timeslices()
            .iter()
            .find(|slice| slice.start_ns == 1_000_000_000)
            .unwrap();
        assert_eq!(late.end_ns, 1_800_000_000);
        assert!(
            !late
                .metrics
                .contains_key(MetricTagId::InputSequenceLength.as_str())
        );
        assert!(
            !late
                .metrics
                .contains_key(MetricTagId::OutputSequenceLength.as_str())
        );
        for tag in [
            MetricTagId::EffectiveDecodeThroughput,
            MetricTagId::EffectiveTotalThroughput,
            MetricTagId::TokensInFlight,
            MetricTagId::EffectiveDecodeConcurrency,
        ] {
            assert!(
                late.metrics
                    .get(tag.as_str())
                    .and_then(MetricResult::finite_value)
                    .unwrap()
                    > 0.0,
                "{tag:?}"
            );
        }
        assert_eq!(
            late.metrics
                .get(MetricTagId::EffectiveImageSamplesPerSecond.as_str())
                .and_then(MetricResult::finite_value),
            Some(0.0)
        );
        // Phase and dimension masks remain authoritative: the failed request
        // does not borrow the active request's input, output, or observed zero.
        let failed_summary =
            accumulator.export_results(&ExportContext::phase_index(Phase::Profiling, 1));
        for tag in [
            MetricTagId::EffectiveDecodeThroughput,
            MetricTagId::EffectiveTotalThroughput,
            MetricTagId::TokensInFlight,
            MetricTagId::EffectiveDecodeConcurrency,
            MetricTagId::EffectiveImageSamplesPerSecond,
        ] {
            assert!(failed_summary.result(tag).is_none(), "{tag:?}");
            for slice in failed_summary.timeslices() {
                assert!(!slice.metrics.contains_key(tag.as_str()), "{tag:?}");
            }
            let failed_series = summary
                .inference_series()
                .iter()
                .find(|series| series.dimensions().model.as_deref() == Some("failed"))
                .unwrap();
            assert!(
                failed_series.result_by_name(tag.as_str()).is_none(),
                "{tag:?}"
            );
        }
        // A window beyond the real source lifetime must not inherit its rows.
        let mut late_only = failed.clone();
        late_only.start_ns = 2_100_000_000;
        late_only.end_ns = 2_800_000_000;
        accumulator.process_record(&late_only);
        let extended = accumulator.summarize();
        let empty = extended
            .timeslices()
            .iter()
            .find(|slice| slice.start_ns == 2_000_000_000)
            .unwrap();
        assert!(
            !empty
                .metrics
                .contains_key(MetricTagId::EffectiveDecodeThroughput.as_str())
        );
        assert!(
            !empty
                .metrics
                .contains_key(MetricTagId::EffectiveImageSamplesPerSecond.as_str())
        );
    }

    #[test]
    fn timeslice_token_sources_stop_at_retained_response_not_transport_tail() {
        for response_end in [700_000_000, 1_800_000_000] {
            let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
                slice_duration_ns: Some(1_000_000_000),
                ..MetricsConfig::default()
            });
            let mut active = RecordIngest::minimal(0, 2_800_000_000, Phase::Profiling);
            active.first_token_ns = Some(300_000_000);
            active.first_output_token_ns = active.first_token_ns;
            active.last_content_ns = Some(600_000_000);
            active.http.last_response_ns = Some(response_end);
            active.tokens.input = Some(100);
            active.tokens.output = Some(200);
            let mut failed = RecordIngest::minimal(1_100_000_000, 1_800_000_000, Phase::Profiling);
            failed.errored = true;
            accumulator.process_record(&active);
            accumulator.process_record(&failed);
            let summary = accumulator.summarize();
            let late = summary
                .timeslices()
                .iter()
                .find(|slice| slice.start_ns == 1_000_000_000)
                .unwrap();
            for tag in [
                MetricTagId::EffectiveDecodeThroughput,
                MetricTagId::EffectiveTotalThroughput,
                MetricTagId::TokensInFlight,
                MetricTagId::EffectiveDecodeConcurrency,
            ] {
                let value = late
                    .metrics
                    .get(tag.as_str())
                    .and_then(MetricResult::finite_value);
                if response_end < late.start_ns {
                    assert!(value.is_none(), "{tag:?}: {value:?}");
                } else {
                    assert!(value.is_some_and(|value| value > 0.0), "{tag:?}: {value:?}");
                }
            }
            assert_eq!(active.end_ns, 2_800_000_000);
        }
    }

    #[test]
    fn phase_image_rate_uses_benchmark_duration_not_lifecycle_bounds() {
        for storage_mode in [
            MetricsStorageMode::Exact,
            MetricsStorageMode::Sketch { compression: 100.0 },
        ] {
            let mut caps = MetricsConfig::default().run_capabilities;
            caps.set(Capabilities::IMAGE_INPUT, true);
            let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
                storage_mode,
                run_capabilities: caps,
                ..MetricsConfig::default()
            });
            let mut record = successful_record(1_000_000_000, 2_000_000_000);
            record.num_images = Some(2);
            accumulator.process_record(&record);
            let mut context = ExportContext::phase(Phase::Profiling);
            context.start_ns = Some(0);
            context.end_ns = Some(4_000_000_000);
            let summary = accumulator.export_results(&context);
            assert_eq!(
                summary.finite_value(MetricTagId::BenchmarkDuration),
                Some(1.0)
            );
            assert_eq!(
                summary.finite_value(MetricTagId::ImageSamplesPerSecond),
                Some(2.0)
            );
            if storage_mode == MetricsStorageMode::Exact {
                context.phase = None;
                assert_eq!(
                    accumulator
                        .export_results(&context)
                        .finite_value(MetricTagId::ImageSamplesPerSecond),
                    Some(0.5)
                );
            }
        }
    }

    #[test]
    fn image_sweeps_require_applicability_and_a_value_not_positive_magnitude() {
        for (applicable, images) in [
            (true, None),
            (false, Some(2)),
            (true, Some(0)),
            (true, Some(2)),
        ] {
            let mut caps = MetricsConfig::default().run_capabilities;
            caps.set(Capabilities::IMAGE_INPUT, applicable);
            let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
                run_capabilities: caps,
                ..MetricsConfig::default()
            });
            let mut record = successful_record(1_000_000_000, 1_100_000_000);
            record.num_images = images;
            accumulator.process_record(&record);
            let summary = accumulator.summarize();
            for tag in [
                MetricTagId::EffectiveImageSamplesPerSecond,
                MetricTagId::ActiveImageSamplesPerSecond,
                MetricTagId::EffectiveImageSamplesPerSecondPerUser,
            ] {
                assert_eq!(
                    summary.result(tag).is_some(),
                    applicable && images.is_some(),
                    "{tag:?} {images:?}"
                );
            }
            if images == Some(0) && applicable {
                assert_eq!(
                    summary.finite_value(MetricTagId::EffectiveImageSamplesPerSecond),
                    Some(0.0)
                );
            }
        }
    }

    // Sketch stores preserve phase aggregate presence but intentionally do not
    // retain per-row timelines for sweep curves or bounded-window selection.
    #[test]
    fn image_value_presence_is_scoped_to_phase_window_and_merged_records() {
        for storage_mode in [
            MetricsStorageMode::Exact,
            MetricsStorageMode::Sketch { compression: 100.0 },
        ] {
            let config = MetricsConfig {
                storage_mode,
                ..MetricsConfig::default()
            };
            let mut left = MetricsAccumulator::with_config(config.clone());
            let mut right = MetricsAccumulator::with_config(config);
            let mut zero = successful_record(1_000_000_000, 1_100_000_000);
            zero.phase_index = Some(0);
            zero.num_images = Some(0);
            let mut absent = successful_record(2_000_000_000, 2_100_000_000);
            absent.phase_index = Some(1);
            left.process_record(&zero);
            right.process_record(&absent);
            left.merge(&right).unwrap();
            for (context, observed) in [
                (ExportContext::all(), true),
                (ExportContext::phase(Phase::Profiling), true),
                (ExportContext::phase_index(Phase::Profiling, 0), true),
                (ExportContext::phase_index(Phase::Profiling, 1), false),
            ] {
                let summary = left.export_results(&context);
                assert_eq!(summary.result(MetricTagId::NumImages).is_some(), observed);
                if matches!(storage_mode, MetricsStorageMode::Exact) {
                    assert_eq!(
                        summary.finite_value(MetricTagId::EffectiveImageSamplesPerSecond),
                        observed.then_some(0.0)
                    );
                }
            }
            if matches!(storage_mode, MetricsStorageMode::Exact) {
                for (start, end, observed) in [
                    (1_000_000_000, 1_500_000_000, true),
                    (2_000_000_000, 2_500_000_000, false),
                ] {
                    let summary = left.export_results(&ExportContext::time_range(start, end));
                    assert_eq!(
                        summary.finite_value(MetricTagId::EffectiveImageSamplesPerSecond),
                        observed.then_some(0.0)
                    );
                }
            }
        }
    }

    #[test]
    fn network_adjustment_clamps_at_zero_and_preserves_raw_metric() {
        let mut accumulator = MetricsAccumulator::new();
        accumulator.process_record(&successful_record(1_000_000_000, 1_100_000_000));
        accumulator
            .apply_worker_group_network_rtt(0, Some(120_000_000.0))
            .unwrap();
        let summary = accumulator.summarize();
        assert_eq!(
            summary
                .result(MetricTagId::NetworkAdjustedRequestLatency)
                .unwrap()
                .distribution()
                .unwrap()
                .avg,
            MetricValue::Finite(0.0)
        );
        assert_eq!(
            summary
                .result(MetricTagId::RequestLatency)
                .unwrap()
                .distribution()
                .unwrap()
                .avg,
            MetricValue::Finite(100.0)
        );
        // Request latency, TTFT and TTFO all clamp, but it is one record.
        assert_eq!(
            summary.finite_value(MetricTagId::NetworkAdjustedClampedRecords),
            Some(1.0)
        );
    }

    /// Builds one worker group's accumulator: `count` identical records of
    /// `latency_ns` (TTFT/TTFO 20 ms) with the group's RTT applied.
    fn rtt_group(
        worker_group_id: u32,
        rtt_ns: f64,
        count: i64,
        latency_ns: i64,
    ) -> MetricsAccumulator {
        let mut accumulator = MetricsAccumulator::new();
        for index in 0..count {
            let start_ns = 1_000_000_000 + index * 1_000_000_000;
            accumulator.process_record(&successful_record(start_ns, start_ns + latency_ns));
        }
        accumulator
            .apply_worker_group_network_rtt(worker_group_id, Some(rtt_ns))
            .unwrap();
        accumulator
    }

    fn distribution_of(summary: &AccumulatorSummary, tag: MetricTagId) -> DistributionStats {
        summary
            .result(tag)
            .unwrap_or_else(|| panic!("{tag:?} missing"))
            .distribution()
            .unwrap_or_else(|| panic!("{tag:?} is not a distribution"))
            .clone()
    }

    fn assert_value_close(actual: MetricValue, expected: f64) {
        let actual = actual.as_f64().expect("finite value");
        assert!(
            (actual - expected).abs() < 1e-9,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn each_worker_groups_records_are_adjusted_by_their_own_rtt() {
        // 0.1 ms and 40 ms groups, equal raw 100 ms request latencies.
        let mut merged = rtt_group(0, 100_000.0, 2, 100_000_000);
        merged
            .merge(&rtt_group(1, 40_000_000.0, 2, 100_000_000))
            .expect("different groups with different RTTs merge");
        let summary = merged.summarize();

        let adjusted = distribution_of(&summary, MetricTagId::NetworkAdjustedRequestLatency);
        assert_eq!(adjusted.count, 4);
        assert_value_close(adjusted.min, 60.0);
        assert_value_close(adjusted.max, 99.9);
        let spread = adjusted.max.as_f64().unwrap() - adjusted.min.as_f64().unwrap();
        assert!((spread - 39.9).abs() < 1e-9, "spread={spread}");

        let rtt = distribution_of(&summary, MetricTagId::NetworkRtt);
        // The summary band is the run-level mean, not a per-group spread
        // count 1, every statistic at the pooled mean.
        assert_eq!(rtt.count, 1);
        assert_value_close(rtt.min, 20.05);
        assert_value_close(rtt.max, 20.05);
        assert_eq!(rtt.std, Some(0.0));

        // The 40 ms group's 20 ms TTFT/TTFO clamp; each record counts once.
        assert_eq!(
            summary.finite_value(MetricTagId::NetworkAdjustedClampedRecords),
            Some(2.0)
        );
        assert_eq!(
            merged.network_rtt_by_worker_group(),
            &BTreeMap::from([(0, 100_000.0), (1, 40_000_000.0)])
        );
    }

    #[test]
    fn four_worker_groups_with_different_rtts_merge_to_the_degenerate_pooled_mean_band() {
        let rtts_ms = [1.0, 5.0, 10.0, 15.0];
        let mut merged = rtt_group(0, rtts_ms[0] * 1_000_000.0, 1, 100_000_000);
        for (group, rtt_ms) in rtts_ms.iter().enumerate().skip(1) {
            merged
                .merge(&rtt_group(
                    group as u32,
                    rtt_ms * 1_000_000.0,
                    1,
                    100_000_000,
                ))
                .expect("heterogeneous groups merge");
        }
        let summary = merged.summarize();
        let rtt = distribution_of(&summary, MetricTagId::NetworkRtt);
        // The oracle's `_network_rtt_result` takes one run-level
        // mean — the band never scales with the group count. count 1, every
        // statistic at the pooled mean, std 0.
        assert_eq!(rtt.count, 1);
        assert_value_close(rtt.min, 7.75);
        assert_value_close(rtt.max, 7.75);
        assert_value_close(rtt.avg, 7.75);
        assert_value_close(rtt.sum, 7.75);
        assert_eq!(rtt.std, Some(0.0));

        let adjusted = distribution_of(&summary, MetricTagId::NetworkAdjustedRequestLatency);
        assert_value_close(adjusted.min, 85.0);
        assert_value_close(adjusted.max, 99.0);
        // Every latency exceeds its own group's RTT (TTFT is 20 ms > 15 ms).
        assert_eq!(
            summary.finite_value(MetricTagId::NetworkAdjustedClampedRecords),
            Some(0.0)
        );
    }

    #[test]
    fn clamped_records_are_counted_exactly() {
        let summary = rtt_group(0, 10_000_000.0, 3, 100_000_000).summarize();
        assert_eq!(
            summary.finite_value(MetricTagId::NetworkAdjustedClampedRecords),
            Some(0.0)
        );

        // Group 1's 30 ms RTT exceeds its 20 ms TTFT on all three records;
        // group 2's 150 ms RTT exceeds every latency of its one record.
        let mut merged = rtt_group(0, 10_000_000.0, 3, 100_000_000);
        merged
            .merge(&rtt_group(1, 30_000_000.0, 3, 100_000_000))
            .unwrap();
        merged
            .merge(&rtt_group(2, 150_000_000.0, 1, 100_000_000))
            .unwrap();
        let summary = merged.summarize();
        assert_eq!(
            summary.finite_value(MetricTagId::NetworkAdjustedClampedRecords),
            Some(4.0)
        );
        let ttft = distribution_of(&summary, MetricTagId::NetworkAdjustedTimeToFirstToken);
        assert_eq!(ttft.count, 7);
        assert_value_close(ttft.min, 0.0);
        assert_value_close(ttft.max, 10.0);
    }

    #[test]
    fn one_worker_group_with_two_rtts_is_refused() {
        let mut a = rtt_group(0, 1_000_000.0, 1, 100_000_000);
        let b = rtt_group(0, 2_000_000.0, 1, 100_000_000);
        assert_eq!(
            a.merge(&b),
            Err(MetricsMergeError::DuplicateWorkerGroupNetworkRtt { worker_group_id: 0 })
        );
        assert_eq!(
            a.record_worker_group_network_rtt(0, 3_000_000.0),
            Err(MetricsMergeError::DuplicateWorkerGroupNetworkRtt { worker_group_id: 0 })
        );
        assert_eq!(
            a.network_rtt_by_worker_group(),
            &BTreeMap::from([(0, 1_000_000.0)])
        );
        // The refused merge validated before mutating: no rows were appended.
        assert_eq!(a.column_store().row_count(), 1);
        assert_eq!(a.record_count(), 1);
        assert!(a.error_summary().is_empty());

        // Re-applying a different RTT for the same group is refused and
        // stamps nothing; re-applying the same RTT is a no-op.
        let mut f = rtt_group(0, 1_000_000.0, 1, 100_000_000);
        f.process_record(&successful_record(9_000_000_000, 9_100_000_000));
        assert_eq!(
            f.apply_worker_group_network_rtt(0, Some(9_000_000.0)),
            Err(MetricsMergeError::DuplicateWorkerGroupNetworkRtt { worker_group_id: 0 })
        );
        assert_eq!(f.column_store().network_rtt_ns(1), None);
        assert_eq!(
            f.network_rtt_by_worker_group(),
            &BTreeMap::from([(0, 1_000_000.0)])
        );
        assert!(
            f.apply_worker_group_network_rtt(0, Some(1_000_000.0))
                .is_ok()
        );
        assert_eq!(f.column_store().network_rtt_ns(1), Some(1_000_000.0));

        // The same group with the same RTT, or one side unset, merges.
        let mut c = rtt_group(0, 1_000_000.0, 1, 100_000_000);
        assert!(c.merge(&rtt_group(0, 1_000_000.0, 1, 100_000_000)).is_ok());
        assert!(c.record_worker_group_network_rtt(0, 1_000_000.0).is_ok());
        assert!(c.merge(&MetricsAccumulator::new()).is_ok());
        let mut d = MetricsAccumulator::new();
        assert!(d.merge(&rtt_group(3, 3_000_000.0, 1, 100_000_000)).is_ok());

        // Invalid RTTs never enter the map.
        let mut e = MetricsAccumulator::new();
        assert!(e.apply_worker_group_network_rtt(0, Some(f64::NAN)).is_ok());
        assert!(e.apply_worker_group_network_rtt(1, Some(0.0)).is_ok());
        assert!(e.apply_worker_group_network_rtt(2, None).is_ok());
        assert!(e.record_worker_group_network_rtt(3, -1.0).is_ok());
        assert!(e.network_rtt_by_worker_group().is_empty());
        assert!(e.summarize().result(MetricTagId::NetworkRtt).is_none());
    }

    #[test]
    fn single_worker_group_rtt_keeps_the_oracle_band_and_adjustment() {
        let rtt_ns = 5_000_000.0;
        let mut accumulator = MetricsAccumulator::new();
        for (start, latency) in [(1_000_000_000, 100_000_000), (2_000_000_000, 250_000_000)] {
            accumulator.process_record(&successful_record(start, start + latency));
        }
        let raw = accumulator.summarize();
        accumulator
            .apply_worker_group_network_rtt(0, Some(rtt_ns))
            .unwrap();
        let summary = accumulator.summarize();

        // One RTT value still lowers through the distribution
        // kernel, keeping the oracle's degenerate full band (std 0, every
        // percentile the mean) rather than a bare scalar.
        let rtt = summary.result(MetricTagId::NetworkRtt).unwrap();
        let distribution = rtt.distribution().expect("network_rtt keeps its band");
        // The result is display-converted: the band is in ms, not the ns map key.
        let rtt_ms = rtt_ns / 1_000_000.0;
        assert_eq!(distribution.avg, MetricValue::from_f64(rtt_ms, false));
        assert_eq!(distribution.min, MetricValue::from_f64(rtt_ms, false));
        assert_eq!(distribution.max, MetricValue::from_f64(rtt_ms, false));
        assert_eq!(distribution.sum, MetricValue::from_f64(rtt_ms, false));
        assert_eq!(distribution.count, 1);
        assert_eq!(distribution.std, Some(0.0));
        // Every adjusted distribution is exactly the run-level-scalar formula.
        let mask = accumulator.column_store().mask_for(&ExportContext::all());
        for (target, source) in [
            (
                MetricTagId::NetworkAdjustedRequestLatency,
                MetricTagId::RequestLatency,
            ),
            (
                MetricTagId::NetworkAdjustedTimeToFirstToken,
                MetricTagId::TimeToFirstToken,
            ),
            (
                MetricTagId::NetworkAdjustedTimeToFirstOutputToken,
                MetricTagId::TimeToFirstOutputToken,
            ),
        ] {
            let adjusted = accumulator
                .column_store()
                .numeric_column(source)
                .unwrap()
                .masked_values(&mask)
                .into_iter()
                .map(|value| (value - rtt_ns).max(0.0))
                .collect::<Vec<_>>();
            let sum = adjusted.iter().sum::<f64>();
            let stats = linear_distribution(target.as_str(), adjusted, sum, 0).unwrap();
            let expected = MetricResult::distribution_from_spec(spec_for(target), stats);
            assert_eq!(summary.result(target), Some(&expected), "{target:?}");
        }
        // Every non-network result is untouched by the calibration.
        for (tag, result) in raw.results() {
            assert_eq!(summary.result_by_name(tag), Some(result), "{tag}");
        }
        // The key set is the uncalibrated one plus exactly the RTT family; the
        // clamped-record count is the one key a single group adds over the
        // uncalibrated output.
        let raw_keys = raw.results().map(|(tag, _)| tag).collect::<BTreeSet<_>>();
        let calibrated_keys = summary
            .results()
            .map(|(tag, _)| tag)
            .collect::<BTreeSet<_>>();
        let added = calibrated_keys
            .difference(&raw_keys)
            .copied()
            .collect::<BTreeSet<_>>();
        assert!(raw_keys.is_subset(&calibrated_keys));
        assert_eq!(
            added,
            BTreeSet::from([
                "network_adjusted_clamped_records",
                "network_adjusted_request_latency",
                "network_adjusted_time_to_first_output_token",
                "network_adjusted_time_to_first_token",
                "network_rtt",
            ])
        );

        // An authored fixed mean shared by every group keeps that mean. The
        // per-group RTTs pool to one run-level mean before building the
        // degenerate band: count stays 1 and sum stays equal to the mean,
        // regardless of group count.
        let mut shared = rtt_group(0, rtt_ns, 1, 100_000_000);
        shared.merge(&rtt_group(1, rtt_ns, 1, 100_000_000)).unwrap();
        let shared_summary = shared.summarize();
        let shared_band = shared_summary
            .result(MetricTagId::NetworkRtt)
            .unwrap()
            .distribution()
            .expect("shared-mean RTT keeps its band");
        assert_eq!(shared_band.avg, MetricValue::from_f64(5.0, false));
        assert_eq!(shared_band.min, MetricValue::from_f64(5.0, false));
        assert_eq!(shared_band.max, MetricValue::from_f64(5.0, false));
        assert_eq!(shared_band.std, Some(0.0));
        // Two groups on one host share one fixed latency — the
        // oracle exports count=1, sum=5; the group count must not double it.
        assert_eq!(shared_band.count, 1);
        assert_eq!(shared_band.sum, MetricValue::from_f64(5.0, false));
    }

    #[test]
    fn shared_rtt_band_count_and_sum_do_not_scale_with_group_count() {
        for group_count in [1, 2, 4, 8] {
            let mut merged = rtt_group(0, 5_000_000.0, 1, 100_000_000);
            for group in 1..group_count {
                merged
                    .merge(&rtt_group(group, 5_000_000.0, 1, 100_000_000))
                    .unwrap();
            }
            let summary = merged.summarize();
            let band = summary
                .result(MetricTagId::NetworkRtt)
                .unwrap()
                .distribution()
                .unwrap();
            assert_eq!(band.count, 1, "{group_count} groups");
            assert_eq!(
                band.sum,
                MetricValue::from_f64(5.0, false),
                "{group_count} groups"
            );
            assert_eq!(band.avg, band.sum);
        }
    }

    #[test]
    fn inter_token_and_inter_chunk_latency_are_network_invariant() {
        let build = || {
            let mut accumulator = MetricsAccumulator::new();
            for (start, latency) in [(1_000_000_000, 100_000_000), (2_000_000_000, 150_000_000)] {
                accumulator.process_record(&successful_record(start, start + latency));
            }
            accumulator
        };
        let raw = build().summarize();
        let mut near = build();
        near.apply_worker_group_network_rtt(0, Some(100_000.0))
            .unwrap();
        let mut far = build();
        far.apply_worker_group_network_rtt(1, Some(40_000_000.0))
            .unwrap();
        near.merge(&far).unwrap();
        let mut merged_raw = build();
        merged_raw.merge(&build()).unwrap();
        let merged_raw = merged_raw.summarize();
        let merged = near.summarize();
        for tag in [
            MetricTagId::InterTokenLatency,
            MetricTagId::InterChunkLatency,
        ] {
            assert!(raw.result(tag).is_some(), "{tag:?} must be produced");
            assert_eq!(merged.result(tag), merged_raw.result(tag), "{tag:?}");
        }
    }

    #[test]
    fn interleaved_rows_are_stamped_with_their_own_group_rtt() {
        // A scheduled records merge replays groups interleaved by request index.
        let mut accumulator = MetricsAccumulator::new();
        let group_rtts = [100_000.0, 40_000_000.0];
        for row in 0..4usize {
            let start_ns = 1_000_000_000 + row as i64 * 1_000_000_000;
            let mut record = successful_record(start_ns, start_ns + 100_000_000);
            record.request_index = Some(row);
            accumulator.process_record(&record);
            accumulator.stamp_row_network_rtt(row, group_rtts[row % 2]);
        }
        for (group, rtt_ns) in group_rtts.iter().enumerate() {
            accumulator
                .record_worker_group_network_rtt(group as u32, *rtt_ns)
                .unwrap();
        }
        let store = accumulator.column_store();
        assert_eq!(store.network_rtt_ns(0), Some(100_000.0));
        assert_eq!(store.network_rtt_ns(1), Some(40_000_000.0));
        assert_eq!(store.network_rtt_ns(2), Some(100_000.0));
        let summary = accumulator.summarize();
        let adjusted = distribution_of(&summary, MetricTagId::NetworkAdjustedRequestLatency);
        assert_value_close(adjusted.min, 60.0);
        assert_value_close(adjusted.max, 99.9);
    }

    #[test]
    fn sketch_mode_exports_only_network_rtt() {
        let sketch_group = |group: u32, rtt_ns: f64| {
            let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
                storage_mode: MetricsStorageMode::Sketch { compression: 100.0 },
                ..MetricsConfig::default()
            });
            accumulator.process_record(&successful_record(1_000_000_000, 1_100_000_000));
            accumulator
                .apply_worker_group_network_rtt(group, Some(rtt_ns))
                .unwrap();
            accumulator
        };
        let context = ExportContext::phase(Phase::Profiling);
        let adjusted_tags = [
            MetricTagId::NetworkAdjustedRequestLatency,
            MetricTagId::NetworkAdjustedTimeToFirstToken,
            MetricTagId::NetworkAdjustedTimeToFirstOutputToken,
            MetricTagId::NetworkAdjustedClampedRecords,
        ];

        let single = sketch_group(0, 5_000_000.0).export_results(&context);
        // Even a lone group's RTT keeps the oracle's degenerate band.
        let rtt = single.result(MetricTagId::NetworkRtt).unwrap();
        let distribution = rtt.distribution().expect("single-group RTT keeps its band");
        // Display-converted: 5_000_000 ns reads 5.0 ms.
        assert_eq!(distribution.avg, MetricValue::from_f64(5.0, false));
        assert_eq!(distribution.count, 1);
        assert_eq!(distribution.std, Some(0.0));
        assert!(single.result(MetricTagId::RequestLatency).is_some());

        let mut merged = sketch_group(0, 1_000_000.0);
        merged.merge(&sketch_group(1, 3_000_000.0)).unwrap();
        let merged = merged.export_results(&context);
        let rtt = distribution_of(&merged, MetricTagId::NetworkRtt);
        // The merged band is the run-level mean's degenerate band:
        // the group count does not scale it.
        assert_eq!(rtt.count, 1);
        assert_value_close(rtt.min, 2.0);
        assert_value_close(rtt.max, 2.0);
        assert_eq!(rtt.std, Some(0.0));

        // Sketches retain no rows, so nothing per-record can be adjusted.
        for summary in [&single, &merged] {
            for tag in adjusted_tags {
                assert!(summary.result(tag).is_none(), "{tag:?}");
            }
        }
    }

    #[test]
    fn timeslices_adjust_each_row_by_its_own_rtt_and_report_the_run_map() {
        let config = MetricsConfig {
            slice_duration_ns: Some(1_000_000_000),
            ..MetricsConfig::default()
        };
        let mut near = MetricsAccumulator::with_config(config.clone());
        near.process_record(&successful_record(500_000_000, 600_000_000));
        near.apply_worker_group_network_rtt(0, Some(10_000_000.0))
            .unwrap();
        let mut far = MetricsAccumulator::with_config(config);
        far.process_record(&successful_record(1_500_000_000, 1_600_000_000));
        far.apply_worker_group_network_rtt(1, Some(30_000_000.0))
            .unwrap();
        near.merge(&far).unwrap();
        let summary = near.summarize();
        let slices = summary.timeslices();
        assert_eq!(slices.len(), 2);

        let slice_distribution = |index: usize, tag: MetricTagId| {
            slices[index]
                .metrics
                .get(tag.as_str())
                .and_then(MetricResult::distribution)
                .unwrap_or_else(|| panic!("slice {index} {tag:?}"))
                .clone()
        };
        let slice_value = |index: usize, tag: MetricTagId| {
            slices[index]
                .metrics
                .get(tag.as_str())
                .and_then(MetricResult::finite_value)
        };
        // 100 ms raw: the near slice subtracts 10 ms, the far slice 30 ms.
        assert_value_close(
            slice_distribution(0, MetricTagId::NetworkAdjustedRequestLatency).avg,
            90.0,
        );
        assert_value_close(
            slice_distribution(1, MetricTagId::NetworkAdjustedRequestLatency).avg,
            70.0,
        );
        // Only the far record's 20 ms TTFT is below its RTT.
        assert_eq!(
            slice_value(0, MetricTagId::NetworkAdjustedClampedRecords),
            Some(0.0)
        );
        assert_eq!(
            slice_value(1, MetricTagId::NetworkAdjustedClampedRecords),
            Some(1.0)
        );
        // Rows carry no group id, so every slice reports the whole-run
        // value: the run-level mean's degenerate band.
        for index in 0..2 {
            let rtt = slice_distribution(index, MetricTagId::NetworkRtt);
            assert_eq!(rtt.count, 1);
            assert_value_close(rtt.min, 20.0);
            assert_value_close(rtt.max, 20.0);
        }
    }

    #[test]
    fn controller_rebuild_uses_shipped_row_stamps_and_the_recorded_map() {
        // The controller stamps each group's rows while merging partitions,
        // then rebuilds from columns and installs the per-group map without
        // restamping.
        let mut shipped = Vec::new();
        for (group, rtt_ns) in [(0u32, 100_000.0), (1, 40_000_000.0)] {
            let mut worker = MetricsAccumulator::new();
            worker.process_record(&successful_record(1_000_000_000, 1_100_000_000));
            let mut store = worker.column_store().clone();
            store.stamp_network_rtt(rtt_ns);
            assert_eq!(worker.column_store().network_rtt_ns(0), None);
            shipped.push((group, rtt_ns, store));
        }
        let mut merged_store = shipped[0].2.clone();
        merged_store.append_store(&shipped[1].2);
        let mut controller =
            MetricsAccumulator::from_column_store(MetricsConfig::default(), merged_store);
        for (group, rtt_ns, _) in &shipped {
            controller
                .record_worker_group_network_rtt(*group, *rtt_ns)
                .unwrap();
        }
        let summary = controller.summarize();
        let adjusted = distribution_of(&summary, MetricTagId::NetworkAdjustedRequestLatency);
        assert_value_close(adjusted.min, 60.0);
        assert_value_close(adjusted.max, 99.9);
        let rtt = distribution_of(&summary, MetricTagId::NetworkRtt);
        // The summary band is the run-level pooled mean's degenerate band
        // the {0.1, 40} ms group pair reads count 1 at 20.05 ms.
        assert_eq!(rtt.count, 1);
        assert_value_close(rtt.min, 20.05);
        assert_value_close(rtt.max, 20.05);
    }

    #[test]
    fn rows_without_an_rtt_are_excluded_from_adjusted_metrics() {
        let mut stamped = rtt_group(0, 10_000_000.0, 2, 100_000_000);
        // A group that shipped no RTT contributes rows but no adjustment.
        stamped
            .merge(&rtt_group(1, f64::NAN, 3, 100_000_000))
            .unwrap();
        let summary = stamped.summarize();
        assert_eq!(
            distribution_of(&summary, MetricTagId::NetworkAdjustedRequestLatency).count,
            2
        );
        assert_eq!(
            distribution_of(&summary, MetricTagId::RequestLatency).count,
            5
        );
        // The RTT result itself is a (degenerate) distribution, never a
        // scalar.
        assert!(
            summary
                .result(MetricTagId::NetworkRtt)
                .unwrap()
                .distribution()
                .is_some()
        );
    }

    #[test]
    fn replay_sched_lag_is_anchored_to_min_offset_and_flags_degraded() {
        // Raw send offsets carry an arbitrary additive constant (the
        // wall-clock schedule zero is never recorded anywhere), so only the
        // anchored dispersion is meaningful: lag_i = offset_i - min(offset).
        // The three raw offsets below carry a 200ms constant that must not
        // leak into the reported lag.
        let mut accumulator = MetricsAccumulator::new();
        for (start_ns, offset_ns) in [
            (1_000_000_000_i64, 200_000_000_i64),
            (2_000_000_000_i64, 300_000_000_i64),
            (3_000_000_000_i64, 900_000_000_i64),
        ] {
            let mut record = successful_record(start_ns, start_ns + 100_000_000);
            record.metric_overrides.push((
                MetricTagId::ReplaySendScheduleOffset,
                MetricValue::from_f64(offset_ns as f64, false),
            ));
            accumulator.process_record(&record);
        }
        let summary = accumulator.summarize();

        // Linear-interpolated percentiles over the anchored lag [0, 100ms,
        // 700ms] at count=3: p50 lands exactly on the middle sample; p90/p99
        // interpolate between the middle and top samples.
        assert_eq!(
            summary.finite_value(MetricTagId::ReplaySchedLagP50),
            Some(100.0)
        );
        assert_eq!(
            summary.finite_value(MetricTagId::ReplaySchedLagP90),
            Some(580.0)
        );
        assert_eq!(
            summary.finite_value(MetricTagId::ReplaySchedLagP99),
            Some(688.0)
        );
        // p99 lag (688ms) exceeds REPLAY_SCHED_DEGRADED_THRESHOLD_MS (500ms).
        assert_eq!(
            summary.finite_value(MetricTagId::ReplaySchedDegraded),
            Some(1.0)
        );
    }

    #[test]
    fn replay_sched_lag_is_absent_without_fixed_schedule_offsets() {
        // A non-replay run never writes replay_send_schedule_offset, so the
        // whole injected family stays absent rather than reporting a
        // meaningless zero-record distribution.
        let mut accumulator = MetricsAccumulator::new();
        accumulator.process_record(&successful_record(1_000_000_000, 1_100_000_000));
        let summary = accumulator.summarize();
        assert_eq!(summary.finite_value(MetricTagId::ReplaySchedLagP50), None);
        assert_eq!(summary.finite_value(MetricTagId::ReplaySchedDegraded), None);
    }

    #[test]
    fn dns_cache_hits_preserve_aggregate_count_and_average() {
        use aiperf_core::model::exchange::measure::TraceData;

        let mut accumulator = MetricsAccumulator::new();
        for index in 0..100 {
            let trace = if index == 0 {
                TraceData {
                    dns_lookup_start_ns: Some(10),
                    dns_lookup_end_ns: Some(5_000_010),
                    ..TraceData::default()
                }
            } else {
                TraceData {
                    dns_cache_hit_ns: Some(20),
                    ..TraceData::default()
                }
            };
            let start = 1_000_000_000 + index * 100_000_000;
            let mut record = successful_record(start, start + 50_000_000);
            // Same projection as endpoint_dispatch::http_trace, before the
            // raw cache/start flags are discarded from the metric-ready trace.
            record.http = RequestTrace {
                dns_lookup_ns: trace.dns_lookup(),
                connection_reused: Some(trace.connection_reused_ns.is_some()),
                ..RequestTrace::default()
            };
            accumulator.process_record(&record);
        }
        let summary = accumulator.summarize();
        let stats = distribution_of(&summary, MetricTagId::HttpReqDnsLookup);
        assert_eq!(stats.count, 100);
        assert_close(stats.avg.as_f64(), 0.05);
        let store = accumulator.column_store();
        for row in 1..100 {
            assert_eq!(
                store.metric_f64(row, MetricTagId::HttpReqDnsLookup),
                Some(0.0)
            );
        }
    }

    #[test]
    fn dns_lookup_policy_controls_complete_http_composites() {
        use aiperf_core::model::exchange::measure::TraceData;

        for (start, end, dns_metric) in [
            (None, None, Some(0)),
            (Some(100), None, None),
            (Some(100), Some(90), None),
            (Some(100), Some(160), Some(60)),
        ] {
            let trace = TraceData {
                dns_lookup_start_ns: start,
                dns_lookup_end_ns: end,
                ..TraceData::default()
            };
            let mut record = successful_record(1_000_000_000, 1_050_000_000);
            record.http = RequestTrace {
                blocked_ns: Some(10),
                dns_lookup_ns: trace.dns_lookup(),
                connecting_ns: Some(20),
                sending_ns: Some(30),
                waiting_ns: Some(40),
                receiving_ns: Some(50),
                connection_reused: Some(trace.connection_reused_ns.is_some()),
                ..RequestTrace::default()
            };
            let mut accumulator = MetricsAccumulator::new();
            accumulator.process_record(&record);
            let store = accumulator.column_store();
            assert_eq!(
                store.metric_f64(0, MetricTagId::HttpReqDnsLookup),
                dns_metric.map(|ns| ns as f64)
            );
            assert_eq!(
                store.metric_f64(0, MetricTagId::HttpReqConnectionOverhead),
                dns_metric.map(|ns| (30 + ns) as f64)
            );
            assert_eq!(
                store.metric_f64(0, MetricTagId::HttpReqTotal),
                dns_metric.map(|ns| (150 + ns) as f64)
            );
        }
    }

    #[test]
    fn http_composites_require_every_phase() {
        for missing in 0..=6 {
            let mut record = successful_record(1_000_000_000, 1_100_000_000);
            let mut phases = [Some(10), Some(20), Some(30), Some(40), Some(50), Some(60)];
            if missing < phases.len() {
                phases[missing] = None;
            }
            record.http = RequestTrace {
                blocked_ns: phases[0],
                dns_lookup_ns: phases[1],
                connecting_ns: phases[2],
                sending_ns: phases[3],
                waiting_ns: phases[4],
                receiving_ns: phases[5],
                connection_reused: Some(false),
                ..RequestTrace::default()
            };
            let mut accumulator = MetricsAccumulator::new();
            accumulator.process_record(&record);
            let store = accumulator.column_store();
            assert_eq!(
                store.metric_f64(0, MetricTagId::HttpReqConnectionOverhead),
                (missing >= 3).then_some(60.0),
                "missing component {missing}"
            );
            assert_eq!(
                store.metric_f64(0, MetricTagId::HttpReqTotal),
                (missing == 6).then_some(210.0),
                "missing component {missing}"
            );
        }
    }

    #[test]
    fn reversed_export_window_omits_rate_metrics() {
        let mut accumulator = MetricsAccumulator::new();
        accumulator.process_record(&successful_record(1_000_000_000, 1_100_000_000));
        let context = ExportContext {
            start_ns: Some(2_000_000_000),
            end_ns: Some(1_000_000_000),
            phase: Some(Phase::Profiling),
            phase_index: None,
        };
        let summary = accumulator.export_results(&context);
        assert!(summary.result(MetricTagId::RequestThroughput).is_none());
    }

    #[test]
    fn ordinal_merge_matches_direct_sparse_ingestion_and_rejects_replays() {
        let mut direct = MetricsAccumulator::new();
        let mut workers = [MetricsAccumulator::new(), MetricsAccumulator::new()];
        direct.prepare_request_slots(20);
        for worker in &mut workers {
            worker.prepare_request_slots(20);
        }
        for row in [13, 2, 9, 0, 17] {
            let start = 1_000_000_000 + row as i64 * 100_000_000;
            let mut record = successful_record(start, start + 90_000_000);
            record.request_index = Some(row);
            record.worker_id = Some(format!("worker-{}", row % 2));
            record.set_token_arrivals(&[
                start + 10_000_000,
                start + 30_000_000,
                start + 60_000_000,
            ]);
            direct.process_record(&record);
            workers[row % 2].process_record(&record);
        }
        let mut merged = MetricsAccumulator::new();
        for worker in &workers {
            merged.merge_ordinals(worker).unwrap();
        }
        assert_eq!(merged.summarize(), direct.summarize());
        assert_eq!(merged.column_store().row_count(), 20);
        let before = rmp_serde::to_vec(merged.column_store()).unwrap();
        assert!(matches!(
            merged.merge_ordinals(&workers[0]),
            Err(MetricsMergeError::Ordinal(_))
        ));
        assert_eq!(rmp_serde::to_vec(merged.column_store()).unwrap(), before);
        assert_eq!(merged.summarize(), direct.summarize());
    }

    #[test]
    fn dense_processor_ordinals_bound_columns_and_restore_exact_absolute_order() {
        let mut direct = MetricsAccumulator::new();
        let mut workers = [MetricsAccumulator::new(), MetricsAccumulator::new()];
        // Interleaved, high absolute slots arrive out of order on both processors.
        let ordinals = [10_003, 10_000, 10_001, 10_002];
        for (index, ordinal) in ordinals.into_iter().enumerate() {
            let start = 1_000_000_000 + index as i64 * 100_000_000;
            let mut record = successful_record(start, start + 90_000_000);
            record.request_index = Some(ordinal);
            record.worker_id = Some(format!("worker-{}", ordinal % 2));
            record.session_num = ordinal as u64;
            record.phase = if index == 2 {
                Phase::Warmup
            } else {
                Phase::Profiling
            };
            record.set_token_arrivals(&[start + 10_000_000, start + 30_000_000]);
            let expected_values = direct.process_record_and_project_values(&record);
            let worker = &mut workers[ordinal % 2];
            assert_eq!(
                worker
                    .process_record_at_ordinal(&record, ordinal, true)
                    .unwrap(),
                expected_values
            );
            // These exclusions must not create mapping entries or metric rows.
            let mut excluded = record.clone();
            excluded.is_prewarm = true;
            direct.process_record(&excluded);
            assert!(
                worker
                    .process_record_at_ordinal(&excluded, ordinal + 100, true)
                    .unwrap()
                    .is_none()
            );
            excluded.is_prewarm = false;
            excluded.context_overflow_skip = true;
            direct.process_record(&excluded);
            assert!(
                worker
                    .process_record_at_ordinal(&excluded, ordinal + 200, true)
                    .unwrap()
                    .is_none()
            );
        }
        for worker in &workers {
            let store = worker.column_store();
            assert_eq!(store.row_count(), 2);
            assert_eq!(store.record_count(), 2);
            assert_eq!(store.start_ns().len(), 2);
            assert_eq!(store.end_ns().len(), 2);
            assert_eq!(store.session_nums().len(), 2);
            assert_eq!(store.turn_indices().len(), 2);
            assert_eq!(store.errored().len(), 2);
            assert_eq!(store.canceled().len(), 2);
            assert!(
                store
                    .numeric_tags()
                    .all(|tag| store.numeric_column(tag).unwrap().len() == 2)
            );
            let replay = store.inter_chunk_latency_replay().unwrap();
            assert_eq!(replay.offsets.len(), 2);
            assert_eq!(replay.lengths.len(), 2);
            assert_eq!(worker.dense_ordinals.as_ref().unwrap().len(), 2);
        }
        let mut merged = workers[0].empty_like();
        assert!(merged.dense_ordinals.is_none());
        for worker in workers.iter().rev() {
            merged.merge_ordinals(worker).unwrap();
            assert_eq!(worker.column_store().row_count(), 2, "source stays dense");
        }
        assert_eq!(merged.column_store().row_count(), 10_004);
        assert!(merged.dense_ordinals.is_none());
        assert_eq!(
            &merged.column_store().session_nums()[10_000..],
            &[10_000, 10_001, 10_002, 10_003]
        );
        for phase in [Phase::Profiling, Phase::Warmup] {
            let context = ExportContext::phase(phase);
            assert_eq!(
                merged.export_results(&context),
                direct.export_results(&context)
            );
        }
        assert_eq!(merged.summarize(), direct.summarize());
        let before = rmp_serde::to_vec(merged.column_store()).unwrap();
        assert!(merged.merge_ordinals(&workers[0]).is_err());
        assert_eq!(rmp_serde::to_vec(merged.column_store()).unwrap(), before);
        assert_eq!(merged.summarize(), direct.summarize());
    }

    #[test]
    fn dense_processor_maps_reject_invalid_merges_before_mutation() {
        let record = successful_record(10, 90);
        let mut duplicate = MetricsAccumulator::new();
        duplicate
            .process_record_at_ordinal(&record, 50_000, false)
            .unwrap();
        duplicate
            .process_record_at_ordinal(&record, 50_000, false)
            .unwrap();
        let mut target = MetricsAccumulator::new();
        let before = rmp_serde::to_vec(target.column_store()).unwrap();
        assert!(matches!(
            target.merge_ordinals(&duplicate),
            Err(MetricsMergeError::Ordinal(
                aiperf_core::model::metrics::storage::OrdinalMergeError::Overlap {
                    ordinal: 50_000
                }
            ))
        ));
        assert_eq!(rmp_serde::to_vec(target.column_store()).unwrap(), before);
        assert_eq!(target.record_count(), 0);
        assert!(
            target.merge(&duplicate).is_err(),
            "append must not lose absolute identity"
        );
        assert!(target.merge_rows_at_ordinals(&duplicate, &[1, 2]).is_err());
        assert!(
            duplicate.merge_ordinals(&target).is_err(),
            "only coordinator stores expand"
        );
        assert!(duplicate.merge(&target).is_err());
        assert_eq!(duplicate.column_store().row_count(), 2);

        let mut positional = MetricsAccumulator::new();
        positional.process_record(&record);
        let before = rmp_serde::to_vec(positional.column_store()).unwrap();
        assert!(
            positional
                .process_record_at_ordinal(&record, 10, false)
                .is_err()
        );
        assert_eq!(
            rmp_serde::to_vec(positional.column_store()).unwrap(),
            before
        );
        assert!(
            target
                .process_record_at_ordinal(&record, usize::MAX, false)
                .is_err()
        );
        let mut sketch = sketch_accumulator();
        assert!(
            sketch
                .process_record_at_ordinal(&record, 10, false)
                .is_err()
        );

        // An excluded-only partition still carries skipped-population metadata,
        // but neither its high ordinal nor an empty map allocates metric columns.
        let mut excluded = MetricsAccumulator::new();
        let mut skipped = record;
        skipped.context_overflow_skip = true;
        excluded
            .process_record_at_ordinal(&skipped, 90_000, false)
            .unwrap();
        assert_eq!(excluded.dense_ordinals.as_deref(), Some([].as_slice()));
        target.merge_ordinals(&excluded).unwrap();
        assert_eq!(target.column_store().row_count(), 0);
        assert_eq!(target.summarize(), excluded.summarize());
    }

    #[test]
    fn compact_ordinal_delta_matches_sparse_ingestion_and_rejects_invalid_maps() {
        let ordinals = [31, 2, 19];
        let mut direct = MetricsAccumulator::new();
        let mut delta = MetricsAccumulator::new();
        for ordinal in ordinals {
            let start = 1_000_000_000 + ordinal as i64 * 100_000_000;
            let mut record = successful_record(start, start + 90_000_000);
            record.worker_id = Some(format!("worker-{}", ordinal % 2));
            record.set_token_arrivals(&[start + 10_000_000, start + 30_000_000]);
            record.request_index = Some(ordinal);
            direct.process_record(&record);
            delta.process_record_unindexed(&record);
        }
        assert_eq!(delta.column_store().row_count(), ordinals.len());
        let mut merged = MetricsAccumulator::new();
        merged.merge_rows_at_ordinals(&delta, &ordinals).unwrap();
        assert_eq!(merged.summarize(), direct.summarize());
        assert_eq!(merged.column_store().row_count(), 32);
        let before = rmp_serde::to_vec(merged.column_store()).unwrap();
        for invalid in [
            &ordinals[..],
            &[40, 40, 41][..],
            &[40, 41][..],
            &[40, 41, usize::MAX][..],
        ] {
            assert!(merged.merge_rows_at_ordinals(&delta, invalid).is_err());
            assert_eq!(rmp_serde::to_vec(merged.column_store()).unwrap(), before);
        }
        assert_eq!(merged.summarize(), direct.summarize());
        let mut sparse = MetricsAccumulator::new();
        sparse.prepare_request_slots(4);
        assert!(
            merged
                .merge_rows_at_ordinals(&sparse, &[40, 41, 42, 43])
                .is_err()
        );
    }

    #[test]
    fn per_worker_merge_matches_single_accumulator_ingest_order() {
        let mut first = successful_record(1_000_000_000, 1_100_000_000);
        first.dimensions = ModelEndpoint {
            endpoint_url: Some("https://endpoint-z/v1/chat/completions".to_string()),
            model: Some("model-b".to_string()),
        };
        let mut second = successful_record(1_200_000_000, 1_350_000_000);
        second.worker_id = Some("worker-1".to_string());
        second.turn_index = 1;
        second.dimensions = ModelEndpoint {
            endpoint_url: Some("https://endpoint-a/v1/chat/completions".to_string()),
            model: Some("model-a".to_string()),
        };

        let mut direct = MetricsAccumulator::new();
        direct.process_record(&first);
        direct.process_record(&second);

        let mut left = MetricsAccumulator::new();
        left.process_record(&first);
        let mut right = MetricsAccumulator::new();
        right.process_record(&second);
        left.merge(&right).unwrap();

        assert_eq!(left.summarize(), direct.summarize());
        assert_eq!(
            left.column_store().mask_for_worker("worker-1"),
            vec![false, true]
        );
        let summary = left.summarize();
        assert_eq!(summary.inference_series().len(), 2);
        assert_eq!(
            summary.inference_series()[0]
                .dimensions()
                .endpoint_url
                .as_deref(),
            Some("https://endpoint-a/v1/chat/completions")
        );
        assert_eq!(
            summary.inference_series()[1]
                .dimensions()
                .endpoint_url
                .as_deref(),
            Some("https://endpoint-z/v1/chat/completions")
        );
        assert!(summary.inference_series().iter().all(|series| {
            series
                .result_by_name(MetricTagId::RequestCount.as_str())
                .and_then(MetricResult::finite_value)
                == Some(1.0)
        }));
    }

    #[test]
    fn model_endpoint_series_own_timeslices_and_stable_per_series_rates() {
        let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
            slice_duration_ns: Some(1_000_000_000),
            ..MetricsConfig::default()
        });
        let mut first = successful_record(1_000_000_000, 1_100_000_000);
        first.dimensions = ModelEndpoint {
            endpoint_url: Some("https://endpoint/v1/chat/completions".to_string()),
            model: Some("model-a".to_string()),
        };
        let mut second = successful_record(1_200_000_000, 1_400_000_000);
        second.dimensions = ModelEndpoint {
            endpoint_url: Some("https://endpoint/v1/chat/completions".to_string()),
            model: Some("model-b".to_string()),
        };
        accumulator.process_record(&first);
        accumulator.process_record(&second);

        let summary = accumulator.summarize();
        assert_eq!(summary.inference_series().len(), 2);
        for series in summary.inference_series() {
            assert_eq!(series.timeslices().len(), 1);
            assert_eq!(
                series
                    .result_by_name(MetricTagId::RequestCount.as_str())
                    .and_then(MetricResult::finite_value),
                Some(1.0)
            );
            assert_eq!(
                series.timeslices()[0]
                    .metrics
                    .get(MetricTagId::RequestCount.as_str())
                    .and_then(MetricResult::finite_value),
                Some(1.0)
            );
        }
    }

    /// An absence only a narrower population observes must be reachable.
    ///
    /// The series and timeslice result paths each carry their own diagnostics,
    /// so a report can explain an absence only a narrower population observes
    /// rather than only an aggregate one.
    /// Here one model reports prompt-cache usage and the other does not: the
    /// aggregate derives the cache totals, `model-b`'s series cannot, and that
    /// difference must survive to the report labelled with the scope that
    /// failed it. Absences the aggregate already explains are not repeated.
    #[test]
    fn a_series_only_absence_reaches_the_report_with_its_scope() {
        let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
            slice_duration_ns: Some(1_000_000_000),
            ..MetricsConfig::default()
        });
        for (start, model) in [
            (1_000_000_000, "model-a"),
            (1_200_000_000, "model-b"),
            (2_100_000_000, "model-a"),
            (2_300_000_000, "model-b"),
        ] {
            let mut record = successful_record(start, start + 100_000_000);
            record.dimensions = ModelEndpoint {
                endpoint_url: Some("https://endpoint/v1/chat/completions".to_string()),
                model: Some(model.to_string()),
            };
            if model == "model-b" {
                record.usage.prompt_cache_read_tokens = None;
            }
            accumulator.process_record(&record);
        }

        let summary = accumulator.summarize();
        assert_eq!(summary.inference_series().len(), 2);

        let cache_total = MetricTagId::TotalUsagePromptCacheReadTokens.as_str();
        assert!(
            summary.result_by_name(cache_total).is_some(),
            "the aggregate should still derive the cache total"
        );

        let scoped = summary
            .inference_series()
            .iter()
            .find(|series| series.dimensions().model.as_deref() == Some("model-b"))
            .expect("model-b series")
            .diagnostics()
            .iter()
            .find(|entry| entry.metric == cache_total)
            .copied()
            .expect("model-b's cache-total absence was dropped");
        assert_eq!(scoped.scope, DiagnosticScope::InferenceSeries);

        // model-a derives it, so it records no absence for it at all.
        assert!(
            summary
                .inference_series()
                .iter()
                .find(|series| series.dimensions().model.as_deref() == Some("model-a"))
                .expect("model-a series")
                .diagnostics()
                .iter()
                .all(|entry| entry.metric != cache_total)
        );

        // The report is the consumer of record. It carries the scoped entry,
        // still carries the aggregate ones, and repeats nothing.
        let report = aiperf_core::model::metrics::report::NativeReport::new(&summary, None);
        assert!(
            report.diagnostics.iter().any(|entry| {
                entry.metric == cache_total && entry.scope.as_deref() == Some("inference_series")
            }),
            "the series-scoped absence never reached the report"
        );
        assert!(
            report.diagnostics.iter().any(|entry| entry.scope.is_none()),
            "aggregate diagnostics regressed"
        );
        let keys = report
            .diagnostics
            .iter()
            .map(|entry| (&entry.metric, &entry.reason, &entry.scope))
            .collect::<BTreeSet<_>>();
        assert_eq!(keys.len(), report.diagnostics.len());
    }

    #[test]
    fn every_catalog_metric_is_either_computed_injected_or_data_dependent() {
        let derived = CATALOG
            .iter()
            .filter(|spec| spec.kind == MetricType::Derived)
            .map(|spec| spec.tag)
            .collect::<BTreeSet<_>>();
        let handled = derived
            .iter()
            .copied()
            .filter(|tag| {
                spec_for(*tag).source.is_injected()
                    || derive_scalar(*tag, &FxHashMap::default(), Observation::Window(1.0))
                        .is_value()
                    || matches!(
                        *tag,
                        MetricTagId::CompletedRequestCount
                            | MetricTagId::RequestErrorRate
                            | MetricTagId::Goodput
                            | MetricTagId::GoodRequestFraction
                            | MetricTagId::BenchmarkDuration
                            | MetricTagId::TotalOutputSequenceLength
                            | MetricTagId::TotalInputSequenceLength
                            | MetricTagId::TotalErrorInputSequenceLength
                            | MetricTagId::TotalOutputTokens
                            | MetricTagId::TotalReasoningTokens
                            | MetricTagId::TotalSpecDecodeSteps
                            | MetricTagId::TotalAcceptedDraftTokens
                            | MetricTagId::TotalDraftTokens
                            | MetricTagId::SpecDecodeTokenWeightedAcceptanceLength
                            | MetricTagId::SpecDecodeOverallDraftAcceptanceRate
                            | MetricTagId::TotalNumImages
                            | MetricTagId::ImageSamplesPerSecond
                            | MetricTagId::RequestThroughput
                            | MetricTagId::InputTokenThroughput
                            | MetricTagId::OutputTokenThroughput
                            | MetricTagId::TotalTokenThroughput
                            | MetricTagId::TotalUsagePromptTokens
                            | MetricTagId::TotalUsageCompletionTokens
                            | MetricTagId::TotalUsageTotalTokens
                            | MetricTagId::TotalUsageReasoningTokens
                            | MetricTagId::TotalUsagePromptCacheReadTokens
                            | MetricTagId::TotalUsagePromptCacheWriteTokens
                            | MetricTagId::TotalUsagePromptCacheMissTokens
                            | MetricTagId::TotalUsagePromptAudioTokens
                            | MetricTagId::TotalUsageCompletionAudioTokens
                            | MetricTagId::TotalUsageAcceptedPredictionTokens
                            | MetricTagId::TotalUsageRejectedPredictionTokens
                            | MetricTagId::TotalUsageToolUsePromptTokens
                            | MetricTagId::TotalUsagePromptAudioSeconds
                            | MetricTagId::OverallUsagePromptCacheReadPct
                            | MetricTagId::OverallThinkingEfficiency
                    )
            })
            .collect::<BTreeSet<_>>();
        assert_eq!(derived, handled);
    }

    /// A skip-path record is in no metric or error-summary entry; its per-phase
    /// count survives both storage modes, the store merge, and the wire form.
    #[test]
    fn context_overflow_skip_is_counted_per_phase_and_kept_out_of_metrics() {
        for mode in [
            MetricsStorageMode::Exact,
            MetricsStorageMode::Sketch { compression: 100.0 },
        ] {
            let config = MetricsConfig {
                storage_mode: mode,
                ..MetricsConfig::default()
            };
            let skipped = |start: i64, phase: Phase| {
                let mut record = RecordIngest::minimal(start, start + 10, phase);
                record.errored = true;
                record.context_overflow = true;
                record.context_overflow_skip = true;
                record
            };
            let mut left = MetricsAccumulator::with_config(config.clone());
            left.process_record(&popular_record(0, Phase::Profiling, None));
            left.process_record(&skipped(20, Phase::Profiling));
            left.process_record(&skipped(30, Phase::Warmup));
            let mut right = MetricsAccumulator::with_config(config.clone());
            right.process_record(&skipped(40, Phase::Profiling));

            let wire = rmp_serde::to_vec(right.column_store()).expect("encode store");
            let decoded: ColumnStore = rmp_serde::from_slice(&wire).expect("decode store");
            let right = MetricsAccumulator::from_column_store(config.clone(), decoded);
            left.merge(&right).expect("merge");

            let profiling = left.export_results(&ExportContext::phase(Phase::Profiling));
            assert_eq!(profiling.skipped_context_overflow_count(), 2, "{mode:?}");
            assert_eq!(profiling.finite_value(MetricTagId::RequestCount), Some(1.0));
            assert!(
                profiling
                    .finite_value(MetricTagId::ErrorRequestCount)
                    .is_none_or(|value| value == 0.0)
            );
            assert!(
                profiling
                    .finite_value(MetricTagId::ContextOverflowCount)
                    .is_none_or(|value| value == 0.0)
            );
            let warmup = left.export_results(&ExportContext::phase(Phase::Warmup));
            assert_eq!(warmup.skipped_context_overflow_count(), 1);
            assert_eq!(left.summarize().skipped_context_overflow_count(), 3);
            assert!(left.error_summary().is_empty());
            // A wall-clock window carries no side-channel count.
            assert_eq!(
                left.export_results(&ExportContext::time_range(0, 100))
                    .skipped_context_overflow_count(),
                0
            );
        }
    }

    #[test]
    fn final_phase_window_retains_all_skipped_overflow_counts() {
        for mode in [
            MetricsStorageMode::Exact,
            MetricsStorageMode::Sketch { compression: 100.0 },
        ] {
            let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
                storage_mode: mode,
                ..MetricsConfig::default()
            });
            for (start, phase) in [
                (20, Phase::Profiling),
                (30, Phase::Warmup),
                (40, Phase::Profiling),
            ] {
                let mut record = RecordIngest::minimal(start, start + 10, phase);
                record.context_overflow = true;
                record.context_overflow_skip = true;
                record.errored = true;
                accumulator.process_record(&record);
            }
            let final_summary =
                accumulator.export_phase_results(Phase::Profiling, Some(10), Some(60));
            assert_eq!(
                final_summary.skipped_context_overflow_count(),
                2,
                "{mode:?}"
            );
            assert!(final_summary.results.is_empty(), "{mode:?}");
            assert_eq!(
                accumulator
                    .export_results(&ExportContext::time_range(10, 60))
                    .skipped_context_overflow_count(),
                0,
                "arbitrary windows must not claim timestamp-free counts"
            );
        }
    }

    #[test]
    fn prewarm_record_is_excluded_from_all_aggregates() {
        // A prewarm record (`is_prewarm: true`) must not change any aggregate
        // count, percentile, throughput total, or token total.
        let mut accumulator = MetricsAccumulator::new();
        let mut prewarm = popular_record(100, Phase::Profiling, Some(0));
        prewarm.is_prewarm = true;
        prewarm.usage = UsageMetrics::default();
        prewarm.tokens = TokenCounts::default();
        accumulator.process_record(&prewarm);

        let results = accumulator.export_results(&ExportContext::phase(Phase::Profiling));
        assert!(
            results
                .finite_value(MetricTagId::CompletedRequestCount)
                .is_none(),
            "prewarm must not increment CompletedRequestCount"
        );
        assert!(
            results
                .finite_value(MetricTagId::GoodRequestFraction)
                .is_none(),
            "prewarm must not affect good request fraction"
        );
        assert!(
            results
                .finite_value(MetricTagId::OutputTokenThroughput)
                .is_none(),
            "prewarm must not contribute to throughput"
        );
        assert!(
            results
                .finite_value(MetricTagId::RequestThroughput)
                .is_none(),
            "prewarm must not contribute to request throughput"
        );
        // TTFT and ITL percentile metrics must also be absent
        assert!(
            results.result(MetricTagId::TimeToFirstToken).is_none(),
            "prewarm must not affect TTFT"
        );
        assert!(
            results.result(MetricTagId::InterTokenLatency).is_none(),
            "prewarm must not affect ITL"
        );

        // Now feed a real record after the prewarm — it must be unaffected
        accumulator.process_record(&successful_record(200, 250));
        let results = accumulator.export_results(&ExportContext::phase(Phase::Profiling));
        let req_count = results
            .finite_value(MetricTagId::CompletedRequestCount)
            .unwrap();
        assert_eq!(
            req_count, 1.0,
            "real record count stays 1 after one prewarm + one real"
        );
    }

    /// A loop scenario's load request reaches no metric row, and aggregate rates
    /// divide by the mean measured-slice length instead of the phase span,
    /// while timeslices keep their own windows (oracle `MetricsAccumulator`
    /// `process_record` / `_compute_results` slice override).
    #[test]
    fn loop_slices_drop_load_requests_and_set_the_aggregate_rate_window() {
        const NS_PER_SECOND: i64 = 1_000_000_000;
        let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
            slice_duration_ns: Some(NS_PER_SECOND),
            ..MetricsConfig::default()
        });
        // Lane 0 spans [0 s, 2 s); lane 1 spans [1 s, 4 s): mean slice 2.5 s.
        for (start, end, lane) in [(0, 1, 0), (1, 2, 0), (1, 4, 1)] {
            let mut record = successful_record(start * NS_PER_SECOND, end * NS_PER_SECOND);
            record.slice_lane = Some(lane);
            accumulator.process_record(&record);
        }
        // Load requests: one success and one failure, both outside any slice.
        let mut load = successful_record(5 * NS_PER_SECOND, 9 * NS_PER_SECOND);
        load.outside_slice = true;
        accumulator.process_record(&load);
        let mut failed_load =
            RecordIngest::minimal(6 * NS_PER_SECOND, 7 * NS_PER_SECOND, Phase::Profiling);
        failed_load.errored = true;
        failed_load.error_details = Some(
            aiperf_core::model::exchange::measure::ErrorDetails::http(503, "service unavailable"),
        );
        failed_load.outside_slice = true;
        accumulator.process_record(&failed_load);

        for context in [ExportContext::phase(Phase::Profiling), ExportContext::all()] {
            let summary = accumulator.export_results(&context);
            assert_eq!(
                summary.finite_value(MetricTagId::CompletedRequestCount),
                Some(3.0),
                "{context:?}"
            );
            assert!(
                summary
                    .finite_value(MetricTagId::ErrorRequestCount)
                    .is_none_or(|count| count == 0.0),
                "load-request errors stay out of the metrics: {context:?}"
            );
            let throughput = summary
                .finite_value(MetricTagId::RequestThroughput)
                .expect("request throughput");
            assert!(
                (throughput - 3.0 / 2.5).abs() < 1e-9,
                "rate over the mean slice: {throughput} ({context:?})"
            );
            // The first 1 s timeslice holds one request and divides by its own
            // window, not the slice override.
            let first = summary
                .timeslices()
                .first()
                .and_then(|slice| slice.metrics.get(MetricTagId::RequestThroughput.as_str()))
                .and_then(MetricResult::finite_value);
            assert_eq!(first, Some(1.0), "{context:?}");
        }
        // The load request's failure still reaches the error summary, which
        // the oracle's records-side tracker counts for every request.
        assert_eq!(
            accumulator
                .error_summary()
                .values()
                .map(|entry| entry.count)
                .sum::<usize>(),
            1
        );
    }

    #[test]
    fn slice_spans_merge_per_lane_across_stores() {
        let mut left = MetricsAccumulator::new();
        let mut right = MetricsAccumulator::new();
        for (accumulator, start, end) in [(&mut left, 0, 10), (&mut right, 5, 30)] {
            let mut record = successful_record(start * 1_000_000_000, end * 1_000_000_000);
            record.slice_lane = Some(0);
            accumulator.process_record(&record);
        }
        let mut merged = left.column_store().clone();
        merged.append_store(right.column_store());
        // One lane widened to [0 s, 30 s), not two lanes averaged.
        assert_eq!(
            merged.mean_slice_span_ns(&ExportContext::phase(Phase::Profiling)),
            Some(30_000_000_000)
        );
        assert_eq!(
            merged.mean_slice_span_ns(&ExportContext::phase(Phase::Warmup)),
            None
        );
        // A wall-clock row filter cannot use per-phase totals.
        assert_eq!(
            merged.mean_slice_span_ns(&ExportContext {
                start_ns: Some(0),
                end_ns: Some(1),
                phase: None,
                phase_index: None,
            }),
            None
        );
    }

    fn popular_record(start_ns: i64, phase: Phase, phase_index: Option<usize>) -> RecordIngest {
        let mut record = RecordIngest::minimal(start_ns, start_ns + 10, phase);
        record.phase_index = phase_index;
        record.admit_ns = Some(start_ns - 5_000_000);
        record.first_token_ns = Some(start_ns + 20_000_000);
        record.set_token_arrivals(&[start_ns + 20_000_000, start_ns + 30_000_000]);
        record.tokens = TokenCounts {
            input: Some(50),
            client_input: Some(50),
            output: Some(3),
            reasoning: Some(0),
            requested_output: Some(10),
            first_content_chunk_tokens: None,
            output_token_ids_count: None,
            server_error_input: None,
            uses_server_counts: false,
            first_content_chunk_explicit_empty: false,
        };
        record.usage = UsageMetrics {
            prompt_tokens: Some(50),
            completion_tokens: Some(3),
            total_tokens: Some(53),
            ..UsageMetrics::default()
        };
        record
    }
    // Every derived metric's declared `requires:` matches what its closure
    // actually reads.
    //
    // `requires:` drives the topological order the derived loop runs in
    // (`validate_catalog`), so an undeclared dependency means a metric can be
    // computed before the value it reads exists -- silently yielding `None` on
    // some runs and a value on others, depending on nothing the author
    // controls. Nothing checked the two against each other.
    //
    // The probe traces reads rather than inspecting source. Two hazards, and
    // how each is closed:
    //
    // - An early `?` on an absent value would stop the trace before later
    //   reads. The probe's source is TOTAL: every tag answers `Some`, so no
    //   read short-circuits on absence.
    // - A branch on a VALUE (`total > 0.0`, `attempted == 0.0`) can still skip
    //   a read. The probe therefore runs over several value assignments and
    //   asserts the union, rather than trusting one input's path. Note that
    //   `bool::then_some` takes its argument by value, so the reads inside a
    //   `.then_some(...)` happen on every path regardless.
    #[test]
    fn derived_closures_read_exactly_what_they_declare() {
        use std::cell::RefCell;

        /// A total scalar source that records every tag read.
        struct Probe {
            value: f64,
            touched: RefCell<BTreeSet<MetricTagId>>,
        }

        impl super::ScalarSource for Probe {
            fn scalar(&self, tag: MetricTagId) -> aiperf_core::model::metrics::sample::Sample<f64> {
                self.touched.borrow_mut().insert(tag);
                aiperf_core::model::metrics::sample::Sample::Value(self.value)
            }
        }

        // Values chosen to take both sides of the `> 0`, `== 0` and `min < max`
        // branches the closures guard on.
        const VALUE_MATRIX: [f64; 4] = [0.0, 1.0, 2.0, -1.0];

        let mut undeclared: Vec<String> = Vec::new();
        let mut unread: Vec<String> = Vec::new();

        for spec in aiperf_core::model::metrics::catalog::CATALOG.iter() {
            if spec.kind != MetricType::Derived || spec.source.is_injected() {
                continue;
            }
            let mut touched = BTreeSet::new();
            for value in VALUE_MATRIX {
                for observation in [
                    super::Observation::WholeRun,
                    super::Observation::Window(1.0),
                    super::Observation::InvalidWindow,
                ] {
                    let probe = Probe {
                        value,
                        touched: RefCell::new(BTreeSet::new()),
                    };
                    let _ = super::derive_scalar(spec.tag, &probe, observation);
                    touched.extend(probe.touched.into_inner());
                }
            }
            // A closure that reads nothing has no dependencies to check; its
            // value comes from elsewhere in the loop.
            if touched.is_empty() {
                continue;
            }
            let declared: BTreeSet<MetricTagId> = spec.required.iter().copied().collect();
            for tag in touched.difference(&declared) {
                undeclared.push(format!("{} reads undeclared {}", spec.tag, tag));
            }
            for tag in declared.difference(&touched) {
                unread.push(format!("{} declares unread {}", spec.tag, tag));
            }
        }

        assert!(
            undeclared.is_empty(),
            "derived metrics read dependencies they do not declare, so the topological \
             order does not guarantee those values exist yet:\n  {}",
            undeclared.join("\n  ")
        );
        assert!(
            unread.is_empty(),
            "derived metrics declare dependencies their closures never read:\n  {}",
            unread.join("\n  ")
        );
    }
    // Two worker groups that injected different values for the same run-level
    // scalar cannot be merged, and the error names the tag.
    #[test]
    fn merging_conflicting_injected_scalars_is_refused_by_tag() {
        let mut a = MetricsAccumulator::new();
        let mut b = MetricsAccumulator::new();
        a.inject_scalar(MetricTagId::TotalGpuEnergy, MetricValue::Finite(10.0));
        b.inject_scalar(MetricTagId::TotalGpuEnergy, MetricValue::Finite(11.0));
        assert!(matches!(
            a.merge(&b),
            Err(MetricsMergeError::InjectedScalarConflict(
                MetricTagId::TotalGpuEnergy
            ))
        ));

        // Equal values merge; disjoint tags concatenate.
        let mut c = MetricsAccumulator::new();
        let mut d = MetricsAccumulator::new();
        c.inject_scalar(MetricTagId::TotalGpuEnergy, MetricValue::Finite(10.0));
        d.inject_scalar(MetricTagId::TotalGpuEnergy, MetricValue::Finite(10.0));
        d.inject_scalar(MetricTagId::TotalGpuPower, MetricValue::Finite(250.0));
        assert!(c.merge(&d).is_ok());
    }

    // Accumulator-level counterpart to the six-order shard check in
    // `streaming_observability.rs`.
    #[test]
    fn merge_is_commutative_and_associative_over_three_shards() {
        fn shard(start: i64) -> MetricsAccumulator {
            let mut accumulator = MetricsAccumulator::new();
            for offset in 0..3 {
                let mut record = RecordIngest::minimal(
                    start + offset * 10,
                    start + offset * 10 + 5,
                    Phase::Profiling,
                );
                record.request_index = None;
                record.first_token_ns = Some(start + offset * 10 + 1);
                record.tokens.output = Some(4);
                accumulator.process_record(&record);
            }
            accumulator
        }

        let summarize = |order: [i64; 3]| {
            let mut first = shard(order[0]);
            first.merge(&shard(order[1])).expect("merge");
            first.merge(&shard(order[2])).expect("merge");
            let results = first.export_results(&ExportContext::all());
            results
                .result(MetricTagId::RequestCount)
                .and_then(|result| match &result.data {
                    MetricResultData::Scalar { value } => value.as_f64(),
                    _ => None,
                })
        };

        let reference = summarize([0, 100, 200]);
        assert_eq!(reference, Some(9.0));
        for order in [
            [0, 200, 100],
            [100, 0, 200],
            [100, 200, 0],
            [200, 0, 100],
            [200, 100, 0],
        ] {
            assert_eq!(summarize(order), reference, "order {order:?}");
        }
    }

    // On a reused/keep-alive HTTP connection the pool-wait/DNS/connect phases
    // never happen, so their `TraceData` timestamps stay `None`. They are
    // zero-filled -- present with value `0` -- to match Python and keep
    // aggregate denominators honest: leaving them absent would skew
    // mean/percentile rollups toward the non-reused minority whenever
    // connection reuse is common. `HttpReqSending`/`Waiting`/`Receiving`/
    // `Duration` are unaffected by reuse and stay present at their measured
    // values, and `HttpReqConnectionOverhead`/`HttpReqTotal` sum the present
    // zeros like any other input.
    #[test]
    fn http_trace_phases_zero_fill_on_connection_reuse() {
        let mut accumulator = MetricsAccumulator::new();
        let mut record = RecordIngest::minimal(0, 10_000_000, Phase::Profiling);
        record.first_token_ns = Some(1_000_000);
        record.tokens.output = Some(1);
        record.http = RequestTrace {
            // Reused connection: no pool wait, no DNS, no TCP/TLS connect.
            blocked_ns: None,
            dns_lookup_ns: None,
            connecting_ns: None,
            sending_ns: Some(50_000),
            waiting_ns: Some(900_000),
            receiving_ns: Some(50_000),
            duration_ns: Some(1_000_000),
            connection_reused: Some(true),
            ..RequestTrace::default()
        };
        accumulator.process_record(&record);

        let store = accumulator.column_store();
        assert_close(store.metric_f64(0, MetricTagId::HttpReqBlocked), 0.0);
        assert_close(store.metric_f64(0, MetricTagId::HttpReqDnsLookup), 0.0);
        assert_close(store.metric_f64(0, MetricTagId::HttpReqConnecting), 0.0);

        assert_close(store.metric_f64(0, MetricTagId::HttpReqSending), 50_000.0);
        assert_close(store.metric_f64(0, MetricTagId::HttpReqWaiting), 900_000.0);
        assert_close(store.metric_f64(0, MetricTagId::HttpReqReceiving), 50_000.0);
        assert_close(
            store.metric_f64(0, MetricTagId::HttpReqDuration),
            1_000_000.0,
        );

        // The zero-filled phases are real, present zeros now, so the
        // overhead sum is a present 0 rather than fabricated absence.
        assert_close(
            store.metric_f64(0, MetricTagId::HttpReqConnectionOverhead),
            0.0,
        );
        // Total still sums the present phases (sending+waiting+receiving);
        // the zero-filled phases contribute nothing numerically.
        assert_close(store.metric_f64(0, MetricTagId::HttpReqTotal), 1_000_000.0);
    }

    // A connection that never got far enough to establish reuse status at
    // all (e.g. a dropped/failed connection before any phase timing was
    // captured) must not be zero-filled -- only the "reused connection, phase
    // genuinely skipped" case gets a fabricated 0. Here `connection_reused`
    // itself is `None`, so the phases stay absent.
    #[test]
    fn http_trace_phases_stay_absent_when_reuse_status_unknown() {
        let mut accumulator = MetricsAccumulator::new();
        let mut record = RecordIngest::minimal(0, 10_000_000, Phase::Profiling);
        record.first_token_ns = Some(1_000_000);
        record.tokens.output = Some(1);
        record.http = RequestTrace {
            blocked_ns: None,
            dns_lookup_ns: None,
            connecting_ns: None,
            sending_ns: Some(50_000),
            waiting_ns: Some(900_000),
            receiving_ns: Some(50_000),
            duration_ns: Some(1_000_000),
            connection_reused: None,
            ..RequestTrace::default()
        };
        accumulator.process_record(&record);

        let store = accumulator.column_store();
        assert_eq!(store.metric_f64(0, MetricTagId::HttpReqBlocked), None);
        assert_eq!(store.metric_f64(0, MetricTagId::HttpReqDnsLookup), None);
        assert_eq!(store.metric_f64(0, MetricTagId::HttpReqConnecting), None);
        assert_eq!(
            store.metric_f64(0, MetricTagId::HttpReqConnectionOverhead),
            None
        );
    }

    #[test]
    fn timeslices_keep_both_memberships_on_rounded_epoch_boundaries() {
        // 7 ms is not a multiple of the f64 spacing at epoch nanoseconds, so
        // rounded slice ends and starts do not always meet.
        const SLICE_NS: i64 = 7_000_000;
        const EPOCH_NS: i64 = 1_798_500_000_123_456_789;
        let mut acc = MetricsAccumulator::with_config(MetricsConfig {
            slice_duration_ns: Some(SLICE_NS),
            ..MetricsConfig::default()
        });
        let starts: Vec<i64> = (0..200_i64)
            // One record on each side of every boundary, one f64 step apart.
            .flat_map(|i| [-256, 0, 256].map(|offset| EPOCH_NS + i * SLICE_NS + offset))
            .collect();
        for (index, &start) in starts.iter().enumerate() {
            let mut rec = RecordIngest::minimal(start, start + 3_000_000, Phase::Profiling);
            rec.request_index = Some(index);
            acc.process_record(&rec);
        }
        let exported = acc.export_results(&ExportContext::phase(Phase::Profiling));

        // The reference is the membership rule itself, applied to every record.
        let first = starts[0] as f64;
        let expected: Vec<f64> = (0..)
            .map(|index| first + f64::from(index) * SLICE_NS as f64)
            .take_while(|&slice_start| slice_start <= (starts[599] + 3_000_000) as f64)
            .map(|slice_start| {
                let slice_end = slice_start + SLICE_NS as f64;
                let members = starts
                    .iter()
                    .filter(|&&start| (start as f64) >= slice_start && (start as f64) < slice_end);
                members.count() as f64
            })
            .filter(|&count| count > 0.0)
            .collect();
        let got: Vec<f64> = exported
            .timeslices
            .iter()
            .filter_map(|slice| {
                slice.metrics[MetricTagId::CompletedRequestCount.as_str()].finite_value()
            })
            .collect();
        assert_eq!(got, expected);
    }
}
