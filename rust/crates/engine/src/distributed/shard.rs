// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Records-shard capture and serializable partitions.
//!
//! A [`RecordsShard`] captures a worker group's completed records locally and exports a
//! serializable [`RecordsShardPartition`] at a phase boundary. The controller
//! merges every worker group partition into the final report.
//!
//! Two partition forms, because two properties are wanted:
//!
//! - [`RecordsShardPartition`] carries the worker group's raw [`RecordIngest`] records.
//!   The controller re-ingests every worker group's records **in global dispatch-ordinal
//!   order** ([`merge_records_in_global_order`]) — the exact mechanism the
//!   single-process path uses to make its report independent of worker count. This
//!   is the **authoritative, byte-exact** path: because both the numeric columns
//!   (summed in absolute-slot order) and the ragged columns (summed in
//!   ingest/`append_order`) then match a single-worker-group run, the merged report is
//!   byte-identical to the same run executed as one worker group.
//! - [`ColumnStorePartition`] carries a worker group's pre-accumulated [`ColumnStore`]. Its merge
//!   ([`merge_store_partitions`]) is [`ColumnStore::append_store`], **deterministic at a
//!   fixed topology** (the partitions fold in ascending worker-group order). For
//!   row-carrying (exact-fold) stores the merge concatenates rows, so its summaries
//!   match a single-worker-group run only up to the last ULP (floating summation
//!   order); for sketch stores the t-digest percentiles are fold-order-dependent
//!   beyond that — measured spread 7.34e-3 relative at p50, compression 500.
//!   It is the cheap live/summary form;
//!   the byte-exact report uses [`RecordsShardPartition`].
//!
//! Both wire forms use MessagePack: a self-describing binary format that preserves
//! the NaN/`+inf` sentinels JSON cannot and round-trips the untagged `MetricValue`
//! encoding a non-self-describing format cannot.

use std::fmt::{self, Display, Formatter};

use serde::{Deserialize, Serialize};

use crate::kernel::distributed_hooks::{PartitionSpans, ProfilingWindow};
use aiperf_core::model::distributed::network_rtt::{
    ProbeRttSummary, WorkerGroupRttInput, pool_network_rtt_by_host,
};
use aiperf_core::model::metrics::accumulator::{
    ErrorSummaryEntry, ErrorSummaryKey, MetricsConfig, MetricsMergeError, check_worker_group_rtt,
};
use aiperf_core::model::metrics::ingest::RecordIngest;
use aiperf_core::model::metrics::value::MetricValue;
use aiperf_core::model::report::metric_tag::MetricTagId;
use aiperf_results::metrics::accumulator::MetricsAccumulator;
use aiperf_results::metrics::store::{ColumnStore, is_valid_network_rtt};
use aiperf_workloads::graph::supplement::GraphWorkerGroupSupplement;
use indexmap::IndexMap;
use std::collections::{BTreeMap, BTreeSet};

/// A conflict discovered while deterministically folding store partitions.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum StorePartitionMergeError {
    /// A partition cannot be placed safely on the common run timeline.
    #[error("invalid partition timeline: {0}")]
    Timeline(&'static str),
    /// Worker-local metric supplements disagree.
    #[error(transparent)]
    Metrics(#[from] MetricsMergeError),
    /// GPU telemetry ownership or metadata overlaps across worker groups.
    #[error(transparent)]
    GpuTelemetry(#[from] aiperf_results::gpu_telemetry::GpuMergeError),
    /// A partition's network RTT map names a worker group other than its own,
    /// or carries an invalid RTT or probe summary. Its rows would be stamped
    /// with the owner's RTT, so the merge refuses it rather than misattribute.
    #[error("worker group {worker_group_id} shipped a network RTT that is not its own valid RTT")]
    InvalidPartitionNetworkRtt {
        /// The worker group whose partition carried the invalid RTT.
        worker_group_id: u32,
    },
}

/// One worker group's captured records, ready for global-order re-ingestion by the
/// controller. This is the authoritative, byte-exact records-shard partition.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecordsShardPartition {
    worker_group_id: u32,
    records: Vec<RecordIngest>,
    #[serde(default)]
    graph_supplement: Option<GraphWorkerGroupSupplement>,
    /// This worker group's raw per-device GPU telemetry state
    /// (`union_by_device_key`).
    #[serde(default)]
    gpu_telemetry: aiperf_results::gpu_telemetry::accumulator::GpuTelemetryWireState,
    /// This worker group's observed server-metrics state; endpoints may overlap
    /// other groups.
    #[serde(default)]
    server_metrics: aiperf_results::server_metrics::ServerMetricsWireState,
    /// This worker group's resolved network RTT (ns). The merge stamps each of
    /// these records with the group's effective RTT, so a record is adjusted by
    /// its own host's RTT.
    #[serde(default)]
    network_rtt_ns: Option<f64>,
    /// The probe samples behind a measured `network_rtt_ns`, which the merge
    /// pools across worker groups sharing a host.
    #[serde(default)]
    probe_rtt_summary: Option<ProbeRttSummary>,
    /// This worker group's profiling span dated as UTC epoch nanoseconds through
    /// its own UTC anchor, appended to the positional MessagePack wire.
    #[serde(default)]
    run_span_utc_ns: Option<(i64, i64)>,
    /// Success-only UTC span. Kept after the all-record span on the positional wire.
    #[serde(default)]
    successful_run_span_utc_ns: Option<(i64, i64)>,
    /// Profiling lifecycle window on this group's run-origin timeline, with
    /// that origin's UTC instant, appended after the UTC spans on the positional wire.
    #[serde(default)]
    profiling_window: Option<ProfilingWindow>,
    /// Finalized grading custody, appended to the positional partition wire.
    #[serde(default)]
    accuracy: Option<aiperf_core::model::metrics::accuracy::AccuracyPartition>,
    /// Actual prepared phase width, appended to the positional partition wire.
    #[serde(default)]
    graph_allocation: Option<aiperf_workloads::graph::placement::PreparedGraphAllocation>,
    /// This worker group's finalized media-fetch drain counters: `Some` (even
    /// all-zero) when its media wiring ran and drained, `None` when unwired or
    /// the drain failed to join. Only the primary worker group ever serves, so
    /// only the primary may carry `Some`; the controller fold refuses any other
    /// owner. Appended on the coordinated positional wire after the
    /// graph allocation.
    #[serde(default)]
    media_counters: Option<aiperf_core::model::metrics::report::MediaFetchCounters>,
    /// This worker group's terminal per-phase lifecycle facts, dated by its
    /// run-origin UTC instant: `Some` whenever the run's executor drove a
    /// phase program, even when no profiling window completed. Appended on
    /// the coordinated positional wire after the media counters.
    #[serde(default)]
    phase_lifecycle:
        Option<aiperf_core::model::metrics::phase_lifecycle::TerminalPhaseLifecycleFacts>,
    /// This worker group's terminal errors pre-grouped by configured phase
    /// with retention-invariant first-seen representatives (warmup phases
    /// included). Appended on the coordinated positional wire, after the
    /// lifecycle carrier.
    #[serde(default)]
    phase_errors: Option<Vec<aiperf_core::model::metrics::phase_errors::TerminalPhaseErrorGroup>>,
    /// Primary collector's finalized distributions. Appended after phase errors;
    /// absent on older frames, unwired runs and failed collector joins.
    #[serde(default)]
    media_distributions: Option<aiperf_core::model::metrics::media_fetch::MediaFetchDistributions>,
    /// This worker group's run-level DAG branch counters (the profiling sum),
    /// appended after the media distributions; absent when it ran no DAG.
    #[serde(default)]
    branch_stats: Option<aiperf_core::model::report::report_output::BranchStats>,
}

impl RecordsShardPartition {
    /// Attach the primary collector's finalized measured distributions.
    pub fn with_media_distributions(
        mut self,
        distributions: Option<aiperf_core::model::metrics::media_fetch::MediaFetchDistributions>,
    ) -> Self {
        self.media_distributions = distributions;
        self
    }

    /// Borrow the finalized summaries without pooling or clock rebasing.
    pub fn media_distributions(
        &self,
    ) -> Option<&aiperf_core::model::metrics::media_fetch::MediaFetchDistributions> {
        self.media_distributions.as_ref()
    }

    /// Attach this worker group's run-level DAG branch counters.
    pub fn with_branch_stats(
        mut self,
        branch_stats: Option<aiperf_core::model::report::report_output::BranchStats>,
    ) -> Self {
        self.branch_stats = branch_stats;
        self
    }

    /// This worker group's run-level DAG branch counters, if it ran a DAG.
    pub fn branch_stats(&self) -> Option<aiperf_core::model::report::report_output::BranchStats> {
        self.branch_stats
    }

    /// Attach actual prepared placement width from the runtime producer.
    pub fn with_graph_allocation(
        mut self,
        allocation: Option<aiperf_workloads::graph::placement::PreparedGraphAllocation>,
    ) -> Self {
        self.graph_allocation = allocation;
        self
    }

    /// Actual prepared width carried by this authenticated owner.
    pub fn graph_allocation(
        &self,
    ) -> Option<aiperf_workloads::graph::placement::PreparedGraphAllocation> {
        self.graph_allocation
    }

    /// Attach this worker group's finalized media-fetch drain counters.
    pub fn with_media_counters(
        mut self,
        media_counters: Option<aiperf_core::model::metrics::report::MediaFetchCounters>,
    ) -> Self {
        self.media_counters = media_counters;
        self
    }

    /// This worker group's finalized media-fetch drain counters, if wired and drained.
    pub fn media_counters(
        &self,
    ) -> Option<aiperf_core::model::metrics::report::MediaFetchCounters> {
        self.media_counters
    }

    /// Attach this worker group's terminal phase lifecycle carrier.
    pub fn with_phase_lifecycle(
        mut self,
        phase_lifecycle: Option<
            aiperf_core::model::metrics::phase_lifecycle::TerminalPhaseLifecycleFacts,
        >,
    ) -> Self {
        self.phase_lifecycle = phase_lifecycle;
        self
    }

    /// This worker group's terminal phase lifecycle carrier, if its executor
    /// drove a phase program.
    pub fn phase_lifecycle(
        &self,
    ) -> Option<&aiperf_core::model::metrics::phase_lifecycle::TerminalPhaseLifecycleFacts> {
        self.phase_lifecycle.as_ref()
    }

    /// Attach this worker group's terminal per-phase error groups.
    pub fn with_phase_errors(
        mut self,
        phase_errors: Option<
            Vec<aiperf_core::model::metrics::phase_errors::TerminalPhaseErrorGroup>,
        >,
    ) -> Self {
        self.phase_errors = phase_errors;
        self
    }

    /// This worker group's terminal per-phase error groups, if its executor
    /// drove a phase program.
    pub fn phase_errors(
        &self,
    ) -> Option<&[aiperf_core::model::metrics::phase_errors::TerminalPhaseErrorGroup]> {
        self.phase_errors.as_deref()
    }

    /// Attach finalized accuracy results to this authenticated partition.
    pub fn with_accuracy(
        mut self,
        accuracy: Option<aiperf_core::model::metrics::accuracy::AccuracyPartition>,
    ) -> Self {
        self.accuracy = accuracy;
        self
    }

    /// Borrow this worker group's finalized accuracy results.
    pub fn accuracy(&self) -> Option<&aiperf_core::model::metrics::accuracy::AccuracyPartition> {
        self.accuracy.as_ref()
    }

    /// Wraps a worker group's captured records as its partition.
    pub fn new(worker_group_id: u32, records: Vec<RecordIngest>) -> Self {
        Self {
            worker_group_id,
            records,
            graph_supplement: None,
            graph_allocation: None,
            media_counters: None,
            phase_lifecycle: None,
            phase_errors: None,
            media_distributions: None,
            branch_stats: None,
            accuracy: None,
            gpu_telemetry:
                aiperf_results::gpu_telemetry::accumulator::GpuTelemetryWireState::default(),
            server_metrics: aiperf_results::server_metrics::ServerMetricsWireState::default(),
            network_rtt_ns: None,
            probe_rtt_summary: None,
            run_span_utc_ns: None,
            successful_run_span_utc_ns: None,
            profiling_window: None,
        }
    }

    /// This worker group's UTC-dated profiling span, if any.
    pub fn run_span_utc_ns(&self) -> Option<(i64, i64)> {
        self.run_span_utc_ns
    }

    /// This group's successful-request UTC profiling span.
    pub fn successful_run_span_utc_ns(&self) -> Option<(i64, i64)> {
        self.successful_run_span_utc_ns
    }

    /// Attach this worker group's profiling spans and lifecycle window.
    pub fn with_spans(mut self, spans: PartitionSpans) -> Self {
        let PartitionSpans {
            run_span_utc_ns,
            successful_run_span_utc_ns,
            profiling_window,
        } = spans;
        self.run_span_utc_ns = run_span_utc_ns;
        self.successful_run_span_utc_ns = successful_run_span_utc_ns;
        self.profiling_window = profiling_window;
        self
    }

    /// This group's profiling lifecycle window and its run origin.
    pub fn profiling_window(&self) -> Option<ProfilingWindow> {
        self.profiling_window
    }

    /// Attach this worker group's resolved network RTT (ns), if any.
    pub fn with_network_rtt_ns(mut self, network_rtt_ns: Option<f64>) -> Self {
        self.network_rtt_ns = network_rtt_ns;
        self
    }

    /// This worker group's resolved network RTT (ns), if any.
    pub fn network_rtt_ns(&self) -> Option<f64> {
        self.network_rtt_ns
    }

    /// Attach the probe samples behind a measured network RTT, if any.
    pub fn with_probe_rtt_summary(mut self, probe_rtt_summary: Option<ProbeRttSummary>) -> Self {
        self.probe_rtt_summary = probe_rtt_summary;
        self
    }

    /// The probe samples behind this worker group's measured network RTT, if any.
    #[cfg(test)]
    pub fn probe_rtt_summary(&self) -> Option<&ProbeRttSummary> {
        self.probe_rtt_summary.as_ref()
    }

    /// Whether the carried RTT, if any, is finite and positive, and a carried
    /// probe summary is valid and accompanies an RTT. The controller refuses a
    /// partition that fails this at admission.
    pub fn has_valid_network_rtt(&self) -> bool {
        self.network_rtt_ns.is_none_or(is_valid_network_rtt)
            && has_valid_probe_rtt_summary(self.probe_rtt_summary.as_ref(), self.network_rtt_ns)
    }

    /// Attach this worker group's raw per-device GPU telemetry state.
    pub fn with_gpu_telemetry(
        mut self,
        gpu_telemetry: aiperf_results::gpu_telemetry::accumulator::GpuTelemetryWireState,
    ) -> Self {
        self.gpu_telemetry = gpu_telemetry;
        self
    }

    /// Borrows this worker group's raw per-device GPU telemetry state.
    pub fn gpu_telemetry(
        &self,
    ) -> &aiperf_results::gpu_telemetry::accumulator::GpuTelemetryWireState {
        &self.gpu_telemetry
    }

    /// Attach this worker group's observed server-metrics state; endpoints may
    /// overlap other groups.
    pub fn with_server_metrics(
        mut self,
        server_metrics: aiperf_results::server_metrics::ServerMetricsWireState,
    ) -> Self {
        self.server_metrics = server_metrics;
        self
    }

    /// Borrows this worker group's server-metrics state.
    pub fn server_metrics(&self) -> &aiperf_results::server_metrics::ServerMetricsWireState {
        &self.server_metrics
    }

    /// Attach the bounded replay facts produced by this graph worker group. These facts are
    /// folded only by the controller after every terminal partition arrives.
    pub fn with_graph_supplement(mut self, supplement: GraphWorkerGroupSupplement) -> Self {
        self.graph_supplement = Some(supplement);
        self
    }

    /// The identifier of the worker group that produced this partition.
    pub fn worker_group_id(&self) -> u32 {
        self.worker_group_id
    }

    /// Borrows the captured records.
    pub fn records(&self) -> &[RecordIngest] {
        &self.records
    }

    /// Consumes the partition, returning the owned records.
    pub fn into_records(self) -> Vec<RecordIngest> {
        self.records
    }

    /// Borrows the graph replay facts carried with this terminal partition.
    pub fn graph_supplement(&self) -> Option<&GraphWorkerGroupSupplement> {
        self.graph_supplement.as_ref()
    }

    /// The number of captured records.
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Whether the worker group captured no records.
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Serializes to the MessagePack wire form.
    pub fn to_bytes(&self) -> Result<Vec<u8>, PartitionCodecError> {
        rmp_serde::to_vec(self).map_err(|error| PartitionCodecError::Encode(error.to_string()))
    }

    /// Deserializes from the MessagePack wire form.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PartitionCodecError> {
        rmp_serde::from_slice(bytes).map_err(|error| PartitionCodecError::Decode(error.to_string()))
    }
}

/// One partition's run-origin UTC instant for timeline placement: the
/// profiling window's origin, or — when no completed profiling window shipped
/// (graph runs, warmup-only or cancelled-before-profiling runs) — the
/// terminal phase lifecycle carrier's origin. A partition whose window and
/// carrier disagree about their shared run origin is corrupt: its rows and
/// lifecycle bounds would shift by different deltas, so the merge refuses it
/// rather than guess.
fn partition_origin_utc_ns(
    window: Option<ProfilingWindow>,
    lifecycle: Option<&aiperf_core::model::metrics::phase_lifecycle::TerminalPhaseLifecycleFacts>,
) -> Result<Option<i64>, &'static str> {
    match (window, lifecycle) {
        (Some(window), Some(lifecycle)) => match (window.origin_utc_ns, lifecycle.origin_utc_ns) {
            (Some(window_origin), Some(carrier_origin)) if window_origin != carrier_origin => Err(
                "partition origin conflict between profiling window and phase lifecycle carrier",
            ),
            (Some(window_origin), Some(_)) => Ok(Some(window_origin)),
            // A present-but-undated window beside a dated carrier (or the
            // reverse) contradicts the member's own dating: its rows and
            // lifecycle bounds would shift by different deltas.
            (Some(_), None) => {
                Err("dated profiling window beside an undated phase lifecycle carrier")
            }
            (None, Some(_)) => {
                Err("undated profiling window beside a dated phase lifecycle carrier")
            }
            (None, None) => Ok(None),
        },
        // A phase-less partition (request-replay) ships no carrier; its
        // window origin, when dated, is its own authority.
        (Some(window), None) => Ok(window.origin_utc_ns),
        // A graph partition ships no completed window; the carrier's origin
        // dates its rows.
        (None, Some(lifecycle)) => Ok(lifecycle.origin_utc_ns),
        (None, None) => Ok(None),
    }
}

fn timeline_delta(origin: Option<i64>, reference: Option<i64>) -> Result<i64, &'static str> {
    match (origin, reference) {
        (Some(origin), Some(reference)) => {
            origin.checked_sub(reference).ok_or("origin delta overflow")
        }
        (None, Some(_)) => Err("undated partition beside a dated origin"),
        (_, None) => Ok(0),
    }
}

/// Merges every worker group's records into one accumulator for the final report.
///
/// Each record carries the **global cumulative dispatch ordinal**
/// ([`request_index`](RecordIngest::request_index)) the per-worker-group issuer stamped — the
/// exact absolute slot a single-worker-group run assigns (warmup block `[0, W)`, then
/// profiling `[W, W+P)`), because the worker group adds its phase's global base to its
/// phase-local index. Records are re-ingested in ascending ordinal order, so both
/// surviving-record placement and ragged `append_order` match a single-worker-group run: the
/// summary is byte-identical to the same records accumulated as one worker group. Each record's
/// row is stamped with its own partition's effective network RTT (groups interleave by ordinal,
/// so the RTT must travel per record; measured RTTs of groups sharing a host are pooled first,
/// see `effective_network_rtts`), and every group's effective RTT is recorded in the merged
/// per-group map. Injected side-channel scalars are applied by the caller.
///
/// This is the RETAINED-record merge, and it relies on `request_index` being both the
/// store placement slot and the run-wide ordinal — which holds only on that path, where
/// the issuer stamps the same value into both fields. A fold-and-drop shard deliberately
/// breaks that equality, keeping `request_index` dense and store-local (`0..N_shard`) so
/// shard stores concatenate, and carrying the run-wide value in `global_dispatch_index`
/// alone. Such a partition cannot be merged here: `W` shards would each claim store slot
/// 0, and [`MetricsAccumulator::process_record`] places at `request_index`.
///
/// So the two fields are checked for agreement before anything is placed, and a
/// disagreement is a typed [`RecordsMergeError::OrdinalDisagreement`] rather than a
/// duplicate-slot panic or, worse, a report silently ordered by store row. After
/// validating and sorting these incoming ordinals, the merge assigns dense storage
/// rows; the run-wide ordinal remains in `global_dispatch_index`.
///
/// Every surviving record must have a unique ordinal. Phase cancellation can leave
/// gaps, so sorted survivors are placed in dense storage rows while retaining their
/// `global_dispatch_index`. Validation before placement rejects missing or duplicate
/// ordinals from [`RecordsShardPartition::from_bytes`] without a duplicate-slot panic;
/// dense placement avoids O(max-ordinal) allocation.
pub fn merge_records_in_global_order(
    config: MetricsConfig,
    partitions: Vec<RecordsShardPartition>,
) -> Result<MetricsAccumulator, RecordsMergeError> {
    let mut accumulator = MetricsAccumulator::with_config(config);
    let effective = install_records_network_rtts(&mut accumulator, &partitions)?;
    // Resolve every partition's run origin (profiling window or terminal
    // lifecycle carrier) before any row moves, so a within-partition origin
    // conflict fails the merge before anything shifts.
    let origins = partitions
        .iter()
        .map(|partition| {
            partition_origin_utc_ns(partition.profiling_window(), partition.phase_lifecycle())
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(RecordsMergeError::Timeline)?;
    let reference = origins.iter().flatten().min().copied();
    let mut records: Vec<(RecordIngest, Option<f64>)> = Vec::new();
    for (partition, origin) in partitions.into_iter().zip(origins) {
        let delta = timeline_delta(origin, reference).map_err(RecordsMergeError::Timeline)?;
        let network_rtt_ns = effective.get(&partition.worker_group_id).copied();
        for mut record in partition.into_records() {
            record
                .shift_timeline(delta)
                .ok_or(RecordsMergeError::Timeline("record timestamp overflow"))?;
            records.push((record, network_rtt_ns));
        }
    }

    let mut seen = BTreeSet::new();
    for (record, _) in &records {
        if let (Some(row), Some(global)) = (record.request_index, record.global_dispatch_index)
            && row != global
        {
            return Err(RecordsMergeError::OrdinalDisagreement {
                request_index: row,
                global_dispatch_index: global,
            });
        }
        match record.request_index {
            Some(ordinal) => {
                if !seen.insert(ordinal) {
                    return Err(RecordsMergeError::DuplicateOrdinal(ordinal));
                }
            }
            None => return Err(RecordsMergeError::MissingOrdinal),
        }
    }

    // Cancelled turns leave gaps in dispatch ordinals. Sort by the original
    // ordinal, then place survivors densely without changing their global identity
    // or allocating storage proportional to an untrusted maximum ordinal.
    records.sort_by_key(|(record, _)| record.request_index);

    for (row, (mut record, network_rtt_ns)) in records.into_iter().enumerate() {
        record.request_index = Some(row);
        accumulator.process_record(&record);
        if let Some(rtt_ns) = network_rtt_ns {
            accumulator.stamp_row_network_rtt(row, rtt_ns);
        }
    }
    Ok(accumulator)
}

/// Resolves every records partition's effective (host-pooled) network RTT and
/// installs it in the merged per-group map before any record is placed, so a
/// conflict leaves nothing half-merged. Returns the effective RTT per group.
fn install_records_network_rtts(
    accumulator: &mut MetricsAccumulator,
    partitions: &[RecordsShardPartition],
) -> Result<BTreeMap<u32, f64>, RecordsMergeError> {
    let effective = effective_network_rtts(partitions.iter().filter_map(|partition| {
        partition.network_rtt_ns.map(|rtt_ns| {
            (
                partition.worker_group_id,
                rtt_ns,
                partition.probe_rtt_summary.as_ref(),
            )
        })
    }))
    .map_err(RecordsMergeError::NetworkRtt)?;
    for (worker_group_id, rtt_ns) in &effective {
        accumulator
            .record_worker_group_network_rtt(*worker_group_id, *rtt_ns)
            .map_err(RecordsMergeError::NetworkRtt)?;
    }
    Ok(effective)
}

/// Each worker group's effective network RTT (ns) for one merge.
///
/// `groups` yields `(worker_group_id, shipped RTT, probe summary)` per
/// partition RTT entry. Invalid RTTs are skipped, like every other RTT
/// consumer. One group carrying two different RTTs or probe summaries is a
/// duplicated or corrupted partition and is refused. Measured RTTs of groups
/// sharing a host are then pooled ([`pool_network_rtt_by_host`]); every other
/// group keeps its shipped RTT. Host names are logged at debug only and never
/// reach an artifact.
///
/// # Errors
///
/// [`MetricsMergeError::DuplicateWorkerGroupNetworkRtt`] on a conflict.
fn effective_network_rtts<'a>(
    groups: impl IntoIterator<Item = (u32, f64, Option<&'a ProbeRttSummary>)>,
) -> Result<BTreeMap<u32, f64>, MetricsMergeError> {
    let mut shipped = BTreeMap::new();
    let mut inputs: BTreeMap<u32, WorkerGroupRttInput<'a>> = BTreeMap::new();
    for (worker_group_id, rtt_ns, probe_summary) in groups {
        if !is_valid_network_rtt(rtt_ns) {
            continue;
        }
        check_worker_group_rtt(&shipped, worker_group_id, rtt_ns)?;
        if inputs
            .get(&worker_group_id)
            .is_some_and(|existing| existing.probe_summary != probe_summary)
        {
            return Err(MetricsMergeError::DuplicateWorkerGroupNetworkRtt { worker_group_id });
        }
        shipped.insert(worker_group_id, rtt_ns);
        inputs.insert(
            worker_group_id,
            WorkerGroupRttInput {
                rtt_ns,
                probe_summary,
            },
        );
    }
    let pooled = pool_network_rtt_by_host(&inputs);
    for (host, worker_groups) in &pooled.pooled_worker_groups_by_host {
        let rtt_ns = worker_groups
            .first()
            .and_then(|worker_group_id| pooled.rtt_ns_by_worker_group.get(worker_group_id));
        tracing::debug!(
            host = %host,
            worker_groups = ?worker_groups,
            pooled_rtt_ns = ?rtt_ns,
            "pooled measured network RTT across worker groups sharing a host"
        );
    }
    if !pooled.pooled_worker_groups_by_host.is_empty() {
        tracing::info!(
            hosts = pooled.pooled_worker_groups_by_host.len(),
            worker_groups = pooled
                .pooled_worker_groups_by_host
                .values()
                .map(Vec::len)
                .sum::<usize>(),
            "pooled measured network RTT by host; worker groups sharing a host adjust by one RTT"
        );
    }
    Ok(pooled.rtt_ns_by_worker_group)
}

/// Whether a carried probe summary, if any, is valid and accompanies a
/// shipped RTT. Admission checks it so pooling only sees trustworthy input.
fn has_valid_probe_rtt_summary(
    probe_rtt_summary: Option<&ProbeRttSummary>,
    network_rtt_ns: Option<f64>,
) -> bool {
    probe_rtt_summary.is_none_or(|summary| summary.is_valid() && network_rtt_ns.is_some())
}

/// Merges every worker group's records by **dense re-numbering**, for graph-mode distributed
/// where worker groups cannot pre-tile a global dispatch ordinal.
///
/// The byte-exact sibling [`merge_records_in_global_order`] requires every record's
/// [`request_index`](RecordIngest::request_index) to already be a permutation of
/// `0..total` — the absolute slot a single-worker-group run assigns. Graph worker groups cannot
/// supply that: each worker group stamps a **local** `request_index` (`0..N` per worker group,
/// ordered by wall-clock start), so the ordinals collide across worker groups. This merge
/// instead concatenates the worker groups' records in ascending `worker_group_id` order and assigns a
/// fresh dense global slot to each, preserving every worker group's own start-time order
/// through the local index it stamped.
///
/// This is **numerically correct**. `request_index` only selects which absolute
/// column slot a record occupies in the store — it never feeds a metric formula — and
/// phase separation rides each record's [`phase`](RecordIngest::phase) field, not its
/// slot (see [`ExportContext`](aiperf_core::model::metrics::window::ExportContext): "phase
/// masks are authoritative over wall-clock bounds"). So re-numbering can neither move
/// a record between phases nor change any per-record value; it only changes which
/// store column the record lands in.
///
/// It is **deterministic-per-topology, not byte-identical** to a single-worker-group run.
/// Because concatenation interleaves the worker groups' records in a different order than a
/// single worker group's dispatch sequence, the order-sensitive floating-point reductions sum
/// in a different order and can disagree in the last ULP. Sorting the partitions by
/// `worker_group_id` makes the output independent of partition arrival order, so at a fixed
/// topology the result is bit-stable. Any set of records renumbers into a dense `0..total`,
/// so there is no permutation precondition to reject; the only failure is one worker group
/// shipping two partitions with different network RTTs. Each record's row is stamped with
/// its own partition's effective (host-pooled) RTT (not a trailing "stamp everything
/// unstamped" pass, which would hand an RTT-less partition's rows to the next group's RTT).
pub fn merge_records_by_concatenation(
    config: MetricsConfig,
    mut partitions: Vec<RecordsShardPartition>,
) -> Result<MetricsAccumulator, RecordsMergeError> {
    // Deterministic regardless of arrival order: concatenate in ascending worker_group_id.
    partitions.sort_by_key(RecordsShardPartition::worker_group_id);
    let mut accumulator = MetricsAccumulator::with_config(config);
    let effective = install_records_network_rtts(&mut accumulator, &partitions)?;
    let origins = partitions
        .iter()
        .map(|partition| {
            partition_origin_utc_ns(partition.profiling_window(), partition.phase_lifecycle())
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(RecordsMergeError::Timeline)?;
    let reference = origins.iter().flatten().min().copied();
    let mut slot = 0usize;
    for (partition, origin) in partitions.into_iter().zip(origins) {
        let delta = timeline_delta(origin, reference).map_err(RecordsMergeError::Timeline)?;
        let network_rtt_ns = effective.get(&partition.worker_group_id).copied();
        // Preserve each worker group's own (start-time) order via the local request_index it
        // stamped, then assign the dense global slot.
        let mut records = partition.into_records();
        records.sort_by_key(|record| record.request_index);
        for mut record in records {
            record
                .shift_timeline(delta)
                .ok_or(RecordsMergeError::Timeline("record timestamp overflow"))?;
            record.request_index = Some(slot);
            accumulator.process_record(&record);
            if let Some(rtt_ns) = network_rtt_ns {
                accumulator.stamp_row_network_rtt(slot, rtt_ns);
            }
            slot += 1;
        }
    }
    Ok(accumulator)
}

/// Error merging worker group records: dispatch ordinals were missing, duplicated,
/// or inconsistent, or partition timeline/network RTT metadata prevented re-ingestion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecordsMergeError {
    /// A partition cannot be placed safely on the common run timeline.
    Timeline(&'static str),
    /// One worker group shipped partitions with two different network RTTs.
    NetworkRtt(MetricsMergeError),
    /// A record carried no global dispatch ordinal.
    MissingOrdinal,
    /// Two records claimed the same global ordinal.
    DuplicateOrdinal(usize),
    /// A record's store row disagreed with its run-wide dispatch ordinal, so the
    /// partition is fold-shaped and cannot be merged by the retained-record path.
    OrdinalDisagreement {
        /// The store placement slot.
        request_index: usize,
        /// The run-wide dispatch ordinal.
        global_dispatch_index: usize,
    },
}

impl Display for RecordsMergeError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Timeline(error) => write!(f, "invalid partition timeline: {error}"),
            Self::NetworkRtt(error) => write!(f, "{error}"),
            Self::MissingOrdinal => write!(
                f,
                "a worker group record carried no global dispatch ordinal"
            ),
            Self::DuplicateOrdinal(ordinal) => {
                write!(
                    f,
                    "two worker group records claimed global ordinal {ordinal}"
                )
            }
            Self::OrdinalDisagreement {
                request_index,
                global_dispatch_index,
            } => write!(
                f,
                "worker group record store row {request_index} disagrees with run-wide ordinal \
                 {global_dispatch_index}; a fold-and-drop partition cannot be merged by \
                 the retained-record path"
            ),
        }
    }
}

impl std::error::Error for RecordsMergeError {}

/// Captures a worker group's completed records as a serializable, mergeable partition.
pub trait RecordsShard {
    /// Captures one completed record into this shard.
    fn capture(&mut self, record: RecordIngest);

    /// Exports the shard's captured records as its partition.
    fn export_partition(&self) -> RecordsShardPartition;

    /// The identifier of the worker group this shard belongs to.
    fn worker_group_id(&self) -> u32;
}

/// One worker group's in-process record buffer.
#[derive(Debug)]
pub struct DirectRecordsShard {
    worker_group_id: u32,
    records: Vec<RecordIngest>,
}

impl DirectRecordsShard {
    /// Builds an empty shard for `worker_group_id`.
    #[cfg(any(test, feature = "test-util"))]
    pub fn new(worker_group_id: u32) -> Self {
        Self {
            worker_group_id,
            records: Vec::new(),
        }
    }

    /// Whether the shard has captured no records.
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
}

impl RecordsShard for DirectRecordsShard {
    fn capture(&mut self, record: RecordIngest) {
        self.records.push(record);
    }

    fn export_partition(&self) -> RecordsShardPartition {
        RecordsShardPartition::new(self.worker_group_id, self.records.clone())
    }

    fn worker_group_id(&self) -> u32 {
        self.worker_group_id
    }
}

/// One worker group's pre-accumulated column store for summary shipping.
///
/// Merge ([`merge_store_partitions`]) is [`ColumnStore::append_store`]:
/// deterministic at a fixed topology. It concatenates rows, so its summaries match
/// a single-worker-group run only up to floating-point summation order; the byte-exact
/// report path is [`RecordsShardPartition`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColumnStorePartition {
    worker_group_id: u32,
    store: ColumnStore,
    #[serde(default)]
    graph_supplement: Option<GraphWorkerGroupSupplement>,
    /// This worker group's run-level injected scalars (GPU energy and friends).
    ///
    /// Dropped by the same `from_column_store` path. `BTreeMap` rather than a
    /// hash map so the encoded bytes are key-ordered and therefore stable.
    #[serde(default)]
    injected_scalars: BTreeMap<MetricTagId, MetricValue>,
    /// This worker group's grouped profiling-phase error counts
    /// (`grouped_error_detail`, `sum_by_key`).
    ///
    /// The raw records a `RecordsShardPartition` carries have error messages;
    /// a `ColumnStorePartition` folds them away into columns before shipping,
    /// so the messages must be carried alongside as their own summary.
    #[serde(default)]
    error_summary: IndexMap<ErrorSummaryKey, ErrorSummaryEntry>,
    /// This worker group's raw per-device GPU telemetry state
    /// (`union_by_device_key`). Not derivable from the column store, so
    /// it is attached by the caller the same way `error_summary` is.
    #[serde(default)]
    gpu_telemetry: aiperf_results::gpu_telemetry::accumulator::GpuTelemetryWireState,
    /// This worker group's observed server-metrics state; endpoints may overlap
    /// other groups.
    #[serde(default)]
    server_metrics: aiperf_results::server_metrics::ServerMetricsWireState,
    /// Network RTT (ns) per worker group whose rows this partition holds; a
    /// worker group's own leaf partition carries at most its own entry.
    ///
    /// A worker group ships its rows unstamped: the controller merge stamps
    /// each partition's rows with the group's effective (host-pooled) RTT and
    /// installs the effective map, which `from_column_store` cannot recover
    /// from columns.
    #[serde(default)]
    network_rtt_by_worker_group: BTreeMap<u32, f64>,
    /// The probe samples behind this worker group's measured network RTT,
    /// pooled across groups sharing a host.
    #[serde(default)]
    probe_rtt_summary: Option<ProbeRttSummary>,
    /// This worker group's profiling span dated as UTC epoch nanoseconds through
    /// its own UTC anchor, appended to the positional MessagePack wire.
    #[serde(default)]
    run_span_utc_ns: Option<(i64, i64)>,
    /// Success-only UTC span. Kept after the all-record span on the positional wire.
    #[serde(default)]
    successful_run_span_utc_ns: Option<(i64, i64)>,
    /// Profiling lifecycle window on this group's run-origin timeline, with
    /// that origin's UTC instant, appended after the UTC spans on the positional wire.
    #[serde(default)]
    profiling_window: Option<ProfilingWindow>,
    /// Finalized grading custody, appended to the positional partition wire.
    #[serde(default)]
    accuracy: Option<aiperf_core::model::metrics::accuracy::AccuracyPartition>,
    /// Actual prepared phase width, appended to the positional partition wire.
    #[serde(default)]
    graph_allocation: Option<aiperf_workloads::graph::placement::PreparedGraphAllocation>,
    /// This worker group's finalized media-fetch drain counters: `Some` (even
    /// all-zero) when its media wiring ran and drained, `None` when unwired or
    /// the drain failed to join. Only the primary worker group ever serves, so
    /// only the primary may carry `Some`; the controller fold refuses any other
    /// owner. Appended on the coordinated positional wire after the
    /// graph allocation.
    #[serde(default)]
    media_counters: Option<aiperf_core::model::metrics::report::MediaFetchCounters>,
    /// This worker group's terminal per-phase lifecycle facts, dated by its
    /// run-origin UTC instant: `Some` whenever the run's executor drove a
    /// phase program, even when no profiling window completed. Appended on
    /// the coordinated positional wire after the media counters.
    #[serde(default)]
    phase_lifecycle:
        Option<aiperf_core::model::metrics::phase_lifecycle::TerminalPhaseLifecycleFacts>,
    /// This worker group's terminal errors pre-grouped by configured phase
    /// with retention-invariant first-seen representatives (warmup phases
    /// included). Appended on the coordinated positional wire, after the
    /// lifecycle carrier.
    #[serde(default)]
    phase_errors: Option<Vec<aiperf_core::model::metrics::phase_errors::TerminalPhaseErrorGroup>>,
    /// Primary collector's finalized distributions. Appended after phase errors;
    /// absent on older frames, unwired runs and failed collector joins.
    #[serde(default)]
    media_distributions: Option<aiperf_core::model::metrics::media_fetch::MediaFetchDistributions>,
    /// This worker group's run-level DAG branch counters (the profiling sum),
    /// appended after the media distributions; absent when it ran no DAG.
    #[serde(default)]
    branch_stats: Option<aiperf_core::model::report::report_output::BranchStats>,
}

impl ColumnStorePartition {
    /// Attach the primary collector's finalized measured distributions.
    pub fn with_media_distributions(
        mut self,
        distributions: Option<aiperf_core::model::metrics::media_fetch::MediaFetchDistributions>,
    ) -> Self {
        self.media_distributions = distributions;
        self
    }

    /// Borrow the finalized summaries without pooling or clock rebasing.
    pub fn media_distributions(
        &self,
    ) -> Option<&aiperf_core::model::metrics::media_fetch::MediaFetchDistributions> {
        self.media_distributions.as_ref()
    }

    /// Attach this worker group's run-level DAG branch counters.
    pub fn with_branch_stats(
        mut self,
        branch_stats: Option<aiperf_core::model::report::report_output::BranchStats>,
    ) -> Self {
        self.branch_stats = branch_stats;
        self
    }

    /// This worker group's run-level DAG branch counters, if it ran a DAG.
    pub fn branch_stats(&self) -> Option<aiperf_core::model::report::report_output::BranchStats> {
        self.branch_stats
    }

    /// Attach actual prepared placement width from the runtime producer.
    pub fn with_graph_allocation(
        mut self,
        allocation: Option<aiperf_workloads::graph::placement::PreparedGraphAllocation>,
    ) -> Self {
        self.graph_allocation = allocation;
        self
    }

    /// Actual prepared width carried by this authenticated owner.
    pub fn graph_allocation(
        &self,
    ) -> Option<aiperf_workloads::graph::placement::PreparedGraphAllocation> {
        self.graph_allocation
    }

    /// Attach this worker group's finalized media-fetch drain counters.
    pub fn with_media_counters(
        mut self,
        media_counters: Option<aiperf_core::model::metrics::report::MediaFetchCounters>,
    ) -> Self {
        self.media_counters = media_counters;
        self
    }

    /// This worker group's finalized media-fetch drain counters, if wired and drained.
    pub fn media_counters(
        &self,
    ) -> Option<aiperf_core::model::metrics::report::MediaFetchCounters> {
        self.media_counters
    }

    /// Attach this worker group's terminal phase lifecycle carrier.
    pub fn with_phase_lifecycle(
        mut self,
        phase_lifecycle: Option<
            aiperf_core::model::metrics::phase_lifecycle::TerminalPhaseLifecycleFacts,
        >,
    ) -> Self {
        self.phase_lifecycle = phase_lifecycle;
        self
    }

    /// This worker group's terminal phase lifecycle carrier, if its executor
    /// drove a phase program.
    pub fn phase_lifecycle(
        &self,
    ) -> Option<&aiperf_core::model::metrics::phase_lifecycle::TerminalPhaseLifecycleFacts> {
        self.phase_lifecycle.as_ref()
    }

    /// Attach this worker group's terminal per-phase error groups.
    pub fn with_phase_errors(
        mut self,
        phase_errors: Option<
            Vec<aiperf_core::model::metrics::phase_errors::TerminalPhaseErrorGroup>,
        >,
    ) -> Self {
        self.phase_errors = phase_errors;
        self
    }

    /// This worker group's terminal per-phase error groups, if its executor
    /// drove a phase program.
    pub fn phase_errors(
        &self,
    ) -> Option<&[aiperf_core::model::metrics::phase_errors::TerminalPhaseErrorGroup]> {
        self.phase_errors.as_deref()
    }

    /// Attach finalized accuracy results to this authenticated partition.
    pub fn with_accuracy(
        mut self,
        accuracy: Option<aiperf_core::model::metrics::accuracy::AccuracyPartition>,
    ) -> Self {
        self.accuracy = accuracy;
        self
    }

    /// Borrow this worker group's finalized accuracy results.
    pub fn accuracy(&self) -> Option<&aiperf_core::model::metrics::accuracy::AccuracyPartition> {
        self.accuracy.as_ref()
    }

    /// Wraps a worker group's populated column store as its terminal partition.
    ///
    /// This constructor is the terminal ship: the store's sketch digests are
    /// flushed to their compact stable form first,
    /// so the wire carries committed centroids only.
    /// The flush is value-neutral for the shipped snapshot: quantile queries
    /// already evaluate the flushed form on a clone, and the exact
    /// count/sum/min/max/std scalars are untouched. Multi-partition fold
    /// trajectories are flush-point sensitive in the digest approximation
    /// (fold trajectories over gapped populations are approximate in the
    /// digest). Mid-run snapshots that must resume exactly from the pending
    /// buffer are built with [`Self::from_accumulator`], which does not flush;
    /// serialization itself never flushes.
    pub fn from_store(worker_group_id: u32, store: ColumnStore) -> Self {
        let mut store = store;
        store.compress_sketches();
        Self {
            worker_group_id,
            store,
            graph_supplement: None,
            graph_allocation: None,
            media_counters: None,
            phase_lifecycle: None,
            phase_errors: None,
            media_distributions: None,
            branch_stats: None,
            accuracy: None,
            injected_scalars: BTreeMap::new(),
            error_summary: IndexMap::new(),
            gpu_telemetry:
                aiperf_results::gpu_telemetry::accumulator::GpuTelemetryWireState::default(),
            server_metrics: aiperf_results::server_metrics::ServerMetricsWireState::default(),
            network_rtt_by_worker_group: BTreeMap::new(),
            probe_rtt_summary: None,
            run_span_utc_ns: None,
            successful_run_span_utc_ns: None,
            profiling_window: None,
        }
    }

    /// This worker group's UTC-dated profiling span, if any.
    pub fn run_span_utc_ns(&self) -> Option<(i64, i64)> {
        self.run_span_utc_ns
    }

    /// This group's successful-request UTC profiling span.
    pub fn successful_run_span_utc_ns(&self) -> Option<(i64, i64)> {
        self.successful_run_span_utc_ns
    }

    /// Attach this worker group's profiling spans and lifecycle window.
    pub fn with_spans(mut self, spans: PartitionSpans) -> Self {
        let PartitionSpans {
            run_span_utc_ns,
            successful_run_span_utc_ns,
            profiling_window,
        } = spans;
        self.run_span_utc_ns = run_span_utc_ns;
        self.successful_run_span_utc_ns = successful_run_span_utc_ns;
        self.profiling_window = profiling_window;
        self
    }

    /// This group's profiling lifecycle window and its run origin.
    pub fn profiling_window(&self) -> Option<ProfilingWindow> {
        self.profiling_window
    }

    /// Record this partition's own worker group RTT (ns) in its per-group map.
    ///
    /// The merge stamps `store`'s rows with the group's effective RTT, which is
    /// this value unless the group is pooled with others on its host. `None`
    /// leaves the map unchanged.
    pub fn with_network_rtt_ns(mut self, network_rtt_ns: Option<f64>) -> Self {
        if let Some(rtt_ns) = network_rtt_ns {
            self.network_rtt_by_worker_group
                .insert(self.worker_group_id, rtt_ns);
        }
        self
    }

    /// Network RTT (ns) per worker group whose rows this partition holds.
    pub fn network_rtt_by_worker_group(&self) -> &BTreeMap<u32, f64> {
        &self.network_rtt_by_worker_group
    }

    /// Attach the probe samples behind this worker group's measured RTT, if any.
    pub fn with_probe_rtt_summary(mut self, probe_rtt_summary: Option<ProbeRttSummary>) -> Self {
        self.probe_rtt_summary = probe_rtt_summary;
        self
    }

    /// The probe samples behind this worker group's measured RTT, if any.
    #[cfg(test)]
    pub fn probe_rtt_summary(&self) -> Option<&ProbeRttSummary> {
        self.probe_rtt_summary.as_ref()
    }

    /// Whether a worker group's own leaf partition carries at most its own RTT,
    /// finite and positive, and a carried probe summary is valid and
    /// accompanies that RTT. The controller refuses a partition that fails
    /// this at admission, so one group cannot add or contradict another's RTT.
    pub fn has_valid_own_network_rtt(&self) -> bool {
        self.network_rtt_by_worker_group
            .iter()
            .all(|(worker_group_id, rtt_ns)| {
                *worker_group_id == self.worker_group_id && is_valid_network_rtt(*rtt_ns)
            })
            && has_valid_probe_rtt_summary(
                self.probe_rtt_summary.as_ref(),
                self.network_rtt_by_worker_group
                    .get(&self.worker_group_id)
                    .copied(),
            )
    }

    /// Attach the bounded replay facts produced by this graph worker group.
    pub fn with_graph_supplement(mut self, supplement: GraphWorkerGroupSupplement) -> Self {
        self.graph_supplement = Some(supplement);
        self
    }

    /// Attach this worker group's grouped profiling-phase error summary.
    pub fn with_error_summary(
        mut self,
        error_summary: IndexMap<ErrorSummaryKey, ErrorSummaryEntry>,
    ) -> Self {
        self.error_summary = error_summary;
        self
    }

    /// Attach this worker group's raw per-device GPU telemetry state.
    pub fn with_gpu_telemetry(
        mut self,
        gpu_telemetry: aiperf_results::gpu_telemetry::accumulator::GpuTelemetryWireState,
    ) -> Self {
        self.gpu_telemetry = gpu_telemetry;
        self
    }

    /// Attach this worker group's observed server-metrics state; endpoints may
    /// overlap other groups.
    pub fn with_server_metrics(
        mut self,
        server_metrics: aiperf_results::server_metrics::ServerMetricsWireState,
    ) -> Self {
        self.server_metrics = server_metrics;
        self
    }

    /// Builds an accumulator's store into a partition for `worker_group_id`.
    ///
    /// The store is cloned unflushed: mid-run partitions keep every digest's
    /// exact pending buffer so a resumed digest continues bit-identically.
    /// The terminal ship uses [`Self::from_store`], which flushes
    /// to the compact stable form.
    pub fn from_accumulator(worker_group_id: u32, accumulator: &MetricsAccumulator) -> Self {
        Self {
            worker_group_id,
            store: accumulator.column_store().clone(),
            graph_supplement: None,
            graph_allocation: None,
            media_counters: None,
            phase_lifecycle: None,
            phase_errors: None,
            media_distributions: None,
            branch_stats: None,
            accuracy: None,
            injected_scalars: accumulator.injected_scalars().collect(),
            error_summary: accumulator.error_summary().clone(),
            gpu_telemetry:
                aiperf_results::gpu_telemetry::accumulator::GpuTelemetryWireState::default(),
            server_metrics: aiperf_results::server_metrics::ServerMetricsWireState::default(),
            network_rtt_by_worker_group: accumulator.network_rtt_by_worker_group().clone(),
            probe_rtt_summary: None,
            run_span_utc_ns: None,
            successful_run_span_utc_ns: None,
            profiling_window: None,
        }
    }

    /// The identifier of the worker group that produced this partition.
    pub fn worker_group_id(&self) -> u32 {
        self.worker_group_id
    }

    /// The number of populated request records the partition carries.
    pub fn record_count(&self) -> usize {
        self.store.record_count()
    }

    /// Borrows the underlying column store.
    pub fn store(&self) -> &ColumnStore {
        &self.store
    }

    /// Consumes the partition, returning the owned column store.
    pub fn into_store(self) -> ColumnStore {
        self.store
    }

    /// Borrows the graph replay facts carried with this terminal partition.
    pub fn graph_supplement(&self) -> Option<&GraphWorkerGroupSupplement> {
        self.graph_supplement.as_ref()
    }

    /// Borrows this worker group's raw per-device GPU telemetry state.
    pub fn gpu_telemetry(
        &self,
    ) -> &aiperf_results::gpu_telemetry::accumulator::GpuTelemetryWireState {
        &self.gpu_telemetry
    }

    /// Borrows this worker group's server-metrics state.
    pub fn server_metrics(&self) -> &aiperf_results::server_metrics::ServerMetricsWireState {
        &self.server_metrics
    }

    /// Appends another partition's rows into this one (ascending `worker_group_id` order).
    ///
    /// Network RTT is not handled here: [`merge_store_partitions`] resolves every
    /// group's effective RTT first, stamps each appended row range, and installs
    /// the effective per-group map.
    ///
    /// `injected_scalars` are `ApplyLocallyThenConcat`: each worker group
    /// computed them locally, so a disagreement here means two hosts genuinely
    /// observed different values, which the fold must not paper over with
    /// first-wins. This mirrors `MetricsAccumulator::merge`'s own conflict check.
    fn append(&mut self, other: &ColumnStorePartition) -> Result<(), StorePartitionMergeError> {
        for (tag, value) in &other.injected_scalars {
            if self
                .injected_scalars
                .get(tag)
                .is_some_and(|existing| existing != value)
            {
                return Err(MetricsMergeError::InjectedScalarConflict(*tag).into());
            }
        }
        // Validate GPU ownership before mutating any accumulated state so a
        // conflict cannot leave a partially folded partition behind.
        self.gpu_telemetry.merge(&other.gpu_telemetry)?;

        self.store.append_store(&other.store);
        // Metrics partition supplements fold alongside the columns. Without this only the
        // lowest-numbered worker group's scalars would survive the reduction,
        // which reads as "the other groups reported no GPU energy" rather than
        // as a lost fold.
        for (tag, value) in &other.injected_scalars {
            self.injected_scalars.entry(*tag).or_insert(*value);
        }
        // Same first-seen representative semantics as the accumulator merge.
        for (key, other_entry) in &other.error_summary {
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
        Ok(())
    }

    /// Serializes to the MessagePack wire form.
    pub fn to_bytes(&self) -> Result<Vec<u8>, PartitionCodecError> {
        rmp_serde::to_vec(self).map_err(|error| PartitionCodecError::Encode(error.to_string()))
    }

    /// Deserializes from the MessagePack wire form.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PartitionCodecError> {
        rmp_serde::from_slice(bytes).map_err(|error| PartitionCodecError::Decode(error.to_string()))
    }
}

/// Merges store partitions in ascending `worker_group_id` order into one accumulator.
///
/// The reduction is [`ColumnStore::append_store`]: deterministic at a fixed
/// topology (see [`ColumnStorePartition`] for the byte-parity caveat). Empty input
/// yields an empty accumulator. A [`StorePartitionMergeError`] surfaces a genuine
/// cross-host disagreement in an `ApplyLocallyThenConcat` quantity or an
/// overlapping GPU telemetry owner rather than silently keeping whichever worker
/// group happened to fold first.
pub fn merge_store_partitions(
    config: MetricsConfig,
    mut partitions: Vec<ColumnStorePartition>,
) -> Result<MetricsAccumulator, StorePartitionMergeError> {
    partitions.sort_by_key(ColumnStorePartition::worker_group_id);
    // Each partition's rows are stamped with its own group's RTT, so a map that
    // names any other group would misattribute rows. Admission already refuses
    // such a partition; the merge checks again instead of trusting its caller.
    if let Some(partition) = partitions
        .iter()
        .find(|partition| !partition.has_valid_own_network_rtt())
    {
        return Err(StorePartitionMergeError::InvalidPartitionNetworkRtt {
            worker_group_id: partition.worker_group_id,
        });
    }
    // Resolve every group's effective (host-pooled) RTT before any row moves,
    // so an RTT conflict leaves nothing half-merged.
    let effective = effective_network_rtts(partitions.iter().flat_map(|partition| {
        partition
            .network_rtt_by_worker_group
            .iter()
            .map(|(worker_group_id, rtt_ns)| {
                let probe_summary = (*worker_group_id == partition.worker_group_id)
                    .then_some(partition.probe_rtt_summary.as_ref())
                    .flatten();
                (*worker_group_id, *rtt_ns, probe_summary)
            })
    }))?;
    let origins = partitions
        .iter()
        .map(|partition| {
            partition_origin_utc_ns(partition.profiling_window(), partition.phase_lifecycle())
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(StorePartitionMergeError::Timeline)?;
    let reference = origins.iter().flatten().min().copied();
    let mut merged: Option<ColumnStorePartition> = None;
    for (mut partition, origin) in partitions.into_iter().zip(origins) {
        let delta =
            timeline_delta(origin, reference).map_err(StorePartitionMergeError::Timeline)?;
        partition
            .store
            .shift_timeline(delta)
            .ok_or(StorePartitionMergeError::Timeline(
                "store timestamp overflow",
            ))?;
        let rtt_ns = effective.get(&partition.worker_group_id).copied();
        match merged.as_mut() {
            Some(accumulated) => {
                // `append_store` places the incoming rows contiguously at the end.
                let start = accumulated.store.row_count();
                accumulated.append(&partition)?;
                if let Some(rtt_ns) = rtt_ns {
                    let end = accumulated.store.row_count();
                    accumulated.store.stamp_rows_network_rtt(start..end, rtt_ns);
                }
            }
            None => {
                if let Some(rtt_ns) = rtt_ns {
                    let end = partition.store.row_count();
                    partition.store.stamp_rows_network_rtt(0..end, rtt_ns);
                }
                merged = Some(partition);
            }
        }
    }
    Ok(match merged {
        Some(partition) => {
            // `apply_locally_then_concat`: each worker group applied these
            // to its own state before shipping, so the fold carries them across
            // rather than recomputing. `from_column_store` cannot recover them
            // from columns -- it hard-sets both empty, so they must be carried
            // separately.
            //
            // The rows now carry their effective RTT stamps; the effective
            // per-group map is installed here. `effective_network_rtts` already
            // refused a group carrying two RTTs, so this install cannot conflict.
            let injected_scalars = partition.injected_scalars.clone();
            let error_summary = partition.error_summary.clone();
            let mut accumulator =
                MetricsAccumulator::from_column_store(config, partition.into_store());
            for (worker_group_id, rtt_ns) in effective {
                accumulator.record_worker_group_network_rtt(worker_group_id, rtt_ns)?;
            }
            for (tag, value) in injected_scalars {
                accumulator.inject_scalar(tag, value);
            }
            accumulator.merge_error_summary(&error_summary);
            accumulator
        }
        None => MetricsAccumulator::with_config(config),
    })
}

/// Error encoding or decoding a partition on the wire.
///
/// A plain enum with a hand-written [`Display`] per the crate's error convention;
/// the underlying codec error is captured as a string so this type carries no
/// serde-library type in its public surface.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PartitionCodecError {
    /// Serialization to the wire form failed.
    Encode(String),
    /// Deserialization from the wire form failed.
    Decode(String),
}

impl Display for PartitionCodecError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Encode(error) => write!(f, "failed to encode shard partition: {error}"),
            Self::Decode(error) => write!(f, "failed to decode shard partition: {error}"),
        }
    }
}

impl std::error::Error for PartitionCodecError {}

/// The merged run's UTC span: the earliest dated start and latest dated end
/// across every worker group that shipped one (the Python oracle takes
/// `min(start_ns)`/`max(requests_end_ns)` across groups the same way).
/// Each group dates its own run-relative span through its own UTC anchor, so
/// groups with unrelated monotonic origins still compare. `None` when no group
/// shipped a span (virtual clock or no ingested profiling record).
pub fn merged_run_span_utc_ns(
    spans: impl IntoIterator<Item = Option<(i64, i64)>>,
) -> Option<(i64, i64)> {
    spans
        .into_iter()
        .flatten()
        .reduce(|(start, end), (next_start, next_end)| (start.min(next_start), end.max(next_end)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::exchange::dispatch::ObservedSpecDecodeAcceptance;
    use aiperf_core::model::metrics::accumulator::{AccumulatorSummary, MetricResult};
    use aiperf_core::model::metrics::ingest::TokenCounts;
    use aiperf_core::model::metrics::value::MetricValue;
    use aiperf_core::model::metrics::window::{ExportContext, Phase};
    use aiperf_core::model::report::metric_tag::MetricTagId;
    use aiperf_results::gpu_telemetry::{
        GpuMetadata, GpuTelemetryAccumulator, GpuTelemetryRecord,
        accumulator::GpuTelemetryWireState,
    };
    use aiperf_results::metrics::store::NumericColumn;
    use std::collections::BTreeMap;

    /// A completed record at global dispatch ordinal `idx`, with real
    /// latency/TTFT/ITL/OSL so summaries are non-trivial.
    fn record(idx: u64) -> RecordIngest {
        let start = 1_000_000_000 + idx as i64 * 10_000_000;
        let end = start + 5_000_000 + idx as i64 * 100_000;
        let mut record = RecordIngest::minimal(start, end, Phase::Profiling);
        // Retained-record shape: the store row IS the global slot. Tests that
        // override `request_index` re-align `global_dispatch_index` with it.
        record.request_index = Some(idx as usize);
        record.first_token_ns = Some(start + 1_000_000);
        record.set_token_arrivals(&[
            start + 1_000_000,
            start + 2_000_000,
            start + 3_100_000,
            start + 4_300_000,
        ]);
        record.tokens = TokenCounts {
            output: Some(4),
            ..TokenCounts::default()
        };
        record
    }

    /// A store holding `records` at dense rows `0..records.len()`, as a
    /// fold-and-drop worker group ships it.
    fn dense_store(records: &[RecordIngest]) -> ColumnStore {
        let mut accumulator = MetricsAccumulator::new();
        for (row, record) in records.iter().enumerate() {
            let mut record = record.clone();
            record.request_index = Some(row);
            accumulator.process_record(&record);
        }
        accumulator.column_store().clone()
    }

    fn accumulator_over(records: &[RecordIngest]) -> MetricsAccumulator {
        let mut accumulator = MetricsAccumulator::new();
        for record in records {
            accumulator.process_record(record);
        }
        accumulator
    }

    fn gpu_wire_state(value: f64) -> GpuTelemetryWireState {
        let mut accumulator = GpuTelemetryAccumulator::new();
        accumulator.ingest_record(&GpuTelemetryRecord {
            timestamp_ns: 10,
            endpoint_url: "nvml://localhost".to_string(),
            metadata: GpuMetadata {
                gpu_index: 0,
                gpu_uuid: "GPU-0".to_string(),
                gpu_model_name: "fixture".to_string(),
                pci_bus_id: None,
                device: None,
                hostname: None,
                namespace: None,
                pod_name: None,
                platform: "nvidia".to_string(),
            },
            metrics: BTreeMap::from([("gpu_power_usage".to_string(), value)]),
        });
        accumulator.wire_state()
    }

    fn spec_decode_partition_record(phase_index: usize, accepted: &[u64]) -> RecordIngest {
        let mut record =
            RecordIngest::minimal(phase_index as i64, phase_index as i64 + 1, Phase::Profiling);
        record.phase_index = Some(phase_index);
        // The store ingests spec-decode metrics only for successful outcomes; a
        // record with no content markers classifies as `Outcome::Empty` and is
        // skipped, so the fixture must carry `first_token_ns`.
        record.first_token_ns = Some(phase_index as i64 + 1);
        let steps = accepted.len() as u64;
        let accepted_total = accepted.iter().sum::<u64>();
        let mut histogram = BTreeMap::new();
        for value in accepted {
            *histogram.entry(*value).or_insert(0) += 1;
        }
        record.spec_decode_acceptance = Some(ObservedSpecDecodeAcceptance {
            engine: "vllm".to_string(),
            mean_acceptance_length: 1.0 + accepted_total as f64 / steps as f64,
            draft_acceptance_rate: accepted_total as f64 / (steps * 4) as f64,
            acceptance_histogram: histogram,
            num_accepted_draft_tokens: accepted_total,
            num_draft_tokens: steps * 4,
            num_spec_steps: steps,
            num_spec_tokens: Some(4),
            completion_tokens: Some(accepted_total + steps),
            per_step_accepted: None,
            per_step_drafted: None,
        });
        record
    }

    #[test]
    fn spec_decode_absent_middle_fact_survives_whole_record_partition_codec() {
        let mut record = spec_decode_partition_record(0, &[2, 1]);
        let acceptance = record
            .spec_decode_acceptance
            .as_mut()
            .expect("fixture carries spec decode acceptance");
        acceptance.num_spec_tokens = None;
        acceptance.completion_tokens = Some(5);
        acceptance.per_step_accepted = Some(vec![2, 1]);
        acceptance.per_step_drafted = None;
        // Populated fields after the nested acceptance array make any omitted
        // positional slot visible as more than a type-local round-trip failure.
        record.context_overflow = true;
        record.source_kind = Some("positional-wire-control".into());
        record.agent_depth = 3;

        let partition = RecordsShardPartition::new(7, vec![record]);
        let bytes = partition.to_bytes().expect("encode records partition");
        let restored = RecordsShardPartition::from_bytes(&bytes).expect("decode records partition");
        assert_eq!(restored.worker_group_id(), 7);
        assert_eq!(restored.records(), partition.records());
    }

    #[test]
    fn spec_decode_pool_survives_exact_and_sketch_column_partition_codecs() {
        for storage_mode in [
            aiperf_core::model::metrics::MetricsStorageMode::Exact,
            aiperf_core::model::metrics::MetricsStorageMode::Sketch { compression: 100.0 },
        ] {
            let is_exact = matches!(
                storage_mode,
                aiperf_core::model::metrics::MetricsStorageMode::Exact
            );
            let config = MetricsConfig {
                storage_mode,
                ..MetricsConfig::default()
            };
            let mut first = MetricsAccumulator::with_config(config.clone());
            let mut second = MetricsAccumulator::with_config(config.clone());
            first.process_record(&spec_decode_partition_record(0, &[2, 3, 1, 4, 2, 0, 3, 3]));
            second.process_record(&spec_decode_partition_record(1, &[1, 1, 0]));
            let partitions = [
                ColumnStorePartition::from_accumulator(0, &first),
                ColumnStorePartition::from_accumulator(1, &second),
            ]
            .into_iter()
            .map(|partition| {
                let restored =
                    ColumnStorePartition::from_bytes(&partition.to_bytes().expect("encode"))
                        .expect("decode");
                assert_eq!(
                    restored.store().spec_decode_acceptance(0).is_some(),
                    is_exact
                );
                restored
            })
            .collect();

            let merged = merge_store_partitions(config, partitions).expect("merge");
            let phase = merged.export_results(&ExportContext::phase(Phase::Profiling));
            assert_eq!(
                phase.pooled_spec_decode_acceptance_histogram(),
                Some(&BTreeMap::from([(0, 2), (1, 3), (2, 2), (3, 3), (4, 1)]))
            );
            let indexed = merged.export_results(&ExportContext::phase_index(Phase::Profiling, 1));
            assert_eq!(
                indexed.pooled_spec_decode_acceptance_histogram(),
                Some(&BTreeMap::from([(0, 1), (1, 2)]))
            );
            assert_eq!(
                indexed.finite_value(MetricTagId::TotalSpecDecodeSteps),
                Some(3.0)
            );
        }
    }

    #[test]
    fn spec_decode_histogram_wire_refuses_counts_beyond_u64() {
        let mut record = RecordIngest::minimal(0, 1, Phase::Profiling);
        record.phase_index = Some(0);
        // Content marker: keeps the record out of `Outcome::Empty` so the
        // store's success gate admits its spec-decode histogram.
        record.first_token_ns = Some(1);
        record.spec_decode_acceptance = Some(ObservedSpecDecodeAcceptance {
            engine: "vllm".to_string(),
            mean_acceptance_length: 1.0,
            draft_acceptance_rate: 0.0,
            acceptance_histogram: BTreeMap::from([(0, u64::MAX)]),
            num_accepted_draft_tokens: 0,
            num_draft_tokens: u64::MAX,
            num_spec_steps: u64::MAX,
            num_spec_tokens: Some(1),
            completion_tokens: Some(u64::MAX),
            per_step_accepted: None,
            per_step_drafted: None,
        });
        let mut accumulator = MetricsAccumulator::new();
        accumulator.process_record(&record);
        record.start_ns = 2;
        record.end_ns = 3;
        record.first_token_ns = Some(3);
        record
            .spec_decode_acceptance
            .as_mut()
            .unwrap()
            .acceptance_histogram = BTreeMap::from([(0, 1)]);
        record
            .spec_decode_acceptance
            .as_mut()
            .unwrap()
            .num_draft_tokens = 1;
        record
            .spec_decode_acceptance
            .as_mut()
            .unwrap()
            .num_spec_steps = 1;
        record
            .spec_decode_acceptance
            .as_mut()
            .unwrap()
            .completion_tokens = Some(1);
        accumulator.process_record(&record);

        let error = ColumnStorePartition::from_accumulator(0, &accumulator)
            .to_bytes()
            .expect_err("u128 count must not narrow silently");
        assert!(
            error
                .to_string()
                .contains("exceeds the MessagePack u64 wire")
        );
    }

    #[test]
    fn numeric_column_nan_absence_survives_the_wire() {
        // The absence sentinel is NaN; MessagePack must round-trip the raw bits so
        // a wire-shipped store keeps present-vs-absent semantics exactly.
        let mut column = NumericColumn::new();
        column.push_f64(1.5);
        column.push_absent();
        column.push_f64(3.5);

        let bytes = rmp_serde::to_vec(&column).expect("encode");
        let restored: NumericColumn = rmp_serde::from_slice(&bytes).expect("decode");

        assert_eq!(restored.get(0), Some(1.5));
        assert!(restored.values()[1].is_nan(), "absent slot must stay NaN");
        assert_eq!(restored.get(1), None, "absent slot reads as absent");
        assert_eq!(restored.get(2), Some(3.5));
        assert_eq!(restored.present_count(), 2);
    }

    #[test]
    fn metric_value_round_trips_through_messagepack() {
        for value in [
            MetricValue::Finite(3.5),
            MetricValue::Finite(-0.0),
            MetricValue::PosInf,
            MetricValue::Absent,
        ] {
            let bytes = rmp_serde::to_vec(&value).expect("encode");
            let restored: MetricValue = rmp_serde::from_slice(&bytes).expect("decode");
            assert_eq!(restored, value, "MetricValue must round-trip on the wire");
        }
    }

    /// A loop scenario's lane can send slice requests from several worker
    /// groups. Every aggregation path the controller merges partitions on must
    /// widen that lane to one span (min start .. max end across groups), not
    /// average per-group fragments, and keep load requests out of both the
    /// spans and the metrics, so the aggregate rate window is the mean lane span.
    #[test]
    fn loop_slice_spans_merge_per_lane_across_worker_groups_on_every_merge_path() {
        const S: i64 = 1_000_000_000;
        let slice = |global: usize, start: i64, end: i64, lane: Option<u32>| {
            let mut record = RecordIngest::minimal(start * S, end * S, Phase::Profiling);
            record.request_index = Some(global);
            record.global_dispatch_index = Some(global);
            record.first_token_ns = Some(start * S + 1_000_000);
            record.tokens = TokenCounts {
                output: Some(1),
                ..TokenCounts::default()
            };
            match lane {
                Some(lane) => record.slice_lane = Some(lane),
                None => record.outside_slice = true,
            }
            record
        };
        // Lane 0: [1 s, 2 s) on group 0 and [3 s, 4 s) on group 1 -> 3 s.
        // Lane 1: [2 s, 3 s) on group 1 only -> 1 s. A long load request on
        // group 0 must widen nothing. Mean slice: 2 s; three slice requests.
        let groups = [
            vec![slice(0, 1, 2, Some(0)), slice(1, 0, 9, None)],
            vec![slice(2, 3, 4, Some(0)), slice(3, 2, 3, Some(1))],
        ];
        let context = ExportContext::phase(Phase::Profiling);
        let check = |label: &str, merged: &MetricsAccumulator| {
            assert_eq!(
                merged.column_store().mean_slice_span_ns(&context),
                Some(2 * S),
                "{label}"
            );
            let summary = merged.export_results(&context);
            assert_eq!(
                summary.finite_value(MetricTagId::RequestCount),
                Some(3.0),
                "{label}: only slice requests are measured"
            );
            let throughput = summary
                .finite_value(MetricTagId::RequestThroughput)
                .expect("request throughput");
            assert!(
                (throughput - 1.5).abs() < 1e-9,
                "{label}: rate over the mean lane span, got {throughput}"
            );
        };

        // Folded store partitions (dense rows per group), over the wire.
        let stores = groups
            .iter()
            .enumerate()
            .map(|(group, records)| {
                let mut accumulator = MetricsAccumulator::new();
                for (row, record) in records.iter().enumerate() {
                    let mut record = record.clone();
                    record.request_index = Some(row);
                    accumulator.process_record(&record);
                }
                let bytes = ColumnStorePartition::from_accumulator(group as u32, &accumulator)
                    .to_bytes()
                    .expect("encode store partition");
                ColumnStorePartition::from_bytes(&bytes).expect("decode store partition")
            })
            .collect();
        check(
            "store partitions",
            &merge_store_partitions(MetricsConfig::default(), stores).expect("merge stores"),
        );

        // Retained records partitions, re-ingested at the controller.
        let shards = || {
            groups
                .iter()
                .enumerate()
                .map(|(group, records)| {
                    let bytes = RecordsShardPartition::new(group as u32, records.clone())
                        .to_bytes()
                        .expect("encode records partition");
                    RecordsShardPartition::from_bytes(&bytes).expect("decode records partition")
                })
                .collect::<Vec<_>>()
        };
        check(
            "records in global order",
            &merge_records_in_global_order(MetricsConfig::default(), shards())
                .expect("merge records in global order"),
        );
        check(
            "records by concatenation",
            &merge_records_by_concatenation(MetricsConfig::default(), shards())
                .expect("merge records by concatenation"),
        );
    }

    #[test]
    fn records_partition_wire_round_trip_is_lossless_and_stable() {
        let mut shard = DirectRecordsShard::new(0);
        for idx in 0..16 {
            let mut record = record(idx);
            // Exercise the MetricValue wire on a populated override.
            record
                .metric_overrides
                .push((MetricTagId::NumImages, MetricValue::Finite(2.0)));
            shard.capture(record);
        }
        let partition = shard.export_partition();
        assert_eq!(partition.worker_group_id(), 0);
        assert_eq!(partition.len(), 16);

        let bytes = partition.to_bytes().expect("encode");
        let restored = RecordsShardPartition::from_bytes(&bytes).expect("decode");
        assert_eq!(restored.worker_group_id(), 0);
        assert_eq!(
            restored.records(),
            partition.records(),
            "records round-trip exactly"
        );
        let bytes_again = restored.to_bytes().expect("re-encode");
        assert_eq!(
            bytes, bytes_again,
            "record wire must be byte-stable across a round trip"
        );
    }

    #[test]
    fn merged_worker_group_records_are_byte_identical_to_a_single_worker_group_run() {
        // Global dispatch-order re-ingestion must reproduce single-worker-group reductions.
        let records: Vec<_> = (0..24).map(record).collect();
        let direct = accumulator_over(&records);

        let mut worker_groups = [
            DirectRecordsShard::new(0),
            DirectRecordsShard::new(1),
            DirectRecordsShard::new(2),
        ];
        for (index, record) in records.iter().enumerate() {
            worker_groups[index % 3].capture(record.clone());
        }

        // Ship each partition over the wire before merging (as a transport would).
        let partitions: Vec<_> = worker_groups
            .iter()
            .map(|worker_group| {
                let bytes = worker_group.export_partition().to_bytes().expect("encode");
                RecordsShardPartition::from_bytes(&bytes).expect("decode")
            })
            .collect();

        let merged = merge_records_in_global_order(MetricsConfig::default(), partitions)
            .expect("worker group ordinals tile 0..24");
        assert_eq!(merged.record_count(), 24);
        assert_eq!(
            merged.summarize(),
            direct.summarize(),
            "merge of worker group records must be byte-identical to the single-worker-group run"
        );
    }

    #[test]
    fn multi_phase_merge_is_byte_identical_to_a_single_worker_group_run() {
        // A worker group stamps the GLOBAL cumulative slot (its phase's global base plus its
        // phase-local index), so warmup fills `[0, W)` and profiling `[W, W+P)` — the
        // same absolute slots a single-worker-group run assigns. Warmup is intentionally
        // not a multiple of the worker group count.
        let (warmup_n, profiling_n, worker_group_count) = (5usize, 7usize, 2usize);
        // Distinct content per (phase, phase-relative position).
        let content = |warmup: bool, pos: usize| {
            if warmup {
                pos as u64
            } else {
                1000 + pos as u64
            }
        };
        // Global cumulative slot for a phase-relative position.
        let slot = |warmup: bool, pos: usize| if warmup { pos } else { warmup_n + pos };

        // Single-worker-group reference: every record at its global slot.
        let mut reference = Vec::new();
        for (warmup, count) in [(true, warmup_n), (false, profiling_n)] {
            for pos in 0..count {
                let mut r = record(content(warmup, pos));
                r.phase = if warmup {
                    Phase::Warmup
                } else {
                    Phase::Profiling
                };
                r.request_index = Some(slot(warmup, pos));
                reference.push(r);
            }
        }
        let direct = accumulator_over(&reference);

        // Worker groups: each owns its round-robin share of each phase (worker group k owns
        // phase-relative pos where pos % C == k) and stamps that same global slot.
        let mut worker_groups: Vec<DirectRecordsShard> = (0..worker_group_count as u32)
            .map(DirectRecordsShard::new)
            .collect();
        for (warmup, count) in [(true, warmup_n), (false, profiling_n)] {
            for pos in 0..count {
                let mut r = record(content(warmup, pos));
                r.phase = if warmup {
                    Phase::Warmup
                } else {
                    Phase::Profiling
                };
                r.request_index = Some(slot(warmup, pos));
                r.global_dispatch_index = r.request_index;
                worker_groups[pos % worker_group_count].capture(r);
            }
        }
        let partitions: Vec<_> = worker_groups
            .iter()
            .map(|worker_group| {
                let bytes = worker_group.export_partition().to_bytes().expect("encode");
                RecordsShardPartition::from_bytes(&bytes).expect("decode")
            })
            .collect();

        let merged = merge_records_in_global_order(MetricsConfig::default(), partitions)
            .expect("global ordinals tile 0..W+P");
        assert_eq!(merged.record_count(), warmup_n + profiling_n);
        assert_eq!(
            merged.summarize(),
            direct.summarize(),
            "multi-phase merge must be byte-identical to the single-worker-group run"
        );
    }

    /// A fold-and-drop shard keeps `request_index` dense and store-local while
    /// carrying the run-wide value in `global_dispatch_index` alone. That partition
    /// cannot be merged by the retained-record path — the store places at
    /// `request_index`, so `W` shards would each claim slot 0. It must be refused
    /// with a typed error rather than mis-merged or panicking on a duplicate slot.
    #[test]
    fn merge_refuses_a_fold_shaped_partition_instead_of_mis_ordering_it() {
        let fold_shaped = |store_row: usize, global: usize| {
            let mut r = record(global as u64);
            r.request_index = Some(store_row);
            r.global_dispatch_index = Some(global);
            r
        };
        let merged = merge_records_in_global_order(
            MetricsConfig::default(),
            vec![
                RecordsShardPartition::new(0, vec![fold_shaped(0, 0)]),
                // Store row 0 again — legitimate for a fold shard, fatal here.
                RecordsShardPartition::new(1, vec![fold_shaped(0, 1)]),
            ],
        );
        assert_eq!(
            merged.unwrap_err(),
            RecordsMergeError::OrdinalDisagreement {
                request_index: 0,
                global_dispatch_index: 1,
            }
        );
    }

    /// An absent run-wide ordinal is not a disagreement: sketch mode publishes no
    /// per-record artifact and leaves the field unset rather than guessing.
    #[test]
    fn merge_tolerates_an_absent_global_dispatch_index() {
        let mut r = record(0);
        r.request_index = Some(0);
        r.global_dispatch_index = None;
        let merged = merge_records_in_global_order(
            MetricsConfig::default(),
            vec![RecordsShardPartition::new(0, vec![r])],
        );
        assert!(merged.is_ok(), "{:?}", merged.err());
    }

    #[test]
    fn merge_rejects_duplicate_and_missing_ordinals() {
        let dup = merge_records_in_global_order(
            MetricsConfig::default(),
            vec![
                RecordsShardPartition::new(0, vec![record(0)]),
                RecordsShardPartition::new(1, vec![record(0)]),
            ],
        );
        assert_eq!(dup.unwrap_err(), RecordsMergeError::DuplicateOrdinal(0));

        let mut indexless = record(0);
        indexless.request_index = None;
        let missing = merge_records_in_global_order(
            MetricsConfig::default(),
            vec![RecordsShardPartition::new(0, vec![indexless])],
        );
        assert_eq!(missing.unwrap_err(), RecordsMergeError::MissingOrdinal);
    }

    #[test]
    fn record_merge_preserves_survivors_across_cancelled_dispatch_gaps() {
        // Warmup/profiling cancellation may omit leading and interior dispatches.
        // A huge final ordinal also proves storage is bounded by survivor count.
        let mut survivors = [record(2), record(5), record(9)];
        survivors[2].request_index = Some(usize::MAX);
        survivors[2].global_dispatch_index = Some(usize::MAX);
        let mut direct = MetricsAccumulator::with_config(MetricsConfig::default());
        for (row, record) in survivors.iter().enumerate() {
            let mut record = record.clone();
            record.request_index = Some(row);
            direct.process_record(&record);
        }
        let merged = merge_records_in_global_order(
            MetricsConfig::default(),
            vec![
                RecordsShardPartition::new(1, vec![survivors[2].clone(), survivors[0].clone()]),
                RecordsShardPartition::new(0, vec![survivors[1].clone()]),
            ],
        )
        .expect("cancelled dispatch gaps are valid");
        assert_eq!(merged.record_count(), 3);
        assert_eq!(merged.column_store().row_count(), 3);
        assert_eq!(merged.summarize(), direct.summarize());
    }

    #[test]
    fn record_merge_accepts_two_group_capture_with_cancelled_middle_credits() {
        // Retained and exact-fold capture both preserve [0, 4] / [1, 5]
        // when each group's middle credit (global 2 / 3) is cancelled.
        let partitions = vec![
            RecordsShardPartition::new(1, vec![record(1), record(5)]),
            RecordsShardPartition::new(0, vec![record(0), record(4)]),
        ];
        let wire = rmp_serde::to_vec(&partitions).unwrap();
        let decoded: Vec<RecordsShardPartition> = rmp_serde::from_slice(&wire).unwrap();
        let merged = merge_records_in_global_order(MetricsConfig::default(), decoded).unwrap();
        let mut direct = MetricsAccumulator::with_config(MetricsConfig::default());
        for (row, ordinal) in [0, 1, 4, 5].into_iter().enumerate() {
            let mut ingest = record(ordinal);
            ingest.request_index = Some(row);
            direct.process_record(&ingest);
        }
        assert_eq!(merged.record_count(), 4);
        assert_eq!(merged.column_store().row_count(), 4);
        assert_eq!(merged.summarize(), direct.summarize());
    }

    #[test]
    fn records_partition_wire_preserves_observed_cancellation_instant() {
        // Guard: `RecordsShardPartition` is the distributed
        // producer→consumer boundary for retained `RecordIngest` rows; the
        // appended observed-cancellation instant must survive the positional
        // MessagePack round trip, independently of the terminal `canceled`
        // classification (false here), and absence must stay absent.
        let mut observed = record(0);
        observed.cancellation_observed_ns = Some(1_040_000_000);
        let partitions = vec![RecordsShardPartition::new(0, vec![observed])];
        let wire = rmp_serde::to_vec(&partitions).unwrap();
        let decoded: Vec<RecordsShardPartition> = rmp_serde::from_slice(&wire).unwrap();
        let restored = &decoded[0].records()[0];
        assert_eq!(restored.cancellation_observed_ns, Some(1_040_000_000));
        assert!(!restored.canceled);

        let absent = record(1);
        let partitions = vec![RecordsShardPartition::new(0, vec![absent])];
        let wire = rmp_serde::to_vec(&partitions).unwrap();
        let decoded: Vec<RecordsShardPartition> = rmp_serde::from_slice(&wire).unwrap();
        assert_eq!(decoded[0].records()[0].cancellation_observed_ns, None);
    }

    #[test]
    fn record_merge_keeps_warmup_cancellation_gaps_and_profiling_restart() {
        use aiperf_core::model::distributed::ModuloWorkerGroupPartition;
        use aiperf_core::model::distributed::issuance::{
            DistributedAutonomousIssuer, IssuanceAuthority,
        };
        for cancelled_within in [1, 2] {
            let mut partitions = Vec::new();
            let mut survivors = Vec::new();
            for group in 0..2 {
                let issuer = DistributedAutonomousIssuer::new(
                    ModuloWorkerGroupPartition::new(group, 2).unwrap(),
                );
                let mut records = Vec::new();
                for phase_index in 0..3 {
                    for within in 0..3 {
                        if phase_index == 0 && within == cancelled_within {
                            continue;
                        }
                        let global = issuer.global_ordinal(
                            phase_index * 3 + within,
                            if phase_index == 0 { 0 } else { 6 },
                            within + if phase_index == 2 { 3 } else { 0 },
                            Some(phase_index),
                        );
                        let mut ingest = record(global as u64);
                        ingest.global_dispatch_index = Some(global);
                        ingest.phase = if phase_index == 0 {
                            aiperf_core::model::metrics::Phase::Warmup
                        } else {
                            aiperf_core::model::metrics::Phase::Profiling
                        };
                        ingest.phase_index = Some(phase_index);
                        ingest.session_num =
                            issuer.phase_local_ordinal(Some(phase_index), within) as u64;
                        // Records partitions carry retained rows at their global
                        // slots; exact-fold column-store partitions use a separate
                        // merge contract. Densification happens at the controller.
                        ingest.request_index = Some(global);
                        survivors.push(ingest.clone());
                        records.push(ingest);
                    }
                }
                assert_eq!(records[2].global_dispatch_index, Some(6 + group as usize));
                assert_eq!(records[2].session_num, u64::from(group));
                partitions.push(RecordsShardPartition::new(group, records));
            }
            survivors.sort_by_key(|r| r.global_dispatch_index);
            let mut direct = MetricsAccumulator::with_config(MetricsConfig::default());
            for (row, mut ingest) in survivors.into_iter().enumerate() {
                ingest.request_index = Some(row);
                direct.process_record(&ingest);
            }
            partitions.reverse();
            let wire = rmp_serde::to_vec(&partitions).unwrap();
            let decoded: Vec<RecordsShardPartition> = rmp_serde::from_slice(&wire).unwrap();
            let merged = merge_records_in_global_order(MetricsConfig::default(), decoded).unwrap();
            assert_eq!(merged.record_count(), 16);
            assert_eq!(merged.column_store().row_count(), 16);
            assert_eq!(merged.summarize(), direct.summarize());
        }
    }

    #[test]
    fn record_merge_is_independent_of_partition_arrival_order() {
        let records: Vec<_> = (0..18).map(record).collect();
        let mut worker_groups = [
            DirectRecordsShard::new(0),
            DirectRecordsShard::new(1),
            DirectRecordsShard::new(2),
        ];
        for (index, record) in records.iter().enumerate() {
            worker_groups[index % 3].capture(record.clone());
        }
        let p: Vec<_> = worker_groups
            .iter()
            .map(DirectRecordsShard::export_partition)
            .collect();

        let ascending = merge_records_in_global_order(
            MetricsConfig::default(),
            vec![p[0].clone(), p[1].clone(), p[2].clone()],
        )
        .expect("worker group ordinals tile 0..18");
        let shuffled = merge_records_in_global_order(
            MetricsConfig::default(),
            vec![p[2].clone(), p[0].clone(), p[1].clone()],
        )
        .expect("worker group ordinals tile 0..18");
        assert_eq!(ascending.summarize(), shuffled.summarize());
    }

    #[test]
    fn empty_records_partition_merges_to_empty_accumulator() {
        let merged = merge_records_in_global_order(
            MetricsConfig::default(),
            vec![
                RecordsShardPartition::new(0, Vec::new()),
                RecordsShardPartition::new(1, Vec::new()),
            ],
        )
        .expect("no records is a trivial permutation");
        assert_eq!(merged.record_count(), 0);
    }

    #[test]
    fn store_partition_wire_round_trip_preserves_summary() {
        // The store partition is a lossy-order but lossless-content wire form: a
        // round-tripped store summarizes identically to its source.
        let records: Vec<_> = (0..12).map(record).collect();
        let source = accumulator_over(&records);
        let partition = ColumnStorePartition::from_accumulator(3, &source);
        assert_eq!(partition.worker_group_id(), 3);

        let bytes = partition.to_bytes().expect("encode");
        let restored = ColumnStorePartition::from_bytes(&bytes).expect("decode");
        let restored_acc =
            MetricsAccumulator::from_column_store(MetricsConfig::default(), restored.into_store());
        assert_eq!(restored_acc.summarize(), source.summarize());
    }

    /// `(min, max)` of a distribution result, in display units.
    fn min_max(summary: &AccumulatorSummary, tag: MetricTagId) -> (f64, f64) {
        let stats = summary
            .result(tag)
            .and_then(MetricResult::distribution)
            .unwrap_or_else(|| panic!("{tag:?} should be a distribution"));
        (stats.min.as_f64().unwrap(), stats.max.as_f64().unwrap())
    }

    fn assert_close(actual: f64, expected: f64, context: &str) {
        assert!(
            (actual - expected).abs() < 1e-9,
            "{context}: {actual} != {expected}"
        );
    }

    #[test]
    fn store_partition_merge_preserves_metrics_supplement() {
        let mut first = accumulator_over(&[record(0)]);
        first
            .apply_worker_group_network_rtt(0, Some(2_000_000.0))
            .expect("apply RTT");
        first.inject_scalar(
            MetricTagId::TotalGpuPower,
            MetricValue::from_f64(40.0, false),
        );
        let mut second = accumulator_over(&[record(1)]);
        second
            .apply_worker_group_network_rtt(1, Some(2_000_000.0))
            .expect("apply RTT");
        second.inject_scalar(
            MetricTagId::TotalGpuEnergy,
            MetricValue::from_f64(60.0, false),
        );

        let partitions = [
            ColumnStorePartition::from_accumulator(0, &first),
            ColumnStorePartition::from_accumulator(1, &second),
        ]
        .into_iter()
        .map(|partition| {
            ColumnStorePartition::from_bytes(&partition.to_bytes().expect("encode"))
                .expect("decode")
        })
        .collect();
        let summary = merge_store_partitions(MetricsConfig::default(), partitions)
            .expect("merge")
            .summarize();

        // `finite_value` reports the DISPLAY unit. NetworkRtt is declared
        // `unit: Nanosecond, display_unit: Millisecond`, so the 2_000_000 ns
        // injected above surfaces as 2 ms. Two groups with the same RTT keep
        // the oracle's degenerate band, never a bare scalar.
        assert_eq!(summary.finite_value(MetricTagId::NetworkRtt), Some(2.0));
        assert!(
            summary
                .result(MetricTagId::NetworkRtt)
                .and_then(MetricResult::distribution)
                .is_some()
        );
        assert_eq!(summary.finite_value(MetricTagId::TotalGpuPower), Some(40.0));
        assert_eq!(
            summary.finite_value(MetricTagId::TotalGpuEnergy),
            Some(60.0)
        );
    }

    #[test]
    fn store_partition_merge_adjusts_each_group_by_its_own_network_rtt() {
        // Group 0 is 0.1 ms from the endpoint, group 1 is 4 ms: the normal
        // multi-host case, which must merge rather than be refused.
        // Each worker group ships its store unstamped, exactly as the runtime
        // does, and the merge stamps each group's rows with its own RTT.
        let first = accumulator_over(&[record(0), record(1)]);
        let second = accumulator_over(&[record(2), record(3)]);
        let partitions = [(0, 100_000.0, first), (1, 4_000_000.0, second)]
            .into_iter()
            .map(|(worker_group_id, rtt_ns, accumulator)| {
                let store = accumulator.column_store().clone();
                let partition = ColumnStorePartition::from_store(worker_group_id, store)
                    .with_network_rtt_ns(Some(rtt_ns));
                ColumnStorePartition::from_bytes(&partition.to_bytes().expect("encode"))
                    .expect("decode")
            })
            .collect();

        let merged =
            merge_store_partitions(MetricsConfig::default(), partitions).expect("merge succeeds");
        assert_eq!(
            merged.network_rtt_by_worker_group(),
            &BTreeMap::from([(0, 100_000.0), (1, 4_000_000.0)])
        );
        let summary = merged.summarize();

        // Latencies are 5.0/5.1 ms (group 0) and 5.2/5.3 ms (group 1).
        let (min, max) = min_max(&summary, MetricTagId::NetworkAdjustedRequestLatency);
        assert_close(min, 5.2 - 4.0, "group 1 adjusted by 4 ms");
        assert_close(max, 5.1 - 0.1, "group 0 adjusted by 0.1 ms");
        // TTFT is 1 ms everywhere: group 1's 4 ms RTT clamps both of its records.
        assert_eq!(
            summary.finite_value(MetricTagId::NetworkAdjustedClampedRecords),
            Some(2.0)
        );
        let (rtt_min, rtt_max) = min_max(&summary, MetricTagId::NetworkRtt);
        // The summary band is the run-level pooled mean, degenerate — the
        // group count never scales it.
        assert_close(rtt_min, 2.05, "network_rtt min is the pooled mean");
        assert_close(rtt_max, 2.05, "network_rtt max is the pooled mean");
    }

    #[test]
    fn store_partition_merge_refuses_one_group_with_two_network_rtts() {
        let first = ColumnStorePartition::from_accumulator(0, &accumulator_over(&[record(0)]))
            .with_network_rtt_ns(Some(1_000_000.0));
        let second = ColumnStorePartition::from_accumulator(0, &accumulator_over(&[record(1)]))
            .with_network_rtt_ns(Some(3_000_000.0));

        let result = merge_store_partitions(MetricsConfig::default(), vec![first, second]);

        assert_eq!(
            result.unwrap_err(),
            StorePartitionMergeError::Metrics(MetricsMergeError::DuplicateWorkerGroupNetworkRtt {
                worker_group_id: 0
            })
        );
    }

    #[test]
    fn store_partition_wire_round_trip_carries_the_network_rtt_map_and_stamps() {
        let mut source = accumulator_over(&[record(0), record(1)]);
        source
            .apply_worker_group_network_rtt(2, Some(25_000_000.0))
            .expect("apply RTT");
        let partition = ColumnStorePartition::from_accumulator(2, &source);
        let bytes = partition.to_bytes().expect("encode");
        let restored = ColumnStorePartition::from_bytes(&bytes).expect("decode");
        assert_eq!(
            restored.network_rtt_by_worker_group(),
            &BTreeMap::from([(2, 25_000_000.0)])
        );
        assert_eq!(restored.store().network_rtt_ns(1), Some(25_000_000.0));
        assert_eq!(restored.to_bytes().expect("re-encode"), bytes);
    }

    #[test]
    fn records_partition_wire_round_trip_carries_the_network_rtt() {
        let partition =
            RecordsShardPartition::new(3, vec![record(0)]).with_network_rtt_ns(Some(40_000_000.0));
        let bytes = partition.to_bytes().expect("encode");
        let restored = RecordsShardPartition::from_bytes(&bytes).expect("decode");
        assert_eq!(restored.network_rtt_ns(), Some(40_000_000.0));
        assert_eq!(restored.to_bytes().expect("re-encode"), bytes);
    }

    /// Each worker group's UTC-dated profiling span crosses the MessagePack
    /// wire on both partition kinds, and the merged run takes the earliest start
    /// and latest end across groups, as the Python oracle does.
    #[test]
    fn partitions_carry_utc_run_spans_and_merge_to_min_start_max_end() {
        let records = RecordsShardPartition::new(0, vec![record(0)]).with_spans(PartitionSpans {
            run_span_utc_ns: Some((1_700_000_000_500, 1_700_000_009_000)),
            ..PartitionSpans::default()
        });
        let records = RecordsShardPartition::from_bytes(&records.to_bytes().expect("encode"))
            .expect("decode");
        assert_eq!(
            records.run_span_utc_ns(),
            Some((1_700_000_000_500, 1_700_000_009_000))
        );
        let store = ColumnStorePartition::from_accumulator(1, &accumulator_over(&[record(0)]))
            .with_spans(PartitionSpans {
                run_span_utc_ns: Some((1_700_000_000_100, 1_700_000_004_000)),
                ..PartitionSpans::default()
            });
        let store =
            ColumnStorePartition::from_bytes(&store.to_bytes().expect("encode")).expect("decode");
        assert_eq!(
            store.run_span_utc_ns(),
            Some((1_700_000_000_100, 1_700_000_004_000))
        );
        let silent = RecordsShardPartition::new(2, vec![record(1)]);
        assert_eq!(
            merged_run_span_utc_ns([
                records.run_span_utc_ns(),
                store.run_span_utc_ns(),
                silent.run_span_utc_ns(),
            ]),
            Some((1_700_000_000_100, 1_700_000_009_000))
        );
        assert_eq!(merged_run_span_utc_ns([None, None]), None);
    }

    /// Two worker groups started five seconds apart on unrelated run origins
    /// each observe a local `[0, 1s]` profiling window. Across the partition
    /// wire, the run's window is placed on one controller timeline by their
    /// origins: six seconds, not the one second a raw min/max would report.
    #[test]
    fn profiling_windows_with_unequal_origins_merge_on_one_timeline() {
        const SECOND: i64 = 1_000_000_000;
        let origin = 1_700_000_000 * SECOND;
        let window = |origin_utc_ns: Option<i64>| PartitionSpans {
            profiling_window: Some(ProfilingWindow {
                window_ns: (0, SECOND),
                origin_utc_ns,
            }),
            ..PartitionSpans::default()
        };
        let early = ColumnStorePartition::from_accumulator(0, &accumulator_over(&[record(0)]))
            .with_spans(window(Some(origin)));
        let late = RecordsShardPartition::new(1, vec![record(1)])
            .with_spans(window(Some(origin + 5 * SECOND)));
        let early =
            ColumnStorePartition::from_bytes(&early.to_bytes().expect("encode")).expect("decode");
        let late =
            RecordsShardPartition::from_bytes(&late.to_bytes().expect("encode")).expect("decode");
        let windows = [early.profiling_window(), late.profiling_window()];
        assert_eq!(
            ProfilingWindow::union_on_one_timeline(windows.into_iter().flatten()),
            Some((0, 6 * SECOND))
        );
        // Order does not matter: the timeline is the earliest origin's.
        assert_eq!(
            ProfilingWindow::union_on_one_timeline(windows.into_iter().rev().flatten()),
            Some((0, 6 * SECOND))
        );
        // Equal origins reduce to the plain union.
        assert_eq!(
            ProfilingWindow::union_on_one_timeline([
                window(Some(origin)).profiling_window.unwrap(),
                ProfilingWindow {
                    window_ns: (SECOND / 2, 3 * SECOND),
                    origin_utc_ns: Some(origin),
                },
            ]),
            Some((0, 3 * SECOND))
        );
        // Undated windows (one virtual timeline) union directly; beside a
        // dated window they cannot be placed and are left out.
        assert_eq!(
            ProfilingWindow::union_on_one_timeline([
                window(None).profiling_window.unwrap(),
                ProfilingWindow {
                    window_ns: (2 * SECOND, 4 * SECOND),
                    origin_utc_ns: None,
                },
            ]),
            Some((0, 4 * SECOND))
        );
        assert_eq!(
            ProfilingWindow::union_on_one_timeline([
                window(None).profiling_window.unwrap(),
                ProfilingWindow {
                    window_ns: (2 * SECOND, 4 * SECOND),
                    origin_utc_ns: Some(origin),
                },
            ]),
            Some((2 * SECOND, 4 * SECOND))
        );
        assert_eq!(ProfilingWindow::union_on_one_timeline([]), None);
    }

    #[test]
    fn unequal_origins_merge_records_and_exact_fold_sweeps_on_one_timeline() {
        use aiperf_core::model::metrics::accumulator::MetricResultData;
        const SECOND: i64 = 1_000_000_000;
        let origin = 1_700_000_000 * SECOND;
        let config = MetricsConfig {
            slice_duration_ns: Some(SECOND),
            ..MetricsConfig::default()
        };
        let spans = |offset| PartitionSpans {
            profiling_window: Some(ProfilingWindow {
                window_ns: (0, SECOND),
                origin_utc_ns: Some(origin + offset),
            }),
            ..PartitionSpans::default()
        };
        let records: Vec<_> = (0..2)
            .map(|index| {
                let mut record = RecordIngest::minimal(0, SECOND, Phase::Profiling);
                record.request_index = Some(index);
                record.session_num = index as u64;
                record.admit_ns = Some(0);
                record.credit_drop_ns = Some(0);
                record.first_output_token_ns = Some(SECOND / 4);
                record.last_content_ns = Some(SECOND);
                record.set_token_arrivals(&[SECOND / 4, SECOND / 2, SECOND]);
                record.tokens.input = Some(10);
                record.tokens.output = Some(3);
                record
            })
            .collect();
        let retained: Vec<_> = records
            .iter()
            .enumerate()
            .map(|(index, record)| {
                let partition = RecordsShardPartition::new(index as u32, vec![record.clone()])
                    .with_spans(spans(index as i64 * 5 * SECOND));
                RecordsShardPartition::from_bytes(&partition.to_bytes().unwrap()).unwrap()
            })
            .collect();
        let folded: Vec<_> = records
            .iter()
            .enumerate()
            .map(|(index, record)| {
                let partition = ColumnStorePartition::from_store(
                    index as u32,
                    dense_store(std::slice::from_ref(record)),
                )
                .with_spans(spans(index as i64 * 5 * SECOND));
                ColumnStorePartition::from_bytes(&partition.to_bytes().unwrap()).unwrap()
            })
            .collect();
        let mut baseline = MetricsAccumulator::with_config(config.clone());
        baseline.process_record(&records[0]);
        let mut late = records[1].clone();
        late.shift_timeline(5 * SECOND).unwrap();
        baseline.process_record(&late);
        let (start, end) = ProfilingWindow::union_on_one_timeline(
            retained
                .iter()
                .filter_map(RecordsShardPartition::profiling_window),
        )
        .unwrap();
        assert_eq!((start, end), (0, 6 * SECOND));
        let context = ExportContext {
            start_ns: Some(start),
            end_ns: Some(end),
            ..ExportContext::phase(Phase::Profiling)
        };
        let expected = baseline.export_results(&context);
        for merged in [
            merge_records_in_global_order(config.clone(), retained.clone()).unwrap(),
            merge_records_by_concatenation(config.clone(), retained.into_iter().rev().collect())
                .unwrap(),
            merge_store_partitions(config, folded.into_iter().rev().collect()).unwrap(),
        ] {
            let summary = merged.export_results(&context);
            assert_eq!(
                summary, expected,
                "every sweep and timeslice must match a single common-timeline accumulator"
            );
            let MetricResultData::SweepCurve(concurrency) = &summary
                .result(MetricTagId::EffectiveConcurrency)
                .unwrap()
                .data
            else {
                panic!("missing concurrency sweep")
            };
            assert_eq!(concurrency.max.as_f64(), Some(1.0));
            assert_eq!(
                summary.finite_value(MetricTagId::RequestThroughput),
                Some(2.0 / 6.0)
            );
            assert_eq!(
                summary
                    .timeslices()
                    .iter()
                    .map(|slice| slice.start_ns)
                    .collect::<Vec<_>>(),
                vec![0, 5 * SECOND]
            );
            for slice in summary.timeslices() {
                let count = slice
                    .metrics
                    .get(MetricTagId::RequestCount.as_str())
                    .and_then(MetricResult::finite_value)
                    .unwrap_or(0.0);
                assert_eq!(
                    count,
                    if slice.start_ns == 0 || slice.start_ns == 5 * SECOND {
                        1.0
                    } else {
                        0.0
                    }
                );
            }
            assert_eq!(
                merged.column_store().start_ns(),
                &[0.0, (5 * SECOND) as f64]
            );
        }
    }

    #[test]
    fn trailing_network_rtt_fields_default_when_absent_from_the_wire() {
        // Partitions travel only between a controller and worker groups running
        // the same binary and are never persisted, so there is no cross-version
        // wire contract; `serde(default)` only guarantees that a truncated
        // positional array lacking the trailing RTT field decodes with no RTT,
        // which this pins by encoding every field but that last one as the same
        // positional array.
        let records =
            RecordsShardPartition::new(3, vec![record(0)]).with_network_rtt_ns(Some(40_000_000.0));
        let truncated = rmp_serde::to_vec(&(
            records.worker_group_id,
            &records.records,
            &records.graph_supplement,
            &records.gpu_telemetry,
            &records.server_metrics,
        ))
        .expect("encode");
        let restored =
            RecordsShardPartition::from_bytes(&truncated).expect("decode without the trailing RTT");
        assert_eq!(restored.network_rtt_ns(), None);
        assert_eq!(restored.records(), records.records());

        let store = ColumnStorePartition::from_accumulator(3, &accumulator_over(&[record(0)]))
            .with_network_rtt_ns(Some(40_000_000.0));
        let truncated = rmp_serde::to_vec(&(
            store.worker_group_id,
            &store.store,
            &store.graph_supplement,
            &store.injected_scalars,
            &store.error_summary,
            &store.gpu_telemetry,
            &store.server_metrics,
        ))
        .expect("encode");
        let restored = ColumnStorePartition::from_bytes(&truncated)
            .expect("decode without the trailing RTT map");
        assert!(restored.network_rtt_by_worker_group().is_empty());
        assert_eq!(restored.record_count(), 1);
    }

    fn lifecycle_facts(
        origin_utc_ns: Option<i64>,
    ) -> aiperf_core::model::metrics::phase_lifecycle::TerminalPhaseLifecycleFacts {
        use aiperf_core::model::metrics::phase_lifecycle::{
            TerminalPhaseLifecycleFact, TerminalPhaseLifecycleFacts,
        };
        TerminalPhaseLifecycleFacts {
            origin_utc_ns,
            request_report_tail_throttled: false,
            phases: vec![
                TerminalPhaseLifecycleFact {
                    phase_index: 0,
                    phase_id: "warmup".to_owned(),
                    phase_kind: Phase::Warmup,
                    start_ns: Some(0),
                    sent_end_ns: Some(100),
                    requests_end_ns: Some(200),
                    was_cancelled: false,
                },
                TerminalPhaseLifecycleFact {
                    phase_index: 1,
                    phase_id: "profiling".to_owned(),
                    phase_kind: Phase::Profiling,
                    start_ns: Some(200),
                    sent_end_ns: Some(500),
                    requests_end_ns: Some(900),
                    was_cancelled: false,
                },
            ],
        }
    }

    #[test]
    fn terminal_phase_lifecycle_survives_both_partition_codecs() {
        let error_groups = || {
            vec![
                aiperf_core::model::metrics::phase_errors::TerminalPhaseErrorGroup {
                    phase_index: 1,
                    code: Some(500),
                    error_type: "NativeRequestError".to_owned(),
                    message: "boom".to_owned(),
                    cause: Some("root".to_owned()),
                    cause_chain: None,
                    count: 2,
                    representative_end_ns: 900,
                    representative_global_dispatch_index: Some(3),
                    representative_uuid: uuid::Uuid::from_u128(7),
                },
            ]
        };
        for partition in [
            RecordsShardPartition::new(3, vec![record(0)]).with_phase_lifecycle(None),
            RecordsShardPartition::new(3, vec![record(0)])
                .with_phase_lifecycle(Some(lifecycle_facts(Some(1_700_000_000_000_000_000))))
                .with_phase_errors(Some(error_groups())),
        ] {
            let restored =
                RecordsShardPartition::from_bytes(&partition.to_bytes().expect("encode"))
                    .expect("decode");
            assert_eq!(restored.phase_lifecycle(), partition.phase_lifecycle());
            assert_eq!(restored.phase_errors(), partition.phase_errors());
            // The map form is the valid control: named encoding decodes to the
            // same value as the positional one.
            let named = rmp_serde::to_vec_named(&partition).expect("named encode");
            let restored_named = RecordsShardPartition::from_bytes(&named).expect("named decode");
            assert_eq!(
                restored_named.phase_lifecycle(),
                partition.phase_lifecycle()
            );
            assert_eq!(restored_named.phase_errors(), partition.phase_errors());
        }
        let store = ColumnStorePartition::from_accumulator(3, &accumulator_over(&[record(0)]))
            .with_phase_lifecycle(Some(lifecycle_facts(Some(1_700_000_000_000_000_000))))
            .with_phase_errors(Some(error_groups()));
        let restored =
            ColumnStorePartition::from_bytes(&store.to_bytes().expect("encode")).expect("decode");
        assert_eq!(restored.phase_lifecycle(), store.phase_lifecycle());
        assert_eq!(restored.phase_errors(), store.phase_errors());

        // A positional array lacking a trailing field decodes it with the
        // default — the same trailing-default guarantee the other appended
        // fields pin. Two truncations: without the error groups, and without
        // both phase carriers.
        let records = RecordsShardPartition::new(3, vec![record(0)])
            .with_phase_lifecycle(Some(lifecycle_facts(Some(1_700_000_000_000_000_000))));
        let truncated = rmp_serde::to_vec(&(
            records.worker_group_id,
            &records.records,
            &records.graph_supplement,
            &records.gpu_telemetry,
            &records.server_metrics,
            &records.network_rtt_ns,
            &records.probe_rtt_summary,
            &records.run_span_utc_ns,
            &records.successful_run_span_utc_ns,
            &records.profiling_window,
            &records.accuracy,
            &records.graph_allocation,
            &records.media_counters,
            &records.phase_lifecycle,
        ))
        .expect("encode");
        let restored = RecordsShardPartition::from_bytes(&truncated)
            .expect("decode without the trailing error groups");
        assert_eq!(
            restored.phase_lifecycle().map(|facts| facts.origin_utc_ns),
            Some(Some(1_700_000_000_000_000_000)),
            "the lifecycle carrier rides inside the array's earlier position"
        );
        assert_eq!(
            restored.phase_errors(),
            None,
            "a positional array lacking the trailing error groups decodes with none"
        );
        let truncated_twice = rmp_serde::to_vec(&(
            records.worker_group_id,
            &records.records,
            &records.graph_supplement,
            &records.gpu_telemetry,
            &records.server_metrics,
            &records.network_rtt_ns,
            &records.probe_rtt_summary,
            &records.run_span_utc_ns,
            &records.successful_run_span_utc_ns,
            &records.profiling_window,
            &records.accuracy,
            &records.graph_allocation,
            &records.media_counters,
        ))
        .expect("encode");
        let restored = RecordsShardPartition::from_bytes(&truncated_twice)
            .expect("decode without both trailing phase carriers");
        assert_eq!(restored.phase_lifecycle(), None);
        assert_eq!(restored.phase_errors(), None);
    }

    /// Graph runs ship no completed-window fact: the carrier's dated run
    /// origin is what aligns their rows onto the shared timeline. Two members
    /// with unequal dated origins shift by exactly their origin delta, once.
    #[test]
    fn carrier_origins_align_windowless_partitions_on_one_timeline() {
        const SECOND: i64 = 1_000_000_000;
        let origin = 1_700_000_000 * SECOND;
        let records: Vec<_> = (0..2)
            .map(|index| {
                let mut record = RecordIngest::minimal(0, SECOND, Phase::Profiling);
                record.request_index = Some(index);
                record
            })
            .collect();
        let retained: Vec<_> = records
            .iter()
            .enumerate()
            .map(|(index, record)| {
                let partition = RecordsShardPartition::new(index as u32, vec![record.clone()])
                    .with_phase_lifecycle(Some(lifecycle_facts(Some(
                        origin + index as i64 * 5 * SECOND,
                    ))));
                RecordsShardPartition::from_bytes(&partition.to_bytes().unwrap()).unwrap()
            })
            .collect();
        let folded: Vec<_> = records
            .iter()
            .enumerate()
            .map(|(index, record)| {
                let partition = ColumnStorePartition::from_store(
                    index as u32,
                    dense_store(std::slice::from_ref(record)),
                )
                .with_phase_lifecycle(Some(lifecycle_facts(Some(
                    origin + index as i64 * 5 * SECOND,
                ))));
                ColumnStorePartition::from_bytes(&partition.to_bytes().unwrap()).unwrap()
            })
            .collect();
        for merged in [
            merge_records_in_global_order(MetricsConfig::default(), retained.clone()).unwrap(),
            merge_records_by_concatenation(
                MetricsConfig::default(),
                retained.into_iter().rev().collect(),
            )
            .unwrap(),
            merge_store_partitions(MetricsConfig::default(), folded.into_iter().rev().collect())
                .unwrap(),
        ] {
            assert_eq!(
                merged.column_store().start_ns(),
                &[0.0, (5 * SECOND) as f64],
                "the later member's rows shift by exactly its origin delta"
            );
        }
    }

    /// A partition whose profiling window and lifecycle carrier disagree
    /// about their shared run origin is corrupt: refusing it beats shifting
    /// rows and lifecycle bounds by different deltas.
    #[test]
    fn merge_rejects_a_within_partition_origin_conflict() {
        let conflicted = RecordsShardPartition::new(0, vec![record(0)])
            .with_spans(PartitionSpans {
                profiling_window: Some(ProfilingWindow {
                    window_ns: (0, 1_000),
                    origin_utc_ns: Some(1_000_000),
                }),
                ..PartitionSpans::default()
            })
            .with_phase_lifecycle(Some(lifecycle_facts(Some(2_000_000))));
        let error = merge_records_in_global_order(MetricsConfig::default(), vec![conflicted])
            .expect_err("a within-partition origin conflict must be refused");
        assert!(
            matches!(error, RecordsMergeError::Timeline(message) if message.contains("origin conflict")),
            "{error}"
        );
        let conflicted = ColumnStorePartition::from_accumulator(0, &accumulator_over(&[record(0)]))
            .with_spans(PartitionSpans {
                profiling_window: Some(ProfilingWindow {
                    window_ns: (0, 1_000),
                    origin_utc_ns: Some(1_000_000),
                }),
                ..PartitionSpans::default()
            })
            .with_phase_lifecycle(Some(lifecycle_facts(Some(2_000_000))));
        let error = merge_store_partitions(MetricsConfig::default(), vec![conflicted])
            .expect_err("a within-partition origin conflict must be refused");
        assert!(
            matches!(error, StorePartitionMergeError::Timeline(message) if message.contains("origin conflict")),
            "{error}"
        );
    }

    /// A present-but-undated profiling window beside a dated carrier (or the
    /// reverse) contradicts the member's OWN dating; both directions are
    /// refused before any row shifts, while an absent window with a dated
    /// carrier — the graph shape — merges fine.
    #[test]
    fn merge_rejects_within_partition_dating_contradictions_in_both_directions() {
        let dated_window_undated_carrier = RecordsShardPartition::new(0, vec![record(0)])
            .with_spans(PartitionSpans {
                profiling_window: Some(ProfilingWindow {
                    window_ns: (0, 1_000),
                    origin_utc_ns: Some(1_000_000),
                }),
                ..PartitionSpans::default()
            })
            .with_phase_lifecycle(Some(lifecycle_facts(None)));
        let error = merge_records_in_global_order(
            MetricsConfig::default(),
            vec![dated_window_undated_carrier],
        )
        .expect_err("dated window beside an undated carrier must be refused");
        assert!(
            matches!(error, RecordsMergeError::Timeline(message) if message.contains("dated profiling window beside an undated phase lifecycle carrier")),
            "{error}"
        );
        let undated_window_dated_carrier = RecordsShardPartition::new(0, vec![record(0)])
            .with_spans(PartitionSpans {
                profiling_window: Some(ProfilingWindow {
                    window_ns: (0, 1_000),
                    origin_utc_ns: None,
                }),
                ..PartitionSpans::default()
            })
            .with_phase_lifecycle(Some(lifecycle_facts(Some(1_000_000))));
        let error = merge_records_in_global_order(
            MetricsConfig::default(),
            vec![undated_window_dated_carrier],
        )
        .expect_err("undated window beside a dated carrier must be refused");
        assert!(
            matches!(error, RecordsMergeError::Timeline(message) if message.contains("undated profiling window beside a dated phase lifecycle carrier")),
            "{error}"
        );
        // Same two directions on the store arm.
        let store_conflict = |window_origin, carrier_origin| {
            ColumnStorePartition::from_accumulator(0, &accumulator_over(&[record(0)]))
                .with_spans(PartitionSpans {
                    profiling_window: Some(ProfilingWindow {
                        window_ns: (0, 1_000),
                        origin_utc_ns: window_origin,
                    }),
                    ..PartitionSpans::default()
                })
                .with_phase_lifecycle(Some(lifecycle_facts(carrier_origin)))
        };
        let error = merge_store_partitions(
            MetricsConfig::default(),
            vec![store_conflict(Some(1_000_000), None)],
        )
        .expect_err("store arm: dated window beside an undated carrier must be refused");
        assert!(
            matches!(error, StorePartitionMergeError::Timeline(message) if message.contains("dated profiling window beside an undated")),
            "{error}"
        );
        let error = merge_store_partitions(
            MetricsConfig::default(),
            vec![store_conflict(None, Some(1_000_000))],
        )
        .expect_err("store arm: undated window beside a dated carrier must be refused");
        assert!(
            matches!(error, StorePartitionMergeError::Timeline(message) if message.contains("undated profiling window beside a dated")),
            "{error}"
        );
        // Positive: an absent window with a dated carrier is the graph shape —
        // a single dated member is its own reference and shifts by zero.
        let legit_records = RecordsShardPartition::new(0, vec![record(0)])
            .with_phase_lifecycle(Some(lifecycle_facts(Some(1_000_000))));
        merge_records_in_global_order(MetricsConfig::default(), vec![legit_records])
            .expect("absent window + dated carrier merges");
        let legit_store =
            ColumnStorePartition::from_accumulator(0, &accumulator_over(&[record(0)]))
                .with_phase_lifecycle(Some(lifecycle_facts(Some(1_000_000))));
        merge_store_partitions(MetricsConfig::default(), vec![legit_store])
            .expect("absent window + dated carrier merges");
    }

    /// A dated carrier beside an undated one mixes unrelated clock bases; the
    /// merge refuses rather than silently leaving the undated member's rows
    /// unshifted beside shifted ones.
    #[test]
    fn merge_rejects_mixed_dated_and_undated_carriers() {
        let dated = RecordsShardPartition::new(0, vec![record(0)])
            .with_phase_lifecycle(Some(lifecycle_facts(Some(1_000_000))));
        let undated = RecordsShardPartition::new(1, vec![record(1)])
            .with_phase_lifecycle(Some(lifecycle_facts(None)));
        let error = merge_records_in_global_order(MetricsConfig::default(), vec![dated, undated])
            .expect_err("a dated member beside an undated one must be refused");
        assert!(
            matches!(error, RecordsMergeError::Timeline(message) if message.contains("undated partition beside a dated origin")),
            "{error}"
        );
    }

    #[test]
    fn admission_accepts_only_a_partitions_own_valid_network_rtt() {
        let own = ColumnStorePartition::from_accumulator(2, &accumulator_over(&[record(0)]));
        assert!(own.has_valid_own_network_rtt(), "no RTT is valid");
        assert!(
            own.clone()
                .with_network_rtt_ns(Some(1_000_000.0))
                .has_valid_own_network_rtt()
        );
        for invalid in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(
                !own.clone()
                    .with_network_rtt_ns(Some(invalid))
                    .has_valid_own_network_rtt(),
                "{invalid} must be refused"
            );
        }
        // A leaf partition claiming another group's RTT is refused.
        let mut foreign = accumulator_over(&[record(0)]);
        foreign
            .apply_worker_group_network_rtt(1, Some(1_000_000.0))
            .expect("apply RTT");
        assert!(!ColumnStorePartition::from_accumulator(2, &foreign).has_valid_own_network_rtt());
        // The merge refuses it too, rather than stamping group 1's rows as group 2's.
        assert_eq!(
            merge_store_partitions(
                MetricsConfig::default(),
                vec![ColumnStorePartition::from_accumulator(2, &foreign)],
            )
            .err(),
            Some(StorePartitionMergeError::InvalidPartitionNetworkRtt { worker_group_id: 2 })
        );

        let records = RecordsShardPartition::new(2, vec![record(0)]);
        assert!(records.has_valid_network_rtt());
        assert!(
            records
                .clone()
                .with_network_rtt_ns(Some(1.0))
                .has_valid_network_rtt()
        );
        for invalid in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(
                !records
                    .clone()
                    .with_network_rtt_ns(Some(invalid))
                    .has_valid_network_rtt()
            );
        }
    }

    #[test]
    fn records_merge_leaves_an_rtt_less_groups_interleaved_rows_unstamped() {
        let mut partitions = interleaved_rtt_partitions();
        partitions[0] = partitions[0].clone().with_network_rtt_ns(None);
        let merged =
            merge_records_in_global_order(MetricsConfig::default(), partitions).expect("merge");
        for row in 0..8 {
            let expected = (row % 2 == 1).then_some(4_000_000.0);
            assert_eq!(merged.column_store().network_rtt_ns(row), expected);
        }
        assert_eq!(
            merged.network_rtt_by_worker_group(),
            &BTreeMap::from([(1, 4_000_000.0)])
        );
    }

    /// Two worker groups whose ordinals interleave (group 0 even, group 1 odd),
    /// with 0.1 ms and 4 ms RTTs.
    fn interleaved_rtt_partitions() -> Vec<RecordsShardPartition> {
        (0..2_u32)
            .map(|worker_group_id| {
                let records = (0..8)
                    .filter(|idx| idx % 2 == u64::from(worker_group_id))
                    .map(record)
                    .collect();
                let rtt_ns = if worker_group_id == 0 {
                    100_000.0
                } else {
                    4_000_000.0
                };
                RecordsShardPartition::new(worker_group_id, records)
                    .with_network_rtt_ns(Some(rtt_ns))
            })
            .collect()
    }

    #[test]
    fn records_merge_adjusts_each_interleaved_record_by_its_own_group_rtt() {
        let merged =
            merge_records_in_global_order(MetricsConfig::default(), interleaved_rtt_partitions())
                .expect("heterogeneous RTTs merge");
        assert_eq!(
            merged.network_rtt_by_worker_group(),
            &BTreeMap::from([(0, 100_000.0), (1, 4_000_000.0)])
        );
        for row in 0..8 {
            let expected = if row % 2 == 0 { 100_000.0 } else { 4_000_000.0 };
            assert_eq!(merged.column_store().network_rtt_ns(row), Some(expected));
        }
        let summary = merged.summarize();
        // Group 0 latencies 5.0/5.2/5.4/5.6 ms -> 4.9..5.5; group 1 5.1..5.7 -> 1.1..1.7.
        let (min, max) = min_max(&summary, MetricTagId::NetworkAdjustedRequestLatency);
        assert_close(min, 1.1, "group 1's fastest record minus 4 ms");
        assert_close(max, 5.5, "group 0's slowest record minus 0.1 ms");
        assert_close(
            summary
                .finite_value(MetricTagId::NetworkAdjustedRequestLatency)
                .unwrap(),
            5.35 - (0.1 + 4.0) / 2.0,
            "avg adjusted = avg raw - record-weighted mean group RTT",
        );
        assert_eq!(
            summary.finite_value(MetricTagId::NetworkAdjustedClampedRecords),
            Some(4.0),
            "group 1's four 1 ms TTFTs clamp under its 4 ms RTT"
        );
        // Stamping never touches the unadjusted metrics: identical to an RTT-free merge.
        let plain = merge_records_in_global_order(
            MetricsConfig::default(),
            interleaved_rtt_partitions()
                .into_iter()
                .map(|partition| partition.with_network_rtt_ns(None))
                .collect(),
        )
        .expect("merge")
        .summarize();
        for tag in [
            MetricTagId::RequestLatency,
            MetricTagId::TimeToFirstToken,
            MetricTagId::InterTokenLatency,
        ] {
            assert_eq!(summary.result(tag), plain.result(tag), "{tag:?} unchanged");
        }
        assert!(plain.result(MetricTagId::NetworkRtt).is_none());
    }

    /// A skip-path context overflow shipped in a retained-record partition keeps
    /// its flag across the MessagePack wire form, so the controller's merge
    /// counts it on the side channel instead of ingesting it as an error.
    #[test]
    fn records_partition_round_trips_a_context_overflow_skip() {
        let mut skipped = record(1);
        skipped.errored = true;
        skipped.context_overflow = true;
        skipped.context_overflow_skip = true;
        let partition = RecordsShardPartition::new(0, vec![record(0), skipped]);
        let restored = RecordsShardPartition::from_bytes(&partition.to_bytes().expect("encode"))
            .expect("decode");
        assert!(restored.records()[1].context_overflow_skip);
        let merged =
            merge_records_in_global_order(MetricsConfig::default(), vec![restored]).expect("merge");
        let summary = merged.export_results(&ExportContext::phase(Phase::Profiling));
        assert_eq!(summary.skipped_context_overflow_count(), 1);
        assert!(
            summary
                .finite_value(MetricTagId::ErrorRequestCount)
                .is_none_or(|v| v == 0.0)
        );
        assert!(merged.error_summary().is_empty());
    }

    #[test]
    fn records_merge_refuses_one_group_with_two_network_rtts() {
        let partitions = vec![
            RecordsShardPartition::new(0, vec![record(0)]).with_network_rtt_ns(Some(1.0e6)),
            RecordsShardPartition::new(0, vec![record(1)]).with_network_rtt_ns(Some(2.0e6)),
        ];
        assert_eq!(
            merge_records_in_global_order(MetricsConfig::default(), partitions.clone())
                .unwrap_err(),
            RecordsMergeError::NetworkRtt(MetricsMergeError::DuplicateWorkerGroupNetworkRtt {
                worker_group_id: 0
            })
        );
        assert!(merge_records_by_concatenation(MetricsConfig::default(), partitions).is_err());
    }

    #[test]
    fn concatenation_stamps_each_partition_with_its_own_rtt_even_after_an_rtt_less_group() {
        // Group 0 has no RTT: its rows must stay unstamped rather than inherit
        // group 1's value.
        let partitions = vec![
            RecordsShardPartition::new(0, vec![local_record(10, Phase::Profiling, 0)]),
            RecordsShardPartition::new(1, vec![local_record(20, Phase::Profiling, 0)])
                .with_network_rtt_ns(Some(4_000_000.0)),
            RecordsShardPartition::new(2, vec![local_record(30, Phase::Profiling, 0)])
                .with_network_rtt_ns(Some(100_000.0)),
        ];
        let merged =
            merge_records_by_concatenation(MetricsConfig::default(), partitions).expect("merge");
        assert_eq!(merged.column_store().network_rtt_ns(0), None);
        assert_eq!(merged.column_store().network_rtt_ns(1), Some(4_000_000.0));
        assert_eq!(merged.column_store().network_rtt_ns(2), Some(100_000.0));
        assert_eq!(
            merged.network_rtt_by_worker_group(),
            &BTreeMap::from([(1, 4_000_000.0), (2, 100_000.0)])
        );
    }

    fn probe(host: &str, sum_ms: f64, count: u64) -> ProbeRttSummary {
        ProbeRttSummary {
            host: host.to_string(),
            sum_ns: sum_ms * 1.0e6,
            count,
        }
    }

    /// Pooled RTT of host `a` in the tests below: (10 + 40) ms over 1 + 3 probes.
    const POOLED_A_NS: f64 = 12.5e6;

    /// Group 0 (host `a`, 1 probe of 10 ms) and group 1 (host `a`, 3 probes
    /// summing to 40 ms) interleave by ordinal; group 2 (7 ms, no summary: a
    /// fixed or overridden RTT) owns ordinals 8 and 9.
    fn pooled_records_partitions() -> Vec<RecordsShardPartition> {
        let even = (0..8).filter(|idx| idx % 2 == 0).map(record).collect();
        let odd = (0..8).filter(|idx| idx % 2 == 1).map(record).collect();
        vec![
            RecordsShardPartition::new(0, even)
                .with_network_rtt_ns(Some(10.0e6))
                .with_probe_rtt_summary(Some(probe("a", 10.0, 1))),
            RecordsShardPartition::new(1, odd)
                .with_network_rtt_ns(Some(40.0e6 / 3.0))
                .with_probe_rtt_summary(Some(probe("a", 40.0, 3))),
            RecordsShardPartition::new(2, vec![record(8), record(9)])
                .with_network_rtt_ns(Some(7.0e6)),
        ]
    }

    #[test]
    fn records_merge_pools_groups_sharing_a_host_by_probe_sample() {
        let merged =
            merge_records_in_global_order(MetricsConfig::default(), pooled_records_partitions())
                .expect("merge");
        assert_eq!(
            merged.network_rtt_by_worker_group(),
            &BTreeMap::from([(0, POOLED_A_NS), (1, POOLED_A_NS), (2, 7.0e6)])
        );
        for row in 0..8 {
            assert_eq!(merged.column_store().network_rtt_ns(row), Some(POOLED_A_NS));
        }
        for row in 8..10 {
            assert_eq!(merged.column_store().network_rtt_ns(row), Some(7.0e6));
        }
    }

    #[test]
    fn concatenation_merge_pools_groups_sharing_a_host() {
        let local = |start_ms| local_record(start_ms, Phase::Profiling, 0);
        let partitions = vec![
            RecordsShardPartition::new(0, vec![local(10)])
                .with_network_rtt_ns(Some(10.0e6))
                .with_probe_rtt_summary(Some(probe("a", 10.0, 1))),
            RecordsShardPartition::new(1, vec![local(20)])
                .with_network_rtt_ns(Some(40.0e6 / 3.0))
                .with_probe_rtt_summary(Some(probe("a", 40.0, 3))),
            RecordsShardPartition::new(2, vec![local(30)])
                .with_network_rtt_ns(Some(30.0e6))
                .with_probe_rtt_summary(Some(probe("b", 30.0, 1))),
        ];
        let merged =
            merge_records_by_concatenation(MetricsConfig::default(), partitions).expect("merge");
        assert_eq!(merged.column_store().network_rtt_ns(0), Some(POOLED_A_NS));
        assert_eq!(merged.column_store().network_rtt_ns(1), Some(POOLED_A_NS));
        assert_eq!(merged.column_store().network_rtt_ns(2), Some(30.0e6));
        assert_eq!(
            merged.network_rtt_by_worker_group(),
            &BTreeMap::from([(0, POOLED_A_NS), (1, POOLED_A_NS), (2, 30.0e6)])
        );
    }

    #[test]
    fn store_merge_stamps_each_partitions_rows_with_its_pooled_rtt() {
        // Worker groups ship their stores unstamped; the merge stamps each
        // partition's contiguous row range with its effective RTT.
        let partitions = [
            (
                0,
                vec![record(0), record(1)],
                Some(10.0e6),
                Some(probe("a", 10.0, 1)),
            ),
            (
                1,
                vec![record(2)],
                Some(40.0e6 / 3.0),
                Some(probe("a", 40.0, 3)),
            ),
            (2, vec![record(3), record(4)], Some(7.0e6), None),
            (3, vec![record(5)], None, None),
        ]
        .into_iter()
        .map(|(worker_group_id, records, rtt_ns, summary)| {
            let partition =
                ColumnStorePartition::from_store(worker_group_id, dense_store(&records))
                    .with_network_rtt_ns(rtt_ns)
                    .with_probe_rtt_summary(summary);
            assert!(partition.has_valid_own_network_rtt());
            ColumnStorePartition::from_bytes(&partition.to_bytes().expect("encode"))
                .expect("decode")
        })
        .collect();
        let merged = merge_store_partitions(MetricsConfig::default(), partitions).expect("merge");
        let expected = [
            Some(POOLED_A_NS),
            Some(POOLED_A_NS),
            Some(POOLED_A_NS),
            Some(7.0e6),
            Some(7.0e6),
            None,
        ];
        for (row, expected) in expected.into_iter().enumerate() {
            assert_eq!(
                merged.column_store().network_rtt_ns(row),
                expected,
                "row {row}"
            );
        }
        assert_eq!(
            merged.network_rtt_by_worker_group(),
            &BTreeMap::from([(0, POOLED_A_NS), (1, POOLED_A_NS), (2, 7.0e6)])
        );
    }

    #[test]
    fn merges_on_one_host_keep_the_pooled_degenerate_band() {
        // Only host `a`'s two groups: ordinals 0..8 still tile.
        let mut partitions = pooled_records_partitions();
        partitions.truncate(2);
        let summary = merge_records_in_global_order(MetricsConfig::default(), partitions)
            .expect("merge")
            .summarize();
        assert_eq!(summary.finite_value(MetricTagId::NetworkRtt), Some(12.5));
        // Equal pooled RTTs lower through the distribution kernel with the
        // oracle's degenerate band, never a bare scalar.
        assert!(
            summary
                .result(MetricTagId::NetworkRtt)
                .and_then(MetricResult::distribution)
                .is_some()
        );
    }

    #[test]
    fn merge_refuses_one_group_with_two_probe_summaries() {
        let partitions = vec![
            RecordsShardPartition::new(0, vec![record(0)])
                .with_network_rtt_ns(Some(1.0e6))
                .with_probe_rtt_summary(Some(probe("a", 1.0, 1))),
            RecordsShardPartition::new(0, vec![record(1)])
                .with_network_rtt_ns(Some(1.0e6))
                .with_probe_rtt_summary(Some(probe("b", 1.0, 1))),
        ];
        assert_eq!(
            merge_records_in_global_order(MetricsConfig::default(), partitions).unwrap_err(),
            RecordsMergeError::NetworkRtt(MetricsMergeError::DuplicateWorkerGroupNetworkRtt {
                worker_group_id: 0
            })
        );
    }

    #[test]
    fn admission_refuses_an_invalid_or_rtt_less_probe_summary() {
        let invalid_summaries = [
            probe("", 1.0, 1),
            probe(&"h".repeat(256), 1.0, 1),
            probe("a", 0.0, 1),
            probe("a", f64::NAN, 1),
            probe("a", f64::INFINITY, 1),
            probe("a", 1.0, 0),
        ];
        let records = RecordsShardPartition::new(2, vec![record(0)]).with_network_rtt_ns(Some(1.0));
        let store = ColumnStorePartition::from_store(2, dense_store(&[record(0)]))
            .with_network_rtt_ns(Some(1.0));
        let valid = probe(&"h".repeat(255), 1.0, 1);
        assert!(
            records
                .clone()
                .with_probe_rtt_summary(Some(valid.clone()))
                .has_valid_network_rtt()
        );
        assert!(
            store
                .clone()
                .with_probe_rtt_summary(Some(valid.clone()))
                .has_valid_own_network_rtt()
        );
        for summary in invalid_summaries {
            assert!(
                !records
                    .clone()
                    .with_probe_rtt_summary(Some(summary.clone()))
                    .has_valid_network_rtt(),
                "{summary:?}"
            );
            assert!(
                !store
                    .clone()
                    .with_probe_rtt_summary(Some(summary.clone()))
                    .has_valid_own_network_rtt(),
                "{summary:?}"
            );
        }
        // A summary without the RTT it describes is refused.
        assert!(
            !RecordsShardPartition::new(2, vec![record(0)])
                .with_probe_rtt_summary(Some(valid.clone()))
                .has_valid_network_rtt()
        );
        assert!(
            !ColumnStorePartition::from_store(2, dense_store(&[record(0)]))
                .with_probe_rtt_summary(Some(valid))
                .has_valid_own_network_rtt()
        );
    }

    #[test]
    fn probe_summaries_round_trip_and_default_when_absent_from_the_wire() {
        let records = RecordsShardPartition::new(3, vec![record(0)])
            .with_network_rtt_ns(Some(4.0e6))
            .with_probe_rtt_summary(Some(probe("a", 8.0, 2)));
        let restored = RecordsShardPartition::from_bytes(&records.to_bytes().expect("encode"))
            .expect("decode");
        assert_eq!(restored.probe_rtt_summary(), Some(&probe("a", 8.0, 2)));
        assert_eq!(restored.network_rtt_ns(), Some(4.0e6));
        let truncated = rmp_serde::to_vec(&(
            records.worker_group_id,
            &records.records,
            &records.graph_supplement,
            &records.gpu_telemetry,
            &records.server_metrics,
            records.network_rtt_ns,
        ))
        .expect("encode");
        let restored = RecordsShardPartition::from_bytes(&truncated).expect("decode");
        assert_eq!(restored.network_rtt_ns(), Some(4.0e6));
        assert_eq!(restored.probe_rtt_summary(), None);

        let store = ColumnStorePartition::from_store(3, dense_store(&[record(0)]))
            .with_network_rtt_ns(Some(4.0e6))
            .with_probe_rtt_summary(Some(probe("a", 8.0, 2)));
        let restored =
            ColumnStorePartition::from_bytes(&store.to_bytes().expect("encode")).expect("decode");
        assert_eq!(restored.probe_rtt_summary(), Some(&probe("a", 8.0, 2)));
        let truncated = rmp_serde::to_vec(&(
            store.worker_group_id,
            &store.store,
            &store.graph_supplement,
            &store.injected_scalars,
            &store.error_summary,
            &store.gpu_telemetry,
            &store.server_metrics,
            &store.network_rtt_by_worker_group,
        ))
        .expect("encode");
        let restored = ColumnStorePartition::from_bytes(&truncated).expect("decode");
        assert_eq!(
            restored.network_rtt_by_worker_group(),
            &BTreeMap::from([(3, 4.0e6)])
        );
        assert_eq!(restored.probe_rtt_summary(), None);
    }

    fn measured_media() -> aiperf_core::model::metrics::media_fetch::MediaFetchDistributions {
        let distribution = |tag, values| {
            aiperf_core::model::metrics::linear_distribution(tag, values, f64::NAN, 1)
        };
        aiperf_core::model::metrics::media_fetch::MediaFetchDistributions {
            time_to_media_fetch: distribution("time_to_media_fetch", vec![300.0, 400.0, 500.0]),
            media_serving_latency: distribution("media_serving_latency", vec![40.0, 60.0, 80.0]),
            media_time_to_first_byte: distribution(
                "media_time_to_first_byte",
                vec![20.0, 30.0, 40.0],
            ),
            media_transfer_duration: distribution(
                "media_transfer_duration",
                vec![10.0, 15.0, 20.0],
            ),
            media_bytes_served: distribution("media_bytes_served", vec![300.0, 500.0]),
            media_fetch_count: distribution("media_fetch_count", vec![1.0, 2.0]),
        }
    }

    #[test]
    fn media_distributions_append_after_phase_errors_on_both_positional_wires() {
        let mut virtual_measured = measured_media();
        virtual_measured.time_to_media_fetch = None;
        for distributions in [
            None,
            Some(Default::default()),
            Some(measured_media()),
            Some(virtual_measured),
        ] {
            let completed_fetches = distributions.as_ref().map_or(3, |value| {
                value
                    .media_serving_latency
                    .as_ref()
                    .map_or(0, |stats| stats.count as u64)
            });
            let counters = aiperf_core::model::metrics::report::MediaFetchCounters {
                total_fetches: completed_fetches,
                completed_fetches,
                incomplete_fetches: 0,
                unmatched: 1,
                negative_ttmf: 0,
            };
            let records = RecordsShardPartition::new(0, vec![record(0)])
                .with_accuracy(Some(accuracy_fixture()))
                .with_graph_allocation(Some(
                    aiperf_workloads::graph::placement::PreparedGraphAllocation::new(2).unwrap(),
                ))
                .with_media_counters(Some(counters))
                .with_phase_lifecycle(Some(lifecycle_facts(Some(1000))))
                .with_phase_errors(Some(Vec::new()))
                .with_media_distributions(distributions.clone());
            let store = ColumnStorePartition::from_accumulator(0, &accumulator_over(&[record(0)]))
                .with_accuracy(Some(accuracy_fixture()))
                .with_graph_allocation(records.graph_allocation())
                .with_media_counters(Some(counters))
                .with_phase_lifecycle(records.phase_lifecycle().cloned())
                .with_phase_errors(Some(Vec::new()))
                .with_media_distributions(distributions.clone());
            for named in [false, true] {
                let bytes = if named {
                    rmp_serde::to_vec_named(&records).unwrap()
                } else {
                    records.to_bytes().unwrap()
                };
                let restored: RecordsShardPartition = rmp_serde::from_slice(&bytes).unwrap();
                assert_eq!(restored.media_distributions(), distributions.as_ref());
                assert_eq!(restored.media_counters(), Some(counters));
                assert_eq!(
                    rmp_serde::to_vec(&restored.accuracy()).unwrap(),
                    rmp_serde::to_vec(&records.accuracy()).unwrap()
                );
                assert_eq!(restored.graph_allocation(), records.graph_allocation());
                assert_eq!(restored.phase_lifecycle(), records.phase_lifecycle());
                assert_eq!(restored.phase_errors(), records.phase_errors());
                let bytes = if named {
                    rmp_serde::to_vec_named(&store).unwrap()
                } else {
                    store.to_bytes().unwrap()
                };
                let restored: ColumnStorePartition = rmp_serde::from_slice(&bytes).unwrap();
                assert_eq!(restored.media_distributions(), distributions.as_ref());
                assert_eq!(restored.media_counters(), Some(counters));
                assert_eq!(
                    rmp_serde::to_vec(&restored.accuracy()).unwrap(),
                    rmp_serde::to_vec(&store.accuracy()).unwrap()
                );
                assert_eq!(restored.graph_allocation(), store.graph_allocation());
                assert_eq!(restored.phase_lifecycle(), store.phase_lifecycle());
                assert_eq!(restored.phase_errors(), store.phase_errors());
            }
            // Serialize the exact predecessor prefixes, not new frames with nil tails.
            for with_phase_errors in [false, true] {
                use serde::ser::{SerializeSeq, Serializer};
                let mut bytes = Vec::new();
                let mut serializer = rmp_serde::Serializer::new(&mut bytes);
                let mut seq = serializer
                    .serialize_seq(Some(if with_phase_errors { 15 } else { 13 }))
                    .unwrap();
                macro_rules! fields { ($($field:ident),+) => { $(seq.serialize_element(&records.$field).unwrap();)+ }; }
                fields!(
                    worker_group_id,
                    records,
                    graph_supplement,
                    gpu_telemetry,
                    server_metrics,
                    network_rtt_ns,
                    probe_rtt_summary,
                    run_span_utc_ns,
                    successful_run_span_utc_ns,
                    profiling_window,
                    accuracy,
                    graph_allocation,
                    media_counters
                );
                if with_phase_errors {
                    seq.serialize_element(&records.phase_lifecycle).unwrap();
                    seq.serialize_element(&records.phase_errors).unwrap();
                }
                seq.end().unwrap();
                let restored: RecordsShardPartition = rmp_serde::from_slice(&bytes).unwrap();
                assert!(restored.media_distributions().is_none());
                assert_eq!(restored.media_counters(), Some(counters));
                assert_eq!(restored.phase_errors().is_some(), with_phase_errors);
                let mut bytes = Vec::new();
                let mut serializer = rmp_serde::Serializer::new(&mut bytes);
                let mut seq = serializer
                    .serialize_seq(Some(if with_phase_errors { 17 } else { 15 }))
                    .unwrap();
                macro_rules! fields { ($($field:ident),+) => { $(seq.serialize_element(&store.$field).unwrap();)+ }; }
                fields!(
                    worker_group_id,
                    store,
                    graph_supplement,
                    injected_scalars,
                    error_summary,
                    gpu_telemetry,
                    server_metrics,
                    network_rtt_by_worker_group,
                    probe_rtt_summary,
                    run_span_utc_ns,
                    successful_run_span_utc_ns,
                    profiling_window,
                    accuracy,
                    graph_allocation,
                    media_counters
                );
                if with_phase_errors {
                    seq.serialize_element(&store.phase_lifecycle).unwrap();
                    seq.serialize_element(&store.phase_errors).unwrap();
                }
                seq.end().unwrap();
                let restored: ColumnStorePartition = rmp_serde::from_slice(&bytes).unwrap();
                assert!(restored.media_distributions().is_none());
                assert_eq!(restored.media_counters(), Some(counters));
                assert_eq!(restored.phase_errors().is_some(), with_phase_errors);
            }
        }
    }

    #[test]
    fn branch_stats_ride_both_positional_wires_and_default_absent_on_older_frames() {
        let stats = aiperf_core::model::report::report_output::BranchStats {
            children_spawned: 3,
            parents_suspended: 2,
            parents_resumed: 1,
            ..Default::default()
        };
        let records = RecordsShardPartition::new(0, vec![record(0)]).with_branch_stats(Some(stats));
        let store = ColumnStorePartition::from_accumulator(0, &accumulator_over(&[record(0)]))
            .with_branch_stats(Some(stats));
        for named in [false, true] {
            let bytes = if named {
                rmp_serde::to_vec_named(&records).unwrap()
            } else {
                records.to_bytes().unwrap()
            };
            let restored: RecordsShardPartition = rmp_serde::from_slice(&bytes).unwrap();
            assert_eq!(restored.branch_stats(), Some(stats));
            let bytes = if named {
                rmp_serde::to_vec_named(&store).unwrap()
            } else {
                store.to_bytes().unwrap()
            };
            let restored: ColumnStorePartition = rmp_serde::from_slice(&bytes).unwrap();
            assert_eq!(restored.branch_stats(), Some(stats));
        }
        let absent = RecordsShardPartition::new(0, vec![record(0)]);
        let restored: RecordsShardPartition =
            rmp_serde::from_slice(&absent.to_bytes().unwrap()).unwrap();
        assert_eq!(restored.branch_stats(), None);

        // The exact predecessor frames end at `media_distributions` with no
        // `branch_stats` element at all; both shapes decode it as absent and
        // keep every earlier field.
        use serde::ser::{SerializeSeq, Serializer};
        let distributions = Some(measured_media());
        let records = records.with_media_distributions(distributions.clone());
        let mut bytes = Vec::new();
        let mut serializer = rmp_serde::Serializer::new(&mut bytes);
        let mut seq = serializer.serialize_seq(Some(16)).unwrap();
        macro_rules! fields { ($($field:ident),+) => { $(seq.serialize_element(&records.$field).unwrap();)+ }; }
        fields!(
            worker_group_id,
            records,
            graph_supplement,
            gpu_telemetry,
            server_metrics,
            network_rtt_ns,
            probe_rtt_summary,
            run_span_utc_ns,
            successful_run_span_utc_ns,
            profiling_window,
            accuracy,
            graph_allocation,
            media_counters,
            phase_lifecycle,
            phase_errors,
            media_distributions
        );
        seq.end().unwrap();
        let restored: RecordsShardPartition = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(restored.branch_stats(), None);
        assert_eq!(restored.media_distributions(), distributions.as_ref());

        let store = store.with_media_distributions(distributions.clone());
        let mut bytes = Vec::new();
        let mut serializer = rmp_serde::Serializer::new(&mut bytes);
        let mut seq = serializer.serialize_seq(Some(18)).unwrap();
        macro_rules! fields { ($($field:ident),+) => { $(seq.serialize_element(&store.$field).unwrap();)+ }; }
        fields!(
            worker_group_id,
            store,
            graph_supplement,
            injected_scalars,
            error_summary,
            gpu_telemetry,
            server_metrics,
            network_rtt_by_worker_group,
            probe_rtt_summary,
            run_span_utc_ns,
            successful_run_span_utc_ns,
            profiling_window,
            accuracy,
            graph_allocation,
            media_counters,
            phase_lifecycle,
            phase_errors,
            media_distributions
        );
        seq.end().unwrap();
        let restored: ColumnStorePartition = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(restored.branch_stats(), None);
        assert_eq!(restored.media_distributions(), distributions.as_ref());
    }

    #[test]
    fn media_distribution_domain_validation_runs_on_real_partition_decode() {
        let mut invalid = measured_media();
        invalid.time_to_media_fetch.as_mut().unwrap().std = Some(f64::NAN);
        let records = RecordsShardPartition::new(0, Vec::new())
            .with_media_distributions(Some(invalid.clone()));
        let store = ColumnStorePartition::from_store(0, ColumnStore::new())
            .with_media_distributions(Some(invalid));
        assert!(
            rmp_serde::from_slice::<RecordsShardPartition>(&records.to_bytes().unwrap()).is_err()
        );
        assert!(rmp_serde::from_slice::<ColumnStorePartition>(&store.to_bytes().unwrap()).is_err());
    }

    #[test]
    fn media_counters_round_trip_on_both_partition_shapes() {
        let counters = aiperf_core::model::metrics::report::MediaFetchCounters {
            total_fetches: 4,
            completed_fetches: 4,
            incomplete_fetches: 0,
            unmatched: 1,
            negative_ttmf: 2,
        };
        // Zero counters are a real wired-empty drain and must survive verbatim.
        let zero = aiperf_core::model::metrics::report::MediaFetchCounters::default();

        for owned in [Some(counters), Some(zero), None] {
            let records = RecordsShardPartition::new(0, vec![record(0)]).with_media_counters(owned);
            let restored = RecordsShardPartition::from_bytes(&records.to_bytes().expect("encode"))
                .expect("decode");
            assert_eq!(restored.media_counters(), owned);

            let store = ColumnStorePartition::from_store(0, dense_store(&[record(0)]))
                .with_media_counters(owned);
            let restored = ColumnStorePartition::from_bytes(&store.to_bytes().expect("encode"))
                .expect("decode");
            assert_eq!(restored.media_counters(), owned);
        }
    }

    fn accuracy_fixture() -> aiperf_core::model::metrics::accuracy::AccuracyPartition {
        use aiperf_core::model::metrics::accuracy::{AccuracyRecord, GradingResult};
        use aiperf_core::model::report::accuracy_output::CorrelationId;
        use aiperf_core::model::report::accuracy_output::TaskId;
        aiperf_core::model::metrics::accuracy::AccuracyPartition {
            records: vec![AccuracyRecord {
                correlation_id: CorrelationId::new("one"),
                task: TaskId::new("math"),
                phase: aiperf_core::model::metrics::window::Phase::Profiling,
                start_ns: 0,
                end_ns: 10,
                result: GradingResult {
                    correct: true,
                    unparsed: false,
                    confidence: Some(1.0),
                    extracted: None,
                    ground_truth: None,
                    reasoning: None,
                },
            }],
            export_records: None,
            tasks: [TaskId::new("math")].into(),
            evaluator: serde_json::from_value(serde_json::json!({
                "protocol": 1, "worker_version": "fixture", "python_version": "none",
                "python_executable": "none", "packages": {}, "worker_source_sha256": "fixture",
                "benchmark": "fixture", "grader": "fixture",
                "dataset": {"provider": "fixture", "revision": "pinned", "evaluation_splits": ["test"]}
            }))
            .unwrap(),
            run_origin_utc_ns: None,
        }
    }

    #[test]
    fn media_counters_coexist_with_accuracy_and_graph_allocation_on_the_wire() {
        let counters = aiperf_core::model::metrics::report::MediaFetchCounters {
            total_fetches: 4,
            completed_fetches: 4,
            incomplete_fetches: 0,
            unmatched: 1,
            negative_ttmf: 2,
        };
        let allocation =
            aiperf_workloads::graph::placement::PreparedGraphAllocation::new(2).unwrap();
        // Every trailing optional field populated at once, on both shapes.
        let records = RecordsShardPartition::new(0, vec![record(0)])
            .with_accuracy(Some(accuracy_fixture()))
            .with_graph_allocation(Some(allocation))
            .with_media_counters(Some(counters));
        let restored = RecordsShardPartition::from_bytes(&records.to_bytes().expect("encode"))
            .expect("decode");
        assert_eq!(restored.media_counters(), Some(counters));
        assert_eq!(restored.graph_allocation(), Some(allocation));
        assert!(restored.accuracy().is_some());

        let store = ColumnStorePartition::from_store(0, dense_store(&[record(0)]))
            .with_accuracy(Some(accuracy_fixture()))
            .with_graph_allocation(Some(allocation))
            .with_media_counters(Some(counters));
        let restored =
            ColumnStorePartition::from_bytes(&store.to_bytes().expect("encode")).expect("decode");
        assert_eq!(restored.media_counters(), Some(counters));
        assert_eq!(restored.graph_allocation(), Some(allocation));
        assert!(restored.accuracy().is_some());
    }

    #[test]
    fn media_counters_default_when_absent_from_older_wire_frames() {
        let records = RecordsShardPartition::new(0, vec![record(0)]).with_media_counters(Some(
            aiperf_core::model::metrics::report::MediaFetchCounters {
                total_fetches: 4,
                completed_fetches: 4,
                incomplete_fetches: 0,
                unmatched: 0,
                negative_ttmf: 0,
            },
        ));
        // A frame ending at the graph allocation (the pre-media layout) decodes
        // with the counters defaulted to None.
        let graph_ending = rmp_serde::to_vec(&(
            records.worker_group_id,
            &records.records,
            &records.graph_supplement,
            &records.gpu_telemetry,
            &records.server_metrics,
            records.network_rtt_ns,
            &records.probe_rtt_summary,
            &records.run_span_utc_ns,
            &records.successful_run_span_utc_ns,
            &records.profiling_window,
            &records.accuracy,
            &records.graph_allocation,
        ))
        .expect("encode");
        let restored = RecordsShardPartition::from_bytes(&graph_ending)
            .expect("decode without the trailing media counters");
        assert_eq!(restored.media_counters(), None);
        // A frame ending at the accuracy custody (the pre-graph layout) decodes
        // with both trailing fields defaulted.
        let accuracy_ending = rmp_serde::to_vec(&(
            records.worker_group_id,
            &records.records,
            &records.graph_supplement,
            &records.gpu_telemetry,
            &records.server_metrics,
            records.network_rtt_ns,
            &records.probe_rtt_summary,
            &records.run_span_utc_ns,
            &records.successful_run_span_utc_ns,
            &records.profiling_window,
            &records.accuracy,
        ))
        .expect("encode");
        let restored = RecordsShardPartition::from_bytes(&accuracy_ending)
            .expect("decode without the trailing graph allocation and media counters");
        assert_eq!(restored.media_counters(), None);
        assert_eq!(restored.graph_allocation(), None);

        let store = ColumnStorePartition::from_store(0, dense_store(&[record(0)]))
            .with_media_counters(Some(
                aiperf_core::model::metrics::report::MediaFetchCounters {
                    total_fetches: 4,
                    completed_fetches: 4,
                    incomplete_fetches: 0,
                    unmatched: 0,
                    negative_ttmf: 0,
                },
            ));
        let graph_ending = rmp_serde::to_vec(&(
            store.worker_group_id,
            &store.store,
            &store.graph_supplement,
            &store.injected_scalars,
            &store.error_summary,
            &store.gpu_telemetry,
            &store.server_metrics,
            &store.network_rtt_by_worker_group,
            &store.probe_rtt_summary,
            &store.run_span_utc_ns,
            &store.successful_run_span_utc_ns,
            &store.profiling_window,
            &store.accuracy,
            &store.graph_allocation,
        ))
        .expect("encode");
        let restored = ColumnStorePartition::from_bytes(&graph_ending)
            .expect("decode without the trailing media counters");
        assert_eq!(restored.media_counters(), None);
        // A store frame ending at the accuracy custody (the pre-graph layout)
        // decodes with both trailing fields defaulted.
        let accuracy_ending = rmp_serde::to_vec(&(
            store.worker_group_id,
            &store.store,
            &store.graph_supplement,
            &store.injected_scalars,
            &store.error_summary,
            &store.gpu_telemetry,
            &store.server_metrics,
            &store.network_rtt_by_worker_group,
            &store.probe_rtt_summary,
            &store.run_span_utc_ns,
            &store.successful_run_span_utc_ns,
            &store.profiling_window,
            &store.accuracy,
        ))
        .expect("encode");
        let restored = ColumnStorePartition::from_bytes(&accuracy_ending)
            .expect("decode without the trailing graph allocation and media counters");
        assert_eq!(restored.media_counters(), None);
        assert_eq!(restored.graph_allocation(), None);
    }

    #[test]
    fn store_partition_merge_refuses_conflicting_injected_scalars() {
        let mut first = accumulator_over(&[record(0)]);
        first.inject_scalar(
            MetricTagId::TotalGpuPower,
            MetricValue::from_f64(40.0, false),
        );
        let mut second = accumulator_over(&[record(1)]);
        second.inject_scalar(
            MetricTagId::TotalGpuPower,
            MetricValue::from_f64(99.0, false),
        );

        let partitions = [
            ColumnStorePartition::from_accumulator(0, &first),
            ColumnStorePartition::from_accumulator(1, &second),
        ]
        .into_iter()
        .collect();
        let result = merge_store_partitions(MetricsConfig::default(), partitions);

        assert_eq!(
            result.unwrap_err(),
            StorePartitionMergeError::Metrics(MetricsMergeError::InjectedScalarConflict(
                MetricTagId::TotalGpuPower
            ))
        );
    }

    #[test]
    fn store_partition_merge_fails_closed_on_duplicate_gpu_owner() {
        let partitions = vec![
            ColumnStorePartition::from_accumulator(0, &MetricsAccumulator::new())
                .with_gpu_telemetry(gpu_wire_state(10.0)),
            ColumnStorePartition::from_accumulator(1, &MetricsAccumulator::new())
                .with_gpu_telemetry(gpu_wire_state(20.0)),
        ];

        assert!(
            merge_store_partitions(MetricsConfig::default(), partitions).is_err(),
            "duplicate GPU ownership must fail the folded-store reduction"
        );
    }

    #[test]
    fn store_partition_merge_sums_error_summary_by_key_across_worker_groups() {
        use aiperf_core::model::exchange::measure::ErrorDetails;

        let mut errored_a = record(0);
        errored_a.errored = true;
        errored_a.error_details = Some(ErrorDetails::http(503, "unavailable"));
        let mut errored_b = record(1);
        errored_b.errored = true;
        errored_b.error_details = Some(ErrorDetails::http(503, "unavailable"));
        let mut errored_c = record(2);
        errored_c.errored = true;
        errored_c.error_details = Some(ErrorDetails::http(500, "server error"));

        let first = accumulator_over(&[errored_a, errored_b]);
        let second = accumulator_over(&[errored_c]);
        let partitions = [
            ColumnStorePartition::from_accumulator(0, &first),
            ColumnStorePartition::from_accumulator(1, &second),
        ]
        .into_iter()
        .map(|partition| {
            ColumnStorePartition::from_bytes(&partition.to_bytes().expect("encode"))
                .expect("decode")
        })
        .collect();
        let merged = merge_store_partitions(MetricsConfig::default(), partitions).expect("merge");

        let summary = merged.error_summary();
        assert_eq!(
            summary.get(&(
                Some(503),
                "HttpError".to_string(),
                "unavailable".to_string()
            )),
            Some(&ErrorSummaryEntry {
                count: 2,
                cause: None,
                cause_chain: None,
            }),
            "two worker groups' matching (code, type, message) keys sum rather \
             than overwrite"
        );
        assert_eq!(
            summary.get(&(
                Some(500),
                "HttpError".to_string(),
                "server error".to_string()
            )),
            Some(&ErrorSummaryEntry {
                count: 1,
                cause: None,
                cause_chain: None,
            })
        );
    }

    #[test]
    fn store_partition_merge_keeps_the_first_seen_causal_representative() {
        use aiperf_core::model::exchange::measure::ErrorDetails;

        // An entry's bounded cause/cause_chain cross the MessagePack
        // wire and the merge — the group's representative is the first-seen
        // record's causal metadata, while counts still sum across groups.
        let mut with_cause = record(3);
        with_cause.errored = true;
        let mut details = ErrorDetails::http(503, "unavailable");
        details.cause =
            Some("TCP connect to 10.0.0.1:443: Connection refused (os error 111)".to_string());
        details.cause_chain = Some(vec!["HttpError".to_string(), "ConnectError".to_string()]);
        with_cause.error_details = Some(details);

        // Same (code, type, message) key with no causal metadata: merging it
        // first must not win the representative slot... but it cannot, because
        // the representative is the FIRST partition's entry — so pin both
        // orders to prove first-seen semantics rather than incidental order.
        let mut without_cause = record(4);
        without_cause.errored = true;
        without_cause.error_details = Some(ErrorDetails::http(503, "unavailable"));

        let cause_partition = accumulator_over(&[with_cause]);
        let plain_partition = accumulator_over(&[without_cause]);
        let wire_roundtrip = |partition: ColumnStorePartition| {
            ColumnStorePartition::from_bytes(&partition.to_bytes().expect("encode"))
                .expect("decode")
        };

        let merged = merge_store_partitions(
            MetricsConfig::default(),
            vec![
                wire_roundtrip(ColumnStorePartition::from_accumulator(0, &cause_partition)),
                wire_roundtrip(ColumnStorePartition::from_accumulator(1, &plain_partition)),
            ],
        )
        .expect("merge");
        let key = (
            Some(503),
            "HttpError".to_string(),
            "unavailable".to_string(),
        );
        assert_eq!(
            merged.error_summary().get(&key),
            Some(&ErrorSummaryEntry {
                count: 2,
                cause: Some(
                    "TCP connect to 10.0.0.1:443: Connection refused (os error 111)".to_string()
                ),
                cause_chain: Some(vec!["HttpError".to_string(), "ConnectError".to_string()]),
            }),
            "the first worker group's causal representative survives the wire \
             round-trip and the fold"
        );

        let reversed = merge_store_partitions(
            MetricsConfig::default(),
            vec![
                wire_roundtrip(ColumnStorePartition::from_accumulator(0, &plain_partition)),
                wire_roundtrip(ColumnStorePartition::from_accumulator(1, &cause_partition)),
            ],
        )
        .expect("merge");
        assert_eq!(
            reversed.error_summary().get(&key),
            Some(&ErrorSummaryEntry {
                count: 2,
                cause: None,
                cause_chain: None,
            }),
            "first-seen semantics: the plain entry wins the representative slot \
             when its worker group folds first"
        );
    }

    #[test]
    fn store_partition_merge_is_deterministic_at_a_fixed_topology() {
        let records: Vec<_> = (0..20).map(record).collect();
        let mut cell0 = MetricsAccumulator::new();
        let mut cell1 = MetricsAccumulator::new();
        for (index, record) in records.iter().enumerate() {
            let mut record = record.clone();
            // Dense per-worker-group slots so append_store's dense-store precondition holds.
            record.request_index = None;
            if index % 2 == 0 {
                cell0.process_record(&record);
            } else {
                cell1.process_record(&record);
            }
        }
        let p0 = ColumnStorePartition::from_accumulator(0, &cell0);
        let p1 = ColumnStorePartition::from_accumulator(1, &cell1);

        let first = merge_store_partitions(MetricsConfig::default(), vec![p0.clone(), p1.clone()])
            .expect("merge");
        let second = merge_store_partitions(MetricsConfig::default(), vec![p1, p0]).expect("merge");
        // worker_group_id-ordered reduction is identical regardless of input order.
        assert_eq!(first.summarize(), second.summarize());
        assert_eq!(first.record_count(), 20);
    }

    #[test]
    fn sketch_store_partitions_merge_matches_single_sketch_and_carry_the_count() {
        use aiperf_core::model::metrics::MetricsStorageMode;
        // Each sketch worker group folds records into a bounded t-digest store with no rows.
        // The controller merges the stores in pinned worker-group order (deterministic
        // at that order; approximately associative across orders).
        // Counts and extrema stay exact. Sums can round differently across orders.
        // Percentiles are approximate. The record total travels with the store.
        // A sketch store's `record_count()`
        // is 0, so `ingested_count()` is the only surviving total across ship+merge.
        let sketch_cfg = || MetricsConfig {
            storage_mode: MetricsStorageMode::Sketch { compression: 100.0 },
            ..MetricsConfig::default()
        };
        let records: Vec<_> = (0..30).map(record).collect();

        // Compare against one sketch over every record.
        let mut single = MetricsAccumulator::with_config(sketch_cfg());
        for r in &records {
            single.process_record(r);
        }

        // Three worker groups, each folding a disjoint round-robin third into its own sketch,
        // shipped through the msgpack wire form exactly as a worker group ships to the controller.
        let mut partitions = Vec::new();
        for worker_group in 0..3u32 {
            let mut acc = MetricsAccumulator::with_config(sketch_cfg());
            for (idx, r) in records.iter().enumerate() {
                if idx as u32 % 3 == worker_group {
                    acc.process_record(r);
                }
            }
            // The store folded-and-cleared every row; only the counter survives.
            assert_eq!(acc.record_count(), 0, "a sketch store retains no rows");
            assert_eq!(
                acc.ingested_count(),
                10,
                "per-worker-group fold count survives the clear"
            );
            let bytes = ColumnStorePartition::from_accumulator(worker_group, &acc)
                .to_bytes()
                .expect("encode");
            partitions.push(ColumnStorePartition::from_bytes(&bytes).expect("decode"));
        }

        let merged = merge_store_partitions(sketch_cfg(), partitions).expect("merge");

        // The true total survives fold-and-clear + serialize + the pinned-order merge,
        // even
        // though the merged store retains no rows (this is what the controller's outcome
        // `record_count` reads via `ingested_count`).
        assert_eq!(merged.record_count(), 0);
        assert_eq!(merged.ingested_count(), 30);

        let single_sum = single.summarize();
        let merged_sum = merged.summarize();
        assert_eq!(
            merged_sum.finite_value(MetricTagId::RequestCount),
            single_sum.finite_value(MetricTagId::RequestCount),
            "request count is exact across the sketch merge",
        );
        let single_lat = single_sum
            .result(MetricTagId::RequestLatency)
            .unwrap()
            .distribution()
            .unwrap();
        let merged_lat = merged_sum
            .result(MetricTagId::RequestLatency)
            .unwrap()
            .distribution()
            .unwrap();
        // Exact: count, min, max (t-digest anchors the extrema exactly).
        assert_eq!(merged_lat.count, single_lat.count);
        assert_eq!(merged_lat.min, single_lat.min);
        assert_eq!(merged_lat.max, single_lat.max);
        // Within a few ULPs: the sum/avg (reordered Welford combine on the merge).
        if let (Some(m), Some(s)) = (merged_lat.sum.as_f64(), single_lat.sum.as_f64()) {
            rel_close_f64(m, s, "sketch merge latency sum");
        }
        if let (Some(m), Some(s)) = (merged_lat.avg.as_f64(), single_lat.avg.as_f64()) {
            rel_close_f64(m, s, "sketch merge latency avg");
        }
    }

    /// Relative-tolerance float comparison for store-merge parity:
    /// sums/means may drift a few ULPs from the reordered f64 summation (`~1e-9`).
    fn rel_close_f64(a: f64, b: f64, context: &str) {
        if a == b {
            return;
        }
        let denom = a.abs().max(b.abs()).max(1.0);
        assert!(
            (a - b).abs() / denom <= 1e-9,
            "{context}: {a} vs {b} exceeds 1e-9 relative tolerance"
        );
    }

    /// A finite [`MetricValue`] pair within tolerance; a non-finite pair must match
    /// exactly (a `+inf`/`NaN` sentinel is a present-vs-absent distinction, not a sum).
    fn rel_close_mv(a: MetricValue, b: MetricValue, context: &str) {
        match (a.as_f64(), b.as_f64()) {
            (Some(a), Some(b)) => rel_close_f64(a, b, context),
            _ => assert_eq!(a, b, "{context}: non-finite values must match exactly"),
        }
    }

    #[test]
    fn worker_group_message_store_partition_round_trips_through_messagepack() {
        // A folded ColumnStorePartition carried inside a
        // WorkerGroupMessage must survive the exact rmp-serde path the velo transport uses,
        // preserving the store's NaN-sparse columns (present-vs-absent semantics).
        use crate::distributed::transport::WorkerGroupMessage;
        let records: Vec<_> = (0..10).map(record).collect();
        let source = accumulator_over(&records);
        let message = WorkerGroupMessage::StorePartition(Box::new(
            ColumnStorePartition::from_accumulator(2, &source),
        ));

        let bytes = rmp_serde::to_vec(&message).expect("encode WorkerGroupMessage::StorePartition");
        let restored: WorkerGroupMessage = rmp_serde::from_slice(&bytes).expect("decode");
        let WorkerGroupMessage::StorePartition(partition) = restored else {
            panic!("round-trip must preserve the StorePartition variant");
        };
        assert_eq!(partition.worker_group_id(), 2);
        assert_eq!(partition.record_count(), 10);
        let restored_acc =
            MetricsAccumulator::from_column_store(MetricsConfig::default(), partition.into_store());
        assert_eq!(
            restored_acc.summarize(),
            source.summarize(),
            "a wire-shipped store partition summarizes identically to its source"
        );
    }

    #[test]
    fn n_store_partitions_merge_within_tolerance_of_the_union() {
        // N worker groups each fold their round-robin share into a
        // LOCAL-dense EXACT accumulator, ship the folded store over the wire, and the
        // controller appends them. The merged summary must be WITHIN TOLERANCE of a
        // single accumulator fed the union — counts/min/max/percentiles/std bit-exact
        // (order-independent sorted reductions), sums/means within `1e-9` (the
        // concatenated f64 summation order differs from the union's row order).
        let records: Vec<_> = (0..24).map(record).collect();

        // Union reference: every record folded into one accumulator, dense-appended.
        let mut union = MetricsAccumulator::new();
        for record in &records {
            let mut record = record.clone();
            record.request_index = None;
            union.process_record(&record);
        }

        // N worker groups: round-robin ownership (worker group k owns i % N == k), each dense-appended.
        let worker_group_count = 4usize;
        let mut worker_groups: Vec<MetricsAccumulator> = (0..worker_group_count)
            .map(|_| MetricsAccumulator::new())
            .collect();
        for (index, record) in records.iter().enumerate() {
            let mut record = record.clone();
            record.request_index = None;
            worker_groups[index % worker_group_count].process_record(&record);
        }
        // Ship each partition over the wire before merging (as the transport would).
        let partitions: Vec<_> = worker_groups
            .iter()
            .enumerate()
            .map(|(worker_group_id, accumulator)| {
                let partition =
                    ColumnStorePartition::from_accumulator(worker_group_id as u32, accumulator);
                let bytes = partition.to_bytes().expect("encode");
                ColumnStorePartition::from_bytes(&bytes).expect("decode")
            })
            .collect();
        let merged = merge_store_partitions(MetricsConfig::default(), partitions).expect("merge");
        assert_eq!(
            merged.record_count(),
            24,
            "every worker group's records are merged"
        );

        let union_out = union.export_results(&ExportContext::phase(Phase::Profiling));
        let merged_out = merged.export_results(&ExportContext::phase(Phase::Profiling));
        assert!(
            !union_out.result_map().is_empty(),
            "the union export must be non-trivial"
        );
        for (tag, u) in union_out.result_map() {
            let m = merged_out
                .result_map()
                .get(tag)
                .unwrap_or_else(|| panic!("merged export missing metric {tag}"));
            match (u.distribution(), m.distribution()) {
                (Some(ud), Some(md)) => {
                    // Count/min/max/percentiles are order-independent set operations over
                    // the SORTED values, so they stay bit-exact across the reordered
                    // concatenation. avg/sum/std ride the row-order f64 sum (std subtracts
                    // avg, so it inherits avg's drift), so they land within `1e-9`.
                    assert_eq!(ud.count, md.count, "{tag} count must be exact");
                    assert_eq!(ud.min, md.min, "{tag} min must be bit-exact (sorted)");
                    assert_eq!(ud.max, md.max, "{tag} max must be bit-exact (sorted)");
                    assert_eq!(
                        ud.percentiles, md.percentiles,
                        "{tag} percentiles must be bit-exact (sorted)"
                    );
                    rel_close_mv(ud.avg, md.avg, &format!("{tag} avg"));
                    rel_close_mv(ud.sum, md.sum, &format!("{tag} sum"));
                    match (ud.std, md.std) {
                        (Some(a), Some(b)) => rel_close_f64(a, b, &format!("{tag} std")),
                        (a, b) => assert_eq!(a, b, "{tag} non-finite std must match"),
                    }
                }
                _ => match (u.finite_value(), m.finite_value()) {
                    (Some(a), Some(b)) => rel_close_f64(a, b, &format!("{tag} scalar")),
                    (a, b) => assert_eq!(a, b, "{tag} non-finite scalar must match"),
                },
            }
        }
    }

    /// A completed record with an explicit phase and the **local** (per-worker-group)
    /// request_index a graph worker group stamps — deliberately colliding across worker groups.
    fn local_record(seed: u64, phase: Phase, local: usize) -> RecordIngest {
        let mut record = record(seed);
        record.phase = phase;
        record.request_index = Some(local);
        record
    }

    #[test]
    fn concatenation_merges_all_worker_groups_and_renumbers_densely() {
        // Two worker groups stamp colliding LOCAL ordinals: worker group 0 has [0, 1], worker group 1 has
        // [0, 1, 2]. If the merge honored those local indices via insert_record_at,
        // the overlap would land five records in three slots; dense re-numbering must
        // place all five at unique global slots.
        let cell0 = RecordsShardPartition::new(
            0,
            vec![
                local_record(10, Phase::Profiling, 0),
                local_record(11, Phase::Profiling, 1),
            ],
        );
        let cell1 = RecordsShardPartition::new(
            1,
            vec![
                local_record(20, Phase::Profiling, 0),
                local_record(21, Phase::Profiling, 1),
                local_record(22, Phase::Profiling, 2),
            ],
        );

        let merged = merge_records_by_concatenation(MetricsConfig::default(), vec![cell0, cell1])
            .expect("merge");
        assert_eq!(
            merged.record_count(),
            5,
            "every record must occupy a unique dense slot; none dropped or overwritten"
        );
    }

    #[test]
    fn concatenation_is_deterministic_regardless_of_partition_order() {
        // worker_group_id-ordered concatenation must ignore partition arrival order.
        let p0 = RecordsShardPartition::new(
            0,
            vec![
                local_record(100, Phase::Profiling, 0),
                local_record(101, Phase::Profiling, 1),
            ],
        );
        let p1 = RecordsShardPartition::new(
            1,
            vec![
                local_record(200, Phase::Profiling, 0),
                local_record(201, Phase::Profiling, 1),
                local_record(202, Phase::Profiling, 2),
            ],
        );

        let forward =
            merge_records_by_concatenation(MetricsConfig::default(), vec![p0.clone(), p1.clone()])
                .expect("merge");
        let reversed =
            merge_records_by_concatenation(MetricsConfig::default(), vec![p1, p0]).expect("merge");
        assert_eq!(
            forward.export_results(&ExportContext::phase(Phase::Profiling)),
            reversed.export_results(&ExportContext::phase(Phase::Profiling)),
            "sorting partitions by worker_group_id makes the merge independent of arrival order"
        );
    }

    #[test]
    fn concatenation_preserves_phase_separation() {
        // Phase separation rides each record's `phase` field, not its slot, so
        // re-numbering must never leak a record across the phase boundary. Each worker group
        // owns a mix of warmup and profiling records under its own local ordinals.
        let cell0 = RecordsShardPartition::new(
            0,
            vec![
                local_record(10, Phase::Warmup, 0),
                local_record(11, Phase::Profiling, 1),
            ],
        );
        let cell1 = RecordsShardPartition::new(
            1,
            vec![
                local_record(20, Phase::Warmup, 0),
                local_record(21, Phase::Warmup, 1),
                local_record(22, Phase::Profiling, 2),
            ],
        );

        let merged = merge_records_by_concatenation(MetricsConfig::default(), vec![cell0, cell1])
            .expect("merge");
        assert_eq!(merged.record_count(), 5, "all five records placed");

        let profiling = merged.export_results(&ExportContext::phase(Phase::Profiling));
        let warmup = merged.export_results(&ExportContext::phase(Phase::Warmup));
        assert_eq!(
            profiling.finite_value(MetricTagId::RequestCount),
            Some(2.0),
            "profiling export sees only the two profiling records"
        );
        assert_eq!(
            warmup.finite_value(MetricTagId::RequestCount),
            Some(3.0),
            "warmup export sees only the three warmup records"
        );
    }

    #[test]
    fn concatenation_preserves_non_producing_output_usage_suppression() {
        let mut embedding = local_record(1, Phase::Profiling, 0);
        embedding.produces_tokens = Some(false);
        embedding.usage.prompt_tokens = Some(7);
        embedding.usage.completion_tokens = Some(90);
        embedding.usage.total_tokens = Some(97);
        embedding.usage.reasoning_tokens = Some(8);
        embedding.usage.completion_audio_tokens = Some(4);
        embedding.usage.accepted_prediction_tokens = Some(3);
        embedding.usage.rejected_prediction_tokens = Some(2);
        let merged = merge_records_by_concatenation(
            MetricsConfig::default(),
            vec![RecordsShardPartition::new(0, vec![embedding])],
        )
        .expect("merge chat_embeddings shard");
        let summary = merged.export_results(&ExportContext::phase(Phase::Profiling));
        assert_eq!(
            summary.finite_value(MetricTagId::TotalUsagePromptTokens),
            Some(7.0)
        );
        for tag in [
            MetricTagId::TotalUsageCompletionTokens,
            MetricTagId::TotalUsageTotalTokens,
            MetricTagId::TotalUsageReasoningTokens,
            MetricTagId::TotalUsageCompletionAudioTokens,
            MetricTagId::TotalUsageAcceptedPredictionTokens,
            MetricTagId::TotalUsageRejectedPredictionTokens,
        ] {
            assert_eq!(
                summary.finite_value(tag),
                None,
                "{tag:?} leaked through distributed concatenation"
            );
        }
    }
}
