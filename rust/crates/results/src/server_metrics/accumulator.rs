// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Phase-scoped server counter attribution and continuous gauge aggregation.
//!
//! Counter and histogram totals use the last series sample before each phase as
//! their reference; continuous records supply gauge distributions, timeslices,
//! and histogram bucket-mean learning.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use crate::server_metrics::history::{
    ObservationHistoryIter, ObservationOrder, RecordHistory, SharedHistoryFuture,
};

use aiperf_core::model::metrics::SidecarTimeslice;
use aiperf_core::model::metrics::{
    Accumulator, AccumulatorSummary, ExportContext, MetricValue, Phase, SidecarMetric,
    SidecarSeries, SidecarStats, linear_distribution, linear_distribution_from_sorted_iter,
};
use aiperf_core::model::report::report_output::ReportError;
use aiperf_core::model::report::report_output::ReportServerMetricsEndpointInfo;
use aiperf_core::model::report::report_output::ReportServerMetricsMetadata;
use aiperf_core::model::report::report_output::ReportServerMetricsPhaseRange;
use aiperf_core::model::report::units::Unit;
use aiperf_core::protocol::sidecar_input::DEFAULT_STORAGE_MAX_BYTES;
use serde::{Deserialize, Serialize};

use crate::server_metrics::atlas::{ServerMetricAtlas, ServerMetricView, VllmSglangMetricAtlas};
use crate::server_metrics::histogram::{
    HistogramSnapshot, accumulate_bucket_statistics, accumulate_bucket_statistics_iter,
    accumulate_bucket_variance_iter, compute_estimated_percentiles,
};
use aiperf_core::model::metrics::server_metrics::{
    HistogramValue, MetricSample, PrometheusMetricType, ServerMetricsRecord,
};
use aiperf_core::model::report::export_sdk::unit_inference::infer_unit;

const NANOS_PER_SECOND: f64 = 1_000_000_000.0;

/// Default cap on distinct retained series, matching the oracle's
/// `AIPERF_SERVER_METRICS_MAX_SERIES` default.
pub const DEFAULT_MAX_SERIES: usize = 20_000;

// The shipping-disabled fallback is one in-memory DTO that is snapshotted more
// than once. Cap it well below the 4 GiB transport ceiling and the 16 GiB disk
// budget so that path cannot turn a large retained history into multi-GiB RAM.
const MAX_WIRE_HISTORY_BYTES: u64 = 256 * 1024 * 1024;

type ScalarLabelKey = Vec<(String, String)>;
type LatestGaugeKey = (String, ScalarLabelKey);
type LatestGaugeMap = BTreeMap<LatestGaugeKey, (i64, f64)>;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct SeriesKey {
    pub(crate) name: String,
    pub(crate) endpoint_url: String,
    pub(crate) labels: BTreeMap<String, String>,
}

/// One checked SQLite insertion whose filesystem work can complete without a
/// borrow of the accumulator being held across an await.
#[must_use = "the prepared insertion must be executed and completed"]
pub struct ServerMetricsIngestOperation {
    incoming: BTreeSet<SeriesKey>,
    write: SharedHistoryFuture,
}

impl ServerMetricsIngestOperation {
    /// Execute the bounded SQLite write and return its outcome for completion by
    /// the same accumulator. Completion releases the single outstanding-ingest
    /// reservation on both success and failure.
    pub async fn execute(self) -> ServerMetricsIngestOutcome {
        let result = self.write.await.map(|()| ServerMetricsIngestCompletion {
            incoming: self.incoming,
        });
        ServerMetricsIngestOutcome { result }
    }
}

/// Proof that one prepared scrape was retained by the shared SQLite writer.
pub struct ServerMetricsIngestCompletion {
    incoming: BTreeSet<SeriesKey>,
}

/// Terminal outcome of one prepared insertion, including its reservation.
#[must_use = "complete the outcome with the originating accumulator"]
pub struct ServerMetricsIngestOutcome {
    result: Result<ServerMetricsIngestCompletion, ServerMetricsHistoryError>,
}

/// One asynchronous phase-boundary write owned by the SQLite history.
#[must_use = "the prepared boundary write must be executed"]
pub struct ServerMetricsBoundaryOperation {
    write: SharedHistoryFuture,
}

impl ServerMetricsBoundaryOperation {
    /// Execute the boundary write without retaining an accumulator borrow.
    pub async fn execute(self) -> Result<(), ServerMetricsHistoryError> {
        self.write.await
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum SeriesValue {
    Scalar(f64),
    Histogram(HistogramValue),
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SeriesObservation {
    pub(crate) timestamp_ns: i64,
    pub(crate) value: SeriesValue,
}

#[derive(Debug, Clone, PartialEq)]
struct SeriesState {
    metric_type: PrometheusMetricType,
    description: String,
    first_timestamp_ns: Option<i64>,
    observations: Vec<SeriesObservation>,
}

type PhaseReferenceIndex<'a> = BTreeMap<
    (
        &'a str,
        &'a str,
        PrometheusMetricType,
        &'a BTreeMap<String, String>,
    ),
    (&'a SeriesKey, i64),
>;
type PhaseReferences = (
    BTreeMap<SeriesKey, SeriesObservation>,
    BTreeMap<SeriesKey, BTreeSet<String>>,
);

/// Forced start/end snapshots for one authoritative phase.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ServerMetricsPhaseBoundary {
    /// Phase identity.
    pub phase: Phase,
    /// Earliest successful start-snapshot timestamp.
    pub start_ns: i64,
    /// Latest successful final-snapshot timestamp.
    pub end_ns: i64,
    /// Start snapshots keyed by credential-free endpoint.
    pub start_records: BTreeMap<String, ServerMetricsRecord>,
    /// End snapshots keyed by credential-free endpoint.
    pub end_records: BTreeMap<String, ServerMetricsRecord>,
}

impl ServerMetricsPhaseBoundary {
    /// Exact authoritative phase duration in seconds.
    pub fn duration_seconds(&self) -> Option<f64> {
        let duration_ns = self.end_ns - self.start_ns;
        (duration_ns > 0).then_some(duration_ns as f64 / NANOS_PER_SECOND)
    }
}

fn report_endpoint_info(
    info: BTreeMap<String, ServerMetricsEndpointInfo>,
) -> BTreeMap<String, ReportServerMetricsEndpointInfo> {
    info.into_iter()
        .map(|(endpoint, info)| {
            (
                endpoint,
                ReportServerMetricsEndpointInfo {
                    total_fetches: info.total_fetches,
                    first_fetch_ns: info.first_fetch_ns,
                    last_fetch_ns: info.last_fetch_ns,
                    avg_fetch_latency_ms: info.avg_fetch_latency_ms,
                    unique_updates: info.unique_updates,
                    first_update_ns: info.first_update_ns,
                    last_update_ns: info.last_update_ns,
                    duration_seconds: info.duration_seconds,
                    avg_update_interval_ms: info.avg_update_interval_ms,
                    median_update_interval_ms: info.median_update_interval_ms,
                },
            )
        })
        .collect()
}

/// Fully computed server telemetry for one phase.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ServerMetricsSummary {
    is_timestamp_fallback: bool,
    sidecar_metrics: BTreeMap<String, SidecarMetric>,
    endpoints_successful: Vec<String>,
    descriptions: BTreeMap<String, String>,
    metric_types: BTreeMap<String, PrometheusMetricType>,
    boundary: Option<ServerMetricsPhaseBoundary>,
    storage_failure: Option<ServerMetricsHistoryError>,
}

impl ServerMetricsSummary {
    /// Native side-channel metrics keyed by Prometheus family name.
    pub fn sidecar_metrics(&self) -> &BTreeMap<String, SidecarMetric> {
        &self.sidecar_metrics
    }

    /// Endpoints that contributed at least one successful boundary scrape.
    pub fn endpoints_successful(&self) -> &[String] {
        &self.endpoints_successful
    }

    /// Prometheus HELP text keyed by metric family name.
    pub fn descriptions(&self) -> &BTreeMap<String, String> {
        &self.descriptions
    }

    /// Prometheus semantic type keyed by normalized metric family name.
    pub fn metric_types(&self) -> &BTreeMap<String, PrometheusMetricType> {
        &self.metric_types
    }

    /// Typed storage read failure, when the retained history could not be projected.
    pub fn storage_failure(&self) -> Option<&ServerMetricsHistoryError> {
        self.storage_failure.as_ref()
    }

    /// Exact boundary used for this summary.
    pub fn boundary(&self) -> Option<&ServerMetricsPhaseBoundary> {
        self.boundary.as_ref()
    }

    /// Attach every server metric to an already computed request summary.
    pub fn attach_to(&self, summary: &mut AccumulatorSummary) {
        summary.extend_sidecar_metrics(
            self.sidecar_metrics
                .iter()
                .map(|(name, metric)| (name.clone(), metric.clone())),
        );
    }
}

/// Append-only native server-metrics accumulator.
#[derive(Debug)]
pub struct ServerMetricsAccumulator {
    records: RecordHistory,
    boundaries: BTreeMap<Phase, ServerMetricsPhaseBoundary>,
    /// Distinct `(endpoint, name, labels)` series this run may retain.
    max_series: usize,
    /// Every distinct series retained so far, so a newly observed series is
    /// charged to the budget exactly once.
    series: BTreeSet<SeriesKey>,
    /// One outstanding prepared insertion reserves series-budget accounting.
    shared_ingest_pending: bool,
    /// Run-scoped collection failures, merged across worker groups by identity.
    errors: Vec<ReportError>,
}

impl PartialEq for ServerMetricsAccumulator {
    fn eq(&self, other: &Self) -> bool {
        self.max_series == other.max_series
            && self.boundaries == other.boundaries
            && self.series == other.series
            && self.errors == other.errors
            && self
                .records()
                .map(|records| records.collect::<Result<Vec<_>, _>>())
                == other
                    .records()
                    .map(|records| records.collect::<Result<Vec<_>, _>>())
    }
}

impl Default for ServerMetricsAccumulator {
    fn default() -> Self {
        Self {
            records: RecordHistory::default(),
            boundaries: BTreeMap::new(),
            max_series: DEFAULT_MAX_SERIES,
            series: BTreeSet::new(),
            shared_ingest_pending: false,
            errors: Vec::new(),
        }
    }
}

/// A retained-history budget or its backing store failed.
///
/// Deliberately not `#[non_exhaustive]`: downstream matches on this enum are
/// exhaustive, so adding the attribute now would itself break them. New
/// variants are therefore a breaking change and must be treated as one.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ServerMetricsHistoryError {
    /// The run would retain more distinct series than its configured budget.
    #[error(
        "Server metrics exceeded the {max_series}-series limit; increase \
         AIPERF_SERVER_METRICS_MAX_SERIES. Server metrics collection is \
         incomplete; inference results are retained."
    )]
    SeriesLimitExceeded {
        /// Configured maximum distinct series.
        max_series: usize,
    },
    /// The run would exceed its backing-store byte budget.
    #[error(
        "Server metrics history reached its {max_bytes}-byte page budget or the artifact \
         filesystem ran out of space. Check available disk space before increasing \
         AIPERF_SERVER_METRICS_STORAGE_MAX_BYTES. Server metrics collection is \
         incomplete; inference results are retained."
    )]
    ByteLimitExceeded {
        /// Configured backing-store budget, including the index and SQLite pages.
        max_bytes: u64,
    },
    /// The artifact-filesystem backing store could not retain telemetry.
    #[error(
        "Server metrics history storage failed on the artifact filesystem; check available \
         space and permissions or increase AIPERF_SERVER_METRICS_STORAGE_MAX_BYTES above \
         {max_bytes}. Server metrics collection is incomplete; inference results are \
         retained. Cause: {detail}"
    )]
    StorageIo {
        /// Configured backing-store budget.
        max_bytes: u64,
        /// Bounded driver or serialization diagnostic without record payloads.
        detail: String,
    },
    /// Storage-backed history was requested, but this build of
    /// `aiperf-results` omits the default-off `server-metrics-storage`
    /// feature. The history never falls back to unbounded memory retention.
    #[error(
        "Server metrics history storage ({max_bytes}-byte budget) is unavailable: this build \
         was compiled without the `server-metrics-storage` feature. Server metrics \
         collection is incomplete; inference results are retained."
    )]
    StorageUnavailable {
        /// Configured backing-store budget of the refused request.
        max_bytes: u64,
    },
}

/// Incompatibility detected while merging independently collected server telemetry.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ServerMetricsMergeError {
    /// Two worker groups claimed ownership of the same endpoint in one phase.
    #[error("duplicate {phase:?} server-metrics owner for {endpoint}")]
    DuplicateEndpointOwner {
        /// Phase whose endpoint ownership overlapped.
        phase: Phase,
        /// Credential-free endpoint claimed by both partitions.
        endpoint: String,
    },
    /// Two worker groups claimed an endpoint without a phase-bearing record.
    #[error("duplicate server-metrics owner for {endpoint} without phase attribution")]
    DuplicateEndpointOwnerWithoutPhase {
        /// Credential-free endpoint claimed by both partitions.
        endpoint: String,
    },
    /// Workers captured different snapshots for the same phase boundary.
    #[error("conflicting {0:?} server-metrics boundaries")]
    BoundaryConflict(Phase),
    /// Merging retained records exhausted or failed the destination history.
    #[error("server metrics history merge failed: {0}")]
    History(#[from] ServerMetricsHistoryError),
}

impl ServerMetricsAccumulator {
    /// Build an empty accumulator with the default series budget.
    pub fn new() -> Self {
        Self::default()
    }

    /// Build an empty accumulator that retains at most `max_series` distinct
    /// `(endpoint, name, labels)` series, matching the oracle's
    /// `AIPERF_SERVER_METRICS_MAX_SERIES`.
    ///
    /// `0` is accepted but degenerate: it rejects every non-empty scrape. The
    /// oracle's `ge=1` bound is enforced at the configuration boundaries
    /// (`AIPERF_SERVER_METRICS_MAX_SERIES` parsing, the sidecar-input
    /// validator, and [`crate`]-external `ServerMetricsRun` construction), not
    /// here.
    pub fn with_max_series(max_series: usize) -> Self {
        Self {
            max_series,
            ..Self::default()
        }
    }

    /// Build a capture accumulator whose records spill to a private,
    /// auto-deleted SQLite store on the artifact filesystem. The file opens
    /// lazily on first ingestion unless the owning runtime explicitly activates
    /// it earlier, so storage failures follow the collection path instead of
    /// aborting runtime preparation.
    ///
    /// Without the `server-metrics-storage` feature the store cannot open:
    /// activation and every ingestion fail closed with
    /// [`ServerMetricsHistoryError::StorageUnavailable`] rather than retaining
    /// the history in memory.
    pub fn with_storage(
        max_series: usize,
        artifact_dir: &Path,
        max_bytes: u64,
        flush_bytes: u64,
    ) -> Self {
        Self {
            records: RecordHistory::storage(artifact_dir, max_bytes, flush_bytes),
            max_series,
            ..Self::default()
        }
    }

    /// The configured distinct-series budget.
    pub fn max_series(&self) -> usize {
        self.max_series
    }

    /// Retain one complete parsed scrape.
    ///
    /// Fails without retaining the scrape when it would push the run past its
    /// distinct-series budget, as the oracle's `ServerMetricsHierarchy` does.
    pub fn ingest_record(
        &mut self,
        record: ServerMetricsRecord,
    ) -> Result<(), ServerMetricsHistoryError> {
        let incoming = series_keys(&record);
        let added = incoming.difference(&self.series).count();
        if self.series.len() + added > self.max_series {
            return Err(ServerMetricsHistoryError::SeriesLimitExceeded {
                max_series: self.max_series,
            });
        }
        // Do not charge the series until the complete record is retained.
        self.records.insert(record)?;
        self.series.extend(incoming);
        Ok(())
    }

    /// Check the series budget and prepare one SQLite insertion without exposing
    /// internal series keys or holding an accumulator borrow across the write.
    pub fn prepare_shared_ingest(
        &mut self,
        record: ServerMetricsRecord,
    ) -> Result<ServerMetricsIngestOperation, ServerMetricsHistoryError> {
        if self.shared_ingest_pending {
            return Err(ServerMetricsHistoryError::StorageIo {
                max_bytes: self.history_max_bytes(),
                detail: "another shared server-metrics insertion is still outstanding".to_owned(),
            });
        }
        let incoming = series_keys(&record);
        let added = incoming.difference(&self.series).count();
        if self.series.len() + added > self.max_series {
            return Err(ServerMetricsHistoryError::SeriesLimitExceeded {
                max_series: self.max_series,
            });
        }
        if let Some(unavailable) = self.records.storage_unavailable() {
            return Err(unavailable);
        }
        let Some(write) = self.records.insert_shared(record) else {
            return Err(ServerMetricsHistoryError::StorageIo {
                max_bytes: self.history_max_bytes(),
                detail: "shared asynchronous insertion requires an active SQLite history"
                    .to_owned(),
            });
        };
        self.shared_ingest_pending = true;
        Ok(ServerMetricsIngestOperation { incoming, write })
    }

    /// Complete one operation, release its reservation, and charge series only
    /// after the shared writer retains the prepared scrape.
    pub fn complete_shared_ingest(
        &mut self,
        outcome: ServerMetricsIngestOutcome,
    ) -> Result<(), ServerMetricsHistoryError> {
        self.shared_ingest_pending = false;
        let completion = outcome.result?;
        self.series.extend(completion.incoming);
        Ok(())
    }

    /// Stream retained scrapes in deterministic timestamp/endpoint order, or the
    /// typed storage read failure that prevents a trustworthy projection.
    pub fn records(
        &self,
    ) -> Result<
        impl Iterator<Item = Result<ServerMetricsRecord, ServerMetricsHistoryError>>,
        ServerMetricsHistoryError,
    > {
        self.records.records()
    }

    /// Open pending storage before any asynchronous source starts.
    pub fn ensure_history_open(&mut self) -> Result<(), ServerMetricsHistoryError> {
        self.records.ensure_open()
    }

    /// Whether the first SQLite open has not happened yet.
    pub fn has_pending_history(&self) -> bool {
        self.records.is_pending()
    }

    /// Whether this history is an open SQLite store rather than an in-memory
    /// vector.
    ///
    /// Pending storage is not included: it owns no writer yet, and a build
    /// without `server-metrics-storage` can never open it. Callers that need
    /// the shared writer (and must not treat a permanently unavailable request
    /// as a usable history) depend on this open-only meaning.
    pub fn has_storage_history(&self) -> bool {
        self.records.is_open_storage()
    }

    /// Configured SQLite budget used by distributed integrity diagnostics.
    pub fn history_max_bytes(&self) -> u64 {
        self.records
            .max_bytes()
            .unwrap_or(DEFAULT_STORAGE_MAX_BYTES)
    }

    /// Prepare a phase-boundary write through the shared blocking SQLite writer.
    pub fn prepare_shared_phase_boundary(
        &self,
        boundary: &ServerMetricsPhaseBoundary,
    ) -> ServerMetricsBoundaryOperation {
        ServerMetricsBoundaryOperation {
            write: self.records.set_phase_boundary_shared(boundary),
        }
    }

    /// Register a boundary after its SQLite transaction completes.
    pub fn complete_phase_boundary(&mut self, boundary: ServerMetricsPhaseBoundary) {
        self.boundaries.insert(boundary.phase, boundary);
    }

    /// Install the exact start/end snapshots for a phase.
    pub fn set_phase_boundary(
        &mut self,
        boundary: ServerMetricsPhaseBoundary,
    ) -> Result<(), ServerMetricsHistoryError> {
        self.records.set_phase_boundary(&boundary)?;
        self.boundaries.insert(boundary.phase, boundary);
        Ok(())
    }

    /// Inject an unreadable payload for consumer-level failure-path tests.
    #[cfg(any(test, feature = "test-util"))]
    pub fn corrupt_storage_payload_for_test(&self) {
        self.records.corrupt_payload_for_test();
    }

    /// Exports the worker-local state carried to the distributed controller.
    ///
    /// Streamed history stays out of this payload. When artifact shipping is
    /// explicitly disabled, the same records use the pre-existing control-plane
    /// fallback instead of disappearing with the unreachable private file.
    pub fn wire_state(
        &self,
        stream_history: bool,
    ) -> Result<ServerMetricsWireState, ServerMetricsHistoryError> {
        // A storage request this build cannot honor must not cross the wire as
        // an empty-but-successful payload.
        if let Some(error) = self.records.storage_unavailable() {
            return Err(error);
        }
        // Streamed history is decoded once by the controller's bounded merge;
        // final local sidecar writes already exercised the worker's read path.
        Ok(ServerMetricsWireState {
            records: if stream_history && self.has_storage_history() {
                Vec::new()
            } else {
                let mut records = Vec::new();
                let mut serialized_bytes = 0_u64;
                let max_wire_bytes = self
                    .records
                    .max_bytes()
                    .unwrap_or(DEFAULT_STORAGE_MAX_BYTES)
                    .min(MAX_WIRE_HISTORY_BYTES);
                for record in self.records()? {
                    let record = record?;
                    let row_bytes = rmp_serde::to_vec(&record)
                        .map_err(|error| ServerMetricsHistoryError::StorageIo {
                            max_bytes: max_wire_bytes,
                            detail: error.to_string(),
                        })?
                        .len() as u64;
                    serialized_bytes = serialized_bytes.checked_add(row_bytes).ok_or(
                        ServerMetricsHistoryError::ByteLimitExceeded {
                            max_bytes: max_wire_bytes,
                        },
                    )?;
                    if serialized_bytes > max_wire_bytes {
                        return Err(ServerMetricsHistoryError::ByteLimitExceeded {
                            max_bytes: max_wire_bytes,
                        });
                    }
                    records.push(record);
                }
                records
            },
            boundaries: self.boundaries.clone(),
            errors: self
                .errors
                .iter()
                .map(ServerMetricsWireError::from)
                .collect(),
            history_expected: false,
            history_streamed: false,
            history_row_count: None,
            history_byte_length: None,
            history_writer_error: None,
        })
    }

    /// Merges one worker group's raw server telemetry into controller state.
    pub fn merge_wire_state(
        &mut self,
        wire: &ServerMetricsWireState,
    ) -> Result<(), ServerMetricsMergeError> {
        self.merge(&Self {
            records: RecordHistory::Memory(wire.records.clone()),
            boundaries: wire.boundaries.clone(),
            errors: wire.errors.iter().map(ReportError::from).collect(),
            ..Self::default()
        })
    }

    /// Merge redundant distributed scrapes without interleaving counter histories.
    ///
    /// The caller supplies partitions in worker-group identity order. The first
    /// group with observations owns each endpoint/phase pair. Disjoint phases
    /// can come from different groups; samples within a phase are never spliced.
    /// Unphased observations use conservative endpoint ownership. All collection
    /// errors survive, and incomplete phase capture is labelled in the report.
    /// Keep [`Self::merge_wire_state`] strict for exclusively owned partitions.
    pub fn merge_redundant_wire_state(
        &mut self,
        worker_group_id: u32,
        owners: &mut BTreeMap<(String, Option<Phase>), u32>,
        wire: &ServerMetricsWireState,
    ) -> Result<BTreeSet<(String, Option<Phase>)>, ServerMetricsMergeError> {
        let owner = |endpoint: &str,
                     phase: Option<Phase>,
                     owners: &BTreeMap<(String, Option<Phase>), u32>|
         -> Option<u32> {
            match phase {
                Some(phase) => owners
                    .get(&(endpoint.to_owned(), Some(phase)))
                    .or_else(|| owners.get(&(endpoint.to_owned(), None)))
                    .copied(),
                None => owners
                    .iter()
                    .filter(|((owned_endpoint, _), _)| owned_endpoint == endpoint)
                    .map(|(_, owner)| *owner)
                    .min(),
            }
        };
        let records: Vec<_> = wire
            .records
            .iter()
            .filter(|record| owner(&record.endpoint_url, record.benchmark_phase, owners).is_none())
            .cloned()
            .collect();
        let mut selected_ownership: Vec<(String, Option<Phase>)> = records
            .iter()
            .map(|record| (record.endpoint_url.clone(), record.benchmark_phase))
            .collect();
        for (phase, boundary) in &wire.boundaries {
            selected_ownership.extend(
                boundary
                    .start_records
                    .keys()
                    .chain(boundary.end_records.keys())
                    .filter(|endpoint| owner(endpoint, Some(*phase), owners).is_none())
                    .map(|endpoint| (endpoint.clone(), Some(*phase))),
            );
        }
        // Only evidence admitted from this worker can claim ownership. A rejected
        // unphased fallback row must not suppress a later worker's phased history.
        for (endpoint, phase) in selected_ownership {
            if phase.is_none() || !owners.contains_key(&(endpoint.clone(), None)) {
                owners.entry((endpoint, phase)).or_insert(worker_group_id);
            }
        }
        let boundaries = wire
            .boundaries
            .iter()
            .filter_map(|(phase, boundary)| {
                let selected = ServerMetricsPhaseBoundary {
                    phase: boundary.phase,
                    start_ns: boundary.start_ns,
                    end_ns: boundary.end_ns,
                    start_records: boundary
                        .start_records
                        .iter()
                        .filter(|(endpoint, _)| {
                            owner(endpoint, Some(*phase), owners)
                                .is_none_or(|owner| owner == worker_group_id)
                        })
                        .map(|(endpoint, record)| (endpoint.clone(), record.clone()))
                        .collect(),
                    end_records: boundary
                        .end_records
                        .iter()
                        .filter(|(endpoint, _)| {
                            owner(endpoint, Some(*phase), owners)
                                .is_none_or(|owner| owner == worker_group_id)
                        })
                        .map(|(endpoint, record)| (endpoint.clone(), record.clone()))
                        .collect(),
                };
                // Failed boundary scrapes do not erase the measured phase window:
                // cadence-only observations still need it, and an error-only phase
                // retains its provenance. Drop only a wholly redundant history.
                let has_selected_records = records
                    .iter()
                    .any(|record| record.benchmark_phase == Some(*phase));
                let arrived_empty =
                    boundary.start_records.is_empty() && boundary.end_records.is_empty();
                let had_phase_records = wire
                    .records
                    .iter()
                    .any(|record| record.benchmark_phase == Some(*phase));
                (!selected.start_records.is_empty()
                    || !selected.end_records.is_empty()
                    || has_selected_records
                    || (arrived_empty && !had_phase_records))
                    .then_some((*phase, selected))
            })
            .collect();
        let observed_phases: BTreeSet<_> = wire
            .records
            .iter()
            .filter_map(|record| {
                record
                    .benchmark_phase
                    .map(|phase| (record.endpoint_url.as_str(), phase))
            })
            .chain(wire.boundaries.iter().flat_map(|(phase, boundary)| {
                boundary
                    .start_records
                    .keys()
                    .chain(boundary.end_records.keys())
                    .map(move |endpoint| (endpoint.as_str(), *phase))
            }))
            .map(|(endpoint, phase)| (endpoint.to_owned(), Some(phase)))
            .collect();
        if records.len() < wire.records.len() {
            tracing::debug!(
                suppressed_records = wire.records.len() - records.len(),
                "discarding redundant server metrics history; first observing owner is not guaranteed complete"
            );
        }
        // Collection failures are independent evidence and must survive a later
        // history insertion or boundary-merge failure.
        for error in &wire.errors {
            record_collection_error(&mut self.errors, ReportError::from(error));
        }
        self.merge_selected(&Self {
            records: RecordHistory::Memory(records),
            boundaries,
            errors: Vec::new(),
            ..Self::default()
        })?;
        // Return raw evidence so the controller can diagnose once after every
        // partition, not before a later owner's boundary has arrived.
        Ok(observed_phases)
    }

    /// Apply the same missing-boundary diagnostic after streamed and fallback
    /// ownership has been selected, rather than after only one transport.
    pub fn record_incomplete_phases(
        &mut self,
        observed_phases: impl IntoIterator<Item = (String, Option<Phase>)>,
    ) {
        for (endpoint, phase) in observed_phases {
            let Some(phase) = phase else {
                continue;
            };
            let incomplete = self.boundaries.get(&phase).is_none_or(|boundary| {
                !boundary.start_records.contains_key(endpoint.as_str())
                    || !boundary.end_records.contains_key(endpoint.as_str())
            });
            if incomplete {
                let message = aiperf_core::model::exchange::redact::redact_diagnostic(format!(
                    "Server metrics for {endpoint} have incomplete {phase:?} boundary capture; the reported phase window is not proof of complete telemetry"
                ));
                // This is a report-visible degraded condition, not a debug-only
                // explanation of suppressed records. Do not count the same
                // missing capture again for every later redundant partition.
                if !self.errors.iter().any(|error| {
                    error.error_type == "server_metrics_incomplete_phase"
                        && error.message == message
                }) {
                    tracing::warn!(
                        ?phase,
                        "server metrics phase capture is incomplete; see server_metrics_error_summary"
                    );
                    record_collection_error(
                        &mut self.errors,
                        ReportError {
                            code: None,
                            error_type: "server_metrics_incomplete_phase".to_owned(),
                            message,
                            cause: None,
                            cause_chain: None,
                            count: 1,
                            projection_parts: Vec::new(),
                        },
                    );
                }
            }
        }
    }

    /// Record a storage failure discovered during a final projection.
    pub fn record_history_failure(&mut self, error: ServerMetricsHistoryError) {
        record_collection_error(
            &mut self.errors,
            ReportError {
                code: None,
                error_type: "server_metrics_collection_stopped".to_owned(),
                message: format!(
                    "Server metrics collection stopped after a resource failure: {error}. Inference request processing and export continue; server metrics are incomplete."
                ),
                cause: None,
                cause_chain: None,
                count: 1,
                projection_parts: Vec::new(),
            },
        );
    }

    /// Merge a streamed full-history JSONL record sequence without retaining
    /// the source history in memory.
    pub fn merge_history_records(
        &mut self,
        worker_group_id: u32,
        owners: &mut BTreeMap<(String, Option<Phase>), u32>,
        observed_phases: &mut BTreeSet<(String, Option<Phase>)>,
        records: impl IntoIterator<Item = Result<ServerMetricsRecord, ServerMetricsHistoryError>>,
    ) -> Result<(), ServerMetricsMergeError> {
        for record in records {
            let record = record?;
            let endpoint = record.endpoint_url.clone();
            let phase = record.benchmark_phase;
            observed_phases.insert((endpoint.clone(), phase));
            let has_unphased = owners.contains_key(&(endpoint.clone(), None));
            let owner = match phase {
                Some(phase) => owners
                    .get(&(endpoint.clone(), Some(phase)))
                    .or_else(|| owners.get(&(endpoint.clone(), None)))
                    .copied()
                    .unwrap_or(worker_group_id),
                None => owners
                    .iter()
                    .filter(|((owned_endpoint, _), _)| owned_endpoint == &endpoint)
                    .map(|(_, owner)| *owner)
                    .min()
                    .unwrap_or(worker_group_id),
            };
            if owner == worker_group_id {
                if phase.is_none() || !has_unphased {
                    owners
                        .entry((endpoint.clone(), phase))
                        .or_insert(worker_group_id);
                }
                self.ingest_record(record)?;
            }
        }
        Ok(())
    }

    /// Run-scoped server-metrics collection failures, in first-seen order.
    ///
    /// The distributed controller rebuilds its accumulator from worker-group
    /// wire states, so this is the only channel a worker group's collection
    /// failure has back to the merged report.
    pub fn error_summary(&self) -> Vec<ReportError> {
        self.errors.clone()
    }

    /// Summarize gauges, counters, and histograms for one phase.
    pub fn summarize_phase(
        &self,
        phase: Phase,
        slice_duration_ns: Option<i64>,
    ) -> ServerMetricsSummary {
        self.summarize_phase_with_atlas(phase, slice_duration_ns, &VllmSglangMetricAtlas)
    }

    /// Whole-run profiling summary, preferring phase-attributed series and otherwise
    /// recomputing over the oracle's timestamp window across every retained phase.
    /// `now_ns` is the injected run clock in epoch nanoseconds, used only before
    /// a profiling boundary exists (for example cancellation after warmup).
    /// `fallback_start_ns` carries the caller's credit-phase warmup end, which
    /// must not be replaced by a boundary widened to include delayed scrapes.
    pub fn summarize_profiling(
        &self,
        slice_duration_ns: Option<i64>,
        now_ns: i64,
        fallback_start_ns: Option<i64>,
    ) -> ServerMetricsSummary {
        let summary = self.summarize_phase(Phase::Profiling, slice_duration_ns);
        if summary.storage_failure.is_some() || !summary.sidecar_metrics.is_empty() {
            return summary;
        }
        match self.try_summarize_fallback(slice_duration_ns, now_ns, fallback_start_ns) {
            Ok(summary) => summary,
            Err(error) => ServerMetricsSummary {
                storage_failure: Some(error),
                ..ServerMetricsSummary::default()
            },
        }
    }

    fn try_summarize_fallback(
        &self,
        slice_duration_ns: Option<i64>,
        now_ns: i64,
        fallback_start_ns: Option<i64>,
    ) -> Result<ServerMetricsSummary, ServerMetricsHistoryError> {
        let (start_ns, end_ns) = if let Some(boundary) = self.boundaries.get(&Phase::Profiling) {
            (boundary.start_ns, boundary.end_ns)
        } else {
            let start_ns = if let Some(start_ns) = fallback_start_ns {
                start_ns
            } else if let Some(warmup) = self.boundaries.get(&Phase::Warmup) {
                if warmup.end_ns > warmup.start_ns {
                    warmup.end_ns
                } else {
                    now_ns
                }
            } else {
                let mut saw_warmup = false;
                for record in self.records()? {
                    if record?.benchmark_phase == Some(Phase::Warmup) {
                        saw_warmup = true;
                        break;
                    }
                }
                if saw_warmup { now_ns } else { 0 }
            };
            (start_ns, now_ns)
        };
        let start_ns = if end_ns < start_ns { 0 } else { start_ns };
        let endpoint_info = self.endpoint_info()?;
        let mut combined = ServerMetricsSummary {
            is_timestamp_fallback: true,
            boundary: Some(ServerMetricsPhaseBoundary {
                phase: Phase::Profiling,
                start_ns,
                end_ns,
                start_records: BTreeMap::new(),
                end_records: BTreeMap::new(),
            }),
            ..ServerMetricsSummary::default()
        };
        for (endpoint, info) in endpoint_info {
            let endpoint_end_ns = end_ns.max(info.last_update_ns);
            if start_ns >= endpoint_end_ns {
                continue;
            }
            let boundary = ServerMetricsPhaseBoundary {
                phase: Phase::Profiling,
                start_ns,
                end_ns: endpoint_end_ns,
                start_records: BTreeMap::new(),
                end_records: BTreeMap::new(),
            };
            let mut states = BTreeMap::new();
            let mut references = BTreeMap::new();
            let mut schemas = BTreeMap::new();
            for record in self.records()? {
                let record = record?;
                // Duplicate fetches still contribute metric samples and the
                // latest cumulative reference; only update metadata excludes them.
                if record.endpoint_url != endpoint || record.timestamp_ns > endpoint_end_ns {
                    continue;
                }
                if record.timestamp_ns >= start_ns {
                    ingest_series(&record, &mut states, !self.records.is_storage());
                } else {
                    // Retain only one pre-window reference per series, not the
                    // full warmup history. SQLite still streams in-window values.
                    let mut prior = BTreeMap::new();
                    ingest_series(&record, &mut prior, true);
                    for (key, state) in prior {
                        states.entry(key.clone()).or_insert_with(|| SeriesState {
                            metric_type: state.metric_type,
                            description: state.description.clone(),
                            first_timestamp_ns: None,
                            observations: Vec::new(),
                        });
                        for observation in state.observations {
                            if let SeriesValue::Histogram(value) = &observation.value {
                                schemas
                                    .entry(key.clone())
                                    .or_insert_with(|| value.buckets.keys().cloned().collect());
                            }
                            references.insert(key.clone(), observation);
                        }
                    }
                }
            }
            let summary = self.summarize_series(
                None,
                &boundary,
                states,
                (references, schemas),
                slice_duration_ns,
                &VllmSglangMetricAtlas,
            )?;
            combined.endpoints_successful.push(endpoint);
            combined.descriptions.extend(summary.descriptions);
            combined.metric_types.extend(summary.metric_types);
            for (name, metric) in summary.sidecar_metrics {
                combined
                    .sidecar_metrics
                    .entry(name)
                    .and_modify(|existing| existing.series.extend(metric.series.clone()))
                    .or_insert(metric);
            }
        }
        Ok(combined)
    }

    /// Summarize one phase with an injected backend metric atlas.
    pub fn summarize_phase_with_atlas(
        &self,
        phase: Phase,
        slice_duration_ns: Option<i64>,
        atlas: &dyn ServerMetricAtlas,
    ) -> ServerMetricsSummary {
        match self.try_summarize_phase_with_atlas(phase, slice_duration_ns, atlas) {
            Ok(summary) => summary,
            Err(error) => ServerMetricsSummary {
                storage_failure: Some(error),
                ..ServerMetricsSummary::default()
            },
        }
    }

    fn try_summarize_phase_with_atlas(
        &self,
        phase: Phase,
        slice_duration_ns: Option<i64>,
        atlas: &dyn ServerMetricAtlas,
    ) -> Result<ServerMetricsSummary, ServerMetricsHistoryError> {
        let Some(boundary) = self.boundaries.get(&phase) else {
            return Ok(ServerMetricsSummary::default());
        };
        let states = self.phase_series(phase, boundary)?;
        let references = self.phase_references(phase, &states)?;
        self.summarize_series(
            Some(phase),
            boundary,
            states,
            references,
            slice_duration_ns,
            atlas,
        )
    }

    fn summarize_series(
        &self,
        phase: Option<Phase>,
        boundary: &ServerMetricsPhaseBoundary,
        mut states: BTreeMap<SeriesKey, SeriesState>,
        references: PhaseReferences,
        slice_duration_ns: Option<i64>,
        atlas: &dyn ServerMetricAtlas,
    ) -> Result<ServerMetricsSummary, ServerMetricsHistoryError> {
        for state in states.values_mut() {
            state
                .observations
                .sort_by_key(|observation| observation.timestamp_ns);
            state.observations.dedup_by(|left, right| {
                left.timestamp_ns == right.timestamp_ns && left.value == right.value
            });
        }
        let (references, bucket_schemas) = references;
        let mut counter_windows = BTreeMap::new();
        let mut metrics = BTreeMap::<String, (Option<Unit>, Vec<SidecarSeries>)>::new();
        let mut descriptions = BTreeMap::new();
        let mut metric_types = BTreeMap::new();

        for (key, state) in &states {
            let reference = references.get(key);
            let stats = match state.metric_type {
                PrometheusMetricType::Gauge | PrometheusMetricType::Unknown => gauge_series(
                    &self.records,
                    phase,
                    key,
                    state,
                    boundary,
                    slice_duration_ns,
                ),
                PrometheusMetricType::Counter => {
                    let window =
                        counter_window(&self.records, phase, key, state, boundary, reference)?;
                    if let Some(window) = window {
                        counter_windows.insert(key.clone(), window);
                    }
                    counter_series(
                        &self.records,
                        phase,
                        key,
                        state,
                        CounterSeriesContext {
                            boundary,
                            window,
                            reference,
                            slice_duration_ns,
                        },
                    )
                }
                PrometheusMetricType::Histogram => histogram_series(
                    &self.records,
                    phase,
                    key,
                    state,
                    HistogramSeriesContext {
                        boundary,
                        reference,
                        bucket_schema: bucket_schemas.get(key),
                        slice_duration_ns,
                    },
                ),
                PrometheusMetricType::Summary => Ok(None),
            }?;
            let Some(series) = stats else {
                continue;
            };
            descriptions
                .entry(key.name.clone())
                .or_insert_with(|| state.description.clone());
            metric_types
                .entry(key.name.clone())
                .or_insert(state.metric_type);
            let unit = infer_unit(&key.name, Some(&state.description));
            metrics
                .entry(key.name.clone())
                .and_modify(|(_, series_list)| series_list.push(series.clone()))
                .or_insert_with(|| (unit, vec![series]));
        }

        let mut sidecar_metrics = metrics
            .into_iter()
            .map(|(name, (unit, mut series))| {
                series.sort_by(|left, right| {
                    left.endpoint_url
                        .cmp(&right.endpoint_url)
                        .then_with(|| left.labels.cmp(&right.labels))
                });
                (name, SidecarMetric::new(unit, series))
            })
            .collect::<BTreeMap<_, _>>();
        // An endpoint is "successful" when it produced at least one valid boundary
        // scrape record (start OR end). A fresh inference server may create its
        // metric families only after the first request; the first valid phase
        // sample then serves as the cumulative baseline when no predecessor exists.
        let endpoints_successful: Vec<String> = boundary
            .start_records
            .keys()
            .chain(boundary.end_records.keys())
            .cloned()
            .collect::<std::collections::BTreeSet<String>>()
            .into_iter()
            .collect();
        // Derive atlas metrics per endpoint because every series must reference
        // an endpoint in the collection metadata; a cross-endpoint aggregate
        // has no representable owner.
        for (phase, endpoint) in phase.into_iter().flat_map(|phase| {
            endpoints_successful
                .iter()
                .map(move |endpoint| (phase, endpoint))
        }) {
            let atlas_view = PhaseMetricView {
                phase,
                records: self,
                boundary,
                endpoint,
                counter_windows: &counter_windows,
            };
            for (name, metric) in atlas.derive(&atlas_view)? {
                let Some(stats) = linear_distribution(&name, vec![metric.value], metric.value, 1)
                else {
                    continue;
                };
                let series = SidecarSeries {
                    labels: None,
                    endpoint_url: Some(endpoint.clone()),
                    stats: SidecarStats::Gauge(stats),
                    timeslices: Vec::new(),
                };
                sidecar_metrics
                    .entry(name.clone())
                    .and_modify(|existing| existing.series.push(series.clone()))
                    .or_insert_with(|| SidecarMetric::new(Some(metric.unit), vec![series]));
                descriptions.insert(name.clone(), metric.description.to_string());
                metric_types.insert(name, PrometheusMetricType::Gauge);
            }
        }
        Ok(ServerMetricsSummary {
            is_timestamp_fallback: phase.is_none(),
            sidecar_metrics,
            endpoints_successful,
            descriptions,
            metric_types,
            boundary: Some(boundary.clone()),
            storage_failure: None,
        })
    }

    /// Collection/update metadata for every endpoint with at least one record.
    pub fn endpoint_info(
        &self,
    ) -> Result<BTreeMap<String, ServerMetricsEndpointInfo>, ServerMetricsHistoryError> {
        self.endpoint_info_within(None)
    }

    /// Collection/update metadata over the records inside the inclusive
    /// `[start_ns, end_ns]` window (every record when `None`), as the
    /// oracle's phase-scoped `_compute_endpoint_info(time_series, filter)`.
    pub fn endpoint_info_within(
        &self,
        window: Option<(i64, i64)>,
    ) -> Result<BTreeMap<String, ServerMetricsEndpointInfo>, ServerMetricsHistoryError> {
        if self.records.is_storage() {
            return self.records.endpoint_info_within(window);
        }
        let history = self.records()?;
        let mut records = BTreeMap::<String, Vec<ServerMetricsRecord>>::new();
        for record in history {
            let record = record?;
            if !window
                .is_none_or(|(start_ns, end_ns)| (start_ns..=end_ns).contains(&record.timestamp_ns))
            {
                continue;
            }
            records
                .entry(record.endpoint_url.clone())
                .or_default()
                .push(record);
        }
        Ok(records
            .into_iter()
            .map(|(endpoint, mut records)| {
                records.sort_by_key(|record| record.timestamp_ns);
                let first_fetch_ns = records.first().map_or(0, |record| record.timestamp_ns);
                let last_fetch_ns = records.last().map_or(0, |record| record.timestamp_ns);
                let latencies = records
                    .iter()
                    .filter_map(|record| record.endpoint_latency_ns)
                    .collect::<Vec<_>>();
                let avg_fetch_latency_ms = if latencies.is_empty() {
                    0.0
                } else {
                    latencies.iter().map(|value| *value as f64).sum::<f64>()
                        / latencies.len() as f64
                        / 1_000_000.0
                };
                let updates = records
                    .iter()
                    .filter(|record| !record.is_duplicate)
                    .map(|record| record.timestamp_ns)
                    .collect::<Vec<_>>();
                let first_update_ns = updates.first().copied().unwrap_or(0);
                let last_update_ns = updates.last().copied().unwrap_or(0);
                let duration_seconds = if updates.is_empty() {
                    0.0
                } else {
                    last_update_ns.saturating_sub(first_update_ns) as f64 / NANOS_PER_SECOND
                };
                let avg_update_interval_ms = if updates.len() > 1 {
                    duration_seconds * 1_000.0 / (updates.len() - 1) as f64
                } else {
                    0.0
                };
                let median_update_interval_ms = median_interval_ms(&updates);
                let info = ServerMetricsEndpointInfo {
                    total_fetches: records.len(),
                    first_fetch_ns,
                    last_fetch_ns,
                    avg_fetch_latency_ms,
                    unique_updates: updates.len(),
                    first_update_ns,
                    last_update_ns,
                    duration_seconds,
                    avg_update_interval_ms,
                    median_update_interval_ms,
                };
                (endpoint, info)
            })
            .collect())
    }

    /// Report metadata for one phase's own summary: its window is the phase
    /// boundary and its endpoint info covers only the scrapes inside it, as
    /// the oracle's phase-scoped `ServerMetricsResults`.
    pub fn phase_report_metadata(
        &self,
        configured_urls: &[String],
        phase: &ServerMetricsSummary,
    ) -> Result<ReportServerMetricsMetadata, ServerMetricsHistoryError> {
        let mut metadata = self.report_metadata(configured_urls, phase, None)?;
        let window = phase
            .boundary()
            .map(|boundary| (boundary.start_ns, boundary.end_ns));
        metadata.endpoint_info = report_endpoint_info(self.endpoint_info_within(window)?);
        Ok(metadata)
    }

    /// Builds native report metadata from controller-merged server telemetry.
    pub fn report_metadata(
        &self,
        configured_urls: &[String],
        profiling: &ServerMetricsSummary,
        warmup: Option<&ServerMetricsSummary>,
    ) -> Result<ReportServerMetricsMetadata, ServerMetricsHistoryError> {
        let mut descriptions = profiling.descriptions().clone();
        let mut metric_types = profiling
            .metric_types()
            .iter()
            .map(|(name, metric_type)| (name.clone(), metric_type.as_str().to_string()))
            .collect::<BTreeMap<_, _>>();
        if let Some(warmup) = warmup {
            for (name, description) in warmup.descriptions() {
                descriptions
                    .entry(name.clone())
                    .or_insert_with(|| description.clone());
            }
            for (name, metric_type) in warmup.metric_types() {
                metric_types
                    .entry(name.clone())
                    .or_insert_with(|| metric_type.as_str().to_string());
            }
        }
        let mut endpoint_info = report_endpoint_info(self.endpoint_info()?);
        // Reachability/success is run-scoped, not a boundary-scrape verdict.
        // Failed and empty fetches never enter retained history.
        let endpoints_successful = endpoint_info.keys().cloned().collect();
        let selected: BTreeSet<&str> = if profiling.is_timestamp_fallback {
            profiling
                .endpoints_successful
                .iter()
                .map(String::as_str)
                .collect()
        } else {
            profiling
                .sidecar_metrics
                .values()
                .flat_map(|metric| {
                    metric
                        .series
                        .iter()
                        .filter_map(|series| series.endpoint_url.as_deref())
                })
                .collect()
        };
        endpoint_info.retain(|url, _| selected.contains(url.as_str()));
        Ok(ReportServerMetricsMetadata {
            endpoints_configured: configured_urls.to_vec(),
            endpoints_successful,
            descriptions,
            metric_types,
            endpoint_info,
            profiling: profiling
                .boundary()
                .map(|boundary| ReportServerMetricsPhaseRange {
                    start_ns: boundary.start_ns,
                    end_ns: boundary.end_ns,
                }),
            warmup: warmup
                .and_then(ServerMetricsSummary::boundary)
                .map(|boundary| ReportServerMetricsPhaseRange {
                    start_ns: boundary.start_ns,
                    end_ns: boundary.end_ns,
                }),
        })
    }

    fn phase_series(
        &self,
        phase: Phase,
        boundary: &ServerMetricsPhaseBoundary,
    ) -> Result<BTreeMap<SeriesKey, SeriesState>, ServerMetricsHistoryError> {
        let mut states = BTreeMap::new();
        let retain_observations = !self.records.is_storage();
        let history = self.records()?;
        for record in history {
            let record = record?;
            if record.benchmark_phase == Some(phase)
                && record.timestamp_ns >= boundary.start_ns
                && record.timestamp_ns <= boundary.end_ns
            {
                ingest_series(&record, &mut states, retain_observations);
            }
        }
        for record in boundary.start_records.values() {
            ingest_series(record, &mut states, retain_observations);
        }
        for record in boundary.end_records.values() {
            ingest_series(record, &mut states, retain_observations);
        }
        Ok(states)
    }

    fn phase_references(
        &self,
        phase: Phase,
        states: &BTreeMap<SeriesKey, SeriesState>,
    ) -> Result<PhaseReferences, ServerMetricsHistoryError> {
        let mut candidates = PhaseReferenceIndex::new();
        for (key, state) in states {
            if !matches!(
                state.metric_type,
                PrometheusMetricType::Counter | PrometheusMetricType::Histogram
            ) {
                continue;
            }
            if let Some(first_timestamp_ns) = state.first_timestamp_ns {
                candidates.insert(
                    (&key.endpoint_url, &key.name, state.metric_type, &key.labels),
                    (key, first_timestamp_ns),
                );
            }
        }
        let Some(last_reference_ns) = candidates.values().map(|(_, start_ns)| *start_ns).max()
        else {
            return Ok((BTreeMap::new(), BTreeMap::new()));
        };

        // Equal-timestamp predecessors remain eligible until this series'
        // first in-phase record. Raw records preserve insertion order for ties.
        let mut latest = BTreeMap::<&SeriesKey, (i64, MetricSample)>::new();
        let mut first_histograms = BTreeMap::<&SeriesKey, HistogramValue>::new();
        let mut seen_first_phase = BTreeSet::<&SeriesKey>::new();
        let history = self.records()?;
        for record in history {
            let record = record?;
            if record.timestamp_ns > last_reference_ns {
                break;
            }
            for (name, family) in &record.metrics {
                for sample in &family.samples {
                    let lookup = (
                        record.endpoint_url.as_str(),
                        name.as_str(),
                        family.metric_type,
                        sample.labels(),
                    );
                    let Some((key, first_ns)) = candidates.get(&lookup) else {
                        continue;
                    };
                    let is_reference = if record.timestamp_ns < *first_ns {
                        true
                    } else if record.timestamp_ns == *first_ns {
                        if record.benchmark_phase == Some(phase) {
                            seen_first_phase.insert(*key);
                            false
                        } else {
                            !seen_first_phase.contains(key)
                        }
                    } else {
                        false
                    };
                    if is_reference {
                        latest.insert(*key, (record.timestamp_ns, sample.clone()));
                        if let MetricSample::Histogram { value, .. } = sample {
                            first_histograms.entry(*key).or_insert(value.clone());
                        }
                    }
                }
            }
        }
        let schemas = first_histograms
            .into_iter()
            .map(|(key, value)| ((*key).clone(), value.buckets.keys().cloned().collect()))
            .collect();
        let references = latest
            .into_iter()
            .map(|(key, (timestamp_ns, sample))| {
                let value = match sample {
                    MetricSample::Scalar { value, .. } => SeriesValue::Scalar(value),
                    MetricSample::Histogram { value, .. } => SeriesValue::Histogram(value),
                };
                (
                    (*key).clone(),
                    SeriesObservation {
                        timestamp_ns,
                        value,
                    },
                )
            })
            .collect();
        Ok((references, schemas))
    }

    fn phase_for_context(&self, context: &ExportContext) -> Option<Phase> {
        let phase = context.phase.or_else(|| {
            [Phase::Profiling, Phase::Warmup]
                .into_iter()
                .find(|phase| self.boundaries.contains_key(phase))
        })?;
        let boundary = self.boundaries.get(&phase)?;
        if context
            .start_ns
            .is_some_and(|start_ns| start_ns != boundary.start_ns)
            || context
                .end_ns
                .is_some_and(|end_ns| end_ns != boundary.end_ns)
        {
            return None;
        }
        Some(phase)
    }

    /// Append histories whose ownership was checked by the strict merge or
    /// selected per endpoint/phase by the redundant distributed merge.
    fn merge_selected(&mut self, other: &Self) -> Result<(), ServerMetricsHistoryError> {
        // Preserve prior diagnostics even if a later boundary or record fails.
        for error in &other.errors {
            record_collection_error(&mut self.errors, error.clone());
        }
        for (phase, boundary) in &other.boundaries {
            self.records.set_phase_boundary(boundary)?;
            match self.boundaries.entry(*phase) {
                std::collections::btree_map::Entry::Vacant(entry) => {
                    entry.insert(boundary.clone());
                }
                std::collections::btree_map::Entry::Occupied(mut entry) => {
                    let existing = entry.get_mut();
                    existing.start_ns = existing.start_ns.min(boundary.start_ns);
                    existing.end_ns = existing.end_ns.max(boundary.end_ns);
                    existing
                        .start_records
                        .extend(boundary.start_records.clone());
                    existing.end_records.extend(boundary.end_records.clone());
                }
            }
        }
        // Each group enforced its own series budget; retain the aggregate
        // accounting without imposing a different controller-side budget.
        let other_records = other.records()?;
        for record in other_records {
            let record = record?;
            self.series.extend(series_keys(&record));
            self.records.insert(record)?;
        }
        Ok(())
    }

    fn owned_endpoints(
        &self,
    ) -> Result<BTreeMap<String, BTreeSet<Phase>>, ServerMetricsHistoryError> {
        let mut endpoints = BTreeMap::<String, BTreeSet<Phase>>::new();
        let records = self.records()?;
        for record in records {
            let record = record?;
            let phases = endpoints.entry(record.endpoint_url.clone()).or_default();
            if let Some(phase) = record.benchmark_phase {
                phases.insert(phase);
            }
        }
        for (phase, boundary) in &self.boundaries {
            for endpoint in boundary
                .start_records
                .keys()
                .chain(boundary.end_records.keys())
            {
                endpoints
                    .entry(endpoint.clone())
                    .or_default()
                    .insert(*phase);
            }
        }
        Ok(endpoints)
    }
}

/// Serializable worker-group server telemetry carried beside metric records.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ServerMetricsWireState {
    records: Vec<ServerMetricsRecord>,
    boundaries: BTreeMap<Phase, ServerMetricsPhaseBoundary>,
    /// Run-scoped collection failures observed by this worker group.
    ///
    /// Additive to the wire shape and last, so the distributed transport's
    /// positional `rmp_serde` encoding stays unambiguous: a payload from a peer
    /// that predates the field simply ends early and takes the default.
    #[serde(default)]
    errors: Vec<ServerMetricsWireError>,
    /// Whether this worker owned at least one resolved history producer.
    #[serde(default)]
    history_expected: bool,
    /// Whether the private MessagePack stream is the authoritative record transport.
    #[serde(default)]
    history_streamed: bool,
    /// Producer-offered row count, including newlines in the byte total.
    #[serde(default)]
    history_row_count: Option<u64>,
    #[serde(default)]
    history_byte_length: Option<u64>,
    /// First terminal producer/writer failure, sanitized for peer transport.
    #[serde(default)]
    history_writer_error: Option<String>,
}

/// One collection failure as it crosses the distributed wire state.
///
/// A wire-local mirror of [`ReportError`]'s report identity, without the
/// presentation-only `projection_parts`. It serializes every field
/// unconditionally: the report type omits an absent `cause`/`cause_chain`
/// (`skip_serializing_if`), which the transport's positional `rmp_serde`
/// encoding cannot decode, so the report type stays serialize-only and this
/// type owns the round trip.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
struct ServerMetricsWireError {
    code: Option<u16>,
    #[serde(rename = "type")]
    error_type: String,
    message: String,
    cause: Option<String>,
    cause_chain: Option<Vec<String>>,
    count: usize,
}

impl From<&ReportError> for ServerMetricsWireError {
    fn from(error: &ReportError) -> Self {
        Self {
            code: error.code,
            error_type: error.error_type.clone(),
            message: error.message.clone(),
            cause: error.cause.clone(),
            cause_chain: error.cause_chain.clone(),
            count: error.count,
        }
    }
}

impl From<&ServerMetricsWireError> for ReportError {
    fn from(error: &ServerMetricsWireError) -> Self {
        Self {
            code: error.code,
            error_type: error.error_type.clone(),
            message: error.message.clone(),
            cause: error.cause.clone(),
            cause_chain: error.cause_chain.clone(),
            count: error.count,
            projection_parts: Vec::new(),
        }
    }
}

impl ServerMetricsWireState {
    /// Whether the worker group observed no server telemetry and no failure.
    ///
    /// A partition that only carries collection failures is not empty: dropping
    /// it would lose the only record that the run's server metrics were never
    /// collected.
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
            && self.boundaries.is_empty()
            && self.errors.is_empty()
            && !self.history_expected
    }

    /// Attach this worker group's run-scoped collection failures.
    pub fn attach_errors(&mut self, errors: Vec<ReportError>) {
        self.errors = errors.iter().map(ServerMetricsWireError::from).collect();
    }

    /// Record how this worker's retained history reaches the controller.
    pub fn set_history_transport(&mut self, expected: bool, streamed: bool) {
        self.history_expected = expected;
        self.history_streamed = expected && streamed;
    }

    /// Whether the controller must consume this worker's private history file.
    pub fn has_streamed_history(&self) -> bool {
        self.history_expected && self.history_streamed
    }

    /// Attach the producer-offered history row/byte counts and any terminal
    /// private-writer failure. Counts describe offered complete rows, not a
    /// guarantee that every byte reached the controller.
    pub fn set_history_receipt(
        &mut self,
        row_count: u64,
        byte_length: u64,
        writer_error: Option<String>,
    ) {
        self.history_row_count = Some(row_count);
        self.history_byte_length = Some(byte_length);
        self.history_writer_error = writer_error;
    }

    /// Return offered history row/byte counts and the first terminal writer error.
    pub fn history_receipt(&self) -> (Option<u64>, Option<u64>, Option<String>) {
        (
            self.history_row_count,
            self.history_byte_length,
            self.history_writer_error.clone(),
        )
    }
}

impl Accumulator<ServerMetricsRecord> for ServerMetricsAccumulator {
    type Summary = ServerMetricsSummary;
    type MergeError = ServerMetricsMergeError;

    fn process_record(&mut self, record: &ServerMetricsRecord) {
        // The generic seam cannot report a budget failure; the collection path
        // calls `ingest_record` directly and stops collection on the error.
        if let Err(error) = self.ingest_record(record.clone()) {
            tracing::warn!(error = %error, "server metrics history budget exceeded");
        }
    }

    fn query_time_range(&self, start_ns: i64, end_ns: i64) -> Vec<bool> {
        match self.records() {
            Ok(records) => records
                .map(|record| {
                    record.map(|record| {
                        record.timestamp_ns >= start_ns && record.timestamp_ns < end_ns
                    })
                })
                .collect::<Result<Vec<_>, _>>()
                .unwrap_or_else(|error| {
                    tracing::error!(%error, "server metrics history query failed");
                    Vec::new()
                }),
            Err(error) => {
                tracing::error!(%error, "server metrics history query failed");
                Vec::new()
            }
        }
    }

    fn export_results(&self, context: &ExportContext) -> Self::Summary {
        self.phase_for_context(context)
            .map_or_else(ServerMetricsSummary::default, |phase| {
                self.summarize_phase(phase, None)
            })
    }

    fn merge(&mut self, other: &Self) -> Result<(), Self::MergeError> {
        let existing_endpoints = self.owned_endpoints()?;
        let incoming_endpoints = other.owned_endpoints()?;
        if let Some((endpoint, incoming_phases)) = incoming_endpoints
            .iter()
            .find(|(endpoint, _)| existing_endpoints.contains_key(*endpoint))
        {
            let phase = existing_endpoints[endpoint]
                .iter()
                .chain(incoming_phases)
                .copied()
                .min();
            return Err(match phase {
                Some(phase) => ServerMetricsMergeError::DuplicateEndpointOwner {
                    phase,
                    endpoint: endpoint.clone(),
                },
                None => ServerMetricsMergeError::DuplicateEndpointOwnerWithoutPhase {
                    endpoint: endpoint.clone(),
                },
            });
        }
        self.merge_selected(other)?;
        Ok(())
    }
}

/// Distinct-shape bound on a run's ordinary collection-error summary, matching
/// the oracle's `_MAX_DISTINCT_COLLECTION_ERRORS`. A pathological endpoint that
/// fails differently on every scrape must not grow the artifact without bound;
/// the terminal collection-stopped sentinel remains exempt.
///
/// Shared by the capture-side collector and the distributed controller's merge
/// so a worker group's summary and a merged multi-group summary obey one bound.
pub const MAX_DISTINCT_COLLECTION_ERRORS: usize = 100;

/// The synthetic entry that absorbs every shape past the distinct bound, the
/// oracle's `AdditionalServerMetricsErrors`.
pub const ADDITIONAL_ERRORS_TYPE: &str = "AdditionalServerMetricsErrors";

/// Message on the overflow row.
pub const ADDITIONAL_ERRORS_MESSAGE: &str =
    "Additional distinct server metrics collection errors were suppressed";

/// The oracle's `ErrorDetails.__eq__`/`__hash__` identity: code, type, message.
fn same_collection_error_identity(left: &ReportError, right: &ReportError) -> bool {
    left.code == right.code && left.error_type == right.error_type && left.message == right.message
}

/// Fold one collection failure into `errors`, summing the count of an existing
/// row with the same identity and bounding ordinary distinct rows at
/// [`MAX_DISTINCT_COLLECTION_ERRORS`] with a single overflow row. The terminal
/// `server_metrics_collection_stopped` sentinel is exempt so truncation can
/// never hide the run-level failure.
pub fn record_collection_error(errors: &mut Vec<ReportError>, error: ReportError) {
    if fold_collection_error(errors, &error) {
        return;
    }
    if error.error_type != "server_metrics_collection_stopped"
        && errors.len() >= MAX_DISTINCT_COLLECTION_ERRORS
    {
        let overflow = ReportError {
            code: None,
            error_type: ADDITIONAL_ERRORS_TYPE.to_owned(),
            message: ADDITIONAL_ERRORS_MESSAGE.to_owned(),
            cause: None,
            cause_chain: None,
            count: error.count,
            projection_parts: Vec::new(),
        };
        if !fold_collection_error(errors, &overflow) {
            errors.push(overflow);
        }
        return;
    }
    errors.push(error);
}

/// Fold `error` into an existing row of the same identity, reporting whether it
/// was absorbed.
fn fold_collection_error(errors: &mut [ReportError], error: &ReportError) -> bool {
    let Some(existing) = errors
        .iter_mut()
        .find(|existing| same_collection_error_identity(existing, error))
    else {
        return false;
    };
    existing.count += error.count;
    true
}

struct PhaseMetricView<'a> {
    phase: Phase,
    records: &'a ServerMetricsAccumulator,
    boundary: &'a ServerMetricsPhaseBoundary,
    /// Credential-free endpoint this view is scoped to; derived metrics are
    /// attributed to exactly one scraped endpoint so their series carry a
    /// concrete `endpoint_url`.
    endpoint: &'a str,
    counter_windows: &'a BTreeMap<SeriesKey, CounterWindow>,
}

impl PhaseMetricView<'_> {
    fn latest_gauges_by_endpoint(
        &self,
        metric_name: &str,
    ) -> Result<BTreeMap<String, f64>, ServerMetricsHistoryError> {
        let mut latest = LatestGaugeMap::new();
        if let Some(record) = self.boundary.start_records.get(self.endpoint) {
            retain_latest_gauges(record, metric_name, self.boundary.start_ns, &mut latest);
        }
        if let Some(observations) = self.records.records.latest_gauge_observations(
            self.phase,
            self.endpoint,
            metric_name,
            self.boundary.start_ns,
            self.boundary.end_ns,
        )? {
            for (labels, timestamp_ns, value) in observations {
                let key = (
                    self.endpoint.to_owned(),
                    labels.into_iter().collect::<Vec<_>>(),
                );
                if latest
                    .get(&key)
                    .is_none_or(|(previous_ns, _)| timestamp_ns >= *previous_ns)
                {
                    latest.insert(key, (timestamp_ns, value));
                }
            }
        } else {
            for record in self.records.records()? {
                let record = record?;
                if record.endpoint_url == self.endpoint
                    && record.benchmark_phase == Some(self.phase)
                    && record.timestamp_ns >= self.boundary.start_ns
                    && record.timestamp_ns <= self.boundary.end_ns
                {
                    retain_latest_gauges(&record, metric_name, record.timestamp_ns, &mut latest);
                }
            }
        }
        if let Some(record) = self.boundary.end_records.get(self.endpoint) {
            retain_latest_gauges(record, metric_name, self.boundary.end_ns, &mut latest);
        }

        let mut endpoints = BTreeMap::<String, f64>::new();
        for ((endpoint, _), (_, value)) in latest {
            endpoints
                .entry(endpoint)
                .and_modify(|current| *current = current.max(value))
                .or_insert(value);
        }
        Ok(endpoints)
    }
}

impl ServerMetricView for PhaseMetricView<'_> {
    fn counter_delta(&self, metric_name: &str) -> Option<f64> {
        let mut windows = self
            .counter_windows
            .iter()
            .filter(|(key, _)| key.endpoint_url == self.endpoint && key.name == metric_name)
            .peekable();
        windows.peek()?;
        Some(windows.map(|(_, window)| window.total).sum())
    }

    fn counter_rate(&self, metric_name: &str) -> Option<f64> {
        let mut rates = self
            .counter_windows
            .iter()
            .filter_map(|(key, window)| {
                (key.endpoint_url == self.endpoint && key.name == metric_name)
                    .then_some(window.rate())
            })
            .peekable();
        rates.peek()?;
        Some(rates.sum())
    }

    fn gauge_latest_max(
        &self,
        metric_name: &str,
    ) -> Result<Option<f64>, ServerMetricsHistoryError> {
        Ok(self
            .latest_gauges_by_endpoint(metric_name)?
            .into_values()
            .max_by(f64::total_cmp))
    }

    fn max_endpoint_gauge_ratio(
        &self,
        numerator_name: &str,
        denominator_name: &str,
    ) -> Result<Option<f64>, ServerMetricsHistoryError> {
        let numerators = self.latest_gauges_by_endpoint(numerator_name)?;
        let denominators = self.latest_gauges_by_endpoint(denominator_name)?;
        Ok(numerators
            .into_iter()
            .filter_map(|(endpoint, numerator)| {
                let denominator = *denominators.get(&endpoint)?;
                (denominator > 0.0).then_some(numerator / denominator)
            })
            .max_by(f64::total_cmp))
    }
}

fn retain_latest_gauges(
    record: &ServerMetricsRecord,
    metric_name: &str,
    timestamp_ns: i64,
    latest: &mut LatestGaugeMap,
) {
    let Some(family) = record
        .metrics
        .get(metric_name)
        .filter(|family| family.metric_type == PrometheusMetricType::Gauge)
    else {
        return;
    };
    for sample in &family.samples {
        let MetricSample::Scalar { labels, value } = sample else {
            continue;
        };
        let key = (
            record.endpoint_url.clone(),
            labels
                .iter()
                .map(|(name, value)| (name.clone(), value.clone()))
                .collect(),
        );
        let should_replace = latest
            .get(&key)
            .is_none_or(|(previous_ns, _)| timestamp_ns >= *previous_ns);
        if should_replace {
            latest.insert(key, (timestamp_ns, *value));
        }
    }
}

/// Compatibility collection metadata for one server-metrics endpoint.
#[derive(Debug, Clone, PartialEq)]
pub struct ServerMetricsEndpointInfo {
    /// All successful fetches, including duplicate bodies.
    pub total_fetches: usize,
    /// First successful fetch timestamp.
    pub first_fetch_ns: i64,
    /// Last successful fetch timestamp.
    pub last_fetch_ns: i64,
    /// Mean successful HTTP latency in milliseconds.
    pub avg_fetch_latency_ms: f64,
    /// Successful fetches whose body changed.
    pub unique_updates: usize,
    /// First changed-body timestamp, or zero when absent.
    pub first_update_ns: i64,
    /// Last changed-body timestamp, or zero when absent.
    pub last_update_ns: i64,
    /// Span between first and last changed bodies in seconds.
    pub duration_seconds: f64,
    /// Mean interval between changed bodies in milliseconds.
    pub avg_update_interval_ms: f64,
    /// Median actual changed-body interval in milliseconds.
    pub median_update_interval_ms: Option<f64>,
}

fn median_interval_ms(timestamps: &[i64]) -> Option<f64> {
    if timestamps.len() < 2 {
        return None;
    }
    let mut intervals = timestamps
        .windows(2)
        .map(|pair| pair[1].saturating_sub(pair[0]))
        .collect::<Vec<_>>();
    intervals.sort_unstable();
    let middle = intervals.len() / 2;
    let median_ns = if intervals.len() % 2 == 0 {
        (intervals[middle - 1] as f64 + intervals[middle] as f64) / 2.0
    } else {
        intervals[middle] as f64
    };
    Some(median_ns / 1_000_000.0)
}

/// Every distinct `(endpoint, name, labels)` series one scrape observes.
///
/// This is the oracle's `ServerMetricKey.from_name_and_labels` population: a
/// series is identified by its endpoint, family name, and sorted labels, so a
/// label set that changes between scrapes is charged as a new series.
fn series_keys(record: &ServerMetricsRecord) -> BTreeSet<SeriesKey> {
    record
        .metrics
        .iter()
        .flat_map(|(name, family)| {
            family.samples.iter().map(|sample| SeriesKey {
                name: name.clone(),
                endpoint_url: record.endpoint_url.clone(),
                labels: sample.labels().clone(),
            })
        })
        .collect()
}

fn ingest_series(
    record: &ServerMetricsRecord,
    states: &mut BTreeMap<SeriesKey, SeriesState>,
    retain_observations: bool,
) {
    for (name, family) in &record.metrics {
        for sample in &family.samples {
            let key = SeriesKey {
                name: name.clone(),
                endpoint_url: record.endpoint_url.clone(),
                labels: sample.labels().clone(),
            };
            let value = retain_observations.then(|| match sample {
                MetricSample::Scalar { value, .. } => SeriesValue::Scalar(*value),
                MetricSample::Histogram { value, .. } => SeriesValue::Histogram(value.clone()),
            });
            let state = states.entry(key).or_insert_with(|| SeriesState {
                metric_type: family.metric_type,
                description: family.description.clone(),
                first_timestamp_ns: None,
                observations: Vec::new(),
            });
            state.first_timestamp_ns = Some(
                state
                    .first_timestamp_ns
                    .map_or(record.timestamp_ns, |first| first.min(record.timestamp_ns)),
            );
            if let Some(value) = value {
                state.observations.push(SeriesObservation {
                    timestamp_ns: record.timestamp_ns,
                    value,
                });
            }
        }
    }
}

fn labels(key: &SeriesKey) -> Option<BTreeMap<String, String>> {
    (!key.labels.is_empty()).then(|| key.labels.clone())
}

fn scalar_values<'a>(
    result: Result<Option<ObservationHistoryIter<'a>>, ServerMetricsHistoryError>,
) -> Box<dyn Iterator<Item = Result<f64, ServerMetricsHistoryError>> + 'a> {
    match result {
        Ok(Some(observations)) => {
            Box::new(observations.filter_map(|observation| match observation {
                Ok(SeriesObservation {
                    value: SeriesValue::Scalar(value),
                    ..
                }) => Some(Ok(value)),
                Ok(SeriesObservation {
                    value: SeriesValue::Histogram(_),
                    ..
                }) => None,
                Err(error) => Some(Err(error)),
            }))
        }
        Ok(None) => Box::new(std::iter::empty()),
        Err(error) => Box::new(std::iter::once(Err(error))),
    }
}

fn observation_bounds(
    history: &RecordHistory,
    phase: Option<Phase>,
    key: &SeriesKey,
    boundary: &ServerMetricsPhaseBoundary,
) -> Result<Option<(SeriesObservation, SeriesObservation)>, ServerMetricsHistoryError> {
    let Some(observations) = history.observations(
        phase,
        key,
        boundary.start_ns,
        boundary.end_ns,
        ObservationOrder::Timestamp,
    )?
    else {
        return Ok(None);
    };
    let mut first = None;
    let mut last = None;
    for observation in observations {
        let observation = observation?;
        first.get_or_insert_with(|| observation.clone());
        last = Some(observation);
    }
    Ok(first.zip(last))
}

fn gauge_series(
    history: &RecordHistory,
    phase: Option<Phase>,
    key: &SeriesKey,
    state: &SeriesState,
    boundary: &ServerMetricsPhaseBoundary,
    slice_duration_ns: Option<i64>,
) -> Result<Option<SidecarSeries>, ServerMetricsHistoryError> {
    let stats = if history.is_storage() {
        let mut count = 0_usize;
        let mut running_sum = 0.0;
        for value in scalar_values(history.observations(
            phase,
            key,
            boundary.start_ns,
            boundary.end_ns,
            ObservationOrder::Timestamp,
        )) {
            let value = value?;
            if !value.is_nan() {
                count += 1;
                running_sum += value;
            }
        }
        linear_distribution_from_sorted_iter(key.name.clone(), count, running_sum, 1, || {
            scalar_values(history.observations(
                phase,
                key,
                boundary.start_ns,
                boundary.end_ns,
                ObservationOrder::Value,
            ))
        })?
    } else {
        let values = state
            .observations
            .iter()
            .filter(|observation| {
                observation.timestamp_ns >= boundary.start_ns
                    && observation.timestamp_ns <= boundary.end_ns
            })
            .filter_map(|observation| match observation.value {
                SeriesValue::Scalar(value) => Some(value),
                SeriesValue::Histogram(_) => None,
            })
            .collect::<Vec<_>>();
        let sum: f64 = values.iter().sum();
        linear_distribution(&key.name, values, sum, 1)
    };
    let Some(stats) = stats else {
        return Ok(None);
    };
    let timeslices = slice_duration_ns
        .filter(|duration| *duration > 0)
        .map(|duration| gauge_timeslices(history, phase, key, state, boundary, duration))
        .transpose()?
        .unwrap_or_default();
    Ok(Some(SidecarSeries {
        labels: labels(key),
        endpoint_url: Some(key.endpoint_url.clone()),
        stats: SidecarStats::Gauge(stats),
        timeslices,
    }))
}

#[derive(Clone, Copy)]
struct CounterWindow {
    total: f64,
    duration_seconds: Option<f64>,
}

impl CounterWindow {
    fn rate(self) -> f64 {
        self.duration_seconds
            .map_or(0.0, |duration| self.total / duration)
    }
}

fn counter_window(
    history: &RecordHistory,
    phase: Option<Phase>,
    key: &SeriesKey,
    state: &SeriesState,
    boundary: &ServerMetricsPhaseBoundary,
    reference: Option<&SeriesObservation>,
) -> Result<Option<CounterWindow>, ServerMetricsHistoryError> {
    let (first, end) = if history.is_storage() {
        let Some((first, end)) = observation_bounds(history, phase, key, boundary)? else {
            return Ok(None);
        };
        (first, end)
    } else {
        let (Some(first), Some(end)) = (state.observations.first(), state.observations.last())
        else {
            return Ok(None);
        };
        (first.clone(), end.clone())
    };
    let start = reference.unwrap_or(&first);
    let Some(end_value) = scalar_value(Some(&end.value)) else {
        return Ok(None);
    };
    let Some(start_value) = scalar_value(Some(&start.value)) else {
        return Ok(None);
    };
    let total = (end_value - start_value).max(0.0);
    let duration_ns = end.timestamp_ns.saturating_sub(start.timestamp_ns);
    Ok(Some(CounterWindow {
        total,
        duration_seconds: (duration_ns > 0).then_some(duration_ns as f64 / NANOS_PER_SECOND),
    }))
}

struct CounterSeriesContext<'a> {
    boundary: &'a ServerMetricsPhaseBoundary,
    window: Option<CounterWindow>,
    reference: Option<&'a SeriesObservation>,
    slice_duration_ns: Option<i64>,
}

fn counter_series(
    history: &RecordHistory,
    phase: Option<Phase>,
    key: &SeriesKey,
    state: &SeriesState,
    context: CounterSeriesContext,
) -> Result<Option<SidecarSeries>, ServerMetricsHistoryError> {
    let CounterSeriesContext {
        boundary,
        window,
        reference,
        slice_duration_ns,
    } = context;
    let Some(window) = window else {
        return Ok(None);
    };
    let total = window.total;
    let rate = Some(window.rate());
    let timeslices = slice_duration_ns
        .filter(|duration| *duration > 0)
        .map(|duration_ns| {
            counter_timeslices(
                history,
                phase,
                key,
                state,
                CumulativeTimesliceContext {
                    boundary,
                    reference,
                    duration_ns,
                },
            )
        })
        .transpose()?
        .unwrap_or_default();
    let rate_distribution = counter_rate_distribution(&timeslices);
    Ok(Some(SidecarSeries {
        labels: labels(key),
        endpoint_url: Some(key.endpoint_url.clone()),
        stats: SidecarStats::Counter {
            total: MetricValue::from_f64(total, false),
            rate: rate.map(|value| MetricValue::from_f64(value, false)),
            rate_avg: rate_distribution.avg,
            rate_min: rate_distribution.min,
            rate_max: rate_distribution.max,
            rate_std: rate_distribution.std,
        },
        timeslices,
    }))
}

/// Time-weighted rate distribution across complete fixed-duration counter
/// timeslices, matching Python's `export_stats._compute_counter_stats`
/// aggregation over `complete_timeslices`.
struct RateDistribution {
    avg: Option<MetricValue>,
    min: Option<MetricValue>,
    max: Option<MetricValue>,
    /// `ddof=1` standard deviation.
    std: Option<MetricValue>,
}

fn counter_rate_distribution(timeslices: &[SidecarTimeslice]) -> RateDistribution {
    let rates: Vec<f64> = timeslices
        .iter()
        .filter(|slice| slice.complete)
        .filter_map(|slice| match &slice.stats {
            SidecarStats::Counter {
                rate: Some(rate), ..
            } => rate.as_f64(),
            _ => None,
        })
        .collect();
    if rates.is_empty() {
        return RateDistribution {
            avg: None,
            min: None,
            max: None,
            std: None,
        };
    }
    let count = rates.len() as f64;
    let avg = rates.iter().sum::<f64>() / count;
    let min = rates.iter().copied().fold(f64::INFINITY, f64::min);
    let max = rates.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let std = if rates.len() > 1 {
        let variance = rates.iter().map(|rate| (rate - avg).powi(2)).sum::<f64>() / (count - 1.0);
        variance.sqrt()
    } else {
        0.0
    };
    RateDistribution {
        avg: Some(MetricValue::from_f64(avg, false)),
        min: Some(MetricValue::from_f64(min, false)),
        max: Some(MetricValue::from_f64(max, false)),
        std: Some(MetricValue::from_f64(std, false)),
    }
}

struct HistogramSeriesContext<'a> {
    boundary: &'a ServerMetricsPhaseBoundary,
    reference: Option<&'a SeriesObservation>,
    bucket_schema: Option<&'a BTreeSet<String>>,
    slice_duration_ns: Option<i64>,
}

fn histogram_series(
    history: &RecordHistory,
    phase: Option<Phase>,
    key: &SeriesKey,
    state: &SeriesState,
    context: HistogramSeriesContext,
) -> Result<Option<SidecarSeries>, ServerMetricsHistoryError> {
    let HistogramSeriesContext {
        boundary,
        reference,
        bucket_schema,
        slice_duration_ns,
    } = context;
    let (first, last) = if history.is_storage() {
        match observation_bounds(history, phase, key, boundary)? {
            Some(bounds) => bounds,
            None if phase.is_none() => match reference {
                Some(reference) => (reference.clone(), reference.clone()),
                None => return Ok(None),
            },
            None => return Ok(None),
        }
    } else {
        match (state.observations.first(), state.observations.last()) {
            (Some(first), Some(last)) => (first.clone(), last.clone()),
            _ if phase.is_none() => match reference {
                Some(reference) => (reference.clone(), reference.clone()),
                None => return Ok(None),
            },
            _ => return Ok(None),
        }
    };
    let start = reference.unwrap_or(&first);
    let Some(first_value) = histogram_value(Some(&first.value)) else {
        return Ok(None);
    };
    let Some(end) = histogram_value(Some(&last.value)) else {
        return Ok(None);
    };
    let Some(start_value) = histogram_value(Some(&start.value)) else {
        return Ok(None);
    };
    let schema = bucket_schema
        .cloned()
        .unwrap_or_else(|| first_value.buckets.keys().cloned().collect());
    let sum = (end.sum.unwrap_or(0.0) - start_value.sum.unwrap_or(0.0)).max(0.0);
    let count = (end.count.unwrap_or(0.0) - start_value.count.unwrap_or(0.0)).max(0.0) as u64;
    let buckets = histogram_bucket_deltas(start_value, end, &schema);
    let cumulative = buckets
        .iter()
        .map(|(name, value)| (name.clone(), *value as f64))
        .collect::<BTreeMap<_, _>>();
    let snapshot = |observation: &SeriesObservation| match &observation.value {
        SeriesValue::Histogram(value) => Some(HistogramSnapshot {
            timestamp_ns: observation.timestamp_ns,
            sum: value.sum.unwrap_or(0.0),
            count: value.count.unwrap_or(0.0),
            buckets: schema
                .iter()
                .map(|name| {
                    (
                        name.clone(),
                        value.buckets.get(name).copied().unwrap_or(0.0),
                    )
                })
                .collect(),
        }),
        SeriesValue::Scalar(_) => None,
    };
    let learned = if history.is_storage() {
        let observations = history.observations(
            phase,
            key,
            boundary.start_ns,
            boundary.end_ns,
            ObservationOrder::Timestamp,
        )?;
        let snapshots = reference
            .into_iter()
            .filter_map(|observation| snapshot(observation).map(|snapshot| Ok(Some(snapshot))))
            .chain(
                observations
                    .into_iter()
                    .flatten()
                    .map(|observation| observation.map(|observation| snapshot(&observation))),
            )
            .filter_map(|observation| match observation {
                Ok(Some(snapshot)) => Some(Ok(snapshot)),
                Ok(None) => None,
                Err(error) => Some(Err(error)),
            });
        let mut read_error = None;
        let snapshots = snapshots.filter_map(|snapshot| match snapshot {
            Ok(snapshot) => Some(snapshot),
            Err(error) => {
                read_error = Some(error);
                None
            }
        });
        let mut learned = accumulate_bucket_statistics_iter(snapshots);
        if let Some(error) = read_error {
            return Err(error);
        }
        let observations = history.observations(
            phase,
            key,
            boundary.start_ns,
            boundary.end_ns,
            ObservationOrder::Timestamp,
        )?;
        let snapshots = reference
            .into_iter()
            .filter_map(|observation| snapshot(observation).map(|snapshot| Ok(Some(snapshot))))
            .chain(
                observations
                    .into_iter()
                    .flatten()
                    .map(|observation| observation.map(|observation| snapshot(&observation))),
            )
            .filter_map(|observation| match observation {
                Ok(Some(snapshot)) => Some(Ok(snapshot)),
                Ok(None) => None,
                Err(error) => Some(Err(error)),
            });
        let mut read_error = None;
        let snapshots = snapshots.filter_map(|snapshot| match snapshot {
            Ok(snapshot) => Some(snapshot),
            Err(error) => {
                read_error = Some(error);
                None
            }
        });
        accumulate_bucket_variance_iter(snapshots, &mut learned);
        if let Some(error) = read_error {
            return Err(error);
        }
        learned
    } else {
        let history = reference
            .into_iter()
            .chain(state.observations.iter())
            .filter_map(snapshot)
            .collect::<Vec<_>>();
        accumulate_bucket_statistics(&history)
    };
    let percentiles = compute_estimated_percentiles(&cumulative, &learned, sum, count)
        .unwrap_or_default()
        .into_iter()
        .map(|(percentile, value)| (percentile, MetricValue::from_f64(value, false)))
        .collect();
    let avg = (count > 0).then(|| MetricValue::from_f64(sum / count as f64, false));
    let duration_ns = last.timestamp_ns.saturating_sub(start.timestamp_ns);
    let duration_seconds = (duration_ns > 0).then_some(duration_ns as f64 / NANOS_PER_SECOND);
    let count_rate =
        duration_seconds.map(|duration| MetricValue::from_f64(count as f64 / duration, false));
    let sum_rate = duration_seconds.map(|duration| MetricValue::from_f64(sum / duration, false));
    let timeslices = slice_duration_ns
        .filter(|duration| *duration > 0)
        .map(|duration| {
            histogram_timeslices(
                history,
                phase,
                key,
                state,
                CumulativeTimesliceContext {
                    boundary,
                    reference,
                    duration_ns: duration,
                },
                &schema,
            )
        })
        .transpose()?
        .unwrap_or_default();
    Ok(Some(SidecarSeries {
        labels: labels(key),
        endpoint_url: Some(key.endpoint_url.clone()),
        stats: SidecarStats::Histogram {
            count,
            sum: MetricValue::from_f64(sum, false),
            avg,
            count_rate,
            sum_rate,
            percentiles,
            buckets,
        },
        timeslices,
    }))
}

fn scalar_value(value: Option<&SeriesValue>) -> Option<f64> {
    match value {
        Some(SeriesValue::Scalar(value)) => Some(*value),
        _ => None,
    }
}

fn histogram_value(value: Option<&SeriesValue>) -> Option<&HistogramValue> {
    match value {
        Some(SeriesValue::Histogram(value)) => Some(value),
        _ => None,
    }
}

fn histogram_bucket_deltas(
    start: &HistogramValue,
    end: &HistogramValue,
    schema: &BTreeSet<String>,
) -> BTreeMap<String, u64> {
    // Python freezes bucket names at the first series sample. A missing final
    // bucket is zero; any resulting reset invalidates the entire distribution.
    let mut buckets = BTreeMap::new();
    for name in schema {
        let start_count = start.buckets.get(name).copied().unwrap_or(0.0);
        let final_count = end.buckets.get(name).copied().unwrap_or(0.0);
        let delta = final_count - start_count;
        if delta < 0.0 {
            return BTreeMap::new();
        }
        buckets.insert(name.clone(), delta as u64);
    }
    buckets
}

fn timeslice_bounds(start_ns: i64, end_ns: i64, duration_ns: i64) -> Vec<(i64, i64, bool)> {
    let mut output = Vec::new();
    let mut start = start_ns;
    while start < end_ns {
        let end = start.saturating_add(duration_ns).min(end_ns);
        output.push((start, end, end - start == duration_ns));
        start = end;
    }
    output
}

fn gauge_timeslices(
    history: &RecordHistory,
    phase: Option<Phase>,
    key: &SeriesKey,
    state: &SeriesState,
    boundary: &ServerMetricsPhaseBoundary,
    duration_ns: i64,
) -> Result<Vec<SidecarTimeslice>, ServerMetricsHistoryError> {
    let mut output = Vec::new();
    for (start_ns, end_ns, complete) in
        timeslice_bounds(boundary.start_ns, boundary.end_ns, duration_ns)
    {
        // Preserve the closed final phase endpoint and half-open interior slices.
        let slice_end_ns = if end_ns == boundary.end_ns {
            end_ns
        } else {
            end_ns.saturating_sub(1)
        };
        let stats = if history.is_storage() {
            let mut count = 0_usize;
            let mut running_sum = 0.0;
            for value in scalar_values(history.observations(
                phase,
                key,
                start_ns,
                slice_end_ns,
                ObservationOrder::Timestamp,
            )) {
                let value = value?;
                if !value.is_nan() {
                    count += 1;
                    running_sum += value;
                }
            }
            linear_distribution_from_sorted_iter(key.name.clone(), count, running_sum, 1, || {
                scalar_values(history.observations(
                    phase,
                    key,
                    start_ns,
                    slice_end_ns,
                    ObservationOrder::Value,
                ))
            })?
        } else {
            let values = state
                .observations
                .iter()
                .filter(|observation| {
                    observation.timestamp_ns >= start_ns
                        && (observation.timestamp_ns < end_ns
                            || (end_ns == boundary.end_ns && observation.timestamp_ns == end_ns))
                })
                .filter_map(|observation| match observation.value {
                    SeriesValue::Scalar(value) => Some(value),
                    SeriesValue::Histogram(_) => None,
                })
                .collect::<Vec<_>>();
            let sum: f64 = values.iter().sum();
            linear_distribution(&key.name, values, sum, 1)
        };
        if let Some(stats) = stats {
            output.push(SidecarTimeslice {
                start_ns,
                end_ns,
                complete,
                stats: SidecarStats::Gauge(stats),
            });
        }
    }
    Ok(output)
}

struct CumulativeTimesliceContext<'a> {
    boundary: &'a ServerMetricsPhaseBoundary,
    reference: Option<&'a SeriesObservation>,
    duration_ns: i64,
}

fn counter_timeslices(
    history: &RecordHistory,
    phase: Option<Phase>,
    key: &SeriesKey,
    state: &SeriesState,
    context: CumulativeTimesliceContext,
) -> Result<Vec<SidecarTimeslice>, ServerMetricsHistoryError> {
    let CumulativeTimesliceContext {
        boundary,
        reference,
        duration_ns,
    } = context;
    // Timestamp-only fallback includes the pre-window reference and clips a
    // boundary before the first sample to that sample, like np.searchsorted.
    let baseline = if phase.is_none() {
        if let Some(reference) = reference {
            scalar_value(Some(&reference.value))
        } else if history.is_storage() {
            let Some(mut observations) = history.observations(
                None,
                key,
                boundary.start_ns,
                boundary.end_ns,
                ObservationOrder::Timestamp,
            )?
            else {
                return Ok(Vec::new());
            };
            let first = observations.next().transpose()?;
            if observations.next().transpose()?.is_none() {
                return Ok(Vec::new());
            }
            first.and_then(|observation| scalar_value(Some(&observation.value)))
        } else {
            if state.observations.len() < 2 {
                return Ok(Vec::new());
            }
            scalar_value(
                state
                    .observations
                    .first()
                    .map(|observation| &observation.value),
            )
        }
    } else {
        None
    };
    let mut output = Vec::new();
    for (start_ns, end_ns, complete) in
        timeslice_bounds(boundary.start_ns, boundary.end_ns, duration_ns)
    {
        let start =
            scalar_at_or_before(history, phase, key, state, boundary, start_ns)?.or(baseline);
        let end = scalar_at_or_before(history, phase, key, state, boundary, end_ns)?.or(baseline);
        let (Some(start), Some(end)) = (start, end) else {
            continue;
        };
        let total = (end - start).max(0.0);
        let duration = (end_ns - start_ns) as f64 / NANOS_PER_SECOND;
        output.push(SidecarTimeslice {
            start_ns,
            end_ns,
            complete,
            stats: SidecarStats::Counter {
                total: MetricValue::from_f64(total, false),
                rate: (duration > 0.0).then(|| MetricValue::from_f64(total / duration, false)),
                rate_avg: None,
                rate_min: None,
                rate_max: None,
                rate_std: None,
            },
        });
    }
    Ok(output)
}

fn histogram_timeslices(
    history: &RecordHistory,
    phase: Option<Phase>,
    key: &SeriesKey,
    state: &SeriesState,
    context: CumulativeTimesliceContext,
    bucket_schema: &BTreeSet<String>,
) -> Result<Vec<SidecarTimeslice>, ServerMetricsHistoryError> {
    let CumulativeTimesliceContext {
        boundary,
        reference,
        duration_ns,
    } = context;
    let baseline = if phase.is_none() {
        if let Some(reference) = reference {
            histogram_value(Some(&reference.value)).cloned()
        } else if history.is_storage() {
            observation_bounds(history, None, key, boundary)?
                .and_then(|(first, _)| histogram_value(Some(&first.value)).cloned())
        } else {
            histogram_value(
                state
                    .observations
                    .first()
                    .map(|observation| &observation.value),
            )
            .cloned()
        }
    } else {
        None
    };
    let mut output = Vec::new();
    for (start_ns, end_ns, complete) in
        timeslice_bounds(boundary.start_ns, boundary.end_ns, duration_ns)
    {
        let start = histogram_at_or_before(history, phase, key, state, boundary, start_ns)?
            .or_else(|| baseline.clone());
        let end = histogram_at_or_before(history, phase, key, state, boundary, end_ns)?
            .or_else(|| baseline.clone());
        let (Some(start), Some(end)) = (start, end) else {
            continue;
        };
        let sum = end.sum.unwrap_or(0.0) - start.sum.unwrap_or(0.0);
        let count = end.count.unwrap_or(0.0) - start.count.unwrap_or(0.0);
        if sum < 0.0 || count < 0.0 {
            continue;
        }
        let count = count as u64;
        let buckets = histogram_bucket_deltas(&start, &end, bucket_schema);
        let duration = (end_ns - start_ns) as f64 / NANOS_PER_SECOND;
        output.push(SidecarTimeslice {
            start_ns,
            end_ns,
            complete,
            stats: SidecarStats::Histogram {
                count,
                sum: MetricValue::from_f64(sum, false),
                avg: (count > 0).then(|| MetricValue::from_f64(sum / count as f64, false)),
                count_rate: (duration > 0.0)
                    .then(|| MetricValue::from_f64(count as f64 / duration, false)),
                sum_rate: (duration > 0.0).then(|| MetricValue::from_f64(sum / duration, false)),
                percentiles: BTreeMap::new(),
                buckets,
            },
        });
    }
    Ok(output)
}

fn scalar_at_or_before(
    history: &RecordHistory,
    phase: Option<Phase>,
    key: &SeriesKey,
    state: &SeriesState,
    boundary: &ServerMetricsPhaseBoundary,
    timestamp_ns: i64,
) -> Result<Option<f64>, ServerMetricsHistoryError> {
    if history.is_storage() {
        let Some(mut observations) = history.observations(
            phase,
            key,
            boundary.start_ns,
            timestamp_ns,
            ObservationOrder::TimestampDesc,
        )?
        else {
            return Ok(None);
        };
        return observations.next().transpose().map(|observation| {
            observation.and_then(|observation| match observation.value {
                SeriesValue::Scalar(value) => Some(value),
                SeriesValue::Histogram(_) => None,
            })
        });
    }
    Ok(state
        .observations
        .iter()
        .rev()
        .find(|observation| observation.timestamp_ns <= timestamp_ns)
        .and_then(|observation| match observation.value {
            SeriesValue::Scalar(value) => Some(value),
            SeriesValue::Histogram(_) => None,
        }))
}

fn histogram_at_or_before(
    history: &RecordHistory,
    phase: Option<Phase>,
    key: &SeriesKey,
    state: &SeriesState,
    boundary: &ServerMetricsPhaseBoundary,
    timestamp_ns: i64,
) -> Result<Option<HistogramValue>, ServerMetricsHistoryError> {
    if history.is_storage() {
        let Some(mut observations) = history.observations(
            phase,
            key,
            boundary.start_ns,
            timestamp_ns,
            ObservationOrder::TimestampDesc,
        )?
        else {
            return Ok(None);
        };
        return observations.next().transpose().map(|observation| {
            observation.and_then(|observation| match observation.value {
                SeriesValue::Histogram(value) => Some(value),
                SeriesValue::Scalar(_) => None,
            })
        });
    }
    Ok(state
        .observations
        .iter()
        .rev()
        .find(|observation| observation.timestamp_ns <= timestamp_ns)
        .and_then(|observation| match &observation.value {
            SeriesValue::Histogram(value) => Some(value.clone()),
            SeriesValue::Scalar(_) => None,
        }))
}

#[cfg(test)]
impl ServerMetricsAccumulator {
    /// Ingest a test record and fail the test if it exceeds the budget.
    fn ingest_ok(&mut self, record: ServerMetricsRecord) {
        self.ingest_record(record)
            .expect("test record is within the series budget");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server_metrics::parser::{MetricsTextParser, PrometheusTextParser};
    use aiperf_core::model::metrics::server_metrics::MetricFamily;

    fn record(
        timestamp_ns: i64,
        counter: f64,
        gauge: f64,
        histogram_count: f64,
    ) -> ServerMetricsRecord {
        let scalar = |value| MetricSample::Scalar {
            labels: BTreeMap::new(),
            value,
        };
        let histogram = MetricSample::Histogram {
            labels: BTreeMap::new(),
            value: HistogramValue {
                buckets: BTreeMap::from([
                    ("1.0".to_string(), histogram_count),
                    ("+Inf".to_string(), histogram_count),
                ]),
                sum: Some(histogram_count * 0.5),
                count: Some(histogram_count),
            },
        };
        ServerMetricsRecord {
            endpoint_url: "http://server/metrics".to_string(),
            timestamp_ns,
            endpoint_latency_ns: Some(10),
            request_sent_ns: Some(timestamp_ns - 10),
            first_byte_ns: Some(timestamp_ns),
            is_duplicate: false,
            benchmark_phase: Some(Phase::Profiling),
            phase_index: None,
            profiling_index: None,
            phase_name: None,
            phase_kind: None,
            metrics: BTreeMap::from([
                (
                    "requests".to_string(),
                    MetricFamily {
                        metric_type: PrometheusMetricType::Counter,
                        description: "Requests".to_string(),
                        samples: vec![scalar(counter)],
                    },
                ),
                (
                    "queue".to_string(),
                    MetricFamily {
                        metric_type: PrometheusMetricType::Gauge,
                        description: "Queue".to_string(),
                        samples: vec![scalar(gauge)],
                    },
                ),
                (
                    "latency_seconds".to_string(),
                    MetricFamily {
                        metric_type: PrometheusMetricType::Histogram,
                        description: "Latency in seconds".to_string(),
                        samples: vec![histogram],
                    },
                ),
            ]),
        }
    }

    fn insert_scalar(
        record: &mut ServerMetricsRecord,
        name: &str,
        metric_type: PrometheusMetricType,
        value: f64,
    ) {
        record.metrics.insert(
            name.to_string(),
            MetricFamily {
                metric_type,
                description: String::new(),
                samples: vec![MetricSample::Scalar {
                    labels: BTreeMap::new(),
                    value,
                }],
            },
        );
    }

    fn derived_value(summary: &ServerMetricsSummary, name: &str) -> f64 {
        let SidecarStats::Gauge(stats) = &summary.sidecar_metrics()[name].series[0].stats else {
            panic!("derived gauge")
        };
        let MetricValue::Finite(value) = stats.avg else {
            panic!("finite derived gauge")
        };
        value
    }

    /// The distributed transport seals worker-group partitions with positional
    /// `rmp_serde::to_vec` and opens them with `rmp_serde::from_slice`; the wire
    /// state must round-trip scalar and histogram samples through that encoding.
    #[test]
    fn wire_state_round_trips_through_positional_msgpack() {
        let start = record(0, 100.0, 2.0, 10.0);
        let end = record(2_000_000_000, 110.0, 6.0, 20.0);
        let mut accumulator = ServerMetricsAccumulator::new();
        accumulator.ingest_ok(start.clone());
        accumulator.ingest_ok(end.clone());
        accumulator
            .set_phase_boundary(ServerMetricsPhaseBoundary {
                phase: Phase::Profiling,
                start_ns: 0,
                end_ns: 2_000_000_000,
                start_records: BTreeMap::from([(start.endpoint_url.clone(), start)]),
                end_records: BTreeMap::from([(end.endpoint_url.clone(), end)]),
            })
            .expect("install phase boundary");
        let wire = accumulator.wire_state(true).unwrap();
        let samples = wire
            .records
            .iter()
            .flat_map(|record| record.metrics.values())
            .flat_map(|family| &family.samples)
            .collect::<Vec<_>>();
        assert!(
            samples
                .iter()
                .any(|sample| matches!(sample, MetricSample::Scalar { .. }))
        );
        assert!(
            samples
                .iter()
                .any(|sample| matches!(sample, MetricSample::Histogram { .. }))
        );

        let bytes = rmp_serde::to_vec(&wire).expect("encode wire state");
        let decoded: ServerMetricsWireState =
            rmp_serde::from_slice(&bytes).expect("decode wire state");

        assert_eq!(decoded, wire);
    }

    /// A worker group's collection failures must survive the wire, or the
    /// merged distributed report cannot say its server metrics were never
    /// collected and omits `server_metrics_error_summary` entirely.
    #[test]
    fn wire_state_carries_collection_failures_across_a_merge() {
        let failure = ReportError {
            code: None,
            error_type: "server_metrics_collection".to_owned(),
            message: "endpoint returned non-Prometheus content".to_owned(),
            cause: None,
            cause_chain: None,
            count: 3,
            projection_parts: Vec::new(),
        };
        let mut first = ServerMetricsWireState::default();
        first.attach_errors(vec![failure.clone()]);
        // A partition carrying only failures is not empty; dropping it would
        // lose the only evidence that collection never worked.
        assert!(!first.is_empty());

        let mut accumulator = ServerMetricsAccumulator::new();
        accumulator
            .merge_wire_state(&first)
            .expect("merge failure-only partition");
        // The same shape reported by a second worker group stays one row, and
        // its count is the sum of both groups' counts.
        accumulator
            .merge_wire_state(&first)
            .expect("merge repeated failure");

        let merged = accumulator.error_summary();
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].count, 6);
        assert_eq!(merged[0].error_type, failure.error_type);
        assert_eq!(merged[0].message, failure.message);

        let bytes =
            rmp_serde::to_vec(&accumulator.wire_state(true).unwrap()).expect("encode wire state");
        let decoded: ServerMetricsWireState =
            rmp_serde::from_slice(&bytes).expect("decode wire state");
        assert_eq!(decoded, accumulator.wire_state(true).unwrap());
    }

    /// Each worker group's summary is already bounded, but merging N of them
    /// must not multiply the bound: the controller re-applies it and folds the
    /// excess into the same overflow row a single collector produces.
    #[test]
    fn merge_reapplies_the_distinct_collection_error_bound() {
        let failures = |offset: usize| {
            (0..MAX_DISTINCT_COLLECTION_ERRORS)
                .map(|index| ReportError {
                    code: None,
                    error_type: "server_metrics_collection".to_owned(),
                    message: format!("failure {}", offset + index),
                    cause: None,
                    cause_chain: None,
                    count: 1,
                    projection_parts: Vec::new(),
                })
                .collect::<Vec<_>>()
        };
        let mut first = ServerMetricsWireState::default();
        first.attach_errors(failures(0));
        let mut second = ServerMetricsWireState::default();
        second.attach_errors(failures(MAX_DISTINCT_COLLECTION_ERRORS));

        let mut accumulator = ServerMetricsAccumulator::new();
        accumulator
            .merge_wire_state(&first)
            .expect("merge first partition");
        accumulator
            .merge_wire_state(&second)
            .expect("merge second partition");

        let merged = accumulator.error_summary();
        assert_eq!(merged.len(), MAX_DISTINCT_COLLECTION_ERRORS + 1);
        let overflow = merged.last().expect("overflow row");
        assert_eq!(overflow.error_type, ADDITIONAL_ERRORS_TYPE);
        assert_eq!(overflow.count, MAX_DISTINCT_COLLECTION_ERRORS);
    }

    #[test]
    fn collection_stopped_is_never_hidden_by_the_distinct_error_cap() {
        let mut errors = Vec::new();
        for index in 0..MAX_DISTINCT_COLLECTION_ERRORS {
            record_collection_error(
                &mut errors,
                ReportError {
                    code: None,
                    error_type: "server_metrics_collection".to_owned(),
                    message: format!("failure {index}"),
                    cause: None,
                    cause_chain: None,
                    count: 1,
                    projection_parts: Vec::new(),
                },
            );
        }
        let stopped = ReportError {
            code: None,
            error_type: "server_metrics_collection_stopped".to_owned(),
            message: "collection stopped".to_owned(),
            cause: None,
            cause_chain: None,
            count: 1,
            projection_parts: Vec::new(),
        };
        record_collection_error(&mut errors, stopped.clone());
        record_collection_error(&mut errors, stopped);

        assert!(
            errors.iter().any(|error| {
                error.error_type == "server_metrics_collection_stopped" && error.count == 2
            }),
            "the terminal failure remains visible and folds normally"
        );
    }

    #[test]
    fn boundary_deltas_gauges_histograms_and_timeslices_share_one_phase() {
        let start = record(0, 100.0, 2.0, 10.0);
        let middle = record(1_000_000_000, 106.0, 4.0, 16.0);
        let end = record(2_000_000_000, 110.0, 6.0, 20.0);
        let mut accumulator = ServerMetricsAccumulator::new();
        accumulator.ingest_ok(start.clone());
        accumulator.ingest_ok(middle);
        accumulator.ingest_ok(end.clone());
        accumulator
            .set_phase_boundary(ServerMetricsPhaseBoundary {
                phase: Phase::Profiling,
                start_ns: 0,
                end_ns: 2_000_000_000,
                start_records: BTreeMap::from([(start.endpoint_url.clone(), start)]),
                end_records: BTreeMap::from([(end.endpoint_url.clone(), end)]),
            })
            .expect("install phase boundary");
        let summary = accumulator.summarize_phase(Phase::Profiling, Some(1_000_000_000));
        let counter = &summary.sidecar_metrics()["requests"].series[0];
        let SidecarStats::Counter {
            total,
            rate,
            rate_avg,
            rate_min,
            rate_max,
            rate_std,
        } = &counter.stats
        else {
            panic!("counter")
        };
        assert_eq!(*total, MetricValue::Finite(10.0));
        assert_eq!(*rate, Some(MetricValue::Finite(5.0)));
        // Timeslices: [0,1s) delta 6 -> rate 6.0, [1s,2s) delta 4 -> rate 4.0.
        assert_eq!(*rate_avg, Some(MetricValue::Finite(5.0)));
        assert_eq!(*rate_min, Some(MetricValue::Finite(4.0)));
        assert_eq!(*rate_max, Some(MetricValue::Finite(6.0)));
        let MetricValue::Finite(std) = rate_std.expect("rate_std present") else {
            panic!("finite rate_std")
        };
        assert!((std - 2.0_f64.sqrt()).abs() < 1e-9);
        assert_eq!(counter.timeslices.len(), 2);
        let gauge = &summary.sidecar_metrics()["queue"].series[0];
        let SidecarStats::Gauge(stats) = &gauge.stats else {
            panic!("gauge")
        };
        assert_eq!(stats.avg, MetricValue::Finite(4.0));
        let histogram = &summary.sidecar_metrics()["latency_seconds"].series[0];
        let SidecarStats::Histogram { count, sum, .. } = histogram.stats else {
            panic!("histogram")
        };
        assert_eq!(count, 10);
        assert_eq!(sum, MetricValue::Finite(5.0));
    }

    #[cfg(not(feature = "server-metrics-storage"))]
    #[test]
    fn storage_history_fails_closed_without_the_feature() {
        let directory = tempfile::tempdir().unwrap();
        let unavailable = ServerMetricsHistoryError::StorageUnavailable {
            max_bytes: 1_048_576,
        };
        let mut accumulator = ServerMetricsAccumulator::with_storage(
            DEFAULT_MAX_SERIES,
            directory.path(),
            1_048_576,
            4096,
        );
        assert_eq!(accumulator.ensure_history_open(), Err(unavailable.clone()));
        assert_eq!(
            accumulator.ingest_record(record(0, 100.0, 2.0, 10.0)),
            Err(unavailable.clone())
        );
        assert!(matches!(
            accumulator.prepare_shared_ingest(record(1, 100.0, 2.0, 10.0)),
            Err(error) if error == unavailable
        ));
        // Nothing was retained and nothing was written beside the artifacts.
        assert!(accumulator.has_pending_history());
        assert!(!accumulator.has_storage_history());
        // Reads report the refusal; they do not report an empty history.
        assert!(matches!(
            accumulator.records(),
            Err(error) if error == unavailable
        ));
        assert!(matches!(
            accumulator.endpoint_info(),
            Err(error) if error == unavailable
        ));
        assert!(matches!(
            accumulator.wire_state(true),
            Err(error) if error == unavailable
        ));
        assert!(matches!(
            accumulator.wire_state(false),
            Err(error) if error == unavailable
        ));
        accumulator
            .set_phase_boundary(ServerMetricsPhaseBoundary {
                phase: Phase::Profiling,
                start_ns: 0,
                end_ns: 1,
                start_records: BTreeMap::new(),
                end_records: BTreeMap::new(),
            })
            .expect("a pending boundary is queued, not rejected");
        let summary = accumulator.summarize_phase(Phase::Profiling, None);
        assert_eq!(summary.storage_failure(), Some(&unavailable));
        assert!(directory.path().read_dir().unwrap().next().is_none());

        // The memory history stays the working default.
        let mut memory = ServerMetricsAccumulator::new();
        memory.ingest_record(record(0, 100.0, 2.0, 10.0)).unwrap();
        assert!(!memory.has_storage_history());
        assert_eq!(memory.records().unwrap().count(), 1);
    }

    /// With the feature compiled in, pending storage is a real, still-openable
    /// state: it owns no writer yet, so it is not an open history, and both wire
    /// modes succeed. Opening moves it to the open state, where streamed history
    /// omits inline records and the control-plane fallback carries them.
    #[cfg(feature = "server-metrics-storage")]
    #[test]
    fn pending_storage_is_not_open_and_wire_state_tracks_the_open_state() {
        let directory = tempfile::tempdir().unwrap();
        let mut accumulator = ServerMetricsAccumulator::with_storage(
            DEFAULT_MAX_SERIES,
            directory.path(),
            1_048_576,
            4096,
        );
        assert!(accumulator.has_pending_history());
        assert!(!accumulator.has_storage_history());
        assert!(accumulator.wire_state(true).unwrap().records.is_empty());
        assert!(accumulator.wire_state(false).unwrap().records.is_empty());

        accumulator.ensure_history_open().unwrap();
        assert!(!accumulator.has_pending_history());
        assert!(accumulator.has_storage_history());
        accumulator.ingest_ok(record(0, 100.0, 2.0, 10.0));

        // Streamed history is the private file's job; the control-plane
        // fallback carries the same records inline.
        assert!(accumulator.wire_state(true).unwrap().records.is_empty());
        assert_eq!(accumulator.wire_state(false).unwrap().records.len(), 1);
    }

    #[cfg(feature = "server-metrics-storage")]
    #[test]
    fn pending_boundaries_replay_after_raw_records() {
        let directory = tempfile::tempdir().unwrap();
        let mut accumulator = ServerMetricsAccumulator::with_storage(
            DEFAULT_MAX_SERIES,
            directory.path(),
            16 * 1_048_576,
            4096,
        );
        let start = record(0, 100.0, 2.0, 10.0);
        let end = record(1_000_000_000, 110.0, 6.0, 20.0);
        accumulator
            .set_phase_boundary(ServerMetricsPhaseBoundary {
                phase: Phase::Profiling,
                start_ns: 0,
                end_ns: 1_000_000_000,
                start_records: BTreeMap::from([(start.endpoint_url.clone(), start.clone())]),
                end_records: BTreeMap::from([(end.endpoint_url.clone(), end.clone())]),
            })
            .unwrap();
        accumulator.ingest_ok(start);
        accumulator.ingest_ok(end);
        let summary = accumulator.summarize_phase(Phase::Profiling, Some(1_000_000_000));
        assert!(summary.storage_failure().is_none());
        assert_eq!(
            summary.sidecar_metrics()["requests"].series[0].stats,
            SidecarStats::Counter {
                total: MetricValue::Finite(10.0),
                rate: Some(MetricValue::Finite(10.0)),
                rate_avg: Some(MetricValue::Finite(10.0)),
                rate_min: Some(MetricValue::Finite(10.0)),
                rate_max: Some(MetricValue::Finite(10.0)),
                rate_std: Some(MetricValue::Finite(0.0)),
            }
        );
    }

    #[cfg(feature = "server-metrics-storage")]
    #[test]
    fn sqlite_and_memory_phase_projections_match_including_special_floats() {
        let start = record(0, 100.0, -0.0, 10.0);
        let signed_zero_duplicate = record(0, 100.0, 0.0, 10.0);
        let interleaved = record(0, 101.0, 4.0, 11.0);
        let nan = record(0, 100.0, f64::NAN, 10.0);
        let second_nan = record(0, 100.0, f64::NAN, 10.0);
        let middle = record(1_000_000_000, 106.0, 4.0, 16.0);
        let end = record(2_000_000_000, 110.0, f64::INFINITY, 20.0);
        let records = vec![
            start.clone(),
            signed_zero_duplicate,
            interleaved,
            // Non-adjacent duplicates survive the memory path's stable-sort
            // dedup and must survive the SQLite projection too.
            start.clone(),
            nan,
            second_nan,
            middle,
            end.clone(),
        ];
        let mut summaries = Vec::new();
        for use_storage in [false, true] {
            let directory = tempfile::tempdir().unwrap();
            let mut accumulator = if use_storage {
                ServerMetricsAccumulator::with_storage(
                    DEFAULT_MAX_SERIES,
                    directory.path(),
                    16 * 1_048_576,
                    4096,
                )
            } else {
                ServerMetricsAccumulator::new()
            };
            for record in &records {
                accumulator.ingest_ok(record.clone());
            }
            let boundary = ServerMetricsPhaseBoundary {
                phase: Phase::Profiling,
                start_ns: 0,
                end_ns: 2_000_000_000,
                start_records: BTreeMap::from([(start.endpoint_url.clone(), start.clone())]),
                end_records: BTreeMap::from([(end.endpoint_url.clone(), end.clone())]),
            };
            for _ in 0..2 {
                accumulator
                    .set_phase_boundary(boundary.clone())
                    .expect("install phase boundary");
            }
            summaries.push(accumulator.summarize_phase(Phase::Profiling, Some(1_000_000_000)));
        }
        assert_eq!(summaries[0], summaries[1]);
    }

    #[test]
    fn unphased_streamed_history_has_one_endpoint_owner() {
        let mut first = record(0, 1.0, 2.0, 3.0);
        first.benchmark_phase = None;
        let mut second = first.clone();
        second.timestamp_ns = 1;
        let mut merged = ServerMetricsAccumulator::new();
        let mut owners = BTreeMap::new();
        let mut observed = BTreeSet::new();
        merged
            .merge_history_records(0, &mut owners, &mut observed, vec![Ok(first)])
            .unwrap();
        merged
            .merge_history_records(1, &mut owners, &mut observed, vec![Ok(second)])
            .unwrap();
        let records = merged
            .records()
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].timestamp_ns, 0);
    }

    #[test]
    fn rejected_unphased_rows_do_not_reserve_ownership() {
        let mut profiling = record(0, 1.0, 2.0, 3.0);
        profiling.benchmark_phase = Some(Phase::Profiling);
        let mut unphased = profiling.clone();
        unphased.timestamp_ns = 1;
        unphased.benchmark_phase = None;
        let mut warmup = profiling.clone();
        warmup.timestamp_ns = 2;
        warmup.benchmark_phase = Some(Phase::Warmup);

        let mut streamed = ServerMetricsAccumulator::new();
        let mut owners = BTreeMap::new();
        let mut observed = BTreeSet::new();
        for (worker, record) in [
            (0, profiling.clone()),
            (1, unphased.clone()),
            (2, warmup.clone()),
        ] {
            streamed
                .merge_history_records(worker, &mut owners, &mut observed, vec![Ok(record)])
                .unwrap();
        }
        let mut fallback = ServerMetricsAccumulator::new();
        let mut owners = BTreeMap::new();
        for (worker, record) in [(0, profiling), (1, unphased), (2, warmup)] {
            let mut wire = ServerMetricsAccumulator::new();
            wire.ingest_ok(record);
            fallback
                .merge_redundant_wire_state(worker, &mut owners, &wire.wire_state(false).unwrap())
                .unwrap();
        }
        let timestamps = |accumulator: &ServerMetricsAccumulator| {
            accumulator
                .records()
                .unwrap()
                .map(|record| record.unwrap().timestamp_ns)
                .collect::<Vec<_>>()
        };
        assert_eq!(timestamps(&streamed), vec![0, 2]);
        assert_eq!(timestamps(&fallback), vec![0, 2]);
    }

    #[test]
    fn streamed_producer_keeps_its_own_terminal_boundaries_without_duplicate_rows() {
        let mut sample = record(10, 100.0, 1.0, 10.0);
        sample.benchmark_phase = Some(Phase::Profiling);
        let endpoint = sample.endpoint_url.clone();
        let mut source = ServerMetricsAccumulator::new();
        source.ingest_ok(sample.clone());
        source
            .set_phase_boundary(ServerMetricsPhaseBoundary {
                phase: Phase::Profiling,
                start_ns: 0,
                end_ns: 20,
                start_records: BTreeMap::from([(endpoint.clone(), sample.clone())]),
                end_records: BTreeMap::from([(endpoint, sample.clone())]),
            })
            .unwrap();
        let wire = source.wire_state(false).unwrap();
        let mut merged = ServerMetricsAccumulator::new();
        let mut owners = BTreeMap::new();
        let mut observed = BTreeSet::new();
        merged
            .merge_history_records(7, &mut owners, &mut observed, vec![Ok(sample)])
            .unwrap();
        merged
            .merge_redundant_wire_state(7, &mut owners, &wire)
            .unwrap();
        assert_eq!(
            merged
                .records()
                .unwrap()
                .collect::<Result<Vec<_>, _>>()
                .unwrap()
                .len(),
            1,
            "the fallback wire must not duplicate the streamed cadence row"
        );
        let boundary = merged
            .boundaries
            .get(&Phase::Profiling)
            .expect("the same producer's terminal boundary survives");
        assert_eq!((boundary.start_ns, boundary.end_ns), (0, 20));
    }

    #[test]
    fn equal_timestamp_predecessor_uses_record_order() {
        let mut previous = record(0, 3.0, 1.0, 3.0);
        previous.benchmark_phase = Some(Phase::Warmup);
        let start = record(0, 4.0, 2.0, 4.0);
        let mut later_warmup = record(0, 99.0, 1.0, 99.0);
        later_warmup.benchmark_phase = Some(Phase::Warmup);
        let end = record(1_000_000_000, 6.0, 3.0, 6.0);
        let mut accumulator = ServerMetricsAccumulator::new();
        accumulator.ingest_ok(previous);
        accumulator.ingest_ok(start.clone());
        accumulator.ingest_ok(later_warmup);
        accumulator.ingest_ok(end.clone());
        accumulator
            .set_phase_boundary(ServerMetricsPhaseBoundary {
                phase: Phase::Profiling,
                start_ns: 0,
                end_ns: 1_000_000_000,
                start_records: BTreeMap::from([(start.endpoint_url.clone(), start)]),
                end_records: BTreeMap::from([(end.endpoint_url.clone(), end)]),
            })
            .expect("install phase boundary");
        let summary = accumulator.summarize_phase(Phase::Profiling, None);
        assert!(matches!(
            &summary.sidecar_metrics()["requests"].series[0].stats,
            SidecarStats::Counter {
                total: MetricValue::Finite(3.0),
                ..
            }
        ));
        assert!(matches!(
            &summary.sidecar_metrics()["latency_seconds"].series[0].stats,
            SidecarStats::Histogram {
                count: 3,
                sum: MetricValue::Finite(1.5),
                ..
            }
        ));
    }

    #[test]
    fn pre_phase_counter_and_histogram_samples_are_references_for_profiling() {
        let mut warmup_end = record(-2_000_000_000, 90.0, 1.0, 5.0);
        warmup_end.benchmark_phase = Some(Phase::Warmup);
        let start = record(0, 100.0, 2.0, 10.0);
        let end = record(1_000_000_000, 110.0, 3.0, 20.0);
        let mut accumulator = ServerMetricsAccumulator::new();
        accumulator.ingest_ok(warmup_end);
        accumulator.ingest_ok(start.clone());
        accumulator.ingest_ok(end.clone());
        accumulator
            .set_phase_boundary(ServerMetricsPhaseBoundary {
                phase: Phase::Profiling,
                start_ns: 0,
                end_ns: 1_000_000_000,
                start_records: BTreeMap::from([(start.endpoint_url.clone(), start)]),
                end_records: BTreeMap::from([(end.endpoint_url.clone(), end)]),
            })
            .expect("install phase boundary");

        let summary = accumulator.summarize_phase(Phase::Profiling, None);
        let SidecarStats::Counter { total, rate, .. } =
            &summary.sidecar_metrics()["requests"].series[0].stats
        else {
            panic!("counter")
        };
        assert_eq!(*total, MetricValue::Finite(20.0));
        assert_eq!(*rate, Some(MetricValue::Finite(20.0 / 3.0)));
        let SidecarStats::Histogram {
            count,
            sum,
            buckets,
            count_rate,
            ..
        } = &summary.sidecar_metrics()["latency_seconds"].series[0].stats
        else {
            panic!("histogram")
        };
        assert_eq!(*count, 15);
        assert_eq!(*sum, MetricValue::Finite(7.5));
        assert_eq!(buckets["+Inf"], 15);
        assert_eq!(*count_rate, Some(MetricValue::Finite(5.0)));
    }

    #[test]
    fn missing_start_uses_pre_phase_sample_and_new_series_uses_first_sample() {
        let mut previous = record(-1_000_000_000, 90.0, 1.0, 5.0);
        previous.benchmark_phase = Some(Phase::Warmup);
        previous.metrics.remove("latency_seconds");
        let mut start = record(0, 100.0, 1.0, 10.0);
        start.metrics.remove("requests");
        start.metrics.remove("latency_seconds");
        let end = record(1_000_000_000, 110.0, 1.0, 20.0);
        let mut accumulator = ServerMetricsAccumulator::new();
        accumulator.ingest_ok(previous);
        accumulator.ingest_ok(start.clone());
        accumulator.ingest_ok(end.clone());
        accumulator
            .set_phase_boundary(ServerMetricsPhaseBoundary {
                phase: Phase::Profiling,
                start_ns: 0,
                end_ns: 1_000_000_000,
                start_records: BTreeMap::from([(start.endpoint_url.clone(), start)]),
                end_records: BTreeMap::from([(end.endpoint_url.clone(), end)]),
            })
            .expect("install phase boundary");

        let summary = accumulator.summarize_phase(Phase::Profiling, None);
        assert!(matches!(
            &summary.sidecar_metrics()["requests"].series[0].stats,
            SidecarStats::Counter {
                total: MetricValue::Finite(20.0),
                rate: Some(MetricValue::Finite(10.0)),
                ..
            }
        ));
        assert!(matches!(
            &summary.sidecar_metrics()["latency_seconds"].series[0].stats,
            SidecarStats::Histogram {
                count: 0,
                sum: MetricValue::Finite(0.0),
                ..
            }
        ));
    }

    #[test]
    fn counter_resets_are_clamped_at_the_boundary() {
        let start = record(0, 100.0, 1.0, 10.0);
        let end = record(1_000_000_000, 2.0, 1.0, 2.0);
        let mut accumulator = ServerMetricsAccumulator::new();
        accumulator.ingest_ok(start.clone());
        accumulator.ingest_ok(end.clone());
        accumulator
            .set_phase_boundary(ServerMetricsPhaseBoundary {
                phase: Phase::Profiling,
                start_ns: 0,
                end_ns: 1_000_000_000,
                start_records: BTreeMap::from([(start.endpoint_url.clone(), start)]),
                end_records: BTreeMap::from([(end.endpoint_url.clone(), end)]),
            })
            .expect("install phase boundary");
        let summary = accumulator.summarize_phase(Phase::Profiling, None);
        assert!(matches!(
            summary.sidecar_metrics()["requests"].series[0].stats,
            SidecarStats::Counter {
                total: MetricValue::Finite(0.0),
                ..
            }
        ));
    }

    #[test]
    fn counter_without_final_sample_uses_last_valid_phase_sample() {
        let start = record(0, 100.0, 1.0, 10.0);
        let mut end = record(1_000_000_000, 110.0, 1.0, 20.0);
        end.metrics.remove("requests");
        let mut accumulator = ServerMetricsAccumulator::new();
        accumulator.ingest_ok(start.clone());
        accumulator.ingest_ok(end.clone());
        accumulator
            .set_phase_boundary(ServerMetricsPhaseBoundary {
                phase: Phase::Profiling,
                start_ns: 0,
                end_ns: 1_000_000_000,
                start_records: BTreeMap::from([(start.endpoint_url.clone(), start)]),
                end_records: BTreeMap::from([(end.endpoint_url.clone(), end)]),
            })
            .expect("install phase boundary");

        let summary = accumulator.summarize_phase(Phase::Profiling, None);

        assert!(matches!(
            &summary.sidecar_metrics()["requests"].series[0].stats,
            SidecarStats::Counter {
                total: MetricValue::Finite(0.0),
                rate: Some(MetricValue::Finite(0.0)),
                ..
            }
        ));
    }

    #[test]
    fn histogram_missing_final_bucket_omits_increasing_bucket_data() {
        let start = record(0, 100.0, 1.0, 10.0);
        let mut end = record(1_000_000_000, 110.0, 1.0, 20.0);
        let MetricSample::Histogram { value, .. } =
            &mut end.metrics.get_mut("latency_seconds").unwrap().samples[0]
        else {
            panic!("histogram")
        };
        value.buckets.remove("1.0");
        let mut accumulator = ServerMetricsAccumulator::new();
        accumulator.ingest_ok(start.clone());
        accumulator.ingest_ok(end.clone());
        accumulator
            .set_phase_boundary(ServerMetricsPhaseBoundary {
                phase: Phase::Profiling,
                start_ns: 0,
                end_ns: 1_000_000_000,
                start_records: BTreeMap::from([(start.endpoint_url.clone(), start)]),
                end_records: BTreeMap::from([(end.endpoint_url.clone(), end)]),
            })
            .expect("install phase boundary");

        let summary = accumulator.summarize_phase(Phase::Profiling, None);
        let SidecarStats::Histogram {
            buckets,
            percentiles,
            ..
        } = &summary.sidecar_metrics()["latency_seconds"].series[0].stats
        else {
            panic!("histogram")
        };
        assert!(
            buckets.is_empty(),
            "missing 1.0 resets the whole distribution"
        );
        assert!(percentiles.is_empty());
    }

    #[test]
    fn histogram_without_final_sum_uses_zero_field_fallback() {
        let start = record(0, 100.0, 1.0, 10.0);
        let mut end = record(1_000_000_000, 110.0, 1.0, 20.0);
        let MetricSample::Histogram { value, .. } =
            &mut end.metrics.get_mut("latency_seconds").unwrap().samples[0]
        else {
            panic!("histogram")
        };
        value.sum = None;
        let mut accumulator = ServerMetricsAccumulator::new();
        accumulator.ingest_ok(start.clone());
        accumulator.ingest_ok(end.clone());
        accumulator
            .set_phase_boundary(ServerMetricsPhaseBoundary {
                phase: Phase::Profiling,
                start_ns: 0,
                end_ns: 1_000_000_000,
                start_records: BTreeMap::from([(start.endpoint_url.clone(), start)]),
                end_records: BTreeMap::from([(end.endpoint_url.clone(), end)]),
            })
            .expect("install phase boundary");

        let summary = accumulator.summarize_phase(Phase::Profiling, None);

        assert!(matches!(
            &summary.sidecar_metrics()["latency_seconds"].series[0].stats,
            SidecarStats::Histogram {
                count: 10,
                sum: MetricValue::Finite(0.0),
                ..
            }
        ));
    }

    #[test]
    fn partial_predecessor_histogram_fields_default_to_zero() {
        let mut previous = record(-1_000_000_000, 90.0, 1.0, 5.0);
        previous.benchmark_phase = Some(Phase::Warmup);
        let MetricSample::Histogram { value, .. } =
            &mut previous.metrics.get_mut("latency_seconds").unwrap().samples[0]
        else {
            panic!("histogram")
        };
        value.sum = None;
        value.count = None;
        let mut start = record(0, 100.0, 1.0, 10.0);
        let MetricSample::Histogram { value, .. } =
            &mut start.metrics.get_mut("latency_seconds").unwrap().samples[0]
        else {
            panic!("histogram")
        };
        value.sum = None;
        value.count = None;
        let end = record(1_000_000_000, 110.0, 1.0, 20.0);
        let mut accumulator = ServerMetricsAccumulator::new();
        accumulator.ingest_ok(previous);
        accumulator.ingest_ok(start.clone());
        accumulator.ingest_ok(end.clone());
        accumulator
            .set_phase_boundary(ServerMetricsPhaseBoundary {
                phase: Phase::Profiling,
                start_ns: 0,
                end_ns: 1_000_000_000,
                start_records: BTreeMap::from([(start.endpoint_url.clone(), start)]),
                end_records: BTreeMap::from([(end.endpoint_url.clone(), end)]),
            })
            .expect("install phase boundary");
        let summary = accumulator.summarize_phase(Phase::Profiling, Some(1_000_000_000));
        let series = &summary.sidecar_metrics()["latency_seconds"].series[0];
        let SidecarStats::Histogram {
            count,
            sum,
            buckets,
            count_rate,
            sum_rate,
            ..
        } = &series.stats
        else {
            panic!("histogram")
        };
        assert_eq!(*count, 20);
        assert_eq!(*sum, MetricValue::Finite(10.0));
        assert_eq!(buckets["+Inf"], 15);
        assert_eq!(*count_rate, Some(MetricValue::Finite(10.0)));
        assert_eq!(*sum_rate, Some(MetricValue::Finite(5.0)));
        assert!(matches!(
            &series.timeslices[0].stats,
            SidecarStats::Histogram {
                count: 20,
                sum: MetricValue::Finite(10.0),
                ..
            }
        ));
    }

    #[test]
    fn bucket_reset_omits_the_entire_distribution() {
        let mut previous = record(-1_000_000_000, 90.0, 1.0, 100.0);
        previous.benchmark_phase = Some(Phase::Warmup);
        let MetricSample::Histogram { value, .. } =
            &mut previous.metrics.get_mut("latency_seconds").unwrap().samples[0]
        else {
            panic!("histogram")
        };
        value.buckets.insert("1.0".to_string(), 80.0);
        let start = record(0, 100.0, 1.0, 105.0);
        let mut end = record(1_000_000_000, 110.0, 1.0, 110.0);
        let MetricSample::Histogram { value, .. } =
            &mut end.metrics.get_mut("latency_seconds").unwrap().samples[0]
        else {
            panic!("histogram")
        };
        value.buckets.insert("1.0".to_string(), 10.0);
        let mut accumulator = ServerMetricsAccumulator::new();
        accumulator.ingest_ok(previous);
        accumulator.ingest_ok(start.clone());
        accumulator.ingest_ok(end.clone());
        accumulator
            .set_phase_boundary(ServerMetricsPhaseBoundary {
                phase: Phase::Profiling,
                start_ns: 0,
                end_ns: 1_000_000_000,
                start_records: BTreeMap::from([(start.endpoint_url.clone(), start)]),
                end_records: BTreeMap::from([(end.endpoint_url.clone(), end)]),
            })
            .expect("install phase boundary");
        let summary = accumulator.summarize_phase(Phase::Profiling, Some(1_000_000_000));
        let series = &summary.sidecar_metrics()["latency_seconds"].series[0];
        let SidecarStats::Histogram {
            count,
            sum,
            buckets,
            percentiles,
            ..
        } = &series.stats
        else {
            panic!("histogram")
        };
        assert_eq!(*count, 10);
        assert_eq!(*sum, MetricValue::Finite(5.0));
        assert!(
            buckets.is_empty(),
            "reset must omit even increasing buckets"
        );
        assert!(percentiles.is_empty());
        let SidecarStats::Histogram { buckets, .. } = &series.timeslices[0].stats else {
            panic!("histogram timeslice")
        };
        assert!(buckets.is_empty(), "timeslice reset must also omit buckets");
    }

    #[test]
    fn histogram_bucket_schema_is_frozen_at_first_series_sample() {
        let mut first = record(-2_000_000_000, 90.0, 1.0, 10.0);
        first.benchmark_phase = Some(Phase::Warmup);
        let MetricSample::Histogram { value, .. } =
            &mut first.metrics.get_mut("latency_seconds").unwrap().samples[0]
        else {
            panic!("histogram")
        };
        value.buckets.remove("1.0");
        let mut previous = record(-1_000_000_000, 92.0, 1.0, 12.0);
        previous.benchmark_phase = Some(Phase::Warmup);
        let mut start = record(0, 95.0, 1.0, 15.0);
        let mut end = record(1_000_000_000, 100.0, 1.0, 20.0);
        for (snapshot, bucket) in [(&mut previous, 5.0), (&mut start, 6.0), (&mut end, 10.0)] {
            let MetricSample::Histogram { value, .. } =
                &mut snapshot.metrics.get_mut("latency_seconds").unwrap().samples[0]
            else {
                panic!("histogram")
            };
            value.buckets.insert("1.0".to_string(), bucket);
        }
        let mut accumulator = ServerMetricsAccumulator::new();
        accumulator.ingest_ok(first);
        accumulator.ingest_ok(previous);
        accumulator.ingest_ok(start.clone());
        accumulator.ingest_ok(end.clone());
        accumulator
            .set_phase_boundary(ServerMetricsPhaseBoundary {
                phase: Phase::Profiling,
                start_ns: 0,
                end_ns: 1_000_000_000,
                start_records: BTreeMap::from([(start.endpoint_url.clone(), start)]),
                end_records: BTreeMap::from([(end.endpoint_url.clone(), end)]),
            })
            .expect("install phase boundary");
        let summary = accumulator.summarize_phase(Phase::Profiling, Some(1_000_000_000));
        let series = &summary.sidecar_metrics()["latency_seconds"].series[0];
        let SidecarStats::Histogram { count, buckets, .. } = &series.stats else {
            panic!("histogram")
        };
        assert_eq!(*count, 8);
        assert_eq!(buckets, &BTreeMap::from([("+Inf".to_string(), 8)]));
        let SidecarStats::Histogram { buckets, .. } = &series.timeslices[0].stats else {
            panic!("histogram timeslice")
        };
        assert_eq!(buckets, &BTreeMap::from([("+Inf".to_string(), 5)]));
    }

    #[test]
    fn percentile_learning_ignores_late_bucket_from_python_oracle() {
        // Pinned Python oracle: first schema {1.0, 2.0, +Inf}, later 0.5,
        // final count 10 / sum 12 -> p50_estimate 1.0955172413793104.
        let mut previous = record(-1_000_000_000, 0.0, 0.0, 0.0);
        previous.benchmark_phase = Some(Phase::Warmup);
        let mut start = record(0, 5.0, 0.0, 5.0);
        let mut end = record(1_000_000_000, 10.0, 0.0, 10.0);
        for (snapshot, two_bucket, first_bucket, sum) in [
            (&mut previous, 0.0, 0.0, 0.0),
            (&mut start, 5.0, 5.0, 1.0),
            (&mut end, 10.0, 5.0, 12.0),
        ] {
            let is_late = snapshot.timestamp_ns >= 0;
            let MetricSample::Histogram { value, .. } =
                &mut snapshot.metrics.get_mut("latency_seconds").unwrap().samples[0]
            else {
                panic!("histogram")
            };
            value.buckets.insert("1.0".to_string(), first_bucket);
            value.buckets.insert("2.0".to_string(), two_bucket);
            value.sum = Some(sum);
            if is_late {
                value.buckets.insert("0.5".to_string(), 0.0);
            }
        }
        let mut accumulator = ServerMetricsAccumulator::new();
        accumulator.ingest_ok(previous);
        accumulator.ingest_ok(start.clone());
        accumulator.ingest_ok(end.clone());
        accumulator
            .set_phase_boundary(ServerMetricsPhaseBoundary {
                phase: Phase::Profiling,
                start_ns: 0,
                end_ns: 1_000_000_000,
                start_records: BTreeMap::from([(start.endpoint_url.clone(), start)]),
                end_records: BTreeMap::from([(end.endpoint_url.clone(), end)]),
            })
            .expect("install phase boundary");
        let summary = accumulator.summarize_phase(Phase::Profiling, None);
        let SidecarStats::Histogram {
            count,
            sum,
            buckets,
            percentiles,
            ..
        } = &summary.sidecar_metrics()["latency_seconds"].series[0].stats
        else {
            panic!("histogram")
        };
        assert_eq!(*count, 10);
        assert_eq!(*sum, MetricValue::Finite(12.0));
        assert_eq!(
            buckets,
            &BTreeMap::from([
                ("1.0".to_string(), 5),
                ("2.0".to_string(), 10),
                ("+Inf".to_string(), 10),
            ])
        );
        let Some(MetricValue::Finite(p50)) = percentiles.get(&50) else {
            panic!("finite p50 estimate")
        };
        assert!((*p50 - 1.095_517_241_379_310_4).abs() < 1e-12, "p50={p50}");
    }

    #[test]
    fn missing_final_bucket_resets_the_whole_distribution() {
        let mut previous = record(-1_000_000_000, 90.0, 1.0, 10.0);
        previous.benchmark_phase = Some(Phase::Warmup);
        let start = record(0, 100.0, 1.0, 11.0);
        let mut end = record(1_000_000_000, 110.0, 1.0, 20.0);
        let MetricSample::Histogram { value, .. } =
            &mut end.metrics.get_mut("latency_seconds").unwrap().samples[0]
        else {
            panic!("histogram")
        };
        value.buckets.remove("+Inf");
        let mut accumulator = ServerMetricsAccumulator::new();
        accumulator.ingest_ok(previous);
        accumulator.ingest_ok(start.clone());
        accumulator.ingest_ok(end.clone());
        accumulator
            .set_phase_boundary(ServerMetricsPhaseBoundary {
                phase: Phase::Profiling,
                start_ns: 0,
                end_ns: 1_000_000_000,
                start_records: BTreeMap::from([(start.endpoint_url.clone(), start)]),
                end_records: BTreeMap::from([(end.endpoint_url.clone(), end)]),
            })
            .expect("install phase boundary");
        let summary = accumulator.summarize_phase(Phase::Profiling, Some(1_000_000_000));
        let series = &summary.sidecar_metrics()["latency_seconds"].series[0];
        let SidecarStats::Histogram {
            count,
            buckets,
            percentiles,
            ..
        } = &series.stats
        else {
            panic!("histogram")
        };
        assert_eq!(*count, 10);
        assert!(
            buckets.is_empty(),
            "missing +Inf must invalidate increasing buckets"
        );
        assert!(percentiles.is_empty());
        let SidecarStats::Histogram { buckets, .. } = &series.timeslices[0].stats else {
            panic!("histogram timeslice")
        };
        assert!(buckets.is_empty());
    }

    #[test]
    fn histogram_timeslices_skip_negative_sum_or_count() {
        let start = record(0, 100.0, 1.0, 10.0);
        let mut negative_sum = record(1_000_000_000, 101.0, 1.0, 12.0);
        let mut negative_count = record(2_000_000_000, 102.0, 1.0, 2.0);
        let mut end = record(3_000_000_000, 103.0, 1.0, 6.0);
        for (snapshot, sum) in [
            (&mut negative_sum, 1.0),
            (&mut negative_count, 2.0),
            (&mut end, 3.0),
        ] {
            let MetricSample::Histogram { value, .. } =
                &mut snapshot.metrics.get_mut("latency_seconds").unwrap().samples[0]
            else {
                panic!("histogram")
            };
            value.sum = Some(sum);
        }
        let mut accumulator = ServerMetricsAccumulator::new();
        accumulator.ingest_ok(start.clone());
        accumulator.ingest_ok(negative_sum);
        accumulator.ingest_ok(negative_count);
        accumulator.ingest_ok(end.clone());
        accumulator
            .set_phase_boundary(ServerMetricsPhaseBoundary {
                phase: Phase::Profiling,
                start_ns: 0,
                end_ns: 3_000_000_000,
                start_records: BTreeMap::from([(start.endpoint_url.clone(), start)]),
                end_records: BTreeMap::from([(end.endpoint_url.clone(), end)]),
            })
            .expect("install phase boundary");
        let summary = accumulator.summarize_phase(Phase::Profiling, Some(1_000_000_000));
        let timeslices = &summary.sidecar_metrics()["latency_seconds"].series[0].timeslices;
        assert_eq!(
            timeslices.len(),
            1,
            "sum and count resets must each skip a slice"
        );
        assert_eq!(timeslices[0].start_ns, 2_000_000_000);
        assert!(matches!(
            &timeslices[0].stats,
            SidecarStats::Histogram {
                count: 4,
                sum: MetricValue::Finite(1.0),
                ..
            }
        ));
    }

    #[test]
    fn tainted_start_samples_use_the_last_valid_pre_phase_values() {
        let parser = PrometheusTextParser::default();
        let mut previous = record(-1_000_000_000, 90.0, 1.0, 5.0);
        previous.benchmark_phase = Some(Phase::Warmup);
        let mut start = record(0, 100.0, 1.0, 10.0);
        start.metrics = parser
            .parse_classic(
                "# TYPE requests_total counter\nrequests_total NaN\n\
             # TYPE latency_seconds histogram\nlatency_seconds_bucket{le=\"+Inf\"} NaN\n\
             latency_seconds_sum 5\nlatency_seconds_count 10\n",
            )
            .expect("tainted scrape parses with affected series dropped");
        assert!(!start.metrics.contains_key("requests"));
        assert!(!start.metrics.contains_key("latency_seconds"));
        let end = record(1_000_000_000, 110.0, 1.0, 20.0);
        let mut accumulator = ServerMetricsAccumulator::new();
        accumulator.ingest_ok(previous);
        accumulator.ingest_ok(start.clone());
        accumulator.ingest_ok(end.clone());
        accumulator
            .set_phase_boundary(ServerMetricsPhaseBoundary {
                phase: Phase::Profiling,
                start_ns: 0,
                end_ns: 1_000_000_000,
                start_records: BTreeMap::from([(start.endpoint_url.clone(), start)]),
                end_records: BTreeMap::from([(end.endpoint_url.clone(), end)]),
            })
            .expect("install phase boundary");
        let summary = accumulator.summarize_phase(Phase::Profiling, None);
        assert!(matches!(
            &summary.sidecar_metrics()["requests"].series[0].stats,
            SidecarStats::Counter {
                total: MetricValue::Finite(20.0),
                ..
            }
        ));
        assert!(matches!(
            &summary.sidecar_metrics()["latency_seconds"].series[0].stats,
            SidecarStats::Histogram {
                count: 15,
                sum: MetricValue::Finite(7.5),
                ..
            }
        ));
    }

    #[test]
    fn tainted_end_samples_use_the_last_valid_in_phase_values() {
        let parser = PrometheusTextParser::default();
        let mut previous = record(-1_000_000_000, 90.0, 1.0, 5.0);
        previous.benchmark_phase = Some(Phase::Warmup);
        let start = record(0, 100.0, 1.0, 10.0);
        let middle = record(500_000_000, 106.0, 1.0, 16.0);
        let mut end = record(1_000_000_000, 110.0, 1.0, 20.0);
        end.metrics = parser
            .parse_classic(
                "# TYPE requests_total counter\nrequests_total NaN\n\
                 # TYPE latency_seconds histogram\nlatency_seconds_bucket{le=\"+Inf\"} NaN\n\
                 latency_seconds_sum 10\nlatency_seconds_count 20\n",
            )
            .expect("tainted final scrape parses with affected series dropped");
        assert!(!end.metrics.contains_key("requests"));
        assert!(!end.metrics.contains_key("latency_seconds"));
        let mut accumulator = ServerMetricsAccumulator::new();
        accumulator.ingest_ok(previous);
        accumulator.ingest_ok(start.clone());
        accumulator.ingest_ok(middle);
        accumulator.ingest_ok(end.clone());
        accumulator
            .set_phase_boundary(ServerMetricsPhaseBoundary {
                phase: Phase::Profiling,
                start_ns: 0,
                end_ns: 1_000_000_000,
                start_records: BTreeMap::from([(start.endpoint_url.clone(), start)]),
                end_records: BTreeMap::from([(end.endpoint_url.clone(), end)]),
            })
            .expect("install phase boundary");
        let summary = accumulator.summarize_phase(Phase::Profiling, None);
        assert!(matches!(
            &summary.sidecar_metrics()["requests"].series[0].stats,
            SidecarStats::Counter {
                total: MetricValue::Finite(16.0),
                ..
            }
        ));
        assert!(matches!(
            &summary.sidecar_metrics()["latency_seconds"].series[0].stats,
            SidecarStats::Histogram {
                count: 11,
                sum: MetricValue::Finite(5.5),
                ..
            }
        ));
    }

    #[test]
    fn vllm_atlas_uses_counter_windows_and_latest_gauges() {
        let mut start = record(0, 100.0, 1.0, 10.0);
        let mut end = record(2_000_000_000, 110.0, 1.0, 20.0);
        for (name, value) in [
            ("vllm:prefix_cache_hits", 100.0),
            ("vllm:prefix_cache_queries", 200.0),
            ("vllm:prompt_tokens", 1_000.0),
            ("vllm:generation_tokens", 500.0),
        ] {
            insert_scalar(&mut start, name, PrometheusMetricType::Counter, value);
        }
        for (name, value) in [
            ("vllm:prefix_cache_hits", 180.0),
            ("vllm:prefix_cache_queries", 300.0),
            ("vllm:prompt_tokens", 1_500.0),
            ("vllm:generation_tokens", 750.0),
        ] {
            insert_scalar(&mut end, name, PrometheusMetricType::Counter, value);
        }
        insert_scalar(
            &mut end,
            "vllm:kv_cache_usage_perc",
            PrometheusMetricType::Gauge,
            0.8,
        );
        let mut accumulator = ServerMetricsAccumulator::new();
        accumulator.ingest_ok(start.clone());
        accumulator.ingest_ok(end.clone());
        accumulator
            .set_phase_boundary(ServerMetricsPhaseBoundary {
                phase: Phase::Profiling,
                start_ns: 0,
                end_ns: 2_000_000_000,
                start_records: BTreeMap::from([(start.endpoint_url.clone(), start)]),
                end_records: BTreeMap::from([(end.endpoint_url.clone(), end)]),
            })
            .expect("install phase boundary");

        let summary = accumulator.summarize_phase(Phase::Profiling, None);

        assert_eq!(derived_value(&summary, "prefix_cache_hit_rate"), 80.0);
        assert_eq!(derived_value(&summary, "unique_input_tokens_srv"), 20.0);
        assert_eq!(derived_value(&summary, "kv_cache_usage_pct"), 80.0);
        assert_eq!(derived_value(&summary, "input_token_throughput_srv"), 250.0);
        assert_eq!(
            derived_value(&summary, "output_token_throughput_srv"),
            125.0
        );

        // Every derived series must reference its scraped endpoint in the
        // per-endpoint collection metadata.
        for name in [
            "prefix_cache_hit_rate",
            "unique_input_tokens_srv",
            "kv_cache_usage_pct",
            "input_token_throughput_srv",
            "output_token_throughput_srv",
        ] {
            let series = &summary.sidecar_metrics()[name].series;
            assert_eq!(
                series.len(),
                1,
                "{name} should have one per-endpoint series"
            );
            assert_eq!(
                series[0].endpoint_url.as_deref(),
                Some("http://server/metrics"),
                "{name} series must carry its scraped endpoint_url"
            );
        }
    }

    #[test]
    fn atlas_counter_ratios_and_rates_use_the_same_predecessors_as_exported_series() {
        let mut previous = record(-1_000_000_000, 90.0, 1.0, 5.0);
        previous.benchmark_phase = Some(Phase::Warmup);
        let mut start = record(0, 100.0, 1.0, 10.0);
        let mut end = record(1_000_000_000, 110.0, 1.0, 20.0);
        for (name, before, at_start, at_end) in [
            ("vllm:prefix_cache_hits", 10.0, 20.0, 30.0),
            ("vllm:prefix_cache_queries", 20.0, 40.0, 60.0),
            ("vllm:prompt_tokens", 100.0, 120.0, 160.0),
        ] {
            insert_scalar(&mut previous, name, PrometheusMetricType::Counter, before);
            insert_scalar(&mut start, name, PrometheusMetricType::Counter, at_start);
            insert_scalar(&mut end, name, PrometheusMetricType::Counter, at_end);
        }
        let mut accumulator = ServerMetricsAccumulator::new();
        accumulator.ingest_ok(previous);
        accumulator.ingest_ok(start.clone());
        accumulator.ingest_ok(end.clone());
        accumulator
            .set_phase_boundary(ServerMetricsPhaseBoundary {
                phase: Phase::Profiling,
                start_ns: 0,
                end_ns: 1_000_000_000,
                start_records: BTreeMap::from([(start.endpoint_url.clone(), start)]),
                end_records: BTreeMap::from([(end.endpoint_url.clone(), end)]),
            })
            .expect("install phase boundary");
        let summary = accumulator.summarize_phase(Phase::Profiling, None);
        assert_eq!(derived_value(&summary, "prefix_cache_hit_rate"), 50.0);
        assert_eq!(derived_value(&summary, "unique_input_tokens_srv"), 20.0);
        assert_eq!(derived_value(&summary, "input_token_throughput_srv"), 30.0);
        assert!(matches!(
            summary.sidecar_metrics()["vllm:prompt_tokens"].series[0].stats,
            SidecarStats::Counter {
                total: MetricValue::Finite(60.0),
                rate: Some(MetricValue::Finite(30.0)),
                ..
            }
        ));
    }

    #[test]
    fn derived_metrics_are_attributed_per_endpoint() {
        // Two distinct scraped endpoints, each with its own vLLM counters:
        // every derived series must be tagged with the endpoint it came from.
        let mut start_a = record(0, 100.0, 1.0, 10.0);
        let mut end_a = record(2_000_000_000, 110.0, 1.0, 20.0);
        start_a.endpoint_url = "http://a/metrics".to_string();
        end_a.endpoint_url = "http://a/metrics".to_string();
        let mut start_b = record(0, 100.0, 1.0, 10.0);
        let mut end_b = record(2_000_000_000, 110.0, 1.0, 20.0);
        start_b.endpoint_url = "http://b/metrics".to_string();
        end_b.endpoint_url = "http://b/metrics".to_string();
        insert_scalar(
            &mut start_a,
            "vllm:prompt_tokens",
            PrometheusMetricType::Counter,
            1_000.0,
        );
        insert_scalar(
            &mut end_a,
            "vllm:prompt_tokens",
            PrometheusMetricType::Counter,
            1_500.0,
        );
        insert_scalar(
            &mut start_b,
            "vllm:prompt_tokens",
            PrometheusMetricType::Counter,
            2_000.0,
        );
        insert_scalar(
            &mut end_b,
            "vllm:prompt_tokens",
            PrometheusMetricType::Counter,
            3_000.0,
        );
        let mut accumulator = ServerMetricsAccumulator::new();
        for record in [&start_a, &end_a, &start_b, &end_b] {
            accumulator.ingest_ok(record.clone());
        }
        accumulator
            .set_phase_boundary(ServerMetricsPhaseBoundary {
                phase: Phase::Profiling,
                start_ns: 0,
                end_ns: 2_000_000_000,
                start_records: BTreeMap::from([
                    (start_a.endpoint_url.clone(), start_a),
                    (start_b.endpoint_url.clone(), start_b),
                ]),
                end_records: BTreeMap::from([
                    (end_a.endpoint_url.clone(), end_a),
                    (end_b.endpoint_url.clone(), end_b),
                ]),
            })
            .expect("install phase boundary");

        let summary = accumulator.summarize_phase(Phase::Profiling, None);
        let series = &summary.sidecar_metrics()["input_token_throughput_srv"].series;
        assert_eq!(series.len(), 2);
        let by_endpoint = series
            .iter()
            .map(|series| {
                let SidecarStats::Gauge(stats) = &series.stats else {
                    panic!("derived gauge")
                };
                let MetricValue::Finite(value) = stats.avg else {
                    panic!("finite")
                };
                (series.endpoint_url.clone().unwrap(), value)
            })
            .collect::<BTreeMap<_, _>>();
        // 500 tokens / 2s and 1000 tokens / 2s, each tagged to its own endpoint.
        assert_eq!(by_endpoint["http://a/metrics"], 250.0);
        assert_eq!(by_endpoint["http://b/metrics"], 500.0);
    }

    #[test]
    fn shared_accumulator_seam_queries_half_open_and_exports_by_phase() {
        let start = record(0, 100.0, 1.0, 10.0);
        let middle = record(1_000_000_000, 105.0, 2.0, 15.0);
        let end = record(2_000_000_000, 110.0, 3.0, 20.0);
        let mut accumulator = ServerMetricsAccumulator::new();
        accumulator.process_record(&start);
        accumulator.process_record(&middle);
        accumulator.process_record(&end);
        accumulator
            .set_phase_boundary(ServerMetricsPhaseBoundary {
                phase: Phase::Profiling,
                start_ns: 0,
                end_ns: 2_000_000_000,
                start_records: BTreeMap::from([(start.endpoint_url.clone(), start)]),
                end_records: BTreeMap::from([(end.endpoint_url.clone(), end)]),
            })
            .expect("install phase boundary");

        assert_eq!(
            accumulator.query_time_range(0, 2_000_000_000),
            vec![true, true, false]
        );
        let summary =
            Accumulator::export_results(&accumulator, &ExportContext::phase(Phase::Profiling));
        assert!(summary.sidecar_metrics().contains_key("requests"));
        let missing =
            Accumulator::export_results(&accumulator, &ExportContext::phase(Phase::Warmup));
        assert!(missing.sidecar_metrics().is_empty());
    }

    #[test]
    fn shared_accumulator_merge_rejects_duplicate_endpoint_ownership() {
        let start = record(0, 100.0, 1.0, 10.0);
        let end = record(1_000_000_000, 110.0, 1.0, 20.0);
        let endpoint = start.endpoint_url.clone();
        let boundary = ServerMetricsPhaseBoundary {
            phase: Phase::Profiling,
            start_ns: 0,
            end_ns: 1_000_000_000,
            start_records: BTreeMap::from([(start.endpoint_url.clone(), start)]),
            end_records: BTreeMap::from([(end.endpoint_url.clone(), end)]),
        };
        let mut left = ServerMetricsAccumulator::new();
        left.set_phase_boundary(boundary.clone())
            .expect("install phase boundary");
        let mut right = ServerMetricsAccumulator::new();
        right
            .set_phase_boundary(ServerMetricsPhaseBoundary {
                end_ns: 2_000_000_000,
                ..boundary
            })
            .expect("install phase boundary");

        assert_eq!(
            left.merge(&right),
            Err(ServerMetricsMergeError::DuplicateEndpointOwner {
                phase: Phase::Profiling,
                endpoint,
            })
        );
    }

    #[test]
    fn shared_accumulator_merge_rejects_duplicate_raw_endpoint_without_boundaries() {
        let first = record(0, 100.0, 1.0, 10.0);
        let endpoint = first.endpoint_url.clone();
        let mut left = ServerMetricsAccumulator::new();
        left.ingest_ok(first);
        let mut right = ServerMetricsAccumulator::new();
        right.ingest_ok(record(1_000_000_000, 110.0, 2.0, 20.0));

        assert_eq!(
            left.merge(&right),
            Err(ServerMetricsMergeError::DuplicateEndpointOwner {
                phase: Phase::Profiling,
                endpoint,
            })
        );
    }

    #[test]
    fn redundant_wire_merge_preserves_one_history_boundaries_and_all_errors() {
        let shared = "http://shared/metrics";
        let unique = "http://unique/metrics";
        let wire = |endpoint: &str, start_ns: i64, end_ns: i64| {
            let mut start = record(start_ns, 100.0, 1.0, 10.0);
            start.endpoint_url = endpoint.to_owned();
            let mut end = record(end_ns, 110.0, 1.0, 20.0);
            end.endpoint_url = endpoint.to_owned();
            let mut accumulator = ServerMetricsAccumulator::new();
            accumulator.ingest_ok(start.clone());
            accumulator.ingest_ok(end.clone());
            accumulator
                .set_phase_boundary(ServerMetricsPhaseBoundary {
                    phase: Phase::Profiling,
                    start_ns,
                    end_ns,
                    start_records: BTreeMap::from([(endpoint.to_owned(), start)]),
                    end_records: BTreeMap::from([(endpoint.to_owned(), end)]),
                })
                .expect("install phase boundary");
            accumulator.wire_state(true).unwrap()
        };
        let first = wire(shared, 10, 30);
        let mut second = wire(shared, 0, 100);
        let other = wire(unique, 20, 40);
        second.records.extend(other.records);
        let incoming_boundary = second.boundaries.get_mut(&Phase::Profiling).unwrap();
        let other_boundary = &other.boundaries[&Phase::Profiling];
        incoming_boundary
            .start_records
            .extend(other_boundary.start_records.clone());
        incoming_boundary
            .end_records
            .extend(other_boundary.end_records.clone());
        second.attach_errors(vec![ReportError {
            code: None,
            error_type: "server_metrics_collection".to_owned(),
            message: "secondary scraper failed once".to_owned(),
            cause: None,
            cause_chain: None,
            count: 1,
            projection_parts: Vec::new(),
        }]);
        // Identical wire inputs are rejected by a strict merge.
        let mut strict = ServerMetricsAccumulator::new();
        strict.merge_wire_state(&first).unwrap();
        assert!(matches!(
            strict.merge_wire_state(&second),
            Err(ServerMetricsMergeError::DuplicateEndpointOwner { .. })
        ));
        let mut merged = ServerMetricsAccumulator::new();
        let mut owners = BTreeMap::new();
        merged
            .merge_redundant_wire_state(0, &mut owners, &first)
            .unwrap();
        merged
            .merge_redundant_wire_state(1, &mut owners, &second)
            .unwrap();
        let summary = merged.summarize_phase(Phase::Profiling, None);
        assert!(matches!(
            summary.sidecar_metrics()["requests"].series[0].stats,
            SidecarStats::Counter {
                total: MetricValue::Finite(10.0),
                ..
            }
        ));
        assert_eq!(
            merged
                .records()
                .unwrap()
                .collect::<Result<Vec<_>, _>>()
                .unwrap()
                .len(),
            4
        );
        assert_eq!(
            merged
                .records()
                .unwrap()
                .filter_map(|record| {
                    let record = record.unwrap();
                    (record.endpoint_url == shared).then_some(record.timestamp_ns)
                })
                .collect::<Vec<_>>(),
            vec![10, 30]
        );
        let boundary = &merged.boundaries[&Phase::Profiling];
        // Disjoint retained endpoints still span the union of group windows.
        assert_eq!((boundary.start_ns, boundary.end_ns), (0, 100));
        assert_eq!(boundary.start_records[shared].timestamp_ns, 10);
        assert_eq!(boundary.end_records[shared].timestamp_ns, 30);
        assert!(boundary.start_records.contains_key(unique));
        assert!(boundary.end_records.contains_key(unique));
        assert_eq!(
            merged.error_summary()[0].message,
            "secondary scraper failed once"
        );
        // A fully redundant partition must not stretch the selected boundary.
        let before = merged.boundaries.clone();
        merged
            .merge_redundant_wire_state(2, &mut owners, &wire(shared, -100, 200))
            .unwrap();
        assert_eq!(merged.boundaries, before);
    }

    #[test]
    fn redundant_merge_preserves_cadence_only_and_error_only_phase_windows() {
        for has_cadence in [false, true] {
            let mut source = ServerMetricsAccumulator::new();
            if has_cadence {
                source.ingest_ok(record(500_000_000, 100.0, 7.0, 10.0));
            }
            source
                .set_phase_boundary(ServerMetricsPhaseBoundary {
                    phase: Phase::Profiling,
                    start_ns: 0,
                    end_ns: 1_000_000_000,
                    start_records: BTreeMap::new(),
                    end_records: BTreeMap::new(),
                })
                .expect("install phase boundary");
            let mut wire = source.wire_state(true).unwrap();
            wire.attach_errors(vec![ReportError {
                code: None,
                error_type: "server_metrics_collection".to_owned(),
                message: "boundary scrape failed".to_owned(),
                cause: None,
                cause_chain: None,
                count: 2,
                projection_parts: Vec::new(),
            }]);
            let mut merged = ServerMetricsAccumulator::new();
            let mut owners = BTreeMap::new();
            merged
                .merge_redundant_wire_state(0, &mut owners, &wire)
                .unwrap();
            assert_eq!(merged.error_summary()[0].count, 2);
            let summary = merged.summarize_phase(Phase::Profiling, None);
            let boundary = summary
                .boundary()
                .expect("measured window survives failed boundary scrapes");
            assert_eq!((boundary.start_ns, boundary.end_ns), (0, 1_000_000_000));
            if has_cadence {
                assert!(
                    !summary.sidecar_metrics().is_empty(),
                    "successful cadence scrape remains reportable"
                );
            }
        }
    }

    #[test]
    fn redundant_merge_recovers_profiling_from_a_different_warmup_owner() {
        let mut first = ServerMetricsAccumulator::new();
        let mut warmup = record(0, 100.0, 1.0, 10.0);
        warmup.benchmark_phase = Some(Phase::Warmup);
        let endpoint = warmup.endpoint_url.clone();
        first.ingest_ok(warmup);
        let mut first_wire = first.wire_state(true).unwrap();
        first_wire.attach_errors(vec![ReportError {
            code: None,
            error_type: "server_metrics_collection".to_owned(),
            message: "primary profiling scrape failed".to_owned(),
            cause: None,
            cause_chain: None,
            count: 1,
            projection_parts: Vec::new(),
        }]);
        let mut second = ServerMetricsAccumulator::new();
        let start = record(10, 110.0, 1.0, 10.0);
        let end = record(30, 120.0, 1.0, 20.0);
        second.ingest_ok(start.clone());
        second.ingest_ok(end.clone());
        second
            .set_phase_boundary(ServerMetricsPhaseBoundary {
                phase: Phase::Profiling,
                start_ns: 10,
                end_ns: 30,
                start_records: BTreeMap::from([(endpoint.clone(), start)]),
                end_records: BTreeMap::from([(endpoint, end)]),
            })
            .expect("install phase boundary");
        let mut merged = ServerMetricsAccumulator::new();
        let mut owners = BTreeMap::new();
        merged
            .merge_redundant_wire_state(0, &mut owners, &first_wire)
            .unwrap();
        merged
            .merge_redundant_wire_state(1, &mut owners, &second.wire_state(true).unwrap())
            .unwrap();
        // A warmup observation must not reserve this endpoint's profiling
        // history. The profiling records and boundary come from one group.
        assert_eq!(
            merged
                .records()
                .unwrap()
                .collect::<Result<Vec<_>, _>>()
                .unwrap()
                .len(),
            3
        );
        let profiling = merged.summarize_phase(Phase::Profiling, None);
        let boundary = profiling
            .boundary()
            .expect("later group's profiling window survives");
        assert_eq!((boundary.start_ns, boundary.end_ns), (10, 30));
        assert_eq!(profiling.endpoints_successful().len(), 1);
        assert!(!profiling.sidecar_metrics().is_empty());
        assert_eq!(
            merged.error_summary()[0].message,
            "primary profiling scrape failed"
        );
    }

    #[test]
    fn redundant_merge_labels_missing_phase_windows_in_the_report() {
        for primary_phase in [None, Some(Phase::Profiling)] {
            let mut first = ServerMetricsAccumulator::new();
            let mut primary = record(0, 100.0, 1.0, 10.0);
            primary.benchmark_phase = primary_phase;
            let endpoint = primary.endpoint_url.clone();
            first.ingest_ok(primary);
            let mut second = ServerMetricsAccumulator::new();
            let start = record(10, 110.0, 1.0, 10.0);
            let end = record(30, 120.0, 1.0, 20.0);
            second.ingest_ok(start.clone());
            second.ingest_ok(end.clone());
            second
                .set_phase_boundary(ServerMetricsPhaseBoundary {
                    phase: Phase::Profiling,
                    start_ns: 10,
                    end_ns: 30,
                    start_records: BTreeMap::from([(endpoint.clone(), start)]),
                    end_records: BTreeMap::from([(endpoint, end)]),
                })
                .expect("install phase boundary");
            let mut merged = ServerMetricsAccumulator::new();
            let mut owners = BTreeMap::new();
            let mut observed = BTreeSet::new();
            observed.extend(
                merged
                    .merge_redundant_wire_state(0, &mut owners, &first.wire_state(true).unwrap())
                    .unwrap(),
            );
            let second_wire = second.wire_state(true).unwrap();
            observed.extend(
                merged
                    .merge_redundant_wire_state(1, &mut owners, &second_wire)
                    .unwrap(),
            );
            observed.extend(
                merged
                    .merge_redundant_wire_state(1, &mut owners, &second_wire)
                    .unwrap(),
            );
            merged.record_incomplete_phases(observed);
            assert_eq!(
                merged
                    .records()
                    .unwrap()
                    .collect::<Result<Vec<_>, _>>()
                    .unwrap()
                    .len(),
                1,
                "overlapping or unphased histories are not spliced"
            );
            assert!(
                merged
                    .summarize_phase(Phase::Profiling, None)
                    .boundary()
                    .is_none()
            );
            let errors = merged.error_summary();
            assert_eq!(errors.len(), 1);
            assert_eq!(errors[0].error_type, "server_metrics_incomplete_phase");
            assert!(errors[0].message.contains("Profiling"));
            assert_eq!(
                errors[0].count, 1,
                "one degraded phase, not one error per redundant group"
            );
        }
    }

    #[test]
    fn controller_merge_combines_disjoint_endpoint_boundaries() {
        let mut start_a = record(10, 100.0, 1.0, 10.0);
        start_a.endpoint_url = "http://a/metrics".to_string();
        let mut end_a = record(30, 110.0, 1.0, 20.0);
        end_a.endpoint_url = start_a.endpoint_url.clone();
        let mut start_b = record(20, 200.0, 2.0, 30.0);
        start_b.endpoint_url = "http://b/metrics".to_string();
        let mut end_b = record(40, 220.0, 2.0, 50.0);
        end_b.endpoint_url = start_b.endpoint_url.clone();

        let mut first = ServerMetricsAccumulator::new();
        first.ingest_ok(start_a.clone());
        first.ingest_ok(end_a.clone());
        first
            .set_phase_boundary(ServerMetricsPhaseBoundary {
                phase: Phase::Profiling,
                start_ns: 10,
                end_ns: 30,
                start_records: BTreeMap::from([(start_a.endpoint_url.clone(), start_a)]),
                end_records: BTreeMap::from([(end_a.endpoint_url.clone(), end_a)]),
            })
            .expect("install phase boundary");
        let mut second = ServerMetricsAccumulator::new();
        second.ingest_ok(start_b.clone());
        second.ingest_ok(end_b.clone());
        second
            .set_phase_boundary(ServerMetricsPhaseBoundary {
                phase: Phase::Profiling,
                start_ns: 20,
                end_ns: 40,
                start_records: BTreeMap::from([(start_b.endpoint_url.clone(), start_b)]),
                end_records: BTreeMap::from([(end_b.endpoint_url.clone(), end_b)]),
            })
            .expect("install phase boundary");

        first.merge(&second).unwrap();

        assert_eq!(
            first
                .records()
                .unwrap()
                .map(|record| record.unwrap().endpoint_url)
                .collect::<Vec<_>>(),
            vec![
                "http://a/metrics",
                "http://b/metrics",
                "http://a/metrics",
                "http://b/metrics"
            ]
        );
        let summary = first.summarize_phase(Phase::Profiling, None);
        assert_eq!(
            summary.endpoints_successful(),
            &[
                "http://a/metrics".to_string(),
                "http://b/metrics".to_string()
            ]
        );
        let boundary = summary.boundary().unwrap();
        assert_eq!((boundary.start_ns, boundary.end_ns), (10, 40));
    }

    #[test]
    fn controller_wire_merge_is_independent_of_partition_arrival_order() {
        let wire = |endpoint: &str, start_ns: i64, end_ns: i64| {
            let mut start = record(start_ns, 100.0, 1.0, 10.0);
            start.endpoint_url = endpoint.to_string();
            let mut end = record(end_ns, 110.0, 1.0, 20.0);
            end.endpoint_url = endpoint.to_string();
            let mut accumulator = ServerMetricsAccumulator::new();
            accumulator.ingest_ok(start.clone());
            accumulator.ingest_ok(end.clone());
            accumulator
                .set_phase_boundary(ServerMetricsPhaseBoundary {
                    phase: Phase::Profiling,
                    start_ns,
                    end_ns,
                    start_records: BTreeMap::from([(start.endpoint_url.clone(), start)]),
                    end_records: BTreeMap::from([(end.endpoint_url.clone(), end)]),
                })
                .expect("install phase boundary");
            accumulator.wire_state(true).unwrap()
        };
        let first = wire("http://a/metrics", 10, 30);
        let second = wire("http://b/metrics", 20, 40);

        let mut forward = ServerMetricsAccumulator::new();
        forward.merge_wire_state(&first).unwrap();
        forward.merge_wire_state(&second).unwrap();
        let mut reverse = ServerMetricsAccumulator::new();
        reverse.merge_wire_state(&second).unwrap();
        reverse.merge_wire_state(&first).unwrap();

        assert_eq!(forward, reverse);
        assert_eq!(
            forward
                .records()
                .unwrap()
                .map(|record| {
                    let record = record.unwrap();
                    (record.timestamp_ns, record.endpoint_url)
                })
                .collect::<Vec<_>>(),
            vec![
                (10, "http://a/metrics".to_owned()),
                (20, "http://b/metrics".to_owned()),
                (30, "http://a/metrics".to_owned()),
                (40, "http://b/metrics".to_owned())
            ]
        );
    }

    #[cfg(feature = "server-metrics-storage")]
    #[test]
    fn multiple_atlas_lookups_reopen_storage_history() {
        let directory = tempfile::tempdir().unwrap();
        let mut accumulator =
            ServerMetricsAccumulator::with_storage(20_000, directory.path(), 1_048_576, 4096);
        let mut first = record(10, 1.0, 2.0, 1.0);
        first.metrics.insert(
            "other_gauge".to_owned(),
            MetricFamily {
                metric_type: PrometheusMetricType::Gauge,
                description: "Other".to_owned(),
                samples: vec![MetricSample::Scalar {
                    labels: BTreeMap::new(),
                    value: 7.0,
                }],
            },
        );
        accumulator.ingest_ok(first);
        let boundary = ServerMetricsPhaseBoundary {
            phase: Phase::Profiling,
            start_ns: 0,
            end_ns: 100,
            start_records: BTreeMap::new(),
            end_records: BTreeMap::new(),
        };
        let view = PhaseMetricView {
            phase: Phase::Profiling,
            records: &accumulator,
            boundary: &boundary,
            endpoint: "http://server/metrics",
            counter_windows: &BTreeMap::new(),
        };
        assert_eq!(view.gauge_latest_max("queue").unwrap(), Some(2.0));
        assert_eq!(view.gauge_latest_max("other_gauge").unwrap(), Some(7.0));
    }

    #[test]
    fn default_series_budget_matches_the_oracle_default() {
        assert_eq!(ServerMetricsAccumulator::new().max_series(), 20_000);
        assert_eq!(ServerMetricsAccumulator::with_max_series(7).max_series(), 7);
    }

    #[test]
    fn series_budget_rejects_a_new_series_without_retaining_the_scrape() {
        // One `record` carries three distinct series: requests, queue, and
        // latency_seconds, each with empty labels.
        let mut accumulator = ServerMetricsAccumulator::with_max_series(3);
        accumulator
            .ingest_record(record(0, 100.0, 2.0, 10.0))
            .expect("three series fit the budget");

        let mut over = record(1_000_000_000, 110.0, 3.0, 20.0);
        insert_scalar(&mut over, "extra_series", PrometheusMetricType::Gauge, 1.0);
        assert_eq!(
            accumulator.ingest_record(over),
            Err(ServerMetricsHistoryError::SeriesLimitExceeded { max_series: 3 })
        );
        assert_eq!(
            accumulator
                .records()
                .unwrap()
                .collect::<Result<Vec<_>, _>>()
                .unwrap()
                .len(),
            1,
            "a rejected scrape must not be retained"
        );
    }

    #[test]
    fn series_budget_charges_each_distinct_series_once() {
        // Repeated scrapes of the same three series never grow the budget.
        let mut accumulator = ServerMetricsAccumulator::with_max_series(3);
        for timestamp_ns in [0, 1_000_000_000, 2_000_000_000] {
            accumulator
                .ingest_record(record(timestamp_ns, 100.0, 2.0, 10.0))
                .expect("the same three series stay within budget");
        }
        assert_eq!(
            accumulator
                .records()
                .unwrap()
                .collect::<Result<Vec<_>, _>>()
                .unwrap()
                .len(),
            3
        );
    }

    #[test]
    fn merge_aggregates_worker_bounded_partitions() {
        // Each worker enforces its own budget; the controller aggregates the
        // already-bounded partitions rather than re-bounding them.
        let mut left = ServerMetricsAccumulator::with_max_series(3);
        left.ingest_ok(record(0, 100.0, 2.0, 10.0));

        let mut right = ServerMetricsAccumulator::with_max_series(3);
        let mut extra = record(1_000_000_000, 110.0, 3.0, 20.0);
        extra.endpoint_url = "http://other/metrics".to_string();
        right.ingest_ok(extra);

        left.merge(&right).expect("worker-bounded partitions merge");
        assert_eq!(
            left.records()
                .unwrap()
                .collect::<Result<Vec<_>, _>>()
                .unwrap()
                .len(),
            2
        );
    }
}
