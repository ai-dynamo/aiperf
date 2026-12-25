// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded server-metrics history storage.
//!
//! Ordinary embedders retain a memory history, which is the default and needs
//! no feature. The SQLite-backed history ([`sqlite`]) compiles only with the
//! default-off `server-metrics-storage` feature, so the external AISim closure
//! never links `rusqlite`. With the feature, native capture activates its
//! private SQLite database on the artifact filesystem before the first scrape;
//! an embedded accumulator can still open lazily on its first insertion. SQLite
//! owns the ordered index and bounded page cache, so long runs do not retain
//! every scrape in a Rust `Vec`.
//!
//! Without the feature, a history that was asked for storage stays pending and
//! every operation that would open or read it fails closed with
//! [`ServerMetricsHistoryError::StorageUnavailable`]; the library never
//! silently substitutes an unbounded memory history for an explicit
//! storage-backed one. The engine's capture activation and its distributed
//! controller merge are the owners that keep an in-memory history instead of
//! stopping collection, and each labels that degradation in the run's
//! collection-error summary.

use std::collections::BTreeMap;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;

#[cfg(feature = "server-metrics-storage")]
mod sqlite;

#[cfg(feature = "server-metrics-storage")]
pub(crate) use sqlite::ObservationHistoryIter;
#[cfg(feature = "server-metrics-storage")]
use sqlite::{SqliteHistory, StorageRecordHistoryIter};

use crate::server_metrics::accumulator::{
    SeriesKey, ServerMetricsEndpointInfo, ServerMetricsHistoryError, ServerMetricsPhaseBoundary,
};
use aiperf_core::model::metrics::Phase;
use aiperf_core::model::metrics::server_metrics::ServerMetricsRecord;

pub(crate) type SharedHistoryFuture =
    Pin<Box<dyn Future<Output = Result<(), ServerMetricsHistoryError>> + Send + 'static>>;

type LatestGaugeObservations = Vec<(BTreeMap<String, String>, i64, f64)>;

/// A bounded iterator over retained records in deterministic order.
pub(crate) enum RecordHistoryIter<'a> {
    Memory(std::slice::Iter<'a, ServerMetricsRecord>),
    Empty,
    #[cfg(feature = "server-metrics-storage")]
    Storage(StorageRecordHistoryIter<'a>),
}

impl Iterator for RecordHistoryIter<'_> {
    type Item = Result<ServerMetricsRecord, ServerMetricsHistoryError>;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Memory(records) => records.next().cloned().map(Ok),
            Self::Empty => None,
            #[cfg(feature = "server-metrics-storage")]
            Self::Storage(rows) => rows.next(),
        }
    }
}

/// Indexed ordering for one series' retained observations.
#[derive(Clone, Copy)]
pub(crate) enum ObservationOrder {
    Timestamp,
    TimestampDesc,
    Value,
}

/// The SQLite observation iterator's stand-in when storage is compiled out.
///
/// It is uninhabited: without `server-metrics-storage` no history can be
/// `Storage`, so [`RecordHistory::observations`] only ever returns `None` and
/// callers take their memory path.
#[cfg(not(feature = "server-metrics-storage"))]
pub(crate) struct ObservationHistoryIter<'a> {
    never: std::convert::Infallible,
    _history: std::marker::PhantomData<&'a ()>,
}

#[cfg(not(feature = "server-metrics-storage"))]
impl Iterator for ObservationHistoryIter<'_> {
    type Item =
        Result<crate::server_metrics::accumulator::SeriesObservation, ServerMetricsHistoryError>;

    fn next(&mut self) -> Option<Self::Item> {
        match self.never {}
    }
}

/// Backing history selected by the owning runtime.
pub(crate) enum RecordHistory {
    Memory(Vec<ServerMetricsRecord>),
    /// Storage was requested but has not opened. Without
    /// `server-metrics-storage` it never opens: every operation that needs it
    /// returns [`ServerMetricsHistoryError::StorageUnavailable`].
    PendingStorage {
        // Only the SQLite open reads the location and flush target; a build
        // without it keeps them so the refused request stays fully described.
        #[cfg_attr(not(feature = "server-metrics-storage"), allow(dead_code))]
        directory: PathBuf,
        max_bytes: u64,
        #[cfg_attr(not(feature = "server-metrics-storage"), allow(dead_code))]
        flush_bytes: u64,
        pending_boundaries: Vec<ServerMetricsPhaseBoundary>,
    },
    #[cfg(feature = "server-metrics-storage")]
    Storage(SqliteHistory),
}

impl std::fmt::Debug for RecordHistory {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Memory(records) => formatter
                .debug_tuple("RecordHistory::Memory")
                .field(&records.len())
                .finish(),
            Self::PendingStorage { max_bytes, .. } => formatter
                .debug_struct("RecordHistory::PendingStorage")
                .field("max_bytes", max_bytes)
                .finish_non_exhaustive(),
            #[cfg(feature = "server-metrics-storage")]
            Self::Storage(store) => formatter
                .debug_struct("RecordHistory::Storage")
                .field("max_bytes", &store.max_bytes())
                .finish_non_exhaustive(),
        }
    }
}

impl Default for RecordHistory {
    fn default() -> Self {
        Self::Memory(Vec::new())
    }
}

impl RecordHistory {
    pub(crate) fn storage(directory: &Path, max_bytes: u64, flush_bytes: u64) -> Self {
        Self::PendingStorage {
            directory: directory.to_path_buf(),
            max_bytes,
            flush_bytes,
            pending_boundaries: Vec::new(),
        }
    }

    /// Open pending storage and hand back the boundaries queued before it.
    ///
    /// A failed open leaves the history pending, so boundaries stay queued and
    /// the next attempt reports the same failure instead of retaining nothing.
    #[cfg(feature = "server-metrics-storage")]
    fn open_pending(
        &mut self,
    ) -> Result<Vec<ServerMetricsPhaseBoundary>, ServerMetricsHistoryError> {
        let Self::PendingStorage {
            directory,
            max_bytes,
            flush_bytes,
            pending_boundaries,
        } = self
        else {
            return Ok(Vec::new());
        };
        let store = SqliteHistory::open(directory, *max_bytes, *flush_bytes)?;
        let pending_boundaries = std::mem::take(pending_boundaries);
        *self = Self::Storage(store);
        Ok(pending_boundaries)
    }

    /// Storage is compiled out: a pending history can never open.
    #[cfg(not(feature = "server-metrics-storage"))]
    fn open_pending(
        &mut self,
    ) -> Result<Vec<ServerMetricsPhaseBoundary>, ServerMetricsHistoryError> {
        match self.storage_unavailable() {
            Some(error) => Err(error),
            None => Ok(Vec::new()),
        }
    }

    /// The typed refusal for a storage request this build cannot honor, or
    /// `None` when the history is memory-backed or storage is compiled in.
    pub(crate) fn storage_unavailable(&self) -> Option<ServerMetricsHistoryError> {
        #[cfg(not(feature = "server-metrics-storage"))]
        if let Self::PendingStorage { max_bytes, .. } = self {
            return Some(ServerMetricsHistoryError::StorageUnavailable {
                max_bytes: *max_bytes,
            });
        }
        None
    }

    pub(crate) fn insert(
        &mut self,
        record: ServerMetricsRecord,
    ) -> Result<(), ServerMetricsHistoryError> {
        match self {
            Self::Memory(records) => {
                // Equal timestamp/endpoint keys retain insertion order.
                let index = records.partition_point(|existing| {
                    existing
                        .timestamp_ns
                        .cmp(&record.timestamp_ns)
                        .then_with(|| existing.endpoint_url.cmp(&record.endpoint_url))
                        .is_le()
                });
                records.insert(index, record);
                Ok(())
            }
            Self::PendingStorage { .. } => {
                let pending_boundaries = self.open_pending()?;
                self.insert(record)?;
                for boundary in pending_boundaries {
                    self.set_phase_boundary(&boundary)?;
                }
                Ok(())
            }
            #[cfg(feature = "server-metrics-storage")]
            Self::Storage(store) => store.insert(record),
        }
    }

    /// Whether the SQLite history is open and owns a shared writer.
    pub(crate) fn is_open_storage(&self) -> bool {
        #[cfg(feature = "server-metrics-storage")]
        if let Self::Storage(_) = self {
            return true;
        }
        false
    }

    /// The shared asynchronous insertion, or `None` when no SQLite history
    /// is active to own a shared writer.
    pub(crate) fn insert_shared(&self, record: ServerMetricsRecord) -> Option<SharedHistoryFuture> {
        match self {
            Self::Memory(_) | Self::PendingStorage { .. } => {
                drop(record);
                None
            }
            #[cfg(feature = "server-metrics-storage")]
            Self::Storage(store) => Some(store.insert_async(record)),
        }
    }

    pub(crate) fn records(&self) -> Result<RecordHistoryIter<'_>, ServerMetricsHistoryError> {
        // A storage request this build cannot honor is not an empty history:
        // report the refusal instead of an empty success.
        if let Some(error) = self.storage_unavailable() {
            return Err(error);
        }
        match self {
            Self::Memory(records) => Ok(RecordHistoryIter::Memory(records.iter())),
            Self::PendingStorage { .. } => Ok(RecordHistoryIter::Empty),
            #[cfg(feature = "server-metrics-storage")]
            Self::Storage(store) => store.records(),
        }
    }

    pub(crate) fn ensure_open(&mut self) -> Result<(), ServerMetricsHistoryError> {
        if !self.is_pending() {
            return Ok(());
        }
        for boundary in self.open_pending()? {
            self.set_phase_boundary(&boundary)?;
        }
        Ok(())
    }

    pub(crate) fn is_pending(&self) -> bool {
        matches!(self, Self::PendingStorage { .. })
    }

    pub(crate) fn is_storage(&self) -> bool {
        match self {
            Self::Memory(_) => false,
            Self::PendingStorage { .. } => true,
            #[cfg(feature = "server-metrics-storage")]
            Self::Storage(_) => true,
        }
    }

    pub(crate) fn max_bytes(&self) -> Option<u64> {
        match self {
            Self::Memory(_) => None,
            Self::PendingStorage { max_bytes, .. } => Some(*max_bytes),
            #[cfg(feature = "server-metrics-storage")]
            Self::Storage(store) => Some(store.max_bytes()),
        }
    }

    pub(crate) fn set_phase_boundary(
        &mut self,
        boundary: &ServerMetricsPhaseBoundary,
    ) -> Result<(), ServerMetricsHistoryError> {
        match self {
            Self::Memory(_) => Ok(()),
            // Queue boundaries without reopening a failed first open. The first
            // retained raw row opens storage, then these replay after that row.
            Self::PendingStorage {
                pending_boundaries, ..
            } => {
                pending_boundaries.push(boundary.clone());
                Ok(())
            }
            #[cfg(feature = "server-metrics-storage")]
            Self::Storage(store) => store.set_phase_boundary(boundary),
        }
    }

    pub(crate) fn set_phase_boundary_shared(
        &self,
        boundary: &ServerMetricsPhaseBoundary,
    ) -> SharedHistoryFuture {
        match self {
            #[cfg(feature = "server-metrics-storage")]
            Self::Storage(store) => store.set_phase_boundary_shared(boundary),
            Self::Memory(_) => Box::pin(async { Ok(()) }),
            Self::PendingStorage { max_bytes, .. } => {
                let _ = boundary;
                let error = self.storage_unavailable().unwrap_or_else(|| {
                    storage_io(
                        *max_bytes,
                        "cannot install a shared boundary before SQLite opens".to_owned(),
                    )
                });
                Box::pin(async { Err(error) })
            }
        }
    }

    pub(crate) fn observations<'a>(
        &'a self,
        phase: Option<Phase>,
        series: &SeriesKey,
        start_ns: i64,
        end_ns: i64,
        order: ObservationOrder,
    ) -> Result<Option<ObservationHistoryIter<'a>>, ServerMetricsHistoryError> {
        // Without the feature a pending history can never serve observations;
        // `None` would read as "this history has no indexed observations".
        if let Some(error) = self.storage_unavailable() {
            return Err(error);
        }
        #[cfg(feature = "server-metrics-storage")]
        if let Self::Storage(store) = self {
            return store
                .observations(phase, series, start_ns, end_ns, order)
                .map(Some);
        }
        let _ = (phase, series, start_ns, end_ns, order);
        Ok(None)
    }

    pub(crate) fn latest_gauge_observations(
        &self,
        phase: Phase,
        endpoint: &str,
        metric_name: &str,
        start_ns: i64,
        end_ns: i64,
    ) -> Result<Option<LatestGaugeObservations>, ServerMetricsHistoryError> {
        if let Some(error) = self.storage_unavailable() {
            return Err(error);
        }
        #[cfg(feature = "server-metrics-storage")]
        if let Self::Storage(store) = self {
            return store
                .latest_gauge_observations(phase, endpoint, metric_name, start_ns, end_ns)
                .map(Some);
        }
        let _ = (phase, endpoint, metric_name, start_ns, end_ns);
        Ok(None)
    }

    pub(crate) fn endpoint_info_within(
        &self,
        window: Option<(i64, i64)>,
    ) -> Result<BTreeMap<String, ServerMetricsEndpointInfo>, ServerMetricsHistoryError> {
        if let Some(error) = self.storage_unavailable() {
            return Err(error);
        }
        #[cfg(feature = "server-metrics-storage")]
        if let Self::Storage(store) = self {
            return store.endpoint_info_within(window);
        }
        let _ = window;
        Ok(BTreeMap::new())
    }

    #[cfg(any(test, feature = "test-util"))]
    #[expect(
        clippy::panic,
        reason = "test-util fixture: calling it without SQLite history is a test bug"
    )]
    pub(crate) fn corrupt_payload_for_test(&self) {
        #[cfg(feature = "server-metrics-storage")]
        if let Self::Storage(store) = self {
            store.corrupt_payload_for_test();
            return;
        }
        panic!("test requires active SQLite history")
    }
}

fn storage_io(max_bytes: u64, detail: String) -> ServerMetricsHistoryError {
    ServerMetricsHistoryError::StorageIo { max_bytes, detail }
}

#[cfg(all(test, not(feature = "server-metrics-storage")))]
mod tests {
    use super::*;

    fn record(timestamp_ns: i64) -> ServerMetricsRecord {
        ServerMetricsRecord {
            endpoint_url: "http://a".to_owned(),
            timestamp_ns,
            endpoint_latency_ns: None,
            request_sent_ns: None,
            first_byte_ns: None,
            is_duplicate: false,
            benchmark_phase: None,
            phase_index: None,
            profiling_index: None,
            phase_name: None,
            phase_kind: None,
            metrics: BTreeMap::new(),
        }
    }

    #[test]
    fn memory_history_is_the_default_without_storage() {
        let mut history = RecordHistory::default();
        history.insert(record(20)).unwrap();
        history.insert(record(10)).unwrap();
        assert!(!history.is_storage());
        assert!(history.storage_unavailable().is_none());
        let timestamps = history
            .records()
            .unwrap()
            .map(|record| record.unwrap().timestamp_ns)
            .collect::<Vec<_>>();
        assert_eq!(timestamps, vec![10, 20]);
    }

    #[test]
    fn requested_storage_fails_closed_without_the_feature() {
        let directory = std::env::temp_dir();
        let mut history = RecordHistory::storage(&directory, 4096, 1024);
        let unavailable = ServerMetricsHistoryError::StorageUnavailable { max_bytes: 4096 };
        assert_eq!(history.ensure_open(), Err(unavailable.clone()));
        assert_eq!(history.insert(record(1)), Err(unavailable.clone()));
        // A failed open neither degrades to memory nor retains the record.
        assert!(history.is_pending());
        assert!(!history.is_open_storage());
        // Every storage read reports the refusal instead of an empty success.
        assert!(matches!(history.records(), Err(error) if error == unavailable));
        assert!(matches!(
            history.observations(
                Some(Phase::Profiling),
                &SeriesKey {
                    name: "queue".to_owned(),
                    endpoint_url: "http://a".to_owned(),
                    labels: BTreeMap::new(),
                },
                0,
                1,
                ObservationOrder::Timestamp,
            ),
            Err(error) if error == unavailable
        ));
        assert!(matches!(
            history.latest_gauge_observations(Phase::Profiling, "http://a", "queue", 0, 1),
            Err(error) if error == unavailable
        ));
        assert!(matches!(
            history.endpoint_info_within(None),
            Err(error) if error == unavailable
        ));
    }

    #[tokio::test]
    async fn shared_boundary_on_requested_storage_fails_closed_without_the_feature() {
        let history = RecordHistory::storage(&std::env::temp_dir(), 4096, 1024);
        let boundary = ServerMetricsPhaseBoundary {
            phase: Phase::Profiling,
            start_ns: 0,
            end_ns: 0,
            start_records: BTreeMap::new(),
            end_records: BTreeMap::new(),
        };
        assert_eq!(
            history.set_phase_boundary_shared(&boundary).await,
            Err(ServerMetricsHistoryError::StorageUnavailable { max_bytes: 4096 })
        );
    }
}
