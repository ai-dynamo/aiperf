// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The SQLite-backed server-metrics history, compiled only with the
//! default-off `server-metrics-storage` feature.
//!
//! The database lives in a private, auto-deleted child of the artifact
//! filesystem. SQLite owns the ordered index and bounded page cache, so long
//! runs do not retain every scrape in a Rust `Vec`.

use std::collections::{BTreeMap, VecDeque};
use std::path::Path;

use rusqlite::{Connection, ErrorCode, OpenFlags, OptionalExtension, params};
use tempfile::TempDir;

use super::{
    LatestGaugeObservations, ObservationOrder, RecordHistoryIter, SharedHistoryFuture, storage_io,
};
use crate::server_metrics::accumulator::{
    SeriesKey, SeriesObservation, SeriesValue, ServerMetricsEndpointInfo,
    ServerMetricsHistoryError, ServerMetricsPhaseBoundary,
};
use aiperf_core::model::metrics::Phase;
use aiperf_core::model::metrics::server_metrics::{
    MetricSample, PrometheusMetricType, ServerMetricsRecord,
};

const STORAGE_PAGE_BYTES: u64 = 4096;
/// Bound one refill by both row count and resident payload bytes. A single
/// serialized record may exceed the target, but a 256-row page may not multiply
/// that allocation without limit.
const STORAGE_READ_PAGE_BYTES: usize = 8 * 1024 * 1024;

struct StoredRecordRow {
    timestamp_ns: i64,
    endpoint_url: String,
    sequence: i64,
    payload: Vec<u8>,
}

/// A bounded keyset-paginated cursor. Each statement and row cursor is consumed
/// inside `refill`, so no returned iterator borrows a function-local statement.
pub(crate) struct StorageRecordHistoryIter<'a> {
    connection: &'a Connection,
    cursor: Option<(i64, String, i64)>,
    pending: VecDeque<Vec<u8>>,
    done: bool,
    max_bytes: u64,
}

impl StorageRecordHistoryIter<'_> {
    fn refill(&mut self) -> Result<(), ServerMetricsHistoryError> {
        let started = i64::from(self.cursor.is_some());
        let (timestamp_ns, endpoint_url, sequence) = self
            .cursor
            .as_ref()
            .map(|(timestamp, endpoint, sequence)| (*timestamp, endpoint.clone(), *sequence))
            .unwrap_or_default();
        let mut statement = self
            .connection
            .prepare_cached(
                "SELECT timestamp_ns, endpoint_url, sequence, payload FROM records
                 WHERE (?1 = 0 OR (timestamp_ns, endpoint_url, sequence) > (?2, ?3, ?4))
                 ORDER BY timestamp_ns, endpoint_url, sequence LIMIT 256",
            )
            .map_err(|error| storage_io(self.max_bytes, error.to_string()))?;
        let rows = statement
            .query_map(
                params![started, timestamp_ns, endpoint_url, sequence],
                |row| {
                    Ok(StoredRecordRow {
                        timestamp_ns: row.get(0)?,
                        endpoint_url: row.get(1)?,
                        sequence: row.get(2)?,
                        payload: row.get(3)?,
                    })
                },
            )
            .map_err(|error| storage_io(self.max_bytes, error.to_string()))?;
        let mut pending = VecDeque::new();
        let mut pending_bytes = 0_usize;
        let mut cursor = None;
        for row in rows {
            let row = row.map_err(|error| storage_io(self.max_bytes, error.to_string()))?;
            cursor = Some((row.timestamp_ns, row.endpoint_url, row.sequence));
            pending_bytes = pending_bytes.saturating_add(row.payload.len());
            pending.push_back(row.payload);
            if pending_bytes >= STORAGE_READ_PAGE_BYTES {
                break;
            }
        }
        self.done = pending.is_empty();
        self.cursor = cursor.or_else(|| self.cursor.take());
        self.pending = pending;
        Ok(())
    }
}

impl Iterator for StorageRecordHistoryIter<'_> {
    type Item = Result<ServerMetricsRecord, ServerMetricsHistoryError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.pending.is_empty()
            && !self.done
            && let Err(error) = self.refill()
        {
            self.done = true;
            return Some(Err(error));
        }
        self.pending.pop_front().map(|payload| {
            rmp_serde::from_slice(&payload)
                .map_err(|error| storage_io(self.max_bytes, error.to_string()))
        })
    }
}

struct StoredObservation {
    timestamp_ns: i64,
    sequence: i64,
    kind: u8,
    value: Option<f64>,
    value_bits: i64,
    payload: Option<Vec<u8>>,
}

#[derive(Clone, Copy)]
struct ObservationCursor {
    timestamp_ns: i64,
    sequence: i64,
    value: Option<f64>,
    value_bits: i64,
}

fn observation_page(
    mut rows: rusqlite::Rows<'_>,
) -> rusqlite::Result<(VecDeque<StoredObservation>, Option<ObservationCursor>)> {
    let mut pending = VecDeque::new();
    let mut pending_bytes = 0_usize;
    let mut cursor = None;
    while let Some(row) = rows.next()? {
        let observation = StoredObservation {
            timestamp_ns: row.get(0)?,
            kind: row.get(1)?,
            value: row.get(2)?,
            value_bits: row.get(3)?,
            payload: row.get(4)?,
            sequence: row.get(5)?,
        };
        cursor = Some(ObservationCursor {
            timestamp_ns: observation.timestamp_ns,
            sequence: observation.sequence,
            value: observation.value,
            value_bits: observation.value_bits,
        });
        pending_bytes = pending_bytes
            .saturating_add(observation.payload.as_ref().map_or(0, std::vec::Vec::len));
        pending.push_back(observation);
        if pending_bytes >= STORAGE_READ_PAGE_BYTES {
            break;
        }
    }
    Ok((pending, cursor))
}

/// Streaming analytical projection over one SQLite-backed series.
pub(crate) struct ObservationHistoryIter<'a> {
    connection: &'a Connection,
    phase: Option<Phase>,
    series_key: Vec<u8>,
    start_ns: i64,
    end_ns: i64,
    order: ObservationOrder,
    cursor: Option<ObservationCursor>,
    pending: VecDeque<StoredObservation>,
    done: bool,
    max_bytes: u64,
}

fn observation_query(order: ObservationOrder, phase_scoped: bool) -> String {
    let ordering = match order {
        ObservationOrder::Timestamp => {
            "AND (?5 = 0 OR (timestamp_ns, sequence) > (?6, ?7))
             ORDER BY timestamp_ns, sequence"
        }
        ObservationOrder::TimestampDesc => {
            "AND (?5 = 0 OR (timestamp_ns, sequence) < (?6, ?7))
             ORDER BY timestamp_ns DESC, sequence DESC"
        }
        ObservationOrder::Value => {
            "AND kind = 0 AND value IS NOT NULL
             AND (?5 = 0 OR (value, value_bits, timestamp_ns, sequence) > (?8, ?9, ?6, ?7))
             ORDER BY value, value_bits, timestamp_ns, sequence"
        }
    };
    // Match the memory path's stable timestamp sort followed by adjacent
    // deduplication. A same-timestamp value is suppressed only when its
    // immediate predecessor has the same normalized value; NaN never compares
    // equal, and signed zero uses the same normalized key as positive zero.
    let index = match (phase_scoped, order) {
        (true, ObservationOrder::Timestamp | ObservationOrder::TimestampDesc) => {
            "observations_time"
        }
        (true, ObservationOrder::Value) => "observations_value",
        (false, ObservationOrder::Timestamp | ObservationOrder::TimestampDesc) => {
            "observations_all_time"
        }
        (false, ObservationOrder::Value) => "observations_all_value",
    };
    let phase_filter = if phase_scoped {
        "phase = ?1"
    } else {
        "?1 IS NULL"
    };
    let previous_phase_filter = if phase_scoped {
        "previous.phase = observations.phase AND"
    } else {
        ""
    };
    let preceding_phase_filter = if phase_scoped {
        "preceding.phase = observations.phase AND"
    } else {
        ""
    };
    format!(
        "SELECT timestamp_ns, kind, value, value_bits, payload, sequence FROM observations INDEXED BY {index}
         WHERE {phase_filter} AND series_key = ?2
           AND timestamp_ns >= ?3 AND timestamp_ns <= ?4
           AND (
               dedup_key IS NULL OR NOT EXISTS (
                   SELECT 1 FROM observations previous
                   WHERE {previous_phase_filter} previous.series_key = observations.series_key
                     AND previous.kind = observations.kind
                     AND previous.timestamp_ns = observations.timestamp_ns
                     AND previous.dedup_key = observations.dedup_key
                     AND previous.sequence = (
                         SELECT MAX(preceding.sequence) FROM observations preceding
                         WHERE {preceding_phase_filter} preceding.series_key = observations.series_key
                           AND preceding.kind = observations.kind
                           AND preceding.timestamp_ns = observations.timestamp_ns
                           AND preceding.sequence < observations.sequence
                     )
               )
           ) {ordering} LIMIT 256"
    )
}

impl ObservationHistoryIter<'_> {
    fn refill(&mut self) -> Result<(), ServerMetricsHistoryError> {
        let started = i64::from(self.cursor.is_some());
        let cursor = self.cursor.unwrap_or(ObservationCursor {
            timestamp_ns: 0,
            sequence: 0,
            value: None,
            value_bits: 0,
        });
        let sql = observation_query(self.order, self.phase.is_some());
        let mut statement = self
            .connection
            .prepare_cached(&sql)
            .map_err(|error| storage_io(self.max_bytes, error.to_string()))?;
        let page = match self.order {
            ObservationOrder::Timestamp | ObservationOrder::TimestampDesc => observation_page(
                statement
                    .query(params![
                        self.phase.map(phase_key),
                        &self.series_key,
                        self.start_ns,
                        self.end_ns,
                        started,
                        cursor.timestamp_ns,
                        cursor.sequence,
                    ])
                    .map_err(|error| storage_io(self.max_bytes, error.to_string()))?,
            ),
            ObservationOrder::Value => observation_page(
                statement
                    .query(params![
                        self.phase.map(phase_key),
                        &self.series_key,
                        self.start_ns,
                        self.end_ns,
                        started,
                        cursor.timestamp_ns,
                        cursor.sequence,
                        cursor.value.unwrap_or(0.0),
                        cursor.value_bits,
                    ])
                    .map_err(|error| storage_io(self.max_bytes, error.to_string()))?,
            ),
        }
        .map_err(|error| storage_io(self.max_bytes, error.to_string()))?;
        self.done = page.0.is_empty();
        self.pending = page.0;
        self.cursor = page.1.or(self.cursor);
        Ok(())
    }
}

impl Iterator for ObservationHistoryIter<'_> {
    type Item = Result<SeriesObservation, ServerMetricsHistoryError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.pending.is_empty()
            && !self.done
            && let Err(error) = self.refill()
        {
            self.done = true;
            return Some(Err(error));
        }
        self.pending.pop_front().map(|observation| {
            let value = match (
                observation.kind,
                observation.value,
                observation.value_bits,
                observation.payload,
            ) {
                (0, _, value_bits, _) => SeriesValue::Scalar(f64::from_bits(value_bits as u64)),
                (1, _, _, Some(payload)) => rmp_serde::from_slice(&payload)
                    .map(SeriesValue::Histogram)
                    .map_err(|error| storage_io(self.max_bytes, error.to_string()))?,
                _ => {
                    return Err(storage_io(
                        self.max_bytes,
                        "invalid indexed server-metrics observation".to_owned(),
                    ));
                }
            };
            Ok(SeriesObservation {
                timestamp_ns: observation.timestamp_ns,
                value,
            })
        })
    }
}

pub(crate) struct SqliteHistory {
    // Fields drop in declaration order, so the primary handle (and this
    // owner's writer) close before directory cleanup. Every blocking writer
    // also clones the shared directory owner, so aborted tasks cannot outlive it.
    connection: Connection,
    writer: std::sync::Arc<std::sync::Mutex<Connection>>,
    _directory: std::sync::Arc<TempDir>,
    max_bytes: u64,
}

fn apply_interval_statistics(
    output: &mut BTreeMap<String, ServerMetricsEndpointInfo>,
    endpoint: &str,
    count: usize,
    sum_ns: f64,
    lower: Option<i64>,
    upper: Option<i64>,
) {
    let Some(info) = output.get_mut(endpoint) else {
        return;
    };
    info.avg_update_interval_ms = if count == 0 {
        0.0
    } else {
        sum_ns / count as f64 / 1_000_000.0
    };
    info.median_update_interval_ms = match (lower, upper) {
        (Some(lower), Some(upper)) => Some((lower as f64 + upper as f64) / 2.0 / 1_000_000.0),
        _ => None,
    };
}

fn phase_key(phase: Phase) -> u8 {
    match phase {
        Phase::Warmup => 0,
        Phase::Profiling => 1,
    }
}

fn observation_series_key(
    record: &ServerMetricsRecord,
    name: &str,
    labels: &BTreeMap<String, String>,
    max_bytes: u64,
) -> Result<Vec<u8>, ServerMetricsHistoryError> {
    rmp_serde::to_vec(&(record.endpoint_url.as_str(), name, labels))
        .map_err(|error| storage_io(max_bytes, error.to_string()))
}

fn scalar_dedup_key(value: f64) -> Option<Vec<u8>> {
    if value.is_nan() {
        None
    } else if value == 0.0 {
        Some(0_u64.to_be_bytes().to_vec())
    } else {
        Some(value.to_bits().to_be_bytes().to_vec())
    }
}

fn histogram_dedup_key(
    value: &aiperf_core::model::metrics::server_metrics::HistogramValue,
    max_bytes: u64,
) -> Result<Option<Vec<u8>>, ServerMetricsHistoryError> {
    let has_nan = value.sum.is_some_and(f64::is_nan)
        || value.count.is_some_and(f64::is_nan)
        || value.buckets.values().any(|value| value.is_nan());
    if has_nan {
        return Ok(None);
    }
    let mut normalized = value.clone();
    for value in normalized
        .sum
        .as_mut()
        .into_iter()
        .chain(normalized.count.as_mut())
        .chain(normalized.buckets.values_mut())
    {
        if *value == 0.0 {
            *value = 0.0;
        }
    }
    rmp_serde::to_vec(&normalized)
        .map(Some)
        .map_err(|error| storage_io(max_bytes, error.to_string()))
}

fn insert_observations(
    transaction: &rusqlite::Transaction<'_>,
    record: &ServerMetricsRecord,
    phase: Option<Phase>,
    max_bytes: u64,
) -> Result<(), ServerMetricsHistoryError> {
    let mut statement = transaction
        .prepare_cached(
            "INSERT INTO observations(
                 phase, endpoint_url, metric_name, is_gauge, series_key, kind,
                 timestamp_ns, dedup_key, value, value_bits, payload
             ) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
        )
        .map_err(|error| map_sqlite_error(max_bytes, error))?;
    for (name, family) in &record.metrics {
        for sample in &family.samples {
            let series_key = observation_series_key(record, name, sample.labels(), max_bytes)?;
            let (kind, dedup_key, value, payload) = match sample {
                MetricSample::Scalar { value, .. } => {
                    (0_u8, scalar_dedup_key(*value), Some(*value), None)
                }
                MetricSample::Histogram { value, .. } => {
                    let dedup_key = histogram_dedup_key(value, max_bytes)?;
                    let payload = rmp_serde::to_vec(value)
                        .map_err(|error| storage_io(max_bytes, error.to_string()))?;
                    (1_u8, dedup_key, None, Some(payload))
                }
            };
            let scalar_bits = match sample {
                MetricSample::Scalar { value, .. } => value.to_bits() as i64,
                MetricSample::Histogram { .. } => 0,
            };
            statement
                .execute(params![
                    phase.map(phase_key).unwrap_or(u8::MAX),
                    record.endpoint_url,
                    name,
                    family.metric_type == PrometheusMetricType::Gauge,
                    series_key,
                    kind,
                    record.timestamp_ns,
                    dedup_key,
                    value,
                    scalar_bits,
                    payload,
                ])
                .map_err(|error| map_sqlite_error(max_bytes, error))?;
        }
    }
    Ok(())
}

impl SqliteHistory {
    pub(super) fn open(
        directory: &Path,
        max_bytes: u64,
        flush_bytes: u64,
    ) -> Result<Self, ServerMetricsHistoryError> {
        // The artifact root is the writable run volume in Kubernetes, including
        // when the container root filesystem is read-only. Keep the database in
        // an unlisted hidden child of that root; its random name is not an export
        // artifact and TempDir removes it with the accumulator. Canonicalizing
        // the root confines NOFOLLOW to the newly created final component.
        let directory = std::fs::canonicalize(directory)
            .map_err(|error| storage_io(max_bytes, error.to_string()))?;
        let private_directory = tempfile::Builder::new()
            .prefix(".aiperf-server-metrics-")
            .tempdir_in(directory)
            .map_err(|error| storage_io(max_bytes, error.to_string()))?;
        let path = private_directory.path().join("history.sqlite");
        let connection = open_history_connection(&path, max_bytes)?;
        let max_pages = (max_bytes / STORAGE_PAGE_BYTES).max(1);
        // The reader and writer share the configured total dirty-page target.
        let cache_kib = (flush_bytes / 2 / 1024).clamp(1, i32::MAX as u64);
        // Indexed iteration and the correlated latest-row lookup avoid spill
        // files; MEMORY also keeps any planner scratch out of SQLITE_TMPDIR.
        connection
            .execute_batch(&format!(
                "PRAGMA page_size = {STORAGE_PAGE_BYTES};
                 PRAGMA max_page_count = {max_pages};
                 PRAGMA journal_mode = MEMORY;
                 PRAGMA synchronous = OFF;
                 PRAGMA temp_store = MEMORY;
                 PRAGMA cache_size = -{cache_kib};
                 PRAGMA cache_spill = ON;
                 CREATE TABLE records (
                     sequence INTEGER PRIMARY KEY,
                     timestamp_ns INTEGER NOT NULL,
                     endpoint_url TEXT NOT NULL,
                     endpoint_latency_ns INTEGER,
                     is_duplicate INTEGER NOT NULL,
                     payload BLOB NOT NULL
                 );
                 CREATE INDEX records_order
                     ON records(timestamp_ns, endpoint_url, sequence);
                 CREATE INDEX records_endpoint_order
                     ON records(endpoint_url, timestamp_ns, sequence);
                 CREATE TABLE endpoint_intervals (
                     sequence INTEGER PRIMARY KEY,
                     endpoint_url TEXT NOT NULL,
                     start_ns INTEGER NOT NULL,
                     end_ns INTEGER NOT NULL,
                     start_sequence INTEGER NOT NULL UNIQUE,
                     end_sequence INTEGER NOT NULL UNIQUE,
                     delta_ns INTEGER NOT NULL
                 );
                 CREATE INDEX intervals_value
                     ON endpoint_intervals(endpoint_url, delta_ns, sequence);
                 CREATE TABLE boundary_sources (
                     phase INTEGER NOT NULL,
                     endpoint_url TEXT NOT NULL,
                     is_end INTEGER NOT NULL,
                     record_payload BLOB NOT NULL,
                     UNIQUE(phase, endpoint_url, is_end, record_payload)
                 );
                 CREATE TABLE observations (
                     sequence INTEGER PRIMARY KEY,
                     phase INTEGER NOT NULL,
                     endpoint_url TEXT NOT NULL,
                     metric_name TEXT NOT NULL,
                     is_gauge INTEGER NOT NULL,
                     series_key BLOB NOT NULL,
                     kind INTEGER NOT NULL,
                     timestamp_ns INTEGER NOT NULL,
                     dedup_key BLOB,
                     value REAL,
                     value_bits INTEGER NOT NULL,
                     payload BLOB
                 );
                 CREATE INDEX observations_dedup
                     ON observations(phase, series_key, kind, timestamp_ns, sequence, dedup_key);
                 CREATE INDEX observations_time
                     ON observations(phase, series_key, timestamp_ns, sequence);
                 CREATE INDEX observations_value
                     ON observations(phase, series_key, kind, value, value_bits, timestamp_ns, sequence);
                 CREATE INDEX observations_all_time
                     ON observations(series_key, timestamp_ns, sequence);
                 CREATE INDEX observations_all_value
                     ON observations(series_key, kind, value, value_bits, timestamp_ns, sequence);
                 CREATE INDEX observations_latest_gauge
                     ON observations(phase, endpoint_url, metric_name, is_gauge, kind, series_key, timestamp_ns, sequence);"
            ))
            .map_err(|error| map_sqlite_error(max_bytes, error))?;
        let writer = std::sync::Arc::new(std::sync::Mutex::new(open_history_connection(
            &path, max_bytes,
        )?));
        writer
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .execute_batch(&format!(
                "PRAGMA max_page_count = {max_pages};
                 PRAGMA journal_mode = MEMORY;
                 PRAGMA synchronous = OFF;
                 PRAGMA temp_store = MEMORY;
                 PRAGMA cache_size = -{cache_kib};
                 PRAGMA cache_spill = ON;"
            ))
            .map_err(|error| map_sqlite_error(max_bytes, error))?;
        Ok(Self {
            connection,
            writer,
            _directory: std::sync::Arc::new(private_directory),
            max_bytes,
        })
    }

    pub(super) fn set_phase_boundary(
        &mut self,
        boundary: &ServerMetricsPhaseBoundary,
    ) -> Result<(), ServerMetricsHistoryError> {
        let max_bytes = self.max_bytes;
        Self::set_phase_boundary_with_connection(&mut self.connection, boundary, max_bytes)
    }

    pub(super) fn set_phase_boundary_shared(
        &self,
        boundary: &ServerMetricsPhaseBoundary,
    ) -> SharedHistoryFuture {
        let writer = self.writer.clone();
        let directory = self._directory.clone();
        let boundary = boundary.clone();
        let max_bytes = self.max_bytes;
        Box::pin(async move {
            tokio::task::spawn_blocking(move || {
                let _directory = directory;
                let mut connection = writer.lock().unwrap_or_else(|error| error.into_inner());
                Self::set_phase_boundary_with_connection(&mut connection, &boundary, max_bytes)
            })
            .await
            .map_err(|error| {
                storage_io(max_bytes, format!("SQLite boundary task failed: {error}"))
            })?
        })
    }

    fn set_phase_boundary_with_connection(
        connection: &mut Connection,
        boundary: &ServerMetricsPhaseBoundary,
        max_bytes: u64,
    ) -> Result<(), ServerMetricsHistoryError> {
        let transaction = connection
            .transaction()
            .map_err(|error| map_sqlite_error(max_bytes, error))?;
        for (is_end, records) in [
            (false, &boundary.start_records),
            (true, &boundary.end_records),
        ] {
            for (endpoint, record) in records {
                let payload = rmp_serde::to_vec(record)
                    .map_err(|error| storage_io(max_bytes, error.to_string()))?;
                let inserted = transaction
                    .execute(
                        "INSERT OR IGNORE INTO boundary_sources(
                             phase, endpoint_url, is_end, record_payload
                         ) VALUES(?1, ?2, ?3, ?4)",
                        params![phase_key(boundary.phase), endpoint, is_end, payload],
                    )
                    .map_err(|error| map_sqlite_error(max_bytes, error))?;
                if inserted > 0 {
                    insert_observations(&transaction, record, Some(boundary.phase), max_bytes)?;
                }
            }
        }
        transaction
            .commit()
            .map_err(|error| map_sqlite_error(max_bytes, error))
    }

    pub(super) fn observations<'a>(
        &'a self,
        phase: Option<Phase>,
        series: &SeriesKey,
        start_ns: i64,
        end_ns: i64,
        order: ObservationOrder,
    ) -> Result<ObservationHistoryIter<'a>, ServerMetricsHistoryError> {
        let series_key = rmp_serde::to_vec(&(
            series.endpoint_url.as_str(),
            series.name.as_str(),
            &series.labels,
        ))
        .map_err(|error| storage_io(self.max_bytes, error.to_string()))?;
        Ok(ObservationHistoryIter {
            connection: self.connection(),
            phase,
            series_key,
            start_ns,
            end_ns,
            order,
            cursor: None,
            pending: VecDeque::new(),
            done: false,
            max_bytes: self.max_bytes,
        })
    }

    pub(super) fn latest_gauge_observations(
        &self,
        phase: Phase,
        endpoint: &str,
        metric_name: &str,
        start_ns: i64,
        end_ns: i64,
    ) -> Result<LatestGaugeObservations, ServerMetricsHistoryError> {
        let mut statement = self
            .connection()
            .prepare_cached(
                "SELECT series_key, timestamp_ns, value_bits
                 FROM observations AS current INDEXED BY observations_latest_gauge
                 WHERE current.phase = ?1 AND current.endpoint_url = ?2
                   AND current.metric_name = ?3
                   AND current.is_gauge = 1 AND current.kind = 0
                   AND current.timestamp_ns >= ?4 AND current.timestamp_ns <= ?5
                   AND (current.timestamp_ns, current.sequence) = (
                       SELECT latest.timestamp_ns, latest.sequence
                       FROM observations AS latest
                       WHERE latest.phase = current.phase
                         AND latest.endpoint_url = current.endpoint_url
                         AND latest.metric_name = current.metric_name
                         AND latest.is_gauge = 1 AND latest.kind = 0
                         AND latest.series_key = current.series_key
                         AND latest.timestamp_ns >= ?4 AND latest.timestamp_ns <= ?5
                       ORDER BY latest.timestamp_ns DESC, latest.sequence DESC LIMIT 1
                   )",
            )
            .map_err(|error| storage_io(self.max_bytes, error.to_string()))?;
        let rows = statement
            .query_map(
                params![phase_key(phase), endpoint, metric_name, start_ns, end_ns],
                |row| {
                    Ok((
                        row.get::<_, Vec<u8>>(0)?,
                        row.get::<_, i64>(1)?,
                        row.get::<_, i64>(2)?,
                    ))
                },
            )
            .map_err(|error| storage_io(self.max_bytes, error.to_string()))?;
        let mut latest = Vec::new();
        for row in rows {
            let (series_key, timestamp_ns, value_bits) =
                row.map_err(|error| storage_io(self.max_bytes, error.to_string()))?;
            let (_, _, labels): (String, String, BTreeMap<String, String>) =
                rmp_serde::from_slice(&series_key)
                    .map_err(|error| storage_io(self.max_bytes, error.to_string()))?;
            latest.push((labels, timestamp_ns, f64::from_bits(value_bits as u64)));
        }
        Ok(latest)
    }

    fn insert_endpoint_interval(
        transaction: &rusqlite::Transaction<'_>,
        record: &ServerMetricsRecord,
        record_sequence: i64,
        max_bytes: u64,
    ) -> Result<(), ServerMetricsHistoryError> {
        if record.is_duplicate {
            return Ok(());
        }
        let previous: Option<(i64, i64)> = transaction
            .query_row(
                "SELECT sequence, timestamp_ns FROM records
                 WHERE endpoint_url = ?1 AND is_duplicate = 0
                   AND (timestamp_ns < ?2 OR (timestamp_ns = ?2 AND sequence < ?3))
                 ORDER BY timestamp_ns DESC, sequence DESC LIMIT 1",
                params![record.endpoint_url, record.timestamp_ns, record_sequence],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()
            .map_err(|error| map_sqlite_error(max_bytes, error))?;
        let next: Option<(i64, i64)> = transaction
            .query_row(
                "SELECT sequence, timestamp_ns FROM records
                 WHERE endpoint_url = ?1 AND is_duplicate = 0
                   AND (timestamp_ns > ?2 OR (timestamp_ns = ?2 AND sequence > ?3))
                 ORDER BY timestamp_ns, sequence LIMIT 1",
                params![record.endpoint_url, record.timestamp_ns, record_sequence],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()
            .map_err(|error| map_sqlite_error(max_bytes, error))?;
        if let (Some((previous_sequence, _)), Some((next_sequence, _))) = (previous, next) {
            transaction
                .execute(
                    "DELETE FROM endpoint_intervals
                     WHERE start_sequence = ?1 AND end_sequence = ?2",
                    params![previous_sequence, next_sequence],
                )
                .map_err(|error| map_sqlite_error(max_bytes, error))?;
        }
        let current = (record_sequence, record.timestamp_ns);
        for (start, end) in [(previous, Some(current)), (Some(current), next)] {
            let (Some((start_sequence, start_ns)), Some((end_sequence, end_ns))) = (start, end)
            else {
                continue;
            };
            transaction
                .execute(
                    "INSERT INTO endpoint_intervals(
                         endpoint_url, start_ns, end_ns, start_sequence, end_sequence, delta_ns
                     ) VALUES(?1, ?2, ?3, ?4, ?5, ?6)",
                    params![
                        record.endpoint_url,
                        start_ns,
                        end_ns,
                        start_sequence,
                        end_sequence,
                        end_ns.saturating_sub(start_ns),
                    ],
                )
                .map_err(|error| map_sqlite_error(max_bytes, error))?;
        }
        Ok(())
    }

    pub(super) fn endpoint_info_within(
        &self,
        window: Option<(i64, i64)>,
    ) -> Result<BTreeMap<String, ServerMetricsEndpointInfo>, ServerMetricsHistoryError> {
        let mut output = BTreeMap::new();
        let (start_ns, end_ns) = window.unwrap_or((i64::MIN, i64::MAX));
        let connection = self.connection();
        let mut statement = connection
            .prepare_cached(
                "SELECT endpoint_url, COUNT(*), MIN(timestamp_ns), MAX(timestamp_ns),
                        AVG(endpoint_latency_ns) / 1000000.0,
                        SUM(CASE WHEN is_duplicate = 0 THEN 1 ELSE 0 END),
                        MIN(CASE WHEN is_duplicate = 0 THEN timestamp_ns END),
                        MAX(CASE WHEN is_duplicate = 0 THEN timestamp_ns END)
                 FROM records
                 WHERE timestamp_ns >= ?1 AND timestamp_ns <= ?2
                 GROUP BY endpoint_url",
            )
            .map_err(|error| storage_io(self.max_bytes, error.to_string()))?;
        let rows = statement
            .query_map(params![start_ns, end_ns], |row| {
                let endpoint: String = row.get(0)?;
                let total_fetches: usize = row.get(1)?;
                let first_fetch_ns: i64 = row.get(2)?;
                let last_fetch_ns: i64 = row.get(3)?;
                let avg_fetch_latency_ms: Option<f64> = row.get(4)?;
                let unique_updates: usize = row.get(5)?;
                let first_update_ns: Option<i64> = row.get(6)?;
                let last_update_ns: Option<i64> = row.get(7)?;
                Ok((
                    endpoint,
                    total_fetches,
                    first_fetch_ns,
                    last_fetch_ns,
                    avg_fetch_latency_ms,
                    unique_updates,
                    first_update_ns,
                    last_update_ns,
                ))
            })
            .map_err(|error| storage_io(self.max_bytes, error.to_string()))?;
        for row in rows {
            let (
                endpoint,
                total_fetches,
                first_fetch_ns,
                last_fetch_ns,
                avg_fetch_latency_ms,
                unique_updates,
                first_update_ns,
                last_update_ns,
            ) = row.map_err(|error| storage_io(self.max_bytes, error.to_string()))?;
            let first_update_ns = first_update_ns.unwrap_or(0);
            let last_update_ns = last_update_ns.unwrap_or(0);
            output.insert(
                endpoint,
                ServerMetricsEndpointInfo {
                    total_fetches,
                    first_fetch_ns,
                    last_fetch_ns,
                    avg_fetch_latency_ms: avg_fetch_latency_ms.unwrap_or(0.0),
                    unique_updates,
                    first_update_ns,
                    last_update_ns,
                    duration_seconds: if unique_updates == 0 {
                        0.0
                    } else {
                        last_update_ns.saturating_sub(first_update_ns) as f64 / 1_000_000_000.0
                    },
                    avg_update_interval_ms: 0.0,
                    median_update_interval_ms: None,
                },
            );
        }

        let mut statement = connection
            .prepare_cached(
                "SELECT endpoint_url, delta_ns FROM endpoint_intervals
                 WHERE start_ns >= ?1 AND end_ns <= ?2
                 ORDER BY endpoint_url, delta_ns, sequence",
            )
            .map_err(|error| storage_io(self.max_bytes, error.to_string()))?;
        let mut rows = statement
            .query(params![start_ns, end_ns])
            .map_err(|error| storage_io(self.max_bytes, error.to_string()))?;
        let mut endpoint = String::new();
        let mut count = 0_usize;
        let mut sum_ns = 0.0_f64;
        let mut lower = None;
        let mut upper = None;
        while let Some(row) = rows
            .next()
            .map_err(|error| map_sqlite_error(self.max_bytes, error))?
        {
            let current_endpoint: String = row
                .get(0)
                .map_err(|error| map_sqlite_error(self.max_bytes, error))?;
            let delta_ns: i64 = row
                .get(1)
                .map_err(|error| map_sqlite_error(self.max_bytes, error))?;
            if current_endpoint != endpoint {
                if !endpoint.is_empty() {
                    apply_interval_statistics(&mut output, &endpoint, count, sum_ns, lower, upper);
                }
                endpoint = current_endpoint;
                count = 0;
                sum_ns = 0.0;
                lower = None;
                upper = None;
            }
            let interval_count = output
                .get(&endpoint)
                .map_or(0, |info| info.unique_updates.saturating_sub(1));
            if count == interval_count.saturating_sub(1) / 2 {
                lower = Some(delta_ns);
            }
            if count == interval_count / 2 {
                upper = Some(delta_ns);
            }
            count += 1;
            sum_ns += delta_ns as f64;
        }
        if !endpoint.is_empty() {
            apply_interval_statistics(&mut output, &endpoint, count, sum_ns, lower, upper);
        }
        Ok(output)
    }

    pub(super) fn max_bytes(&self) -> u64 {
        self.max_bytes
    }

    #[cfg(any(test, feature = "test-util"))]
    #[expect(
        clippy::expect_used,
        reason = "test-util fixture: a failed corruption write aborts the calling test"
    )]
    pub(super) fn corrupt_payload_for_test(&self) {
        self.connection()
            .execute("UPDATE records SET payload = X'00'", [])
            .expect("corrupt retained test payload");
    }

    fn connection(&self) -> &Connection {
        &self.connection
    }

    pub(super) fn insert(
        &mut self,
        record: ServerMetricsRecord,
    ) -> Result<(), ServerMetricsHistoryError> {
        let max_bytes = self.max_bytes;
        Self::insert_with_connection(&mut self.connection, record, max_bytes)
    }

    pub(super) fn insert_async(&self, record: ServerMetricsRecord) -> SharedHistoryFuture {
        let writer = self.writer.clone();
        let directory = self._directory.clone();
        let max_bytes = self.max_bytes;
        Box::pin(async move {
            tokio::task::spawn_blocking(move || {
                let _directory = directory;
                let mut connection = writer.lock().unwrap_or_else(|error| error.into_inner());
                Self::insert_with_connection(&mut connection, record, max_bytes)
            })
            .await
            .map_err(|error| storage_io(max_bytes, format!("SQLite writer task failed: {error}")))?
        })
    }

    fn insert_with_connection(
        connection: &mut Connection,
        record: ServerMetricsRecord,
        max_bytes: u64,
    ) -> Result<(), ServerMetricsHistoryError> {
        let payload =
            rmp_serde::to_vec(&record).map_err(|error| storage_io(max_bytes, error.to_string()))?;
        let phase = record.benchmark_phase;
        // The retained row, analytical observations and endpoint intervals share
        // one atomic, page-budgeted write; export never needs a write-time rebuild.
        let transaction = connection
            .transaction()
            .map_err(|error| map_sqlite_error(max_bytes, error))?;
        transaction
            .execute(
                "INSERT INTO records(timestamp_ns, endpoint_url, endpoint_latency_ns, is_duplicate, payload) VALUES(?1, ?2, ?3, ?4, ?5)",
                params![record.timestamp_ns, record.endpoint_url, record.endpoint_latency_ns, record.is_duplicate, payload],
            )
            .map_err(|error| map_sqlite_error(max_bytes, error))?;
        let record_sequence = transaction.last_insert_rowid();
        insert_observations(&transaction, &record, phase, max_bytes)?;
        Self::insert_endpoint_interval(&transaction, &record, record_sequence, max_bytes)?;
        transaction
            .commit()
            .map_err(|error| map_sqlite_error(max_bytes, error))
    }

    pub(super) fn records(&self) -> Result<RecordHistoryIter<'_>, ServerMetricsHistoryError> {
        Ok(RecordHistoryIter::Storage(StorageRecordHistoryIter {
            connection: self.connection(),
            cursor: None,
            pending: VecDeque::new(),
            done: false,
            max_bytes: self.max_bytes,
        }))
    }
}

fn open_history_connection(
    path: &Path,
    max_bytes: u64,
) -> Result<Connection, ServerMetricsHistoryError> {
    let connection =
        Connection::open_with_flags(path, OpenFlags::default() | OpenFlags::SQLITE_OPEN_NOFOLLOW)
            .map_err(|error| map_sqlite_error(max_bytes, error))?;
    connection
        .busy_timeout(std::time::Duration::from_secs(30))
        .map_err(|error| map_sqlite_error(max_bytes, error))?;
    Ok(connection)
}

fn map_sqlite_error(max_bytes: u64, error: rusqlite::Error) -> ServerMetricsHistoryError {
    if matches!(
        error,
        rusqlite::Error::SqliteFailure(ref failure, _)
            if failure.code == ErrorCode::DiskFull
    ) {
        return ServerMetricsHistoryError::ByteLimitExceeded { max_bytes };
    }
    storage_io(max_bytes, error.to_string())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::super::RecordHistory;
    use super::*;
    use aiperf_core::model::metrics::server_metrics::{MetricFamily, PrometheusMetricType};

    fn record(timestamp_ns: i64, endpoint: &str, description: String) -> ServerMetricsRecord {
        ServerMetricsRecord {
            endpoint_url: endpoint.to_owned(),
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
            metrics: BTreeMap::from([(
                "requests".to_owned(),
                MetricFamily {
                    metric_type: PrometheusMetricType::Counter,
                    description,
                    samples: Vec::new(),
                },
            )]),
        }
    }

    #[cfg(unix)]
    #[test]
    fn sqlite_open_refuses_a_symlink_without_touching_its_target() {
        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("target.sqlite");
        let link = directory.path().join("history.sqlite");
        std::fs::write(&target, b"not a database").unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();

        assert!(open_history_connection(&link, 1_048_576).is_err());
        assert_eq!(std::fs::read(target).unwrap(), b"not a database");
    }

    #[cfg(unix)]
    #[test]
    fn sqlite_history_accepts_a_canonicalized_symlinked_ancestor() {
        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("target");
        std::fs::create_dir(&target).unwrap();
        let public = target.join("public");
        std::fs::create_dir(&public).unwrap();
        let link = directory.path().join("linked");
        std::os::unix::fs::symlink(&target, &link).unwrap();

        let mut history = RecordHistory::storage(&link.join("public"), 1_048_576, 4096);
        history
            .insert(record(1, "http://a", "retained".to_owned()))
            .unwrap();
        assert_eq!(history.records().unwrap().count(), 1);
        let children = public
            .read_dir()
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect::<Vec<_>>();
        assert_eq!(children.len(), 1);
        assert!(children[0].starts_with(".aiperf-server-metrics-"));
    }

    #[test]
    fn sqlite_history_preserves_order_and_round_trips_records() {
        let directory = tempfile::tempdir().unwrap();
        let mut history = RecordHistory::storage(directory.path(), 1_048_576, 4096);
        let second = record(20, "http://b", "second".to_owned());
        let first = record(10, "http://a", "first".to_owned());
        history.insert(second.clone()).unwrap();
        history.insert(first.clone()).unwrap();
        assert_eq!(
            history
                .records()
                .unwrap()
                .collect::<Result<Vec<_>, _>>()
                .unwrap(),
            vec![first, second]
        );
        let private_path = match &history {
            RecordHistory::Storage(store) => store._directory.path().join("history.sqlite"),
            _ => panic!("storage should be active"),
        };
        assert!(private_path.exists());
        let children = directory
            .path()
            .read_dir()
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect::<Vec<_>>();
        assert_eq!(children.len(), 1);
        assert!(children[0].starts_with(".aiperf-server-metrics-"));
        drop(history);
        assert!(!private_path.exists());
        assert!(directory.path().read_dir().unwrap().next().is_none());
    }

    #[tokio::test]
    async fn owned_shared_insert_allows_a_reader_while_the_writer_is_blocked() {
        let directory = tempfile::tempdir().unwrap();
        let store = SqliteHistory::open(directory.path(), 1_048_576, 4096).unwrap();
        let writer = store.writer.clone();
        let guard = writer.lock().unwrap();
        let operation = store.insert_async(record(10, "http://a", "retained".to_owned()));
        let task = tokio::spawn(operation);
        assert_eq!(store.records().unwrap().count(), 0);
        drop(guard);
        task.await.unwrap().unwrap();
        assert_eq!(store.records().unwrap().count(), 1);
    }

    #[test]
    fn sqlite_byte_budget_rejects_without_losing_prior_records() {
        let directory = tempfile::tempdir().unwrap();
        let mut history = RecordHistory::storage(directory.path(), 1_048_576, 4096);
        let retained = record(1, "http://a", "retained".to_owned());
        history.insert(retained.clone()).unwrap();
        let mut oversized = record(2, "http://a", "x".to_owned());
        oversized.benchmark_phase = Some(Phase::Profiling);
        oversized.metrics.get_mut("requests").unwrap().samples = (0..16_384)
            .map(|value| MetricSample::Scalar {
                labels: BTreeMap::new(),
                value: value as f64,
            })
            .collect();
        let error = history.insert(oversized).unwrap_err();
        assert_eq!(
            error,
            ServerMetricsHistoryError::ByteLimitExceeded {
                max_bytes: 1_048_576
            }
        );
        assert_eq!(
            history
                .records()
                .unwrap()
                .collect::<Result<Vec<_>, _>>()
                .unwrap(),
            vec![retained]
        );
        let RecordHistory::Storage(store) = &history else {
            panic!("storage should remain active")
        };
        let integrity: String = store
            .connection()
            .query_row("PRAGMA integrity_check", [], |row| row.get(0))
            .unwrap();
        assert_eq!(integrity, "ok");
    }

    #[test]
    fn sqlite_endpoint_info_preserves_median_and_absence_semantics() {
        let directory = tempfile::tempdir().unwrap();
        let mut history = RecordHistory::storage(directory.path(), 1_048_576, 4096);
        for timestamp in [30, 0, 60, 10] {
            let mut sample = record(timestamp, "http://a", "x".to_owned());
            sample.endpoint_latency_ns = Some(1_500_000);
            history.insert(sample).unwrap();
        }
        let info = history.endpoint_info_within(None).unwrap();
        let info = &info["http://a"];
        assert_eq!(info.total_fetches, 4);
        assert_eq!(info.unique_updates, 4);
        assert_eq!(info.avg_fetch_latency_ms, 1.5);
        assert_eq!(info.avg_update_interval_ms, 0.00002);
        assert_eq!(info.median_update_interval_ms, Some(0.00002));

        let mut single = RecordHistory::storage(directory.path(), 1_048_576, 4096);
        single
            .insert(record(10, "http://b", "x".to_owned()))
            .unwrap();
        let info = single.endpoint_info_within(None).unwrap();
        assert_eq!(info["http://b"].median_update_interval_ms, None);
    }

    #[test]
    fn sqlite_observation_queries_use_their_ordering_indexes() {
        let directory = tempfile::tempdir().unwrap();
        let mut history = RecordHistory::storage(directory.path(), 1_048_576, 4096);
        history
            .insert(record(1, "http://a", "probe".to_owned()))
            .unwrap();
        let RecordHistory::Storage(store) = &history else {
            panic!("storage should be active")
        };
        fn detail(row: &rusqlite::Row<'_>) -> rusqlite::Result<String> {
            row.get(3)
        }
        for (order, expected_index) in [
            (ObservationOrder::Timestamp, "observations_time"),
            (ObservationOrder::TimestampDesc, "observations_time"),
            (ObservationOrder::Value, "observations_value"),
        ] {
            let sql = format!("EXPLAIN QUERY PLAN {}", observation_query(order, true));
            let mut statement = store.connection().prepare(&sql).unwrap();
            let rows = match order {
                ObservationOrder::Value => statement.query_map(
                    params![1, Vec::<u8>::new(), 0, 100, 0, 0, 0, 0.0, 0],
                    detail,
                ),
                ObservationOrder::Timestamp | ObservationOrder::TimestampDesc => {
                    statement.query_map(params![1, Vec::<u8>::new(), 0, 100, 0, 0, 0], detail)
                }
            }
            .unwrap();
            let details = rows.collect::<Result<Vec<_>, _>>().unwrap().join("\n");
            assert!(details.contains(expected_index), "{details}");
            assert!(!details.contains("USE TEMP B-TREE"), "{details}");
        }
    }

    #[test]
    fn sqlite_read_decode_failure_is_a_typed_storage_error() {
        let directory = tempfile::tempdir().unwrap();
        let mut history = RecordHistory::storage(directory.path(), 1_048_576, 4096);
        history
            .insert(record(1, "http://a", "retained".to_owned()))
            .unwrap();
        let RecordHistory::Storage(store) = &history else {
            panic!("storage should be active")
        };
        store
            .connection()
            .execute("UPDATE records SET payload = X'00'", [])
            .unwrap();
        let mut records = history.records().unwrap();
        assert!(matches!(
            records.next(),
            Some(Err(ServerMetricsHistoryError::StorageIo { .. }))
        ));
    }
}
