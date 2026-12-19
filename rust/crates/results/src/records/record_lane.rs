// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Streaming per-record artifact lane: `records.jsonl`, `raw.jsonl`, the
//! per-record CSV, `outputs.json`, and the per-record Parquet sidecar, written
//! one row per record at completion.
//!
//! The exact-fold path (`execute::RunCapture`) folds each completed
//! record's metric scalars into the exact accumulator and drops the heavy
//! per-record data mid-run, so it cannot hold every record until end-of-run for the
//! batch writers ([`crate::records::writers::write_records_jsonl`] /
//! `write_raw_records_jsonl` / `write_records_csv`). This lane holds each enabled
//! writer open for the whole run and appends one row per record as it completes,
//! then the fold releases its record copy. This avoids lane-local whole-run record
//! retention, not a bound on total memory: the ordinary-output queue can still
//! retain an unbounded backlog of accepted payloads.
//!
//! Byte-parity contract: every row is produced by the same shared builders the
//! batch writers use (`crate::records::writers::write_record_jsonl_row`,
//! `write_raw_record_jsonl_row`, `record_csv_header`, `record_csv_row`), so a lane
//! that sees the same record sequence emits byte-identical files. The CSV keeps the
//! batch writer's **lazy header** (the file and header are created only at the first
//! non-skipped row) and **skip-empty** rule (a record with no projected metric and no
//! error contributes no row; an all-skipped run writes no file at all).
//!
//! Ordering note: batch metric JSONL sorts by completion time, global dispatch
//! index and UUID; batch raw/CSV/Parquet preserve the supplied record order.
//! Native outputs spool their serialized rows and fixed-width arrival indexes,
//! then publish stable `(phase, session_num, turn_index, arrival_ordinal)` order
//! without retaining the run's row payloads in memory.

use std::cell::RefCell;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use aiperf_core::model::metrics::accumulator::MetricsConfig;
#[cfg(test)]
use aiperf_core::model::report::export_config::MetricVisibility;
use aiperf_core::model::report::profile_contract::ProfileArtifactContract;
use anyhow::{Context, Result};

use crate::records::native_outputs::NativeOutputsSpool;
use crate::records::writers::{
    OutputsArtifact, OutputsWallClock, RecordArtifact, create_export_writer,
    create_staged_record_writer, discard_previous_record_artifact,
    outputs_entry_indented_with_values, publish_staged_record_writer, record_csv_header,
    record_csv_row_with_values, write_raw_record_jsonl_row, write_record_jsonl_row,
    write_suite_record_jsonl_row,
};
use aiperf_core::model::metrics::captured::CapturedRecord;

use crate::records::per_record_parquet::{DEFAULT_ROW_GROUP_ROWS, StreamingPerRecordParquetWriter};
use crate::records::writers::per_record_parquet_row_with_values;
use aiperf_core::model::metrics::{RecordMetricColumn, RecordMetricPolicy, record_metric_columns};

/// Create one direct eval-node export file, creating its parent directory first.
/// Profile record artifacts use [`create_staged_export_file`] instead.
fn create_export_file(path: &Path, what: &str) -> Result<BufWriter<File>> {
    create_export_writer(path, &format!("{what} directory"), what)
}

fn create_staged_export_file(path: &Path, what: &str) -> Result<BufWriter<File>> {
    create_staged_record_writer(path, &format!("{what} directory"), what)
}

/// The lazy CSV sub-writer: it defers staging-file creation and the header until
/// the first non-skipped row, so an all-skipped run leaves no file — matching the batch
/// [`crate::records::writers::write_records_csv`].
struct CsvLaneWriter {
    path: PathBuf,
    include_trace: bool,
    /// The run's per-record metric columns, built once when the lane opens: the
    /// list is a pure function of the run's record-metric policy and the header and every
    /// row must agree on it.
    columns: Vec<RecordMetricColumn>,
    writer: Option<BufWriter<File>>,
    poisoned: bool,
}

impl CsvLaneWriter {
    /// Append one record's CSV row, skipping records with no metric and no error and
    /// creating the staging file + header on the first non-skipped row.
    fn write(
        &mut self,
        captured: &CapturedRecord,
        config: &MetricsConfig,
        values: Option<&aiperf_core::model::metrics::accumulator::RecordMetricValues>,
    ) -> Result<bool> {
        let result = (|| {
            let Some(row) = record_csv_row_with_values(
                captured,
                config,
                self.include_trace,
                &self.columns,
                values,
            ) else {
                return Ok(false);
            };
            let writer = match self.writer.take() {
                Some(writer) => self.writer.insert(writer),
                None => {
                    let mut writer = create_staged_export_file(&self.path, "records CSV export")?;
                    writer
                        .write_all(record_csv_header(config, self.include_trace).as_bytes())
                        .and_then(|()| writer.write_all(b"\n"))
                        .context("writing records CSV header")?;
                    self.writer.insert(writer)
                }
            };
            writer
                .write_all(row.as_bytes())
                .and_then(|()| writer.write_all(b"\n"))
                .context("writing records CSV row")?;
            Ok(true)
        })();
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    fn finish(&mut self) -> Result<()> {
        if self.poisoned {
            return Ok(());
        }
        match self.writer.as_mut() {
            Some(writer) => publish_staged_record_writer(&self.path, "records CSV export", writer),
            None => discard_previous_record_artifact(&self.path, "records CSV export"),
        }
    }
}

/// The `outputs.json` streaming sub-writer. Each completed record is serialized
/// once into the bounded native spool and released by the fold immediately after
/// the append. Finalization performs the fixed-width external sort and atomically
/// publishes the complete document, including an empty run's two empty arrays.
struct OutputsLaneWriter {
    path: PathBuf,
    wall_clock: OutputsWallClock,
    spool: Option<NativeOutputsSpool>,
}

impl OutputsLaneWriter {
    fn create(path: &Path, wall_clock: OutputsWallClock) -> Result<Self> {
        Ok(Self {
            path: path.to_owned(),
            wall_clock,
            spool: Some(NativeOutputsSpool::new(path)?),
        })
    }

    fn write(
        &mut self,
        captured: &CapturedRecord,
        config: &MetricsConfig,
        values: Option<&aiperf_core::model::metrics::accumulator::RecordMetricValues>,
    ) -> Result<()> {
        let (phase, entry) =
            outputs_entry_indented_with_values(captured, config, &self.wall_clock, values)?;
        self.spool
            .as_mut()
            .context("native outputs lane is already finished")?
            .append(
                phase,
                captured.ingest.session_num,
                u64::from(captured.ingest.turn_index),
                &entry,
            )
    }

    fn finish_with_authorization(&mut self, authorize: impl FnOnce() -> Result<()>) -> Result<()> {
        self.spool
            .take()
            .context("native outputs lane is already finished")?
            .finish_with_authorization(&self.path, authorize)
            .map(|_| ())
    }
}

/// Cloneable suite-owned handle for NativeGraph evaluation node records.
///
/// Rows use the same default metric projection and compact JSONL serialization as
/// [`crate::records::writers::write_records_jsonl`]. The file is opened eagerly so
/// an evaluation with no completed nodes still leaves an empty artifact. Record
/// append is reachable by the runtime crate that drives node execution, while
/// cloned handles share one coordinator-local writer.
#[derive(Clone)]
pub struct EvalNodeRecordArtifact {
    inner: Arc<Mutex<EvalNodeRecordWriter>>,
    destination: String,
}

struct EvalNodeRecordWriter {
    writer: BufWriter<File>,
    metrics: MetricsConfig,
}

impl EvalNodeRecordArtifact {
    /// Open (truncating) the node-record artifact and create its parent directory.
    pub fn open(path: &Path) -> Result<Self> {
        let destination = path
            .file_name()
            .and_then(|name| name.to_str())
            .filter(|name| !name.is_empty())
            .unwrap_or("node records")
            .to_owned();
        Ok(Self {
            inner: Arc::new(Mutex::new(EvalNodeRecordWriter {
                writer: create_export_file(path, "native eval node record export")?,
                metrics: MetricsConfig::default(),
            })),
            destination,
        })
    }

    /// Sanitized destination label suitable for public error context.
    pub fn destination(&self) -> &str {
        &self.destination
    }

    /// Append and flush one completed node record using the suite record-row
    /// projection (typed error classification without provider free-form text;
    /// see [`write_suite_record_jsonl_row`]).
    pub fn append(&self, captured: &CapturedRecord) -> Result<()> {
        self.append_with(|writer, metrics| {
            write_suite_record_jsonl_row(
                writer,
                captured,
                metrics,
                false,
                &OutputsWallClock::Virtual,
            )
        })
    }

    /// Append and flush an already-projected typed suite row.
    pub fn append_row(&self, row: &crate::records::writers::EvalRunRecordRow) -> Result<()> {
        self.append_with(|writer, _metrics| row.write(writer))
    }

    fn append_with(
        &self,
        write: impl FnOnce(&mut dyn Write, &MetricsConfig) -> Result<()>,
    ) -> Result<()> {
        let mut inner = self.inner.lock().map_err(|_| {
            anyhow::anyhow!("eval node record writer lock poisoned by a panicked writer")
        })?;
        let EvalNodeRecordWriter { writer, metrics } = &mut *inner;
        // `include_trace` is `false`: no `trace_data` is projected, so the wall
        // clock the rich projection would read is never observed — Virtual is
        // the honest "no projection" value here.
        write(writer, metrics).context("writing eval node record export row")?;
        writer
            .flush()
            .context("flushing eval node record export row")
    }

    /// Flush all appended rows. Repeated calls are harmless.
    pub fn finish(&self) -> Result<()> {
        self.inner
            .lock()
            .map_err(|_| {
                anyhow::anyhow!("eval node record writer lock poisoned by a panicked writer")
            })?
            .writer
            .flush()
            .context("flushing eval node record export")
    }
}

/// Completed per-format appends before final flush or durability. A later-format
/// failure preserves these counts, but never counts a partially written failing row.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RecordArtifactRows {
    /// Canonical metric JSONL rows.
    pub records: u64,
    /// Raw exchange JSONL rows.
    pub raw: u64,
    /// Nonempty CSV metric/error rows.
    pub csv: u64,
    /// Native output entries spooled across profiling and warmup phases.
    pub outputs: u64,
    /// Parquet rows accepted into the row-group buffer.
    pub parquet: u64,
    /// Enabled JSONL rows intentionally filtered by policy or empty projection.
    pub records_filtered: u64,
    /// Enabled CSV rows intentionally filtered by policy or empty projection.
    pub csv_filtered: u64,
    /// Enabled Parquet rows intentionally filtered by context-overflow policy.
    pub parquet_filtered: u64,
}

/// A failed record append with the completed prefix of per-format row counts.
/// The failing format may contain partial bytes; neither flush nor durability is
/// acknowledged by this prefix.
#[derive(Debug)]
pub struct RecordArtifactWriteError {
    /// Rows fully appended before the failing operation.
    pub rows: RecordArtifactRows,
    /// The actual serialization, creation or append failure.
    pub cause: anyhow::Error,
}

impl std::fmt::Display for RecordArtifactWriteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:#}", self.cause)
    }
}

impl std::error::Error for RecordArtifactWriteError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.cause.as_ref())
    }
}

/// A run-held lane that streams enabled per-record artifacts one row at a time.
///
/// Built once (when the exact-fold path requests any of records/raw/CSV/outputs,
/// or the per-record Parquet sidecar), fed
/// [`Self::write`] per completed record, and flushed with [`Self::finish`] at run
/// end. Each writer is optional; a `None` slot is an artifact the run did not
/// request.
pub struct RecordArtifactLane {
    records: Option<RefCell<BufWriter<File>>>,
    records_path: Option<PathBuf>,
    raw: Option<RefCell<BufWriter<File>>>,
    raw_path: Option<PathBuf>,
    /// Run-origin UTC mapping for raw metadata epoch timestamps, bundled with
    /// the raw destination so a raw-only run still dates its rows.
    raw_wall_clock: OutputsWallClock,
    csv: Option<RefCell<CsvLaneWriter>>,
    /// Native outputs spool: each completed record's pretty entry is appended in
    /// arrival order, then the fold drops its response text. `None` when no
    /// `outputs.json` artifact is requested.
    outputs: Option<RefCell<OutputsLaneWriter>>,
    /// Held-open incremental Parquet writer: each completed record's wide
    /// row is buffered and flushed as a bounded row group, so the columnar sidecar
    /// streams without retaining every record. `None` when no Parquet artifact is
    /// requested.
    parquet: RefCell<Option<(StreamingPerRecordParquetWriter, OutputsWallClock)>>,
    include_trace: bool,
    /// Run-origin UTC mapping for JSONL metadata and optional rich traces.
    /// Virtual clocks never fabricate epoch instants; trace capture does not
    /// control metadata dating. The Parquet writer carries its own mapping.
    records_wall_clock: OutputsWallClock,
    /// The run's explicit profile artifact contract: the selected AgentX
    /// 1.0.12 contract omits non-2xx bodies from raw rows (the pinned oracle's
    /// error-record population); the native contract retains them.
    profile_contract: ProfileArtifactContract,
}

impl RecordArtifactLane {
    /// Build the lane from the resolved artifact paths, opening records/raw JSONL
    /// staging writers eagerly (matching the batch writers, so finishing an empty run
    /// still publishes an empty file) and deferring the CSV staging file to its
    /// first non-skipped row. Returns `None` when no lane artifact is requested, so a
    /// caller need not special-case the empty lane. The `records` bundle carries the
    /// wall clock its metadata and rich `trace_data` projections need, exactly as
    /// `raw` and `outputs` bundle their own — a writer never holds a path without
    /// its clock. The lane is uniquely owned; consumers that actually share it
    /// choose local Rc custody.
    #[allow(
        clippy::too_many_arguments,
        reason = "independent artifact destinations share one explicit projection policy"
    )]
    pub fn new(
        records: Option<RecordArtifact>,
        raw: Option<RecordArtifact>,
        csv_path: Option<PathBuf>,
        records_parquet_path: Option<RecordArtifact>,
        outputs: Option<OutputsArtifact>,
        include_trace: bool,
        metric_policy: RecordMetricPolicy,
        profile_contract: ProfileArtifactContract,
    ) -> Result<Option<Self>> {
        let any_parquet = records_parquet_path.is_some();
        if records.is_none()
            && raw.is_none()
            && csv_path.is_none()
            && outputs.is_none()
            && !any_parquet
        {
            return Ok(None);
        }
        // With no records writer the wall clock is never read; Virtual is the honest
        // "no projection" placeholder for that slot.
        let records_wall_clock = records
            .as_ref()
            .map(|artifact| artifact.wall_clock)
            .unwrap_or(OutputsWallClock::Virtual);
        let raw_wall_clock = raw
            .as_ref()
            .map(|artifact| artifact.wall_clock)
            .unwrap_or(OutputsWallClock::Virtual);
        let records_path = records.as_ref().map(|artifact| artifact.path.clone());
        let raw_path = raw.as_ref().map(|artifact| artifact.path.clone());
        let records = records
            .map(|artifact| create_staged_export_file(&artifact.path, "native record export"))
            .transpose()?
            .map(RefCell::new);
        let raw = raw
            .map(|artifact| create_staged_export_file(&artifact.path, "native raw record export"))
            .transpose()?
            .map(RefCell::new);
        let csv = csv_path.map(|path| {
            RefCell::new(CsvLaneWriter {
                path,
                include_trace,
                columns: record_metric_columns(metric_policy),
                writer: None,
                poisoned: false,
            })
        });
        // Outputs use a private spool and publish on finish; an empty run still
        // leaves a valid document with empty data and warmup arrays.
        let outputs = outputs
            .map(|artifact| OutputsLaneWriter::create(&artifact.path, artifact.wall_clock))
            .transpose()?
            .map(RefCell::new);
        // The Parquet writer defers file creation to its first row (matching the
        // batch writer's empty-rows-no-file contract), so it is built here without
        // touching the filesystem.
        let parquet = RefCell::new(records_parquet_path.map(|artifact| {
            (
                StreamingPerRecordParquetWriter::new(
                    artifact.path,
                    record_metric_columns(metric_policy),
                    include_trace,
                    DEFAULT_ROW_GROUP_ROWS,
                ),
                artifact.wall_clock,
            )
        }));
        Ok(Some(Self {
            records,
            records_path,
            raw,
            raw_path,
            raw_wall_clock,
            csv,
            outputs,
            parquet,
            include_trace,
            records_wall_clock,
            profile_contract,
        }))
    }

    /// Whether the JSONL writer consumes canonical per-record metric values.
    pub fn has_records_writer(&self) -> bool {
        self.records.is_some()
    }

    /// Append one completed record's row to each enabled artifact. The caller drops
    /// the record afterward.
    pub fn write(
        &self,
        captured: &CapturedRecord,
        config: &MetricsConfig,
    ) -> std::result::Result<RecordArtifactRows, RecordArtifactWriteError> {
        self.write_with_record_values(captured, config, None)
    }

    /// Append artifacts using values projected by the authoritative exact fold.
    /// `Some(empty)` suppresses isolated ingestion; only `None` selects fallback.
    /// Other formats retain their canonical projections and completed-prefix receipts.
    pub fn write_with_record_values(
        &self,
        captured: &CapturedRecord,
        config: &MetricsConfig,
        values: Option<&aiperf_core::model::metrics::accumulator::RecordMetricValues>,
    ) -> std::result::Result<RecordArtifactRows, RecordArtifactWriteError> {
        let mut rows = RecordArtifactRows::default();
        // `Some(empty)` is the exact fold reporting that this record has no
        // applicable per-record metric, which suppresses isolated ingestion.
        // It is not "no JSONL row": an errored record still writes its error
        // row, because `records.rs` skips only when the metrics and the error
        // are both absent. The CSV, Parquet and `outputs.json`
        // lowerings keep their canonical fallback projection, so they must see
        // `None` rather than an empty projection: an empty projection would
        // skip a row the batch writer emits, and the two must stay
        // byte-identical for the same record.
        let artifact_values = values.filter(|values| !values.is_empty());
        let result = (|| -> Result<()> {
            let records_side = crate::records::writers::is_records_side(captured);
            if records_side && let Some(records) = &self.records {
                let mut writer = records.borrow_mut();
                let emitted = match values {
                    Some(values) => crate::records::writers::write_record_jsonl_row_with_values(
                        &mut *writer,
                        captured,
                        config,
                        self.include_trace,
                        &self.records_wall_clock,
                        values,
                    ),
                    None => write_record_jsonl_row(
                        &mut *writer,
                        captured,
                        config,
                        self.include_trace,
                        &self.records_wall_clock,
                    ),
                }
                .context("streaming record export row")?;
                rows.records = u64::from(emitted);
                rows.records_filtered = 1 - rows.records;
            } else if self.records.is_some() {
                rows.records_filtered = 1;
            }
            if let Some(raw) = &self.raw {
                write_raw_record_jsonl_row(
                    &mut *raw.borrow_mut(),
                    captured,
                    self.profile_contract,
                    &self.raw_wall_clock,
                )
                .context("streaming raw record export row")?;
                rows.raw = 1;
            }
            if records_side && let Some(csv) = &self.csv {
                rows.csv = u64::from(csv.borrow_mut().write(captured, config, artifact_values)?);
                rows.csv_filtered = 1 - rows.csv;
            } else if self.csv.is_some() {
                rows.csv_filtered = 1;
            }
            if let Some(outputs) = &self.outputs {
                outputs
                    .borrow_mut()
                    .write(captured, config, artifact_values)?;
                rows.outputs = 1;
            }
            if let Some((parquet, wall_clock)) = self.parquet.borrow_mut().as_mut() {
                if records_side {
                    parquet
                        .push(per_record_parquet_row_with_values(
                            captured,
                            config,
                            self.include_trace,
                            wall_clock,
                            artifact_values,
                        ))
                        .context("streaming per-record parquet row")?;
                    rows.parquet = 1;
                } else {
                    rows.parquet_filtered = 1;
                }
            }
            Ok(())
        })();
        result
            .map(|()| rows)
            .map_err(|cause| RecordArtifactWriteError { rows, cause })
    }

    /// Flush and publish every open writer at run end. A CSV that never saw a
    /// non-skipped row has no staged file, so finish removes any previous generation.
    pub fn finish(&self) -> Result<()> {
        self.finish_with_authorization(|| Ok(()))
    }

    /// Finish with a final commit-authorization fence for native outputs.
    pub fn finish_with_authorization(&self, authorize: impl FnOnce() -> Result<()>) -> Result<()> {
        if let (Some(records), Some(path)) = (&self.records, &self.records_path) {
            publish_staged_record_writer(path, "native record export", &mut records.borrow_mut())?;
        }
        if let (Some(raw), Some(path)) = (&self.raw, &self.raw_path) {
            publish_staged_record_writer(path, "native raw record export", &mut raw.borrow_mut())?;
        }
        if let Some(csv) = &self.csv {
            csv.borrow_mut().finish()?;
        }
        if let Some(outputs) = &self.outputs {
            outputs.borrow_mut().finish_with_authorization(authorize)?;
        }
        // `StreamingPerRecordParquetWriter::finish` consumes the writer (closing the
        // Arrow file footer), so take it out of the cell. A writer that saw no row
        // has no staged file and removes any previous generation.
        if let Some((parquet, _)) = self.parquet.borrow_mut().take() {
            parquet
                .finish()
                .context("finalizing streaming per-record parquet")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::records::writers::test_outputs_wall_clock;
    use crate::records::writers::{
        write_raw_records_jsonl, write_records_csv, write_records_jsonl,
    };
    use aiperf_core::model::exchange::measure::RequestRecord;
    use aiperf_core::model::exchange::measure::Response;
    use aiperf_core::model::exchange::measure::RichTraceData;
    use aiperf_core::model::exchange::measure::SseMessage;
    use aiperf_core::model::exchange::measure::TraceData;
    use aiperf_core::model::metrics::accumulator::MetricsConfig;
    use aiperf_core::model::metrics::captured::{CapturedHttpExchange, CapturedModelOutput};
    use aiperf_core::model::metrics::{Phase, RecordIngest, TokenCounts};
    use uuid::Uuid;

    use super::*;

    #[test]
    fn later_csv_error_preserves_completed_jsonl_prefix() {
        let root = tempfile::tempdir().unwrap();
        let blocked = root.path().join("blocked");
        std::fs::write(&blocked, b"foreign file").unwrap();
        let config = MetricsConfig::default();
        let lane = RecordArtifactLane::new(
            Some(RecordArtifact {
                path: root.path().join("records.jsonl"),
                wall_clock: OutputsWallClock::Virtual,
            }),
            None,
            Some(blocked.join("records.csv")),
            None,
            None,
            false,
            RecordMetricPolicy::of(&config),
            ProfileArtifactContract::Native,
        )
        .unwrap()
        .unwrap();
        let captured = sample_records().pop().unwrap();
        let error = lane.write(&captured, &config).unwrap_err();
        assert_eq!(error.rows.records, 1);
        assert_eq!(error.rows.records_filtered, 0);
        assert_eq!(error.rows.csv, 0);
        assert_eq!(error.rows.csv_filtered, 0);
        assert!(error.to_string().contains("records CSV export directory"));
        lane.finish().unwrap();
        let mut expected = Vec::new();
        assert!(
            write_record_jsonl_row(
                &mut expected,
                &captured,
                &config,
                false,
                &OutputsWallClock::Virtual
            )
            .unwrap()
        );
        assert_eq!(
            std::fs::read(root.path().join("records.jsonl")).unwrap(),
            expected
        );
        assert_eq!(std::fs::read(&blocked).unwrap(), b"foreign file");
    }

    #[test]
    fn emitted_row_receipts_preserve_metric_empty_filtering() {
        let root = tempfile::tempdir().unwrap();
        let config = MetricsConfig::default();
        let lane = RecordArtifactLane::new(
            Some(RecordArtifact {
                path: root.path().join("records.jsonl"),
                wall_clock: OutputsWallClock::Virtual,
            }),
            None,
            Some(root.path().join("records.csv")),
            None,
            None,
            false,
            RecordMetricPolicy::of(&config),
            ProfileArtifactContract::Native,
        )
        .unwrap()
        .unwrap();
        let mut captured = CapturedRecord {
            uuid: Uuid::from_u128(1),
            x_correlation_id: "empty".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest: RecordIngest::minimal(0, 10, Phase::Profiling),
        };
        let mut bytes = Vec::new();
        assert!(
            !write_record_jsonl_row(
                &mut bytes,
                &captured,
                &config,
                false,
                &OutputsWallClock::Virtual
            )
            .unwrap()
        );
        assert!(bytes.is_empty());
        let empty = lane.write(&captured, &config).unwrap();
        assert_eq!(empty.records, 0);
        assert_eq!(empty.records_filtered, 1);
        assert_eq!(empty.csv, 0);
        assert_eq!(empty.csv_filtered, 1);
        lane.finish().unwrap();
        assert!(
            std::fs::read(root.path().join("records.jsonl"))
                .unwrap()
                .is_empty()
        );
        assert!(!root.path().join("records.csv").exists());

        captured.ingest.tokens.input = Some(8);
        captured.ingest.tokens.output = Some(3);
        captured.ingest.first_token_ns = Some(3);
        captured.ingest.last_content_ns = Some(10);
        captured.ingest.set_token_arrivals(&[3, 6, 10]);
        assert_eq!(
            aiperf_core::model::metrics::outcome::Outcome::of_record(&captured.ingest),
            aiperf_core::model::metrics::outcome::Outcome::Complete,
        );
        assert!(
            write_record_jsonl_row(
                &mut bytes,
                &captured,
                &config,
                false,
                &OutputsWallClock::Virtual
            )
            .unwrap()
        );
        assert!(!bytes.is_empty());
        let emitted = lane.write(&captured, &config).unwrap();
        assert_eq!(emitted.records, 1);
        assert_eq!(emitted.records_filtered, 0);
        assert_eq!(emitted.csv, 1);
        assert_eq!(emitted.csv_filtered, 0);
        lane.finish().unwrap();
        assert_eq!(
            std::fs::read(root.path().join("records.jsonl")).unwrap(),
            bytes
        );
        assert_eq!(
            std::fs::read_to_string(root.path().join("records.csv"))
                .unwrap()
                .lines()
                .count(),
            2
        );
    }

    /// A representative mixed record slice: a normal streaming success carrying a raw
    /// HTTP exchange and a retained rich trace (so the `include_trace` runs exercise
    /// the rich `trace_data` projection through the wall clock, not just the compact
    /// one), plus a cancelled request (HTTP 499, error triple populated).
    fn sample_records() -> Vec<CapturedRecord> {
        let mut ok = RecordIngest::minimal(1_000_000, 11_000_000, Phase::Profiling);
        ok.session_num = 7;
        ok.turn_index = 0;
        ok.first_token_ns = Some(6_000_000);
        ok.set_token_arrivals(&[6_000_000, 8_000_000, 11_000_000]);
        ok.tokens = TokenCounts {
            input: Some(8),
            output: Some(3),
            requested_output: Some(3),
            ..TokenCounts::default()
        };
        // Run-origin-relative rich trace, exactly as the observer's rebase leaves it.
        ok.trace_data = Some(Box::new(RichTraceData {
            trace: TraceData {
                connection_pool_wait_start_ns: Some(200_000),
                connection_pool_wait_end_ns: Some(500_000),
                tcp_connect_start_ns: Some(500_000),
                tcp_connect_end_ns: Some(900_000),
                request_send_start_ns: Some(1_000_000),
                request_headers_sent_ns: Some(1_100_000),
                request_send_end_ns: Some(1_200_000),
                request_chunks_count: 1,
                request_bytes_total: 42,
                request_chunks: vec![(1_200_000, 42)],
                response_status_code: Some(200),
                response_receive_start_ns: Some(6_000_000),
                response_headers_received_ns: Some(5_900_000),
                response_chunks_count: 2,
                response_bytes_total: 7,
                response_chunks: vec![(6_000_000, 2), (11_000_000, 5)],
                response_receive_end_ns: Some(11_000_000),
                ..TraceData::default()
            },
            request_headers: Some(BTreeMap::from([(
                "authorization".into(),
                "[REDACTED]".into(),
            )])),
            response_headers: Some(BTreeMap::from([(
                "content-type".into(),
                "text/event-stream".into(),
            )])),
        }));
        let payload = br#"{"model":"m","messages":[]}"#.to_vec();
        let transport = RequestRecord {
            start_ns: 1_000_000,
            end_ns: Some(11_000_000),
            request_headers: BTreeMap::from([
                ("Authorization".into(), "Bearer super-secret".into()),
                ("X-Custom-Tracking".into(), "trace-123".into()),
            ]),
            status: Some(200),
            response_headers: BTreeMap::from([("content-type".into(), "text/event-stream".into())]),
            responses: vec![
                Response::Sse(SseMessage::parse(
                    "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}",
                    6_000_000,
                )),
                Response::Sse(SseMessage::parse("data: [DONE]", 11_000_000)),
            ],
            ..RequestRecord::default()
        };
        let success = CapturedRecord {
            uuid: Uuid::from_u128(7),
            x_correlation_id: "session-7".into(),
            output: CapturedModelOutput::from_parts("hi", None),
            raw: Some(CapturedHttpExchange {
                request_payload: payload.clone().into(),
                record: transport,
            }),
            ingest: ok,
        };

        let mut cancel = RecordIngest::minimal(1_000_000, 5_000_000, Phase::Profiling);
        cancel.session_num = 3;
        cancel.turn_index = 0;
        cancel.canceled = true;
        cancel.tokens.input = Some(128);
        let cancelled = CapturedRecord {
            uuid: Uuid::from_u128(3),
            x_correlation_id: "session-3".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest: cancel,
        };

        // The lane appends records as they arrive, which in production is
        // completion order (transport terminal ascending); the batch writers
        // sort into that same order. The cancelled record ends first (5 ms vs
        // 11 ms), so it arrives first.
        vec![cancelled, success]
    }

    #[test]
    fn jsonl_receipts_filter_empty_rows_and_require_committed_newlines() {
        struct RejectNewline(Vec<u8>);

        impl std::io::Write for RejectNewline {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                if bytes == b"\n" {
                    return Err(std::io::Error::other("fixture newline failure"));
                }
                self.0.extend_from_slice(bytes);
                Ok(bytes.len())
            }

            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let config = MetricsConfig::default();
        let mut captured = sample_records().remove(1);
        let mut accumulator = crate::metrics::MetricsAccumulator::with_config(config.clone());
        let values = accumulator
            .process_record_and_project_values(&captured.ingest)
            .expect("successful row projection");
        for projected in [false, true] {
            let write = |writer: &mut dyn std::io::Write| {
                if projected {
                    crate::records::writers::write_record_jsonl_row_with_values(
                        writer,
                        &captured,
                        &config,
                        false,
                        &test_outputs_wall_clock(),
                        &values,
                    )
                } else {
                    write_record_jsonl_row(
                        writer,
                        &captured,
                        &config,
                        false,
                        &test_outputs_wall_clock(),
                    )
                }
            };
            let mut committed = Vec::new();
            assert!(write(&mut committed).unwrap());
            assert_eq!(committed.last(), Some(&b'\n'));
            let mut rejected = RejectNewline(Vec::new());
            assert!(write(&mut rejected).is_err());
            serde_json::from_slice::<serde_json::Value>(&rejected.0)
                .expect("serialization completed before the newline failure");
        }

        captured.ingest.is_prewarm = true;
        let mut filtered = Vec::new();
        assert!(
            !write_record_jsonl_row(
                &mut filtered,
                &captured,
                &config,
                false,
                &test_outputs_wall_clock(),
            )
            .unwrap()
        );
        assert!(
            !crate::records::writers::write_record_jsonl_row_with_values(
                &mut filtered,
                &captured,
                &config,
                false,
                &test_outputs_wall_clock(),
                &Vec::new(),
            )
            .unwrap()
        );
        assert!(filtered.is_empty());
    }

    #[test]
    fn exact_row_values_preserve_streaming_jsonl_bytes_and_fallback_modes() {
        use crate::metrics::MetricsAccumulator;
        use aiperf_core::model::metrics::MetricsStorageMode;
        use aiperf_core::model::metrics::capabilities::Capabilities;

        let root = tempfile::tempdir().unwrap();
        for capabilities in [Capabilities::empty(), Capabilities::all()] {
            for visibility in 0..8 {
                for gaps in [0, 1, 650, 1000, 4000] {
                    for (mode, storage_mode) in [
                        MetricsStorageMode::Exact,
                        MetricsStorageMode::Sketch { compression: 100.0 },
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let config = MetricsConfig {
                            storage_mode,
                            run_capabilities: capabilities,
                            visibility: MetricVisibility {
                                dev_mode: visibility & 1 != 0,
                                show_internal_metrics: visibility & 2 != 0,
                                show_experimental_metrics: visibility & 4 != 0,
                            },
                            ..MetricsConfig::default()
                        };
                        let directory = root.path().join(format!(
                            "{}-{visibility}-{gaps}-{mode}",
                            capabilities.bits()
                        ));
                        let baseline_path = directory.join("baseline.jsonl");
                        let projected_path = directory.join("projected.jsonl");
                        let lane = |path: PathBuf| {
                            RecordArtifactLane::new(
                                Some(RecordArtifact {
                                    path,
                                    wall_clock: test_outputs_wall_clock(),
                                }),
                                None,
                                None,
                                None,
                                None,
                                true,
                                RecordMetricPolicy::of(&config),
                                ProfileArtifactContract::Native,
                            )
                            .unwrap()
                            .unwrap()
                        };
                        let baseline = lane(baseline_path.clone());
                        let projected = lane(projected_path.clone());
                        let mut records = sample_records();
                        records.reverse();
                        records[0].ingest.request_index = Some(7);
                        records[1].ingest.request_index = Some(1);
                        let arrivals: Vec<_> = (0..=gaps)
                            .map(|gap| 6_000_000 + gap as i64 * 1000)
                            .collect();
                        records[0].ingest.set_token_arrivals(&arrivals);
                        let mut sparse = records[1].clone();
                        sparse.ingest =
                            RecordIngest::minimal(12_000_000, 13_000_000, Phase::Profiling);
                        sparse.ingest.request_index = Some(9);
                        records.push(sparse);
                        let mut prewarm = records[0].clone();
                        prewarm.ingest.is_prewarm = true;
                        records.push(prewarm);
                        let mut skipped = records[0].clone();
                        skipped.ingest.context_overflow_skip = true;
                        records.push(skipped);
                        let mut accumulator = MetricsAccumulator::with_config(config.clone());
                        accumulator.prepare_request_slots(12);
                        for record in &records {
                            let values =
                                accumulator.process_record_and_project_values(&record.ingest);
                            let ordinary_rows = baseline.write(record, &config).unwrap();
                            let projected_rows = projected
                                .write_with_record_values(record, &config, values.as_ref())
                                .unwrap();
                            assert_eq!(ordinary_rows, projected_rows);
                        }
                        baseline.finish().unwrap();
                        projected.finish().unwrap();
                        assert_eq!(
                            std::fs::read(baseline_path).unwrap(),
                            std::fs::read(projected_path).unwrap(),
                            "caps={capabilities:?} visibility={visibility} gaps={gaps} mode={mode}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn exact_row_values_preserve_every_streaming_artifact_byte_for_byte() {
        use crate::metrics::MetricsAccumulator;

        // The graph exact-fold path now threads the fold's projection through
        // every lane writer. Each lowering must still emit exactly the bytes the
        // fallback projection produced, including for errored, canceled,
        // prewarm, and skipped records.
        let root = tempfile::tempdir().unwrap();
        let config = MetricsConfig::default();
        let mut records = sample_records();
        let mut errored = records[0].clone();
        errored.ingest.errored = true;
        records.push(errored);
        let mut canceled = records[0].clone();
        canceled.ingest.canceled = true;
        records.push(canceled);
        let mut prewarm = records[0].clone();
        prewarm.ingest.is_prewarm = true;
        records.push(prewarm);
        let mut skipped = records[0].clone();
        skipped.ingest.context_overflow_skip = true;
        records.push(skipped);
        for (index, record) in records.iter_mut().enumerate() {
            record.ingest.request_index = Some(index);
        }

        let baseline_dir = root.path().join("baseline");
        let projected_dir = root.path().join("projected");
        std::fs::create_dir_all(&baseline_dir).unwrap();
        std::fs::create_dir_all(&projected_dir).unwrap();
        let lane = |directory: &Path| {
            RecordArtifactLane::new(
                Some(RecordArtifact {
                    path: directory.join("records.jsonl"),
                    wall_clock: test_outputs_wall_clock(),
                }),
                None,
                Some(directory.join("records.csv")),
                Some(RecordArtifact {
                    path: directory.join("records.parquet"),
                    wall_clock: test_outputs_wall_clock(),
                }),
                Some(OutputsArtifact {
                    path: directory.join("outputs.json"),
                    wall_clock: test_outputs_wall_clock(),
                }),
                true,
                RecordMetricPolicy::of(&config),
                ProfileArtifactContract::Native,
            )
            .unwrap()
            .unwrap()
        };
        let baseline = lane(&baseline_dir);
        let projected = lane(&projected_dir);
        let mut accumulator = MetricsAccumulator::with_config(config.clone());
        accumulator.prepare_request_slots(records.len());
        for record in &records {
            let values = accumulator.process_record_and_project_values(&record.ingest);
            baseline.write(record, &config).unwrap();
            projected
                .write_with_record_values(record, &config, values.as_ref())
                .unwrap();
        }
        baseline.finish().unwrap();
        projected.finish().unwrap();

        for name in [
            "records.jsonl",
            "records.csv",
            "outputs.json",
            "records.parquet",
        ] {
            let baseline_path = baseline_dir.join(name);
            if !baseline_path.exists() {
                continue;
            }
            assert_eq!(
                std::fs::read(&baseline_path).unwrap(),
                std::fs::read(projected_dir.join(name)).unwrap(),
                "{name} must be byte-identical with fold-projected values"
            );
        }
    }

    #[test]
    fn empty_exact_row_values_do_not_trigger_isolated_ingestion() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("records.jsonl");
        let config = MetricsConfig::default();
        let lane = RecordArtifactLane::new(
            Some(RecordArtifact {
                path: path.clone(),
                wall_clock: test_outputs_wall_clock(),
            }),
            None,
            None,
            None,
            None,
            false,
            RecordMetricPolicy::of(&config),
            ProfileArtifactContract::Native,
        )
        .unwrap()
        .unwrap();
        let records = sample_records();
        let rows = lane
            .write_with_record_values(&records[1], &config, Some(&Vec::new()))
            .unwrap();
        assert_eq!(rows.records, 0);
        assert_eq!(rows.records_filtered, 1);
        lane.finish().unwrap();
        assert!(std::fs::read(path).unwrap().is_empty());
    }

    /// Drive a record slice through the lane, one `write` per record then `finish`.
    fn drive_lane(
        dir: &Path,
        records: &[CapturedRecord],
        include_trace: bool,
        config: &MetricsConfig,
    ) {
        let lane = RecordArtifactLane::new(
            Some(RecordArtifact {
                path: dir.join("profile_export.jsonl"),
                wall_clock: test_outputs_wall_clock(),
            }),
            Some(RecordArtifact {
                path: dir.join("profile_export_raw.jsonl"),
                wall_clock: test_outputs_wall_clock(),
            }),
            Some(dir.join("profile_export_records.csv")),
            None,
            None,
            include_trace,
            RecordMetricPolicy::of(config),
            ProfileArtifactContract::Native,
        )
        .unwrap()
        .expect("lane requested three artifacts");
        for captured in records {
            lane.write(captured, config).unwrap();
        }
        lane.finish().unwrap();
    }

    /// Write the same slice through the batch writers.
    fn drive_batch(
        dir: &Path,
        records: &[CapturedRecord],
        include_trace: bool,
        config: &MetricsConfig,
    ) {
        write_records_jsonl(
            &dir.join("profile_export.jsonl"),
            records,
            config,
            include_trace,
            &test_outputs_wall_clock(),
        )
        .unwrap();
        write_raw_records_jsonl(
            &dir.join("profile_export_raw.jsonl"),
            records,
            ProfileArtifactContract::Native,
            &test_outputs_wall_clock(),
        )
        .unwrap();
        write_records_csv(
            &dir.join("profile_export_records.csv"),
            records,
            config,
            include_trace,
        )
        .unwrap();
    }

    fn read_opt(path: &Path) -> Option<Vec<u8>> {
        std::fs::read(path).ok()
    }

    fn assert_lane_matches_batch(include_trace: bool) {
        let config = MetricsConfig::default();
        let records = sample_records();

        let lane_dir = tempfile::tempdir().unwrap();
        let batch_dir = tempfile::tempdir().unwrap();
        drive_lane(lane_dir.path(), &records, include_trace, &config);
        drive_batch(batch_dir.path(), &records, include_trace, &config);

        for name in [
            "profile_export.jsonl",
            "profile_export_raw.jsonl",
            "profile_export_records.csv",
        ] {
            let lane_bytes = read_opt(&lane_dir.path().join(name));
            let batch_bytes = read_opt(&batch_dir.path().join(name));
            assert_eq!(
                lane_bytes, batch_bytes,
                "lane vs batch mismatch for {name} (include_trace={include_trace})"
            );
        }
        // The mixed slice always yields at least one non-skipped CSV row, so the CSV
        // file exists in both.
        assert!(lane_dir.path().join("profile_export_records.csv").exists());
    }

    /// A failed append exposes neither the raw destination path nor record
    /// content: the writer's error context is fixed text, and the sanitized
    /// file-name label from `destination()` is the only caller-safe identity.
    #[cfg(unix)]
    #[test]
    fn eval_node_record_append_failure_exposes_neither_raw_path_nor_record_content() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("full");
        let artifact = EvalNodeRecordArtifact::open(&path).unwrap();
        // Opening /dev/full directly is permission-dependent on macOS. Replace
        // only the writer with a read-only handle so append fails identically on
        // every Unix host, after the real artifact open has succeeded.
        artifact.inner.lock().unwrap().writer = BufWriter::new(File::open("/dev/null").unwrap());
        let mut record = sample_records().into_iter().next().unwrap();
        record.x_correlation_id = "private-model-output-marker".to_owned();
        let error = artifact
            .append(&record)
            .expect_err("the failing destination rejects the row");
        let message = format!("{error:#}");
        assert!(
            !message.contains(path.to_str().unwrap()),
            "error omits the raw destination path: {message}"
        );
        assert!(
            !message.contains("private-model-output-marker"),
            "error omits raw record content: {message}"
        );
        assert_eq!(artifact.destination(), "full");
    }

    #[test]
    fn eval_node_record_artifact_is_owned_and_movable() {
        fn assert_send<T: Send>() {}
        assert_send::<EvalNodeRecordArtifact>();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("moved-records.jsonl");
        let artifact = EvalNodeRecordArtifact::open(&path).unwrap();
        std::thread::spawn(move || {
            for record in sample_records() {
                artifact.append(&record).unwrap();
            }
            artifact.finish().unwrap();
        })
        .join()
        .unwrap();
        assert_eq!(std::fs::read_to_string(path).unwrap().lines().count(), 2);
    }

    #[test]
    fn eval_node_record_artifact_matches_canonical_jsonl_rows() {
        let records = sample_records();
        let dir = tempfile::tempdir().unwrap();
        let artifact_path = dir.path().join("eval-node-records.jsonl");
        let canonical_path = dir.path().join("canonical-records.jsonl");

        let artifact = EvalNodeRecordArtifact::open(&artifact_path).unwrap();
        for record in &records {
            artifact.append(record).unwrap();
        }
        artifact.finish().unwrap();
        artifact.finish().unwrap();

        write_records_jsonl(
            &canonical_path,
            &records,
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
        )
        .unwrap();

        let parse_rows = |path: &Path| -> Vec<serde_json::Value> {
            std::fs::read_to_string(path)
                .unwrap()
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect()
        };
        let artifact_rows = parse_rows(&artifact_path);
        let canonical_rows = parse_rows(&canonical_path);
        assert_eq!(artifact_rows.len(), 2);
        assert_eq!(artifact_rows, canonical_rows);
    }

    #[test]
    fn lane_matches_batch_without_trace() {
        assert_lane_matches_batch(false);
    }

    #[test]
    fn lane_matches_batch_with_trace() {
        assert_lane_matches_batch(true);
    }

    #[test]
    fn empty_slice_matches_batch_and_leaves_no_csv() {
        let config = MetricsConfig::default();
        let records: Vec<CapturedRecord> = Vec::new();

        let lane_dir = tempfile::tempdir().unwrap();
        let batch_dir = tempfile::tempdir().unwrap();
        drive_lane(lane_dir.path(), &records, false, &config);
        drive_batch(batch_dir.path(), &records, false, &config);

        // JSONL writers create an (empty) file eagerly in both paths.
        for name in ["profile_export.jsonl", "profile_export_raw.jsonl"] {
            let lane_bytes = read_opt(&lane_dir.path().join(name));
            let batch_bytes = read_opt(&batch_dir.path().join(name));
            assert_eq!(
                lane_bytes,
                Some(Vec::new()),
                "{name} should be an empty file"
            );
            assert_eq!(lane_bytes, batch_bytes, "lane vs batch mismatch for {name}");
        }
        // An all-skipped (here: empty) CSV writes no file in either path.
        assert!(
            !lane_dir.path().join("profile_export_records.csv").exists(),
            "lane must not create a CSV with no rows"
        );
        assert!(!batch_dir.path().join("profile_export_records.csv").exists());
    }

    #[test]
    fn new_returns_none_when_no_artifact_requested() {
        assert!(
            RecordArtifactLane::new(
                None,
                None,
                None,
                None,
                None,
                false,
                RecordMetricPolicy::default(),
                ProfileArtifactContract::Native,
            )
            .unwrap()
            .is_none()
        );
    }

    #[test]
    fn csv_only_lane_writes_only_csv() {
        let config = MetricsConfig::default();
        let records = sample_records();
        let dir = tempfile::tempdir().unwrap();
        let lane = RecordArtifactLane::new(
            None,
            None,
            Some(dir.path().join("profile_export_records.csv")),
            None,
            None,
            false,
            RecordMetricPolicy::of(&config),
            ProfileArtifactContract::Native,
        )
        .unwrap()
        .expect("csv artifact requested");
        for captured in &records {
            lane.write(captured, &config).unwrap();
        }
        lane.finish().unwrap();

        assert!(dir.path().join("profile_export_records.csv").exists());
        assert!(!dir.path().join("profile_export.jsonl").exists());
        assert!(!dir.path().join("profile_export_raw.jsonl").exists());
    }

    /// The lane wires the streaming Parquet sidecar: a parquet-only lane
    /// pushes each record's wide row and, on finish, materializes a non-empty file
    /// while emitting none of the other artifacts. The columnar row-set parity vs the
    /// batch writer is proven in `crate::records::per_record_parquet`'s tests, which read the
    /// file back with `arrow`.
    #[test]
    fn lane_streams_parquet_only() {
        let config = MetricsConfig::default();
        let records = sample_records();
        let dir = tempfile::tempdir().unwrap();
        let lane_path = dir.path().join("profile_export.parquet");

        let lane = RecordArtifactLane::new(
            None,
            None,
            None,
            Some(RecordArtifact {
                path: lane_path.clone(),
                wall_clock: test_outputs_wall_clock(),
            }),
            None,
            false,
            RecordMetricPolicy::default(),
            ProfileArtifactContract::Native,
        )
        .unwrap()
        .expect("parquet artifact requested");
        for captured in &records {
            lane.write(captured, &config).unwrap();
        }
        lane.finish().unwrap();

        assert!(lane_path.exists(), "the streamed parquet sidecar exists");
        assert!(
            std::fs::metadata(&lane_path).unwrap().len() > 0,
            "the streamed parquet sidecar is non-empty"
        );
        assert!(!dir.path().join("profile_export.jsonl").exists());
        assert!(!dir.path().join("profile_export_raw.jsonl").exists());
        assert!(!dir.path().join("profile_export_records.csv").exists());
    }

    /// A parquet-only lane that never sees a row leaves no file, matching the batch
    /// writer's empty-rows contract.
    #[test]
    fn empty_parquet_lane_leaves_no_file() {
        let dir = tempfile::tempdir().unwrap();
        let lane_path = dir.path().join("profile_export.parquet");
        let lane = RecordArtifactLane::new(
            None,
            None,
            None,
            Some(RecordArtifact {
                path: lane_path.clone(),
                wall_clock: test_outputs_wall_clock(),
            }),
            None,
            false,
            RecordMetricPolicy::default(),
            ProfileArtifactContract::Native,
        )
        .unwrap()
        .expect("parquet artifact requested");
        lane.finish().unwrap();
        assert!(!lane_path.exists());
    }

    #[test]
    fn failed_lane_append_never_publishes_partial_text_generations() {
        let directory = tempfile::tempdir().unwrap();
        let records_path = directory.path().join("profile_export.jsonl");
        let raw_path = directory.path().join("profile_export_raw.jsonl");
        let csv_path = directory.path().join("profile_export_records.csv");
        for path in [&records_path, &raw_path, &csv_path] {
            std::fs::write(path, b"previous complete generation\n").unwrap();
        }
        let config = MetricsConfig::default();
        let lane = RecordArtifactLane::new(
            Some(RecordArtifact {
                path: records_path.clone(),
                wall_clock: OutputsWallClock::Virtual,
            }),
            Some(RecordArtifact {
                path: raw_path.clone(),
                wall_clock: OutputsWallClock::Virtual,
            }),
            Some(csv_path.clone()),
            None,
            None,
            false,
            RecordMetricPolicy::of(&config),
            ProfileArtifactContract::Native,
        )
        .unwrap()
        .unwrap();
        // The malformed copy below needs a raw exchange to corrupt; the
        // cancelled sample row carries none.
        let first = sample_records()
            .into_iter()
            .find(|record| record.raw.is_some())
            .expect("sample slice carries a record with a raw exchange");
        lane.write(&first, &config).unwrap();
        // Flush every sink's staging file without publishing it: `finish`
        // would commit the CSV generation and void the assertion below.
        lane.records.as_ref().unwrap().borrow_mut().flush().unwrap();
        lane.raw.as_ref().unwrap().borrow_mut().flush().unwrap();
        lane.csv
            .as_ref()
            .unwrap()
            .borrow_mut()
            .writer
            .as_mut()
            .expect("the first row created the CSV staging file")
            .flush()
            .unwrap();

        let mut malformed = first.clone();
        malformed.raw.as_mut().unwrap().request_payload = bytes::Bytes::from_static(b"not-json");
        let error = lane.write(&malformed, &config).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("validating captured request payload")
        );
        drop(lane);

        for path in [records_path, raw_path, csv_path] {
            assert_eq!(
                std::fs::read(&path).unwrap(),
                b"previous complete generation\n",
                "failed append published a partial generation at {}",
                path.display()
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn lane_text_sinks_reject_final_symlinks_without_touching_targets() {
        use std::os::unix::fs::symlink;

        let config = MetricsConfig::default();
        let record = sample_records().remove(0);
        let mut observed = Vec::new();
        for name in ["records-jsonl", "raw-jsonl", "records-csv"] {
            let directory = tempfile::tempdir().unwrap();
            let outside = directory.path().join("outside");
            let path = directory.path().join("profile_export");
            std::fs::write(&outside, b"outside must survive").unwrap();
            symlink(&outside, &path).unwrap();
            let artifact = || RecordArtifact {
                path: path.clone(),
                wall_clock: OutputsWallClock::Virtual,
            };
            let result = RecordArtifactLane::new(
                (name == "records-jsonl").then(&artifact),
                (name == "raw-jsonl").then(artifact),
                (name == "records-csv").then_some(path.clone()),
                None,
                None,
                false,
                RecordMetricPolicy::of(&config),
                ProfileArtifactContract::Native,
            )
            .and_then(|lane| {
                let lane = lane.expect("one requested lane artifact");
                if name == "records-csv" {
                    lane.write(&record, &config).map_err(anyhow::Error::new)?;
                }
                lane.finish()
            });
            observed.push((
                name,
                result.is_err(),
                std::fs::read(&outside).unwrap(),
                std::fs::symlink_metadata(&path)
                    .unwrap()
                    .file_type()
                    .is_symlink(),
            ));
        }
        assert_eq!(
            observed,
            vec![
                (
                    "records-jsonl",
                    true,
                    b"outside must survive".to_vec(),
                    true
                ),
                ("raw-jsonl", true, b"outside must survive".to_vec(), true),
                ("records-csv", true, b"outside must survive".to_vec(), true),
            ]
        );
    }

    #[test]
    fn empty_lane_keeps_intentional_jsonl_files_and_removes_stale_empty_only_files() {
        let directory = tempfile::tempdir().unwrap();
        let records_path = directory.path().join("profile_export.jsonl");
        let raw_path = directory.path().join("profile_export_raw.jsonl");
        let csv_path = directory.path().join("profile_export_records.csv");
        let parquet_path = directory.path().join("profile_export.parquet");
        for path in [&records_path, &raw_path, &csv_path, &parquet_path] {
            std::fs::write(path, b"stale prior generation").unwrap();
        }
        let lane = RecordArtifactLane::new(
            Some(RecordArtifact {
                path: records_path.clone(),
                wall_clock: OutputsWallClock::Virtual,
            }),
            Some(RecordArtifact {
                path: raw_path.clone(),
                wall_clock: OutputsWallClock::Virtual,
            }),
            Some(csv_path.clone()),
            Some(RecordArtifact {
                path: parquet_path.clone(),
                wall_clock: OutputsWallClock::Virtual,
            }),
            None,
            false,
            RecordMetricPolicy::default(),
            ProfileArtifactContract::Native,
        )
        .unwrap()
        .unwrap();
        lane.finish().unwrap();

        assert_eq!(std::fs::read(&records_path).unwrap(), b"");
        assert_eq!(std::fs::read(&raw_path).unwrap(), b"");
        assert!(
            !csv_path.exists(),
            "an empty CSV lane must not retain a prior generation"
        );
        assert!(
            !parquet_path.exists(),
            "an empty Parquet lane must not retain a prior generation"
        );
    }

    /// A mixed slice for the outputs stream: three profiling records (out of
    /// `(session_num, turn_index)` order) with distinct response/reasoning text, plus a
    /// warmup record that lands in the document's separate `warmup` array.
    fn outputs_records() -> Vec<CapturedRecord> {
        use aiperf_core::model::metrics::captured::CapturedModelOutput;

        let record = |session_num: u64,
                      turn_index: u32,
                      visible: &str,
                      reasoning: Option<&str>,
                      phase: Phase| {
            let mut ingest = RecordIngest::minimal(1_000_000, 11_000_000, phase);
            ingest.session_num = session_num;
            ingest.turn_index = turn_index;
            ingest.conversation_id = Some(format!("conversation-{session_num}"));
            ingest.first_token_ns = Some(6_000_000);
            ingest.set_token_arrivals(&[6_000_000, 8_000_000, 11_000_000]);
            ingest.tokens = TokenCounts {
                input: Some(8),
                output: Some(3),
                requested_output: Some(3),
                ..TokenCounts::default()
            };
            CapturedRecord {
                uuid: Uuid::from_u128(u128::from(session_num) * 10 + u128::from(turn_index)),
                x_correlation_id: format!("session-{session_num}"),
                output: CapturedModelOutput::from_parts(visible, reasoning),
                raw: None,
                ingest,
            }
        };

        vec![
            record(2, 1, "second answer", Some("second why"), Phase::Profiling),
            record(1, 0, "first answer", None, Phase::Profiling),
            record(2, 0, "middle answer", Some("mid why"), Phase::Profiling),
            record(9, 0, "warmup answer", None, Phase::Warmup),
        ]
    }

    fn drive_outputs_lane(dir: &Path, records: &[CapturedRecord], config: &MetricsConfig) {
        let lane = RecordArtifactLane::new(
            None,
            None,
            None,
            None,
            Some(OutputsArtifact {
                path: dir.join("outputs.json"),
                wall_clock: test_outputs_wall_clock(),
            }),
            false,
            RecordMetricPolicy::of(config),
            ProfileArtifactContract::Native,
        )
        .unwrap()
        .expect("outputs artifact requested");
        for captured in records {
            lane.write(captured, config).unwrap();
        }
        lane.finish().unwrap();
    }

    /// Feeding the outputs stream in already-sorted `(session_num, turn_index)` order
    /// yields bytes byte-identical to the batch `write_outputs_json` document, proving
    /// the streamed prefix/entry-indentation/warmup-array/suffix match
    /// `to_writer_pretty` exactly.
    #[test]
    fn outputs_stream_in_sorted_order_matches_batch_bytes() {
        use crate::records::writers::write_outputs_json;

        let config = MetricsConfig::default();
        let mut records = outputs_records();
        // Sort the same way the batch writer sorts each of its arrays.
        records.sort_by_key(|r| (r.ingest.session_num, r.ingest.turn_index));

        let lane_dir = tempfile::tempdir().unwrap();
        let batch_dir = tempfile::tempdir().unwrap();
        drive_outputs_lane(lane_dir.path(), &records, &config);
        write_outputs_json(
            &batch_dir.path().join("outputs.json"),
            &records,
            &config,
            &test_outputs_wall_clock(),
        )
        .unwrap();

        let lane_bytes = std::fs::read(lane_dir.path().join("outputs.json")).unwrap();
        let batch_bytes = std::fs::read(batch_dir.path().join("outputs.json")).unwrap();
        assert_eq!(
            String::from_utf8(lane_bytes).unwrap(),
            String::from_utf8(batch_bytes).unwrap()
        );
    }

    /// Completion-arrival order is externally sorted into exactly the batch
    /// document's bytes, including the warmup partition and phase label.
    #[test]
    fn outputs_stream_sorts_completion_order_and_matches_batch_bytes() {
        use crate::records::writers::write_outputs_json;

        let config = MetricsConfig::default();
        let records = outputs_records(); // deliberately out of order, with a warmup row

        let lane_dir = tempfile::tempdir().unwrap();
        let batch_dir = tempfile::tempdir().unwrap();
        drive_outputs_lane(lane_dir.path(), &records, &config);
        write_outputs_json(
            &batch_dir.path().join("outputs.json"),
            &records,
            &config,
            &test_outputs_wall_clock(),
        )
        .unwrap();

        let lane_bytes = std::fs::read(lane_dir.path().join("outputs.json")).unwrap();
        let batch_bytes = std::fs::read(batch_dir.path().join("outputs.json")).unwrap();
        assert_eq!(lane_bytes, batch_bytes);
        let lane_doc: serde_json::Value = serde_json::from_slice(&lane_bytes).unwrap();
        assert_eq!(lane_doc["schema_version"], "1.1");
        assert_eq!(lane_doc["data"].as_array().unwrap().len(), 3);
        assert_eq!(lane_doc["warmup"].as_array().unwrap().len(), 1);
        assert_eq!(lane_doc["warmup"][0]["session_num"], 9);
        assert_eq!(lane_doc["warmup"][0]["benchmark_phase"], "warmup");
    }

    #[test]
    fn outputs_lane_cancellation_preserves_the_previous_document() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("outputs.json");
        std::fs::write(&path, b"previous complete document").unwrap();
        let config = MetricsConfig::default();
        let lane = RecordArtifactLane::new(
            None,
            None,
            None,
            None,
            Some(OutputsArtifact {
                path: path.clone(),
                wall_clock: test_outputs_wall_clock(),
            }),
            false,
            RecordMetricPolicy::of(&config),
            ProfileArtifactContract::Native,
        )
        .unwrap()
        .unwrap();
        lane.write(&outputs_records()[0], &config).unwrap();
        drop(lane);
        assert_eq!(std::fs::read(path).unwrap(), b"previous complete document");
    }

    #[test]
    fn outputs_lane_fifty_thousand_warmup_rows_emit_no_memory_warning() {
        let dir = tempfile::tempdir().unwrap();
        let config = MetricsConfig::default();
        let template = outputs_records().pop().unwrap();
        let records: Vec<_> = (0..50_000_u64)
            .map(|session| {
                let mut captured = template.clone();
                captured.ingest.session_num = session;
                captured.ingest.phase = Phase::Warmup;
                captured
            })
            .collect();
        let ((), logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            drive_outputs_lane(dir.path(), &records, &config)
        });
        assert!(!logs.contains("buffered"), "{logs}");
        assert!(!logs.contains("held in memory"), "{logs}");
        assert!(!logs.contains("--no-export-outputs-json"), "{logs}");
    }

    /// An all-warmup run leaves `data` empty with the warmup rows in `warmup`,
    /// byte-identical to the batch document.
    #[test]
    fn outputs_stream_all_warmup_matches_batch() {
        use crate::records::writers::write_outputs_json;

        let config = MetricsConfig::default();
        let warmup: Vec<CapturedRecord> = outputs_records()
            .into_iter()
            .filter(|r| r.ingest.phase == Phase::Warmup)
            .collect();

        let lane_dir = tempfile::tempdir().unwrap();
        let batch_dir = tempfile::tempdir().unwrap();
        drive_outputs_lane(lane_dir.path(), &warmup, &config);
        write_outputs_json(
            &batch_dir.path().join("outputs.json"),
            &warmup,
            &config,
            &test_outputs_wall_clock(),
        )
        .unwrap();

        let lane_bytes = std::fs::read(lane_dir.path().join("outputs.json")).unwrap();
        let batch_bytes = std::fs::read(batch_dir.path().join("outputs.json")).unwrap();
        assert_eq!(
            String::from_utf8(lane_bytes).unwrap(),
            String::from_utf8(batch_bytes).unwrap()
        );
    }
}
