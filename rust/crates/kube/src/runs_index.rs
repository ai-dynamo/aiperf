// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The operator's SQLite runs index.
//!
//! Single-writer model: only the operator's kopf-owning process writes; readers
//! (operator FastAPI workers, the results-server sidecar, and the native
//! `aiperf kube` reader) open the DB read-only. The DB lives at
//! `<RESULTS.DIR>/.aiperf_index.sqlite` in WAL mode, which gives non-blocking
//! readers across processes. Every write serializes through one connection
//! behind a mutex, so an autocommit write can never be absorbed into another
//! caller's open transaction; `busy_timeout = 5000` covers cross-process WAL
//! contention.
//!
//! The index is a cache, never a source of truth. Every read site falls back to
//! a filesystem scan on miss and lazy-backfills the row, so a corrupt or stale
//! index degrades to slower, never wrong.
//!
//! The schema is a parity contract with the Python AIPerf operator's runs index;
//! [`SCHEMA_V1`] preserves the DDL and `runs_one_latest` uniqueness contract.
//! Lifecycle merges join phase evidence monotonically: Unknown cannot erase
//! a known state, cancellation wins, and the first nonempty indexed cause is
//! retained, including across forced reconstruction of terminal observations.

mod bootstrap;
mod error;
mod layout;
mod redact;
mod schema;
mod sweep;

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use aiperf_core::cpython_compat::repr::value_is_truthy;
use rusqlite::types::Value as SqlValue;
use rusqlite::{Connection, OpenFlags, OptionalExtension, TransactionBehavior, params_from_iter};
use serde_json::{Map, Value};

pub use error::IndexError;
pub use layout::{
    CatalogSnapshot, IndexedRunState, LATEST_POINTER, SUMMARY_JSON_NAME, TerminalRunState,
    begin_catalog_update, catalog_is_complete, catalog_snapshot, catalog_update_marker,
    epoch_is_current, finish_catalog_update, is_epoch, is_run_ready, job_dir, list_run_epochs,
    mark_catalog_complete, mark_catalog_incomplete, merge_run_state, read_run_terminal_state,
    resolve_latest, sweep_dir, try_list_run_epochs,
};
pub use redact::omit_inline_records_carrier;
pub use schema::{
    CATALOG_COMPLETE_MARKER, CATALOG_PENDING_DIR, META_LAST_BOOTSTRAP_UNIX, META_SCHEMA_VERSION,
    NARROW_METRICS, NARROW_STATS, PHASE_SOURCE_LEGACY, PHASE_SOURCE_OPERATOR,
    PHASE_SOURCE_READY_MARKER, PHASE_SOURCE_UNATTESTED, READY_MARKER, RUNS_PHASE_SOURCE_COLUMN,
    SCHEMA_V1, SCHEMA_VERSION, UNATTESTED_RUN_PHASE,
};

// The operator is the sole writer process. Serialize the filesystem publication
// fence across its handles as well as the SQLite transaction itself.
static CATALOG_MAINTENANCE: Mutex<()> = Mutex::new(());
/// Whether this database's `runs` table records [`RUNS_PHASE_SOURCE_COLUMN`].
///
/// A writer adds the column on open; a read-only reader can still meet a
/// database no upgraded writer has opened, so it selects the column only when
/// this returns `true`.
pub fn runs_record_phase_source(conn: &Connection) -> rusqlite::Result<bool> {
    conn.prepare("SELECT 1 FROM pragma_table_info('runs') WHERE name = ?1")?
        .exists([RUNS_PHASE_SOURCE_COLUMN])
}

/// The terminal phase a run's ready marker itself attests, with its error.
///
/// Only the JSON boolean `was_cancelled: true` (→ `Cancelled`) or a string
/// `terminal_phase` of `Succeeded`/`PartiallyFailed`/`Failed`/`Cancelled`
/// attests anything; a bare `{"ready": true}`, a non-object, and every other
/// field attest nothing.
/// The error is carried only for a non-success phase.
pub fn ready_marker_attestation(marker: &Value) -> Option<(String, Option<String>)> {
    bootstrap::marker_attestation(marker)
}

/// The columns read into a [`RunIndexRow`], in order.
const RUN_ROW_COLS: &str = "namespace, job_id, epoch, phase, is_latest, start_time, end_time, \
     created_unix, mtime_epoch, error, model, endpoint, gpu_count, gpu_name, file_count, \
     total_size_bytes, sweep_namespace, sweep_name, sweep_epoch, sweep_variation_idx";

// One precedence vocabulary for both SQL writes and Rust read projections.
// Active/opaque peer phases have rank 1; absence (SQL NULL) is below Unknown.
const PHASE_PRECEDENCE: [(&str, u8); 5] = [
    ("Unknown", 0),
    ("Succeeded", 2),
    ("PartiallyFailed", 3),
    ("Failed", 4),
    ("Cancelled", 5),
];

fn phase_rank(phase: &str) -> u8 {
    PHASE_PRECEDENCE
        .iter()
        .find(|(name, _)| *name == phase)
        .map_or(1, |(_, rank)| *rank)
}

fn phase_rank_sql(column: &str) -> String {
    let cases = PHASE_PRECEDENCE
        .iter()
        .map(|(phase, rank)| format!("WHEN '{phase}' THEN {rank}"))
        .collect::<Vec<_>>()
        .join(" ");
    format!("CASE {column} {cases} ELSE CASE WHEN {column} IS NULL THEN -1 ELSE 1 END END")
}

fn phase_assignment(table: &str) -> String {
    let existing = phase_rank_sql(&format!("{table}.phase"));
    let incoming = phase_rank_sql("excluded.phase");
    format!("phase = CASE WHEN {incoming} >= {existing} THEN excluded.phase ELSE {table}.phase END")
}

fn run_error_assignment() -> String {
    "error = CASE WHEN runs.phase = 'Cancelled' OR excluded.phase = 'Cancelled' THEN NULL \
     ELSE COALESCE(NULLIF(runs.error, ''), NULLIF(excluded.error, '')) END"
        .to_owned()
}

// Lifecycle writes join monotonically; disk reconciliation can correct a
// marker-derived phase without promoting it to operator evidence.
fn run_phase_assignment() -> String {
    let existing = phase_rank_sql("runs.phase");
    let incoming = phase_rank_sql("excluded.phase");
    format!(
        "phase = CASE WHEN runs.phase = 'Cancelled' THEN runs.phase \
         WHEN excluded.{RUNS_PHASE_SOURCE_COLUMN} = '{PHASE_SOURCE_OPERATOR}' \
         AND {incoming} < {existing} THEN runs.phase ELSE excluded.phase END"
    )
}

fn run_phase_source_assignment() -> String {
    let existing = phase_rank_sql("runs.phase");
    let incoming = phase_rank_sql("excluded.phase");
    format!(
        "{RUNS_PHASE_SOURCE_COLUMN} = CASE \
         WHEN runs.phase = 'Cancelled' OR \
         (excluded.{RUNS_PHASE_SOURCE_COLUMN} = '{PHASE_SOURCE_OPERATOR}' \
         AND {incoming} < {existing}) \
         THEN COALESCE(runs.{RUNS_PHASE_SOURCE_COLUMN}, '{PHASE_SOURCE_LEGACY}') \
         ELSE excluded.{RUNS_PHASE_SOURCE_COLUMN} END"
    )
}

/// One row from the `runs` table, hydrated for read API consumers.
#[derive(Clone, Debug, PartialEq)]
pub struct RunIndexRow {
    /// Kubernetes namespace of the run.
    pub namespace: String,
    /// The AIPerfJob name.
    pub job_id: String,
    /// The run's epoch directory key.
    pub epoch: String,
    /// The lifecycle phase recorded for the run.
    pub phase: String,
    /// Whether this row is the job's latest run.
    pub is_latest: bool,
    /// Run start time as authored by the runtime.
    pub start_time: Option<String>,
    /// Run end time as authored by the runtime.
    pub end_time: Option<String>,
    /// Unix seconds the row was first created.
    pub created_unix: i64,
    /// Run-directory mtime in unix seconds, when recorded.
    pub mtime_epoch: Option<i64>,
    /// First observed run diagnostic, when present; cleared by cancellation.
    pub error: Option<String>,
    /// Model name extracted from the CR spec.
    pub model: Option<String>,
    /// Redacted endpoint URL extracted from the CR spec.
    pub endpoint: Option<String>,
    /// GPU count summarized from telemetry.
    pub gpu_count: i64,
    /// Representative GPU name summarized from telemetry.
    pub gpu_name: Option<String>,
    /// Number of artifact files recorded for the run.
    pub file_count: i64,
    /// Total artifact bytes recorded for the run.
    pub total_size_bytes: i64,
    /// Owning sweep namespace, when the run is a sweep child.
    pub sweep_namespace: Option<String>,
    /// Owning sweep name, when the run is a sweep child.
    pub sweep_name: Option<String>,
    /// Owning sweep epoch, when the run is a sweep child.
    pub sweep_epoch: Option<String>,
    /// Owning sweep variation index, when the run is a sweep child.
    pub sweep_variation_idx: Option<i64>,
}

/// One row from the `sweep_variations` table.
#[derive(Clone, Debug, PartialEq)]
pub struct SweepVariationRow {
    /// Kubernetes namespace of the sweep.
    pub namespace: String,
    /// The AIPerfSweep name.
    pub sweep_name: String,
    /// The sweep's epoch directory key.
    pub sweep_epoch: String,
    /// The variation index within the sweep.
    pub variation_idx: i64,
    /// The sweep mode (`INDEPENDENT`, `ADAPTIVE`, ...).
    pub mode: String,
    /// The variation's lifecycle phase, when recorded.
    pub phase: Option<String>,
    /// `0` for a Pareto-front member, `None` when not ranked.
    pub pareto_rank: Option<i64>,
    /// Whether this variation is a best configuration.
    pub is_best: bool,
    /// Namespace of the child run, when linked.
    pub child_namespace: Option<String>,
    /// Job name of the child run, when linked.
    pub child_job_id: Option<String>,
    /// Epoch of the child run, when linked.
    pub child_epoch: Option<String>,
}

/// Summary counts and on-disk size of the runs index.
#[derive(Clone, Debug, PartialEq)]
pub struct IndexStats {
    /// Number of rows in `runs`.
    pub runs_count: i64,
    /// Number of rows in `sweep_variations`.
    pub sweep_variations_count: i64,
    /// Size of the database file in bytes.
    pub db_bytes: u64,
    /// Unix seconds of the last successful bootstrap, when recorded.
    pub last_bootstrap_unix: Option<i64>,
    /// The schema version this build serves.
    pub schema_version: i64,
}

/// The result of a [`RunsIndex::bootstrap`] pass.
#[derive(Clone, Debug, PartialEq)]
pub struct BootstrapStats {
    /// Whether every visible ready run was indexed and publication of the
    /// completeness proof succeeded. Counts alone are never coverage proof.
    pub catalog_complete: bool,
    /// Number of run rows indexed.
    pub runs_indexed: usize,
    /// Number of sweep-variation rows indexed.
    pub sweep_variations_indexed: usize,
    /// Wall-clock duration of the pass in seconds.
    pub duration_seconds: f64,
}

/// The operator's runs index, backed by one SQLite connection.
pub struct RunsIndex {
    conn: Mutex<Connection>,
    path: PathBuf,
    read_only: bool,
    rebuilding: bool,
}

impl std::fmt::Debug for RunsIndex {
    /// The connection itself has no `Debug`, so only the identity is rendered.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RunsIndex")
            .field("path", &self.path)
            .field("read_only", &self.read_only)
            .finish_non_exhaustive()
    }
}

impl RunsIndex {
    /// Open the database at `path`, creating and migrating the schema as
    /// needed.
    ///
    /// Refuses a forward schema before any DDL/journal mutation. Applies the
    /// writer pragmas (`journal_mode=WAL`, `synchronous=NORMAL`,
    /// `busy_timeout=5000`), then atomically applies idempotent migrations and
    /// the supported schema stamp.
    pub fn open(path: &Path) -> Result<Self, IndexError> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|source| IndexError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }
        let mut conn = Connection::open_with_flags(
            path,
            OpenFlags::SQLITE_OPEN_READ_WRITE
                | OpenFlags::SQLITE_OPEN_CREATE
                | OpenFlags::SQLITE_OPEN_NO_MUTEX
                | OpenFlags::SQLITE_OPEN_NOFOLLOW,
        )?;
        conn.busy_timeout(Duration::from_millis(5_000))?;
        check_schema_version(&conn, path)?;
        // Refuse a forward schema before changing journal mode or running DDL.
        conn.execute_batch("PRAGMA journal_mode = WAL;")?;
        conn.execute_batch("PRAGMA synchronous = NORMAL;")?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let existing = check_schema_version(&tx, path)?;
        if existing != Some(SCHEMA_VERSION)
            && let Some(base) = path.parent()
            && !mark_catalog_incomplete(base)
        {
            return Err(IndexError::Payload(
                "cannot invalidate the previous catalog proof".to_owned(),
            ));
        }
        // Version zero is the unstamped V1 layout. Its idempotent DDL and
        // version stamp commit atomically; an incompatible older table fails
        // without leaving a partially migrated catalog behind.
        tx.execute_batch(SCHEMA_V1)?;
        validate_v1_columns(&tx)?;
        tx.execute(
            "INSERT INTO meta(key, value) VALUES ('schema_version', ?1) \
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            [SCHEMA_VERSION.to_string()],
        )?;
        migrate_phase_provenance(&tx)?;
        tx.commit()?;

        Ok(Self {
            conn: Mutex::new(conn),
            path: path.to_path_buf(),
            read_only: false,
            rebuilding: false,
        })
    }

    /// Open an existing database for read-only serving.
    ///
    /// Read-only is enforced at the SQLite layer (`mode=ro` plus `PRAGMA
    /// query_only`) rather than by the filesystem, because the WAL sidecars
    /// still have to be writable. `immutable=1` is deliberately never used: the
    /// operator writes this file concurrently, and `immutable=1` promises
    /// SQLite the opposite, which yields stale or torn reads instead of an
    /// error.
    pub fn open_readonly(path: &Path) -> Result<Self, IndexError> {
        let uri = format!("file:{}?mode=ro&cache=shared", quote_path(path));
        let conn = Connection::open_with_flags(
            &uri,
            OpenFlags::SQLITE_OPEN_READ_ONLY
                | OpenFlags::SQLITE_OPEN_URI
                | OpenFlags::SQLITE_OPEN_NO_MUTEX
                | OpenFlags::SQLITE_OPEN_NOFOLLOW,
        )
        .map_err(|error| classify_readonly_open_failure(path, error))?;

        let checked = (|| -> Result<(), IndexError> {
            conn.execute_batch("PRAGMA query_only = ON;")?;
            conn.busy_timeout(Duration::from_millis(5_000))?;
            match read_schema_version(&conn)? {
                None => Err(IndexError::MissingSchemaVersion {
                    path: path.to_path_buf(),
                }),
                Some(existing) if existing > SCHEMA_VERSION => Err(IndexError::SchemaTooNew {
                    path: path.to_path_buf(),
                    existing,
                    supported: SCHEMA_VERSION,
                }),
                Some(_) => Ok(()),
            }
        })();
        if let Err(error) = checked {
            return Err(match error {
                IndexError::Sqlite(inner) => classify_readonly_open_failure(path, inner),
                other => other,
            });
        }

        Ok(Self {
            conn: Mutex::new(conn),
            path: path.to_path_buf(),
            read_only: true,
            rebuilding: false,
        })
    }

    /// Close the database.
    pub fn close(self) {}

    /// The path this index was opened from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Whether the open connection is read-only.
    pub fn is_readonly(&self) -> bool {
        self.read_only
    }

    /// Lock the connection, refusing a write on a read-only handle.
    fn writer(&self) -> Result<MutexGuard<'_, Connection>, IndexError> {
        if self.read_only {
            return Err(IndexError::ReadOnly);
        }
        Ok(self.lock())
    }

    /// Atomic multi-statement write, or part of the private rebuild's already
    /// exclusive transaction. Public handles never absorb another transaction.
    fn write_transaction<T>(
        &self,
        apply: impl FnOnce(&Connection) -> Result<T, IndexError>,
    ) -> Result<T, IndexError> {
        let mut conn = self.writer()?;
        if self.rebuilding {
            if conn.is_autocommit() {
                return Err(IndexError::Payload(
                    "private rebuild transaction is not active".to_owned(),
                ));
            }
            return apply(&conn);
        }
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let result = apply(&tx)?;
        tx.commit()?;
        Ok(result)
    }

    /// Lock the connection.
    fn lock(&self) -> MutexGuard<'_, Connection> {
        // A panic while holding the lock leaves the connection itself usable;
        // recovering the guard keeps one bad caller from wedging the index.
        self.conn
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Read a single `meta` row by key.
    pub fn get_meta(&self, key: &str) -> Result<Option<String>, IndexError> {
        let conn = self.lock();
        meta_value(&conn, key)
    }

    /// Upsert a single `meta` row.
    pub fn set_meta(&self, key: &str, value: &str) -> Result<(), IndexError> {
        let conn = self.writer()?;
        conn.execute(
            "INSERT INTO meta(key, value) VALUES(?1, ?2) \
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            [key, value],
        )?;
        Ok(())
    }

    /// Return summary counts and the on-disk size of the index.
    pub fn stats(&self) -> Result<IndexStats, IndexError> {
        let conn = self.lock();
        let runs_count: i64 = conn.query_row("SELECT COUNT(*) FROM runs", [], |row| row.get(0))?;
        let sweep_variations_count: i64 =
            conn.query_row("SELECT COUNT(*) FROM sweep_variations", [], |row| {
                row.get(0)
            })?;
        let last_bootstrap_unix = meta_value(&conn, META_LAST_BOOTSTRAP_UNIX)?
            .and_then(|value| value.parse::<i64>().ok());
        drop(conn);
        let db_bytes = std::fs::metadata(&self.path)
            .map_err(|source| IndexError::Io {
                path: self.path.clone(),
                source,
            })?
            .len();
        Ok(IndexStats {
            runs_count,
            sweep_variations_count,
            db_bytes,
            last_bootstrap_unix,
            schema_version: SCHEMA_VERSION,
        })
    }

    /// Insert (or refresh-on-conflict) the row for a newly-observed AIPerfJob.
    ///
    /// Sets `phase='Pending'` and `created_unix=now`. Pre-existing fields
    /// populated by a previous completion are preserved via `COALESCE`, so an
    /// out-of-order create event after completion cannot erase metrics. The
    /// stored spec also omits any inline-records carrier and redacts endpoint
    /// and dataset credentials.
    pub fn upsert_run_created(
        &self,
        namespace: &str,
        job_id: &str,
        epoch: &str,
        spec: &Value,
    ) -> Result<(), IndexError> {
        let conn = self.writer()?;
        execute_run_created(&conn, namespace, job_id, epoch, spec)
    }

    /// Update phase only — no metric or completion-time mutation.
    ///
    /// Inserts a stub row if the create event was missed. Unknown is below
    /// active phases, then success, partial failure, failure and cancellation.
    /// Cancellation clears error; other merges retain the first indexed cause.
    pub fn upsert_run_phase(
        &self,
        namespace: &str,
        job_id: &str,
        epoch: &str,
        phase: &str,
    ) -> Result<(), IndexError> {
        let now = unix_now();
        let conn = self.writer()?;
        conn.execute(
            &format!(
                "INSERT INTO runs (namespace, job_id, epoch, phase, created_unix, \
                     {RUNS_PHASE_SOURCE_COLUMN}) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6) \
                 ON CONFLICT(namespace, job_id, epoch) DO UPDATE SET \
                     {phase_assignment}, {error_assignment}, \
                     {source_assignment}",
                phase_assignment = run_phase_assignment(),
                error_assignment = run_error_assignment(),
                source_assignment = run_phase_source_assignment(),
            ),
            rusqlite::params![namespace, job_id, epoch, phase, now, PHASE_SOURCE_OPERATOR],
        )?;
        Ok(())
    }

    /// Record the post-run state: phase, metrics, blob, and file inventory.
    ///
    /// `metrics` is the full `/api/metrics` envelope returned by the controller
    /// (top-level metadata plus a nested `metrics` mapping). The narrow compare
    /// columns come from the nested payload, not the envelope itself.
    ///
    /// Phase, diagnostic and metadata commit in one SQL statement. A producer
    /// with a known failure cause must pass it here, not publish `Failed` with
    /// no cause and stamp the cause in a second write: readers and competing
    /// callbacks can observe that intermediate row.
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_run_completed(
        &self,
        namespace: &str,
        job_id: &str,
        epoch: &str,
        summary_blob: &[u8],
        metrics: &Value,
        files: &[String],
        mtime_epoch: i64,
        start_time: Option<&str>,
        end_time: Option<&str>,
        total_size_bytes: i64,
        phase: &str,
        error: Option<&str>,
    ) -> Result<(), IndexError> {
        let completion = RunCompletion {
            summary_blob,
            metrics,
            files,
            mtime_epoch,
            start_time,
            end_time,
            total_size_bytes,
            phase,
            error,
            phase_source: PHASE_SOURCE_OPERATOR,
        };
        let conn = self.writer()?;
        execute_run_completed(&conn, namespace, job_id, epoch, &completion)?;
        drop(conn);
        if !self.rebuilding
            && matches!(
                phase,
                "Succeeded" | "PartiallyFailed" | "Failed" | "Cancelled"
            )
            && let Some(base) = self.path.parent()
            && let Err(error) =
                bootstrap::refresh_sweeps_for_child(self, base, namespace, job_id, epoch)
        {
            mark_catalog_incomplete(base);
            tracing::warn!(namespace, job_id, epoch, %error,
                "runs index: parent sweep refresh degraded after terminal write");
        }
        Ok(())
    }

    /// Record a failure — phase plus error string, with `end_time` stamped now.
    ///
    /// `end_time` is an offset-carrying ISO-8601 string matching what completed
    /// rows store, so `ORDER BY end_time DESC` does not interleave failed and
    /// succeeded runs by separator.
    pub fn upsert_run_failed(
        &self,
        namespace: &str,
        job_id: &str,
        epoch: &str,
        error: &str,
        phase: &str,
    ) -> Result<(), IndexError> {
        let now = unix_now();
        let ended_at = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Micros, false);
        let error = (phase != "Cancelled")
            .then(|| {
                aiperf_core::model::exchange::redact::redact_url(
                    &aiperf_core::model::exchange::redact::redact_string(error),
                )
            })
            .filter(|error| !error.is_empty());
        let conn = self.writer()?;
        conn.execute(
            &format!(
                "INSERT INTO runs (namespace, job_id, epoch, phase, error, created_unix, end_time, \
                     {RUNS_PHASE_SOURCE_COLUMN}) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8) \
                 ON CONFLICT(namespace, job_id, epoch) DO UPDATE SET \
                     {phase_assignment}, {error_assignment}, end_time = excluded.end_time, \
                     {source_assignment}",
                phase_assignment = run_phase_assignment(),
                error_assignment = run_error_assignment(),
                source_assignment = run_phase_source_assignment(),
            ),
            rusqlite::params![
                namespace,
                job_id,
                epoch,
                phase,
                error,
                now,
                ended_at,
                PHASE_SOURCE_OPERATOR
            ],
        )?;
        Ok(())
    }

    /// Atomically flip `is_latest` so exactly one row per `(ns, job)` is latest.
    ///
    /// Uses one `BEGIN IMMEDIATE` transaction: clear every latest row for the
    /// job, then set the target. The `runs_one_latest` partial unique index
    /// turns any race into a hard error rather than a silent dual-latest.
    pub fn set_latest(&self, namespace: &str, job_id: &str, epoch: &str) -> Result<(), IndexError> {
        self.write_transaction(|conn| {
            conn.execute(
                "UPDATE runs SET is_latest = 0 WHERE namespace = ?1 AND job_id = ?2 AND is_latest = 1",
                rusqlite::params![namespace, job_id],
            )?;
            conn.execute(
                "UPDATE runs SET is_latest = 1 WHERE namespace = ?1 AND job_id = ?2 AND epoch = ?3",
                rusqlite::params![namespace, job_id, epoch],
            )?;
            Ok(())
        })
    }

    /// Clear the latest marker when a job has no surviving result epoch.
    pub fn clear_latest(&self, namespace: &str, job_id: &str) -> Result<(), IndexError> {
        let conn = self.writer()?;
        conn.execute(
            "UPDATE runs SET is_latest = 0 WHERE namespace = ?1 AND job_id = ?2 AND is_latest = 1",
            rusqlite::params![namespace, job_id],
        )?;
        Ok(())
    }

    /// Remove one run row. Used by retention and on_delete handlers.
    pub fn delete_run(&self, namespace: &str, job_id: &str, epoch: &str) -> Result<(), IndexError> {
        let conn = self.writer()?;
        conn.execute(
            "DELETE FROM runs WHERE namespace = ?1 AND job_id = ?2 AND epoch = ?3",
            rusqlite::params![namespace, job_id, epoch],
        )?;
        Ok(())
    }

    /// Insert (or update on conflict) one sweep variation row.
    ///
    /// `child_ref` is `(namespace, job_id, epoch)` of the run produced by the
    /// variation's controller pod, or `None` for in-process/aggregate-only
    /// variations.
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_sweep_variation(
        &self,
        namespace: &str,
        sweep_name: &str,
        sweep_epoch: &str,
        variation_idx: i64,
        variation_values: &Value,
        mode: &str,
        phase: Option<&str>,
        metrics: &Value,
        child_ref: Option<(&str, &str, &str)>,
        metrics_blob: &[u8],
    ) -> Result<(), IndexError> {
        let narrow = narrow_metric_columns(metrics)?;
        let (child_ns, child_job, child_epoch) = match child_ref {
            Some((ns, job, epoch)) => (Some(ns), Some(job), Some(epoch)),
            None => (None, None, None),
        };

        let mut cols: Vec<String> = [
            "namespace",
            "sweep_name",
            "sweep_epoch",
            "variation_idx",
            "variation_values_json",
            "mode",
            "phase",
            "child_namespace",
            "child_job_id",
            "child_epoch",
            "metrics_json",
        ]
        .iter()
        .map(|column| (*column).to_owned())
        .collect();
        let mut values: Vec<SqlValue> = vec![
            SqlValue::Text(namespace.to_owned()),
            SqlValue::Text(sweep_name.to_owned()),
            SqlValue::Text(sweep_epoch.to_owned()),
            SqlValue::Integer(variation_idx),
            SqlValue::Blob(zstd_compress_json(
                &aiperf_core::model::exchange::redact::redact_endpoint_spec(variation_values),
            )?),
            SqlValue::Text(mode.to_owned()),
            opt_text(phase),
            opt_text(child_ns),
            opt_text(child_job),
            opt_text(child_epoch),
            SqlValue::Blob(redact_indexed_blob(metrics_blob)?),
        ];
        for (column, value) in narrow {
            cols.push(column);
            values.push(value);
        }

        let placeholders = (1..=cols.len())
            .map(|index| format!("?{index}"))
            .collect::<Vec<_>>()
            .join(", ");
        let assignments = cols
            .iter()
            .filter(|column| {
                !matches!(
                    column.as_str(),
                    "namespace" | "sweep_name" | "sweep_epoch" | "variation_idx"
                )
            })
            .map(|column| {
                if column == "phase" {
                    phase_assignment("sweep_variations")
                } else {
                    format!("{column} = excluded.{column}")
                }
            })
            .collect::<Vec<_>>()
            .join(", ");
        let sql = format!(
            "INSERT INTO sweep_variations ({}) VALUES ({placeholders}) \
             ON CONFLICT(namespace, sweep_name, sweep_epoch, variation_idx) \
             DO UPDATE SET {assignments}",
            cols.join(", ")
        );

        let conn = self.writer()?;
        conn.execute(&sql, params_from_iter(values))?;
        Ok(())
    }

    /// The child-run phases a variation row already records, keyed by child
    /// `(namespace, job_id, epoch)`.
    ///
    /// A single-trial row contributes its `phase` under its child columns; a
    /// multi-trial row contributes each archived trial's own `phase` under its
    /// `child_ref`. An undecodable blob contributes nothing: the previous
    /// record is a hint for keeping a known outcome, never a reason to refuse
    /// re-indexing the variation.
    pub(crate) fn recorded_variation_child_phases(
        &self,
        namespace: &str,
        sweep_name: &str,
        sweep_epoch: &str,
        variation_idx: i64,
    ) -> Result<BTreeMap<(String, String, String), String>, IndexError> {
        let conn = self.lock();
        let row = conn
            .query_row(
                "SELECT phase, child_namespace, child_job_id, child_epoch, metrics_json \
                 FROM sweep_variations WHERE namespace = ?1 AND sweep_name = ?2 \
                 AND sweep_epoch = ?3 AND variation_idx = ?4",
                rusqlite::params![namespace, sweep_name, sweep_epoch, variation_idx],
                |row| {
                    Ok((
                        row.get::<_, Option<String>>(0)?,
                        row.get::<_, Option<String>>(1)?,
                        row.get::<_, Option<String>>(2)?,
                        row.get::<_, Option<String>>(3)?,
                        row.get::<_, Option<Vec<u8>>>(4)?,
                    ))
                },
            )
            .optional()?;
        drop(conn);
        let mut phases = BTreeMap::new();
        let Some((phase, child_ns, child_job, child_epoch, blob)) = row else {
            return Ok(phases);
        };
        if let (Some(phase), Some(child_ns), Some(child_job), Some(child_epoch)) =
            (phase, child_ns, child_job, child_epoch)
        {
            phases.insert((child_ns, child_job, child_epoch), phase);
        }
        let trials = blob
            .and_then(|blob| decode_bounded_artifact(&blob).ok())
            .and_then(|decoded| serde_json::from_slice::<Value>(&decoded).ok())
            .and_then(|doc| doc.get("trials").and_then(Value::as_array).cloned())
            .unwrap_or_default();
        for trial in trials {
            let Some(phase) = trial.get("phase").and_then(Value::as_str) else {
                continue;
            };
            let Some(child) = trial.get("child_ref").and_then(Value::as_object) else {
                continue;
            };
            let field = |key: &str| child.get(key).and_then(Value::as_str).map(str::to_owned);
            if let (Some(child_ns), Some(child_job), Some(child_epoch)) =
                (field("namespace"), field("job_id"), field("epoch"))
            {
                phases.insert((child_ns, child_job, child_epoch), phase.to_owned());
            }
        }
        Ok(phases)
    }

    /// One run's indexed phase, error, and provenance.
    pub(crate) fn indexed_phase(
        &self,
        namespace: &str,
        job_id: &str,
        epoch: &str,
    ) -> Result<Option<IndexedPhase>, IndexError> {
        let conn = self.lock();
        indexed_phase_on(&conn, namespace, job_id, epoch)
    }

    /// Apply `[(variation_idx, pareto_rank, is_best), ...]` in one transaction.
    ///
    /// `pareto_rank` is `0` for a front member and `None` for everything else.
    pub fn mark_sweep_pareto(
        &self,
        namespace: &str,
        sweep_name: &str,
        sweep_epoch: &str,
        rankings: &[(i64, Option<i64>, bool)],
    ) -> Result<(), IndexError> {
        self.write_transaction(|conn| {
            for (idx, rank, best) in rankings {
                conn.execute(
                    "UPDATE sweep_variations SET pareto_rank = ?1, is_best = ?2 \
                     WHERE namespace = ?3 AND sweep_name = ?4 AND sweep_epoch = ?5 \
                     AND variation_idx = ?6",
                    rusqlite::params![
                        rank,
                        i64::from(*best),
                        namespace,
                        sweep_name,
                        sweep_epoch,
                        idx
                    ],
                )?;
            }
            Ok(())
        })
    }

    /// Delete every cached variation row for one removed sweep archive.
    pub fn delete_sweep_epoch(
        &self,
        namespace: &str,
        sweep_name: &str,
        sweep_epoch: &str,
    ) -> Result<(), IndexError> {
        let conn = self.writer()?;
        conn.execute(
            "DELETE FROM sweep_variations \
             WHERE namespace = ?1 AND sweep_name = ?2 AND sweep_epoch = ?3",
            rusqlite::params![namespace, sweep_name, sweep_epoch],
        )?;
        Ok(())
    }

    /// Fetch the indexed row for one `(namespace, job_id, epoch)` run.
    pub fn get_run(
        &self,
        namespace: &str,
        job_id: &str,
        epoch: &str,
    ) -> Result<Option<RunIndexRow>, IndexError> {
        let conn = self.lock();
        let mut statement = conn.prepare(&format!(
            "SELECT {RUN_ROW_COLS} FROM runs WHERE namespace = ?1 AND job_id = ?2 AND epoch = ?3"
        ))?;
        let row = statement
            .query_row(rusqlite::params![namespace, job_id, epoch], row_to_run)
            .optional()?;
        Ok(row)
    }

    /// Return the narrow metric columns for a single run row.
    ///
    /// When `epoch` is `None` the latest run for the job is selected. Returns
    /// `None` when no row exists. The keys mirror the narrow column names:
    /// `epoch` and `phase` plus `<metric>_<stat>` for each of the six
    /// [`NARROW_METRICS`] and the `avg`/`p50`/`p99` stats.
    pub fn get_run_narrow_metrics(
        &self,
        namespace: &str,
        job_id: &str,
        epoch: Option<&str>,
    ) -> Result<Option<Map<String, Value>>, IndexError> {
        let metric_cols = NARROW_METRICS
            .iter()
            .flat_map(|name| {
                NARROW_STATS
                    .iter()
                    .map(move |stat| format!("{name}_{stat}"))
            })
            .collect::<Vec<_>>()
            .join(", ");
        let conn = self.lock();
        let (sql, params): (String, Vec<SqlValue>) = match epoch {
            None => (
                format!(
                    "SELECT epoch, phase, {metric_cols} FROM runs \
                     WHERE namespace = ?1 AND job_id = ?2 AND is_latest = 1"
                ),
                vec![
                    SqlValue::Text(namespace.to_owned()),
                    SqlValue::Text(job_id.to_owned()),
                ],
            ),
            Some(epoch) => (
                format!(
                    "SELECT epoch, phase, {metric_cols} FROM runs \
                     WHERE namespace = ?1 AND job_id = ?2 AND epoch = ?3"
                ),
                vec![
                    SqlValue::Text(namespace.to_owned()),
                    SqlValue::Text(job_id.to_owned()),
                    SqlValue::Text(epoch.to_owned()),
                ],
            ),
        };
        let mut statement = conn.prepare(&sql)?;
        let mut rows = statement.query(params_from_iter(params))?;
        let Some(row) = rows.next()? else {
            return Ok(None);
        };
        let mut out = Map::new();
        out.insert("epoch".to_owned(), json_column(row, 0)?);
        out.insert("phase".to_owned(), json_column(row, 1)?);
        let mut index = 2;
        for name in NARROW_METRICS {
            for stat in NARROW_STATS {
                out.insert(format!("{name}_{stat}"), json_column(row, index)?);
                index += 1;
            }
        }
        Ok(Some(out))
    }

    /// Flat scatter metrics for up to 500 latest runs with a metric populated.
    pub fn scatter_data(&self) -> Result<Vec<Value>, IndexError> {
        let conn = self.lock();
        let mut statement = conn.prepare(
            "SELECT namespace, job_id, epoch, model, \
                    request_throughput_avg, request_latency_p99, \
                    time_to_first_token_avg, output_token_throughput_avg \
             FROM runs \
             WHERE is_latest = 1 \
               AND (request_throughput_avg IS NOT NULL \
                    OR request_latency_p99 IS NOT NULL \
                    OR time_to_first_token_avg IS NOT NULL \
                    OR output_token_throughput_avg IS NOT NULL) \
             ORDER BY epoch DESC LIMIT 500",
        )?;
        let rows = statement.query_map([], |row| {
            let mut entry = Map::new();
            entry.insert("namespace".to_owned(), json_column(row, 0)?);
            entry.insert("job_id".to_owned(), json_column(row, 1)?);
            entry.insert("epoch".to_owned(), json_column(row, 2)?);
            entry.insert("model".to_owned(), json_column(row, 3)?);
            entry.insert("request_throughput_avg".to_owned(), json_column(row, 4)?);
            entry.insert("request_latency_p99".to_owned(), json_column(row, 5)?);
            entry.insert("time_to_first_token_avg".to_owned(), json_column(row, 6)?);
            entry.insert(
                "output_token_throughput_avg".to_owned(),
                json_column(row, 7)?,
            );
            Ok(Value::Object(entry))
        })?;
        Ok(rows.collect::<Result<Vec<_>, _>>()?)
    }

    /// List indexed runs for a job, newest first by run-dir mtime then epoch.
    pub fn list_runs_for_job(
        &self,
        namespace: &str,
        job_id: &str,
    ) -> Result<Vec<RunIndexRow>, IndexError> {
        let conn = self.lock();
        let mut statement = conn.prepare(&format!(
            "SELECT {RUN_ROW_COLS} FROM runs WHERE namespace = ?1 AND job_id = ?2 \
             ORDER BY mtime_epoch DESC NULLS LAST, CAST(epoch AS INTEGER) DESC"
        ))?;
        let rows = statement
            .query_map(rusqlite::params![namespace, job_id], row_to_run)?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Return the zstd-compressed `metrics_json` blob for a run, if indexed.
    pub fn get_summary_blob(
        &self,
        namespace: &str,
        job_id: &str,
        epoch: &str,
    ) -> Result<Option<Vec<u8>>, IndexError> {
        let conn = self.lock();
        let blob: Option<Option<Vec<u8>>> = conn
            .query_row(
                "SELECT metrics_json FROM runs WHERE namespace = ?1 AND job_id = ?2 AND epoch = ?3",
                rusqlite::params![namespace, job_id, epoch],
                |row| row.get(0),
            )
            .optional()?;
        let Some(blob) = blob.flatten().filter(|blob| !blob.is_empty()) else {
            return Ok(None);
        };
        // Old cache rows can predate the persistence redactor. Never expose
        // their metadata just because decompression succeeded.
        Ok(Some(redact_indexed_blob(&blob)?))
    }

    /// List indexed variation rows for one sweep epoch, ordered by index.
    pub fn list_sweep_variations(
        &self,
        namespace: &str,
        sweep_name: &str,
        sweep_epoch: &str,
    ) -> Result<Vec<SweepVariationRow>, IndexError> {
        let conn = self.lock();
        let mut statement = conn.prepare(
            "SELECT namespace, sweep_name, sweep_epoch, variation_idx, mode, phase, \
                    pareto_rank, is_best, child_namespace, child_job_id, child_epoch \
             FROM sweep_variations \
             WHERE namespace = ?1 AND sweep_name = ?2 AND sweep_epoch = ?3 \
             ORDER BY variation_idx ASC",
        )?;
        let rows = statement
            .query_map(
                rusqlite::params![namespace, sweep_name, sweep_epoch],
                |row| {
                    Ok(SweepVariationRow {
                        namespace: row.get(0)?,
                        sweep_name: row.get(1)?,
                        sweep_epoch: row.get(2)?,
                        variation_idx: row.get(3)?,
                        mode: row.get(4)?,
                        phase: row.get(5)?,
                        pareto_rank: row.get(6)?,
                        is_best: row.get::<_, i64>(7)? != 0,
                        child_namespace: row.get(8)?,
                        child_job_id: row.get(9)?,
                        child_epoch: row.get(10)?,
                    })
                },
            )?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// All `is_latest=1` rows, ordered by `end_time DESC NULLS LAST`.
    pub fn list_all_latest(&self) -> Result<Vec<RunIndexRow>, IndexError> {
        let conn = self.lock();
        let mut statement = conn.prepare(&format!(
            "SELECT {RUN_ROW_COLS} FROM runs WHERE is_latest = 1 \
             ORDER BY end_time DESC NULLS LAST, created_unix DESC"
        ))?;
        let rows = statement
            .query_map([], row_to_run)?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Return the `is_latest=1` row for a job, or `None`.
    pub fn get_latest_run(
        &self,
        namespace: &str,
        job_id: &str,
    ) -> Result<Option<RunIndexRow>, IndexError> {
        let conn = self.lock();
        let mut statement = conn.prepare(&format!(
            "SELECT {RUN_ROW_COLS} FROM runs \
             WHERE namespace = ?1 AND job_id = ?2 AND is_latest = 1 LIMIT 1"
        ))?;
        let row = statement
            .query_row(rusqlite::params![namespace, job_id], row_to_run)
            .optional()?;
        Ok(row)
    }

    /// Read a published current run, never interpreting the cached `is_latest`
    /// bit as incarnation evidence. `current_epoch` is the live CR's epoch when
    /// available. Callers fall back to disk on a cache miss.
    pub fn get_current_run(
        &self,
        base: &Path,
        namespace: &str,
        job_id: &str,
        current_epoch: Option<&str>,
    ) -> Result<Option<RunIndexRow>, IndexError> {
        if !aiperf_results::results_layout::is_single_safe_component(namespace)
            || !aiperf_results::results_layout::is_single_safe_component(job_id)
        {
            return Err(IndexError::Payload(
                "invalid run identity for current lookup".to_owned(),
            ));
        }
        let Some(epoch) = resolve_latest(base, namespace, job_id) else {
            return Ok(None);
        };
        if !epoch_is_current(base, namespace, job_id, &epoch, current_epoch)
            || !is_run_ready(&job_dir(base, namespace, job_id).join(&epoch))
        {
            return Ok(None);
        }
        let Some(terminal) =
            read_run_terminal_state(&job_dir(base, namespace, job_id).join(&epoch))
        else {
            return Ok(None);
        };
        let row = self.get_run(namespace, job_id, &epoch)?.map(|mut row| {
            row.is_latest = true;
            let state = merge_run_state(namespace, job_id, &epoch, Some((&row).into()), &terminal);
            row.phase = state.phase;
            row.error = state.error;
            row
        });
        // The pointer can advance during the SQLite query.
        Ok(row.filter(|_| epoch_is_current(base, namespace, job_id, &epoch, current_epoch)))
    }

    /// Lazily refresh one published run, including its terminal marker, even if
    /// a row already exists. Terminal-child publication also refreshes matching
    /// sweep archives whose child export was unavailable.
    pub fn index_run_from_disk(
        &self,
        base: &Path,
        namespace: &str,
        job_id: &str,
        epoch: &str,
    ) -> Result<bool, IndexError> {
        if !aiperf_results::results_layout::is_single_safe_component(namespace)
            || !aiperf_results::results_layout::is_single_safe_component(job_id)
            || !is_epoch(epoch)
        {
            return Err(IndexError::Payload(
                "invalid run identity for disk backfill".to_owned(),
            ));
        }
        if self
            .get_latest_run(namespace, job_id)?
            .is_some_and(|row| !epoch_is_current(base, namespace, job_id, &row.epoch, None))
        {
            self.clear_latest(namespace, job_id)?;
        }
        let indexed = bootstrap::index_run_from_disk(
            self,
            base,
            namespace,
            job_id,
            epoch,
            epoch_is_current(base, namespace, job_id, epoch, None),
        )?;
        if indexed {
            finish_catalog_update(Some(&catalog_update_marker(base, namespace, job_id, epoch)));
            if !self.rebuilding
                && let Err(error) =
                    bootstrap::refresh_sweeps_for_child(self, base, namespace, job_id, epoch)
            {
                mark_catalog_incomplete(base);
                tracing::warn!(namespace, job_id, epoch, %error,
                    "runs index: parent sweep refresh degraded after disk backfill");
            }
        }
        Ok(indexed)
    }

    /// Decompress and return the CR spec stored in `runs.spec_json`.
    ///
    /// When `epoch` is `None`, the `is_latest` row is used. Returns `None` when
    /// no row matches or `spec_json` is null.
    pub fn get_run_spec(
        &self,
        namespace: &str,
        job_id: &str,
        epoch: Option<&str>,
    ) -> Result<Option<Value>, IndexError> {
        let conn = self.lock();
        let (sql, params): (String, Vec<SqlValue>) = match epoch {
            None => (
                "SELECT spec_json FROM runs \
                 WHERE namespace = ?1 AND job_id = ?2 AND is_latest = 1 LIMIT 1"
                    .to_owned(),
                vec![
                    SqlValue::Text(namespace.to_owned()),
                    SqlValue::Text(job_id.to_owned()),
                ],
            ),
            Some(epoch) => (
                "SELECT spec_json FROM runs WHERE namespace = ?1 AND job_id = ?2 AND epoch = ?3"
                    .to_owned(),
                vec![
                    SqlValue::Text(namespace.to_owned()),
                    SqlValue::Text(job_id.to_owned()),
                    SqlValue::Text(epoch.to_owned()),
                ],
            ),
        };
        let mut statement = conn.prepare(&sql)?;
        let blob: Option<Option<Vec<u8>>> = statement
            .query_row(params_from_iter(params), |row| row.get(0))
            .optional()?;
        let Some(blob) = blob.flatten() else {
            return Ok(None);
        };
        let decoded = decode_bounded_artifact(&blob)?;
        let spec = serde_json::from_slice(&decoded).map_err(|error| {
            IndexError::Payload(format!("stored spec_json is not valid JSON: {error}"))
        })?;
        Ok(Some(
            aiperf_core::model::exchange::redact::redact_endpoint_spec(&spec),
        ))
    }

    /// List distinct sweep epochs recorded for a sweep, newest first.
    pub fn list_sweep_epochs_for_sweep(
        &self,
        namespace: &str,
        sweep_name: &str,
    ) -> Result<Vec<String>, IndexError> {
        let conn = self.lock();
        let mut statement = conn.prepare(
            "SELECT DISTINCT sweep_epoch FROM sweep_variations \
             WHERE namespace = ?1 AND sweep_name = ?2 ORDER BY sweep_epoch DESC",
        )?;
        let rows = statement
            .query_map(rusqlite::params![namespace, sweep_name], |row| row.get(0))?
            .collect::<Result<Vec<String>, _>>()?;
        Ok(rows)
    }

    /// `runs` rows that recorded on-disk artifacts, for the prune pass.
    fn run_rows_with_artifacts(&self) -> Result<Vec<(String, String, String)>, IndexError> {
        let conn = self.lock();
        let mut statement = conn.prepare(
            "SELECT namespace, job_id, epoch FROM runs \
             WHERE mtime_epoch IS NOT NULL OR metrics_json IS NOT NULL",
        )?;
        let rows = statement
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Distinct sweep epoch keys, for the prune pass.
    fn sweep_epoch_keys(&self) -> Result<Vec<(String, String, String)>, IndexError> {
        let conn = self.lock();
        let mut statement = conn
            .prepare("SELECT DISTINCT namespace, sweep_name, sweep_epoch FROM sweep_variations")?;
        let rows = statement
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Walk the PVC and converge the index on the disk truth, both directions.
    ///
    /// - `<base>/<ns>/<job>/<epoch>/` for runs (excluding name == `sweeps`)
    /// - `<base>/<ns>/sweeps/<name>/<epoch>/` for sweep variations
    /// - `is_latest` is set per `latest.txt`, not "newest mtime in the table"
    /// - `force` drops nonterminal rows but retains confirmed terminal evidence
    /// - a reverse prune drops rows whose durable directory vanished
    ///
    /// Only runs carrying the readiness marker are ingested: an operator
    /// restart can overlap result export, so a summary's presence alone does
    /// not prove a complete artifact set. An unavailable `base` returns an
    /// error before any deletion. Rebuilds publish atomically, and counts are
    /// accompanied by an explicit catalog-completeness result.
    pub fn bootstrap(&self, base: &Path, force: bool) -> Result<BootstrapStats, IndexError> {
        let _maintenance = CATALOG_MAINTENANCE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // Validate the mount before destructive work, including a forced rebuild.
        layout::directory_entries(base)?;
        if !mark_catalog_incomplete(base) {
            return Err(IndexError::Payload(
                "cannot invalidate catalog proof before rebuild".to_owned(),
            ));
        }
        let mut stats = self.rebuild_transaction(|staging| staging.rebuild_catalog(base, force))?;
        if stats.catalog_complete {
            stats.catalog_complete = mark_catalog_complete(base) && catalog_is_complete(base);
        }
        if !stats.catalog_complete {
            tracing::warn!(path = %base.display(), catalog_complete = false,
                "runs index catalog degraded: incomplete; index-only reads require disk fallback");
        }
        Ok(stats)
    }

    /// Use a private connection for the transaction so nested upserts cannot
    /// absorb another caller's autocommit writes. The public connection's mutex
    /// serializes rebuilds and writers on this handle; SQLite serializes other
    /// writer handles. Read-only connections see the old committed catalog until
    /// the whole replacement commits.
    fn rebuild_transaction<T>(
        &self,
        rebuild: impl FnOnce(&Self) -> Result<T, IndexError>,
    ) -> Result<T, IndexError> {
        let _exclusive_writer = self.writer()?;
        let mut staging = Self::open(&self.path)?;
        staging.rebuilding = true;
        staging.lock().execute_batch("BEGIN IMMEDIATE")?;
        // Dropping this private connection rolls back on every early return,
        // including a failed COMMIT; it never escapes to another caller.
        let result = rebuild(&staging)?;
        staging.lock().execute_batch("COMMIT")?;
        Ok(result)
    }

    fn rebuild_catalog(&self, base: &Path, force: bool) -> Result<BootstrapStats, IndexError> {
        if force {
            let conn = self.writer()?;
            // Confirmed terminal observations are evidence, not a derived
            // metric cache. Force cannot replace them with weaker/Unknown
            // state merely because a marker is older or publication-only.
            conn.execute(
                "DELETE FROM runs WHERE phase NOT IN ('Succeeded', 'Failed', 'Cancelled', 'PartiallyFailed')",
                [],
            )?;
            conn.execute("UPDATE runs SET is_latest = 0", [])?;
            conn.execute("DELETE FROM sweep_variations WHERE phase IS NULL OR phase NOT IN ('Succeeded', 'Failed', 'Cancelled', 'PartiallyFailed')", [])?;
        }

        let started = Instant::now();
        let mut runs_count = 0;
        let mut sweep_count = 0;
        let mut catalog_complete = true;

        layout::directory_entries(base)?;

        bootstrap::prune_stale_run_rows(self, base)?;
        bootstrap::prune_stale_sweep_rows(self, base)?;

        for entry in layout::directory_entries(base)? {
            match bootstrap::classify_entry(&entry) {
                bootstrap::BootstrapEntry::Directory => {}
                bootstrap::BootstrapEntry::Skipped => {
                    // A linked namespace is never followed; its runs stay
                    // unindexed, so the catalog cannot claim completeness.
                    catalog_complete = false;
                    continue;
                }
                bootstrap::BootstrapEntry::Other => continue,
            }
            let ns_dir = entry.path();
            let (namespace_runs, namespace_complete) =
                bootstrap::bootstrap_namespace_runs(self, base, &ns_dir)?;
            runs_count += namespace_runs;
            catalog_complete = catalog_complete && namespace_complete;
            sweep_count += bootstrap::bootstrap_namespace_sweeps(self, &ns_dir)?;
        }

        let elapsed = started.elapsed().as_secs_f64();
        self.set_meta(META_LAST_BOOTSTRAP_UNIX, &unix_now().to_string())?;
        Ok(BootstrapStats {
            catalog_complete,
            runs_indexed: runs_count,
            sweep_variations_indexed: sweep_count,
            duration_seconds: elapsed,
        })
    }

    /// Ingest one harvested sweep epoch (`<base>/<ns>/sweeps/<name>/<epoch>/`)
    /// — variations plus Pareto rankings.
    ///
    /// Returns the number of variation rows indexed; a missing or unreadable
    /// `aggregate.json` ingests nothing and returns 0. This is the per-epoch
    /// entry point of [`RunsIndex::bootstrap`]'s sweep half, for the
    /// operator's harvest commit, which ingests exactly the epoch it just
    /// fetched rather than walking the whole tree. The index is a rebuildable
    /// cache over the durable files, so callers treat a failure as
    /// best-effort (log it; the files remain authoritative).
    ///
    /// `sweep_epoch` must already satisfy the epoch-key grammar
    /// ([`is_epoch`]); the caller fences the value, which is cluster data
    /// read back from the CR status, before it becomes a path component.
    pub fn index_sweep_from_disk(
        &self,
        base: &Path,
        namespace: &str,
        sweep_name: &str,
        sweep_epoch: &str,
    ) -> Result<usize, IndexError> {
        let epoch_dir = sweep_dir(base, namespace, sweep_name).join(sweep_epoch);
        bootstrap::index_sweep_from_disk(self, namespace, sweep_name, sweep_epoch, &epoch_dir)
    }
}

const META_LEGACY_SWEEP_SUCCESS_CLEARED: &str = "legacy_sweep_success_cleared_v1";

/// Add the run-provenance column and clear pre-provenance sweep `Succeeded` rows exactly once.
///
/// The schema probe, pre-provenance sweep cleanup, and its persistent sentinel
/// share one `BEGIN IMMEDIATE` transaction. Pre-provenance sweep writers
/// hard-coded only `Succeeded`; `Failed`/`Cancelled` rows without provenance
/// are genuine and are retained.
/// A success written after the sentinel is never cleared on a later open.
fn migrate_phase_provenance(conn: &Connection) -> Result<(), IndexError> {
    // The caller's schema transaction also owns this additive migration.
    if !runs_record_phase_source(conn)? {
        conn.execute_batch(&format!(
            "ALTER TABLE runs ADD COLUMN {RUNS_PHASE_SOURCE_COLUMN} TEXT"
        ))?;
    }
    if meta_value(conn, META_LEGACY_SWEEP_SUCCESS_CLEARED)?.is_none() {
        conn.execute(
            "UPDATE sweep_variations SET phase = NULL WHERE phase = 'Succeeded'",
            [],
        )?;
        conn.execute(
            "INSERT INTO meta(key, value) VALUES (?1, 'done')",
            [META_LEGACY_SWEEP_SUCCESS_CLEARED],
        )?;
    }
    Ok(())
}

/// One run's currently indexed phase, error, and phase provenance.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct IndexedPhase {
    pub(crate) phase: String,
    pub(crate) error: Option<String>,
    /// `None` for a row written before provenance was recorded.
    pub(crate) source: Option<String>,
}

/// Read one run's [`IndexedPhase`] on an already-locked connection.
pub(crate) fn indexed_phase_on(
    conn: &Connection,
    namespace: &str,
    job_id: &str,
    epoch: &str,
) -> Result<Option<IndexedPhase>, IndexError> {
    let row = conn
        .query_row(
            &format!(
                "SELECT phase, error, {RUNS_PHASE_SOURCE_COLUMN} FROM runs \
                 WHERE namespace = ?1 AND job_id = ?2 AND epoch = ?3"
            ),
            rusqlite::params![namespace, job_id, epoch],
            |row| {
                Ok(IndexedPhase {
                    phase: row.get(0)?,
                    error: row.get(1)?,
                    source: row.get(2)?,
                })
            },
        )
        .optional()?;
    Ok(row)
}

/// Insert (or refresh-on-conflict) a run's created row on `conn`.
///
/// See [`RunsIndex::upsert_run_created`]; a fresh row is recorded as
/// [`PHASE_SOURCE_OPERATOR`]'s `Pending`, and an existing row's phase and
/// provenance are untouched.
pub(crate) fn execute_run_created(
    conn: &Connection,
    namespace: &str,
    job_id: &str,
    epoch: &str,
    spec: &Value,
) -> Result<(), IndexError> {
    let safe_spec = redact::omit_inline_records_carrier(
        &aiperf_core::model::exchange::redact::redact_endpoint_spec(spec),
    );
    let (model, endpoint) = redact::extract_model_endpoint(&safe_spec);
    let spec_blob = zstd_compress_json(&safe_spec)?;
    let now = unix_now();
    conn.execute(
        &format!(
            "INSERT INTO runs (\
                 namespace, job_id, epoch, phase, is_latest, created_unix, \
                 model, endpoint, spec_json, {RUNS_PHASE_SOURCE_COLUMN}\
             ) \
             VALUES (?1, ?2, ?3, 'Pending', 0, ?4, ?5, ?6, ?7, ?8) \
             ON CONFLICT(namespace, job_id, epoch) DO UPDATE SET \
                 model      = COALESCE(runs.model, excluded.model), \
                 endpoint   = COALESCE(runs.endpoint, excluded.endpoint), \
                 spec_json  = COALESCE(runs.spec_json, excluded.spec_json)"
        ),
        rusqlite::params![
            namespace,
            job_id,
            epoch,
            now,
            model,
            endpoint,
            spec_blob,
            PHASE_SOURCE_OPERATOR
        ],
    )?;
    Ok(())
}

/// The post-run state of one run, as both the operator's completion handlers
/// and the disk reconcile record it.
pub(crate) struct RunCompletion<'a> {
    pub(crate) summary_blob: &'a [u8],
    pub(crate) metrics: &'a Value,
    pub(crate) files: &'a [String],
    pub(crate) mtime_epoch: i64,
    pub(crate) start_time: Option<&'a str>,
    pub(crate) end_time: Option<&'a str>,
    pub(crate) total_size_bytes: i64,
    pub(crate) phase: &'a str,
    pub(crate) error: Option<&'a str>,
    /// The `phase_source` recorded with `phase`.
    pub(crate) phase_source: &'a str,
}

/// Record a run's post-run state on `conn`.
///
/// A confirmed `Cancelled` phase is monotonic, and its provenance stays with
/// it: a later completion cannot undo the cancellation or relabel its source.
pub(crate) fn execute_run_completed(
    conn: &Connection,
    namespace: &str,
    job_id: &str,
    epoch: &str,
    completion: &RunCompletion<'_>,
) -> Result<(), IndexError> {
    let metrics = completion.metrics;
    if !metrics.is_object() {
        return Err(IndexError::Payload(
            "metrics payload must be a mapping".to_owned(),
        ));
    }
    let summary_blob = redact_indexed_blob(completion.summary_blob)?;
    let redacted_error = completion.error.map(|value| {
        aiperf_core::model::exchange::redact::redact_url(
            &aiperf_core::model::exchange::redact::redact_string(value),
        )
    });
    let error = redacted_error
        .as_deref()
        .filter(|error| completion.phase != "Cancelled" && !error.is_empty());
    let (gpu_count, gpu_name) = summarize_telemetry(metrics.get("telemetry_data"))?;
    let metrics_payload = metrics
        .get("metrics")
        .filter(|value| value.is_object())
        .cloned()
        .unwrap_or_else(|| metrics.clone());
    let narrow = narrow_metric_columns(&metrics_payload)?;

    let mut cols: Vec<String> = [
        "namespace",
        "job_id",
        "epoch",
        "phase",
        "created_unix",
        "start_time",
        "end_time",
        "mtime_epoch",
        "gpu_count",
        "gpu_name",
        "file_count",
        "total_size_bytes",
        "metrics_json",
        "error",
        RUNS_PHASE_SOURCE_COLUMN,
    ]
    .iter()
    .map(|column| (*column).to_owned())
    .collect();
    let mut values: Vec<SqlValue> = vec![
        SqlValue::Text(namespace.to_owned()),
        SqlValue::Text(job_id.to_owned()),
        SqlValue::Text(epoch.to_owned()),
        SqlValue::Text(completion.phase.to_owned()),
        SqlValue::Integer(unix_now()),
        opt_text(completion.start_time),
        opt_text(completion.end_time),
        SqlValue::Integer(completion.mtime_epoch),
        SqlValue::Integer(gpu_count),
        gpu_name,
        SqlValue::Integer(completion.files.len() as i64),
        SqlValue::Integer(completion.total_size_bytes),
        SqlValue::Blob(summary_blob),
        opt_text(error),
        SqlValue::Text(completion.phase_source.to_owned()),
    ];
    for (column, value) in narrow {
        cols.push(column);
        values.push(value);
    }

    let placeholders = (1..=cols.len())
        .map(|index| format!("?{index}"))
        .collect::<Vec<_>>()
        .join(", ");
    let assignments = cols
        .iter()
        .filter(|column| {
            !matches!(
                column.as_str(),
                "namespace" | "job_id" | "epoch" | "created_unix"
            )
        })
        .map(|column| match column.as_str() {
            "phase" => run_phase_assignment(),
            // Marker-derived state can be corrected; lifecycle writes keep the
            // first observed cause except when cancellation clears it.
            "error" if completion.phase_source == PHASE_SOURCE_OPERATOR => run_error_assignment(),
            "error" => {
                "error = CASE WHEN runs.phase = 'Cancelled' THEN NULL ELSE excluded.error END"
                    .to_owned()
            }
            RUNS_PHASE_SOURCE_COLUMN => run_phase_source_assignment(),
            other => format!("{other} = excluded.{other}"),
        })
        .collect::<Vec<_>>()
        .join(", ");
    let sql = format!(
        "INSERT INTO runs ({}) VALUES ({placeholders}) \
         ON CONFLICT(namespace, job_id, epoch) DO UPDATE SET {assignments}",
        cols.join(", ")
    );
    conn.execute(&sql, params_from_iter(values))?;
    Ok(())
}

/// Read `meta.schema_version` as an integer, or `None` when absent.
fn read_schema_version(conn: &Connection) -> Result<Option<i64>, IndexError> {
    let has_meta: bool = conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta')",
        [],
        |row| row.get(0),
    )?;
    if !has_meta {
        return Ok(None);
    }
    let value: Option<String> = conn
        .query_row(
            "SELECT value FROM meta WHERE key = 'schema_version'",
            [],
            |row| row.get(0),
        )
        .optional()?;
    match value {
        None => Ok(None),
        Some(text) => text.trim().parse::<i64>().map(Some).map_err(|_| {
            IndexError::Payload(format!("meta.schema_version is not an integer: {text:?}"))
        }),
    }
}

/// Idempotent CREATE statements cannot repair a pre-existing partial table.
/// Do not stamp V1 until every column consumed by its readers exists.
fn validate_v1_columns(conn: &Connection) -> Result<(), IndexError> {
    let narrow = NARROW_METRICS
        .iter()
        .flat_map(|name| {
            NARROW_STATS
                .iter()
                .copied()
                .chain(std::iter::once("unit"))
                .map(move |stat| format!("{name}_{stat}"))
        })
        .collect::<Vec<_>>()
        .join(", ");
    conn.prepare(&format!(
        "SELECT {RUN_ROW_COLS}, spec_json, metrics_json, {narrow} FROM runs LIMIT 0"
    ))?;
    conn.prepare(&format!(
        "SELECT namespace, sweep_name, sweep_epoch, variation_idx,
        variation_values_json, mode, phase, pareto_rank, is_best,
        child_namespace, child_job_id, child_epoch, metrics_json, {narrow}
        FROM sweep_variations LIMIT 0"
    ))?;
    Ok(())
}

/// Validate before any schema or journal mutation.
fn check_schema_version(conn: &Connection, path: &Path) -> Result<Option<i64>, IndexError> {
    let version = read_schema_version(conn)?;
    if let Some(existing) = version
        && existing > SCHEMA_VERSION
    {
        return Err(IndexError::SchemaTooNew {
            path: path.to_path_buf(),
            existing,
            supported: SCHEMA_VERSION,
        });
    }
    Ok(version)
}

/// Read a `meta` value on an already-locked connection.
fn meta_value(conn: &Connection, key: &str) -> Result<Option<String>, IndexError> {
    Ok(conn
        .query_row("SELECT value FROM meta WHERE key = ?1", [key], |row| {
            row.get(0)
        })
        .optional()?)
}

/// Map a failed read-only open to the mount-vs-race distinction.
///
/// `unable to open database file` covers both a missing DB and a DB whose
/// directory denies the WAL sidecars, so the file is stat'd to tell the
/// expected startup race apart from a misconfigured mount.
fn classify_readonly_open_failure(path: &Path, error: rusqlite::Error) -> IndexError {
    let message = error.to_string().to_lowercase();
    if path.is_file()
        && (message.contains("readonly") || message.contains("unable to open database"))
    {
        return IndexError::ReadOnlyMount {
            path: path.to_path_buf(),
            detail: error.to_string(),
        };
    }
    IndexError::Sqlite(error)
}

/// Percent-quote a filesystem path for a SQLite URI, keeping `/` unescaped.
///
/// Matches `urllib.parse.quote(path, safe='/')`: unreserved characters
/// (`A-Za-z0-9-._~`) and `/` are preserved, everything else is `%XX`.
fn quote_path(path: &Path) -> String {
    let mut out = String::new();
    for byte in path.to_string_lossy().bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' | b'/' => {
                out.push(byte as char);
            }
            other => out.push_str(&format!("%{other:02X}")),
        }
    }
    out
}

/// The current unix time in whole seconds.
fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs() as i64)
        .unwrap_or(0)
}

/// Bind an optional text value.
fn opt_text(value: Option<&str>) -> SqlValue {
    match value {
        Some(text) => SqlValue::Text(text.to_owned()),
        None => SqlValue::Null,
    }
}

/// Hydrate a `runs` row from a query result.
fn row_to_run(row: &rusqlite::Row<'_>) -> rusqlite::Result<RunIndexRow> {
    Ok(RunIndexRow {
        namespace: row.get(0)?,
        job_id: row.get(1)?,
        epoch: row.get(2)?,
        phase: row.get(3)?,
        is_latest: row.get::<_, i64>(4)? != 0,
        start_time: row.get(5)?,
        end_time: row.get(6)?,
        created_unix: row.get(7)?,
        mtime_epoch: row.get(8)?,
        error: row.get::<_, Option<String>>(9)?.map(|error| {
            aiperf_core::model::exchange::redact::redact_url(
                &aiperf_core::model::exchange::redact::redact_string(&error),
            )
        }),
        model: row
            .get::<_, Option<String>>(10)?
            .map(|value| aiperf_core::model::exchange::redact::redact_url(&value)),
        endpoint: row
            .get::<_, Option<String>>(11)?
            .map(|value| aiperf_core::model::exchange::redact::redact_url(&value)),
        gpu_count: row.get(12)?,
        gpu_name: row.get(13)?,
        file_count: row.get(14)?,
        total_size_bytes: row.get(15)?,
        sweep_namespace: row.get(16)?,
        sweep_name: row.get(17)?,
        sweep_epoch: row.get(18)?,
        sweep_variation_idx: row.get(19)?,
    })
}

/// Convert one SQLite column to a JSON value.
///
/// Used by the read projections that return dict rows, mirroring Python's
/// `dict(zip(columns, row))` over `sqlite3` values. Blobs never appear on these
/// columns and map to `null`.
fn json_column(row: &rusqlite::Row<'_>, index: usize) -> rusqlite::Result<Value> {
    use rusqlite::types::ValueRef;
    Ok(match row.get_ref(index)? {
        ValueRef::Null => Value::Null,
        ValueRef::Integer(value) => Value::from(value),
        ValueRef::Real(value) => serde_json::Number::from_f64(value)
            .map(Value::Number)
            .unwrap_or(Value::Null),
        ValueRef::Text(bytes) => Value::String(String::from_utf8_lossy(bytes).into_owned()),
        ValueRef::Blob(_) => Value::Null,
    })
}

/// Extract `(gpu_count, representative_gpu_name)` from a telemetry payload.
fn summarize_telemetry(telemetry: Option<&Value>) -> Result<(i64, SqlValue), IndexError> {
    let Some(telemetry) = telemetry.filter(|value| value_is_truthy(value)) else {
        return Ok((0, SqlValue::Null));
    };
    let telemetry = telemetry
        .as_object()
        .ok_or_else(|| IndexError::Payload("telemetry must be a mapping".to_owned()))?;
    // Unlike the endpoint entries themselves, Python explicitly tolerates
    // non-mapping endpoints and gpus containers.
    let Some(endpoints) = telemetry.get("endpoints").and_then(Value::as_object) else {
        return Ok((0, SqlValue::Null));
    };
    let mut count = 0i64;
    let mut name = None;
    for endpoint in endpoints.values().filter(|value| value_is_truthy(value)) {
        let endpoint = endpoint.as_object().ok_or_else(|| {
            IndexError::Payload("telemetry endpoint must be a mapping".to_owned())
        })?;
        let Some(gpus) = endpoint.get("gpus").and_then(Value::as_object) else {
            continue;
        };
        count += gpus.len() as i64;
        if name.is_none() {
            for gpu in gpus.values().filter(|value| value_is_truthy(value)) {
                let gpu = gpu.as_object().ok_or_else(|| {
                    IndexError::Payload("telemetry GPU must be a mapping".to_owned())
                })?;
                if let Some(gpu_name) = gpu.get("gpu_name").filter(|value| value_is_truthy(value)) {
                    name = Some(sqlite_scalar(Some(gpu_name))?);
                    break;
                }
            }
        }
    }
    Ok((count, name.unwrap_or(SqlValue::Null)))
}

/// Bind the same scalar types accepted by Python's sqlite3, leaving numeric
/// strings to SQLite's column affinity rather than silently replacing them
/// with NULL. Unsupported containers and overflowing integers fail the write.
fn sqlite_scalar(value: Option<&Value>) -> Result<SqlValue, IndexError> {
    match value {
        None | Some(Value::Null) => Ok(SqlValue::Null),
        Some(Value::String(text)) => Ok(SqlValue::Text(text.clone())),
        Some(Value::Bool(flag)) => Ok(SqlValue::Integer(i64::from(*flag))),
        Some(Value::Number(number)) => {
            if let Some(value) = number.as_i64() {
                Ok(SqlValue::Integer(value))
            } else if number.is_u64() {
                Err(IndexError::Payload(
                    "SQLite integer out of range".to_owned(),
                ))
            } else {
                number
                    .as_f64()
                    .map(SqlValue::Real)
                    .ok_or_else(|| IndexError::Payload("unsupported SQLite number".to_owned()))
            }
        }
        Some(_) => Err(IndexError::Payload(
            "SQLite column value must be a scalar".to_owned(),
        )),
    }
}

/// Flatten the six [`NARROW_METRICS`] into the 24 flat-column pairs.
fn narrow_metric_columns(metrics: &Value) -> Result<Vec<(String, SqlValue)>, IndexError> {
    let metrics = metrics
        .as_object()
        .ok_or_else(|| IndexError::Payload("metrics payload must be a mapping".to_owned()))?;
    let mut out = Vec::with_capacity(NARROW_METRICS.len() * 4);
    for name in NARROW_METRICS {
        let metric = metrics.get(name).filter(|value| value_is_truthy(value));
        if metric.is_some_and(|value| !value.is_object()) {
            return Err(IndexError::Payload(format!(
                "metric {name} must be a mapping"
            )));
        }
        for stat in NARROW_STATS {
            let value = sqlite_scalar(metric.and_then(|metric| metric.get(stat)))?;
            out.push((format!("{name}_{stat}"), value));
        }
        let unit = sqlite_scalar(metric.and_then(|metric| metric.get("unit")))?;
        out.push((format!("{name}_unit"), unit));
    }
    Ok(out)
}

/// Compress raw bytes as a zstd frame.
pub(crate) fn zstd_compress_bytes(raw: &[u8]) -> Result<Vec<u8>, IndexError> {
    zstd::stream::encode_all(raw, 3)
        .map_err(|error| IndexError::Payload(format!("zstd compression failed: {error}")))
}

/// Serialize a JSON value and compress it as a zstd frame.
pub(crate) fn zstd_compress_json(value: &Value) -> Result<Vec<u8>, IndexError> {
    let bytes = serde_json::to_vec(value)
        .map_err(|error| IndexError::Payload(format!("json serialization failed: {error}")))?;
    zstd_compress_bytes(&bytes)
}

/// Decompress a zstd blob whether or not the frame carries a content size.
///
/// The completion handler writes its summary through a streaming compressor
/// that does not embed the content size, so a one-shot decompressor would fail
/// with "could not determine content size in frame header". A streaming
/// decoder handles both framed and stream-mode blobs.
pub fn zstd_decompress(blob: &[u8]) -> Result<Vec<u8>, IndexError> {
    zstd::stream::decode_all(blob)
        .map_err(|error| IndexError::Payload(format!("zstd decompression failed: {error}")))
}

/// Validate and redact the actual compressed metadata on both persistence and
/// read. An absent blob stays absent; malformed data is unavailable, never an
/// empty successful summary.
fn redact_indexed_blob(blob: &[u8]) -> Result<Vec<u8>, IndexError> {
    if blob.is_empty() {
        return Ok(Vec::new());
    }
    let decoded = decode_bounded_artifact(blob)?;
    let metadata: Value = serde_json::from_slice(&decoded).map_err(|error| {
        IndexError::Payload(format!("indexed metadata is not valid JSON: {error}"))
    })?;
    if !metadata.is_object() {
        return Err(IndexError::Payload(
            "indexed metadata must be a mapping".to_owned(),
        ));
    }
    let safe = aiperf_core::model::exchange::redact::redact_endpoint_spec(&metadata);
    if safe == metadata {
        Ok(blob.to_vec())
    } else {
        zstd_compress_json(&safe)
    }
}

/// Maximum bytes of a results-volume artifact the disk reconcile will ingest.
///
/// The index walks a shared results volume, so artifact reads use the core
/// no-follow regular-file opener and enforce the shared results-layout bound
/// during the read, never trusting a pre-open file size. The same policy applies
/// to summary exports, strategy aggregates and `children.json` manifests.
///
/// It is deliberately looser than the 4 MiB the results *archive* reader applies
/// to the same summary export (`MAX_SUMMARY_BYTES` in the `aiperf` binary's
/// kube roles module): an archive refusal is a visible error the
/// user can act on, while an indexer refusal drops the run out of the dashboard.
/// Hiding a run is the worse of the two failures, so the indexer's limit is the
/// looser one. A summary export is metrics plus the authored config — 23 KiB in
/// the largest fixture in this tree — so 64 MiB refuses nothing a run can
/// legitimately produce. The index uses this same generous bound for markers;
/// their writer separately caps them at 16 MiB (`MAX_READY_MARKER_BYTES`).
///
/// A refused ready run leaves the catalog incomplete: index-only reads are
/// gated and consumers must fall back to disk scans. Refusals and that degraded
/// catalog state are reported, rather than silently claiming complete coverage.
pub(crate) const MAX_ARTIFACT_BYTES: u64 = aiperf_results::results_layout::MAX_SWEEP_ARCHIVE_BYTES;

/// Decode a zstd-stored artifact, bounded as decoded.
///
/// The stored bound alone is not enough: a frame within
/// [`MAX_ARTIFACT_BYTES`] can decode to far more, so the decoded side is bounded
/// separately — the same two-sided shape the CLI's
/// `read_result_display_file_bounded` uses.
pub(crate) fn decode_bounded_artifact(blob: &[u8]) -> Result<Vec<u8>, IndexError> {
    let mut decoded = Vec::new();
    zstd::stream::read::Decoder::new(blob)
        .map_err(|error| IndexError::Payload(format!("zstd decoder failed: {error}")))?
        .take(MAX_ARTIFACT_BYTES + 1)
        .read_to_end(&mut decoded)
        .map_err(|error| IndexError::Payload(format!("zstd decompression failed: {error}")))?;
    if decoded.len() as u64 > MAX_ARTIFACT_BYTES {
        return Err(IndexError::Payload(format!(
            "decoded results-volume artifact exceeds {MAX_ARTIFACT_BYTES} bytes"
        )));
    }
    Ok(decoded)
}

/// Read stored bytes, reporting refusals but not expected retention races.
fn read_stored_artifact(path: &Path) -> Option<Vec<u8>> {
    let read = (|| -> std::io::Result<Vec<u8>> {
        let file = aiperf_core::fsio::artifact_file::open_no_follow(path)?;
        let mut bytes = Vec::new();
        file.take(MAX_ARTIFACT_BYTES + 1).read_to_end(&mut bytes)?;
        if bytes.len() as u64 > MAX_ARTIFACT_BYTES {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("results-volume artifact exceeds {MAX_ARTIFACT_BYTES} bytes"),
            ));
        }
        Ok(bytes)
    })();
    match read {
        Ok(bytes) => Some(bytes),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => {
            tracing::warn!(
                path = %path.display(),
                stage = "stored", error = %error,
                "runs index: refusing results artifact"
            );
            None
        }
    }
}

/// Decode an artifact without losing its path or its specific refusal cause.
fn decode_artifact(path: &Path, bytes: &[u8]) -> Option<Vec<u8>> {
    match decode_bounded_artifact(bytes) {
        Ok(decoded) => Some(decoded),
        Err(error) => {
            tracing::warn!(
                path = %path.display(),
                stage = "decoded", error = %error,
                "runs index: refusing results artifact"
            );
            None
        }
    }
}

/// Apply the same stored/decoded policy to every disk projection.
fn read_artifact(path: &Path) -> Option<Vec<u8>> {
    let bytes = read_stored_artifact(path)?;
    if path.extension().is_some_and(|ext| ext == "zst") {
        decode_artifact(path, &bytes)
    } else {
        Some(bytes)
    }
}

/// Parse peer JSON, retaining the path and parse cause in diagnostics.
fn parse_artifact_json(path: &Path, bytes: &[u8]) -> Option<Value> {
    match serde_json::from_slice(bytes) {
        Ok(value) => Some(value),
        Err(error) => {
            tracing::warn!(
                path = %path.display(),
                stage = "json", error = %error,
                "runs index: refusing results artifact"
            );
            None
        }
    }
}

/// Read a JSON artifact with the shared refusal policy.
fn read_json_artifact(path: &Path) -> Option<Value> {
    parse_artifact_json(path, &read_artifact(path)?)
}

/// Run `PRAGMA integrity_check` against `path`.
///
/// Returns `false` on any failure mode (file unreadable, not a SQLite DB, or
/// the pragma returning anything other than exactly `["ok"]`). Never raises.
pub fn integrity_check(path: &Path) -> bool {
    let Ok(conn) = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NOFOLLOW,
    ) else {
        return false;
    };
    let result = (|| -> rusqlite::Result<Vec<String>> {
        let mut statement = conn.prepare("PRAGMA integrity_check")?;
        statement
            .query_map([], |row| row.get::<_, String>(0))?
            .collect::<Result<Vec<_>, _>>()
    })();
    matches!(result, Ok(rows) if rows == ["ok"])
}

/// Quarantine a corrupt database and return the rename target, or `None` when
/// the database is absent or healthy.
///
/// The corrupt file is renamed to `<name>.broken-<unix>` for forensics, and the
/// orphaned `-wal`/`-shm` sidecars are unlinked: a stale `-wal` would be
/// replayed against the fresh database and re-corrupt it.
pub fn recover_corrupt_database(path: &Path) -> Result<Option<PathBuf>, IndexError> {
    let _maintenance = CATALOG_MAINTENANCE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if path.exists() && integrity_check(path) {
        return Ok(None);
    }
    if let Some(base) = path.parent()
        && !mark_catalog_incomplete(base)
    {
        return Err(IndexError::Payload(
            "cannot invalidate catalog proof before recovery".to_owned(),
        ));
    }
    if !path.exists() {
        return Ok(None);
    }
    let file_name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "index".to_owned());
    let broken = path.with_file_name(format!(
        "{file_name}.broken-{}-{:032x}",
        unix_now(),
        rand::random::<u128>()
    ));
    // Do not expose an absent DB name until stale replay sidecars are gone.
    // On a removal failure the original corrupt file still blocks reopening.
    for suffix in ["-wal", "-shm"] {
        let sidecar = path.with_file_name(format!("{file_name}{suffix}"));
        // Python's `sidecar.unlink(missing_ok=True)` ignores only `NotFound`.
        // Any other failure — a permission denial, a directory where a file is
        // expected — aborts startup there, and it has to here too: a stale WAL
        // that could not be removed would be replayed against the fresh
        // database and re-corrupt it, so reporting a successful quarantine
        // while the sidecar survives would be a false claim at exactly the
        // boundary this helper exists to protect.
        match std::fs::remove_file(&sidecar) {
            Ok(()) => {}
            Err(source) if source.kind() == std::io::ErrorKind::NotFound => {}
            Err(source) => {
                return Err(IndexError::Io {
                    path: sidecar,
                    source,
                });
            }
        }
    }
    std::fs::rename(path, &broken).map_err(|source| IndexError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(Some(broken))
}

#[cfg(test)]
#[path = "runs_index/reconcile_tests.rs"]
mod reconcile_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tempfile::TempDir;

    fn open_index() -> (TempDir, RunsIndex) {
        let dir = tempfile::tempdir().expect("temp dir");
        let index = RunsIndex::open(&dir.path().join("idx.sqlite")).expect("open index");
        (dir, index)
    }

    fn complete_metrics(index: &RunsIndex, metrics: &Value) -> Result<(), IndexError> {
        index.upsert_run_completed(
            "ns",
            "job",
            "1700000000",
            &zstd_compress_json(&json!({})).expect("summary blob"),
            metrics,
            &[],
            1,
            None,
            None,
            0,
            "Succeeded",
            None,
        )
    }

    #[test]
    fn parity_non_dict_metrics_refuse_completion_without_mutating_the_row() {
        for metric in [json!(5), json!("fast"), json!([1])] {
            let (_dir, index) = open_index();
            index
                .upsert_run_created("ns", "job", "1700000000", &json!({}))
                .expect("create");
            let result =
                complete_metrics(&index, &json!({"metrics": {"request_throughput": metric}}));
            assert!(
                result.is_err(),
                "truthy non-dict metric must fail: {metric}"
            );
            assert_eq!(
                index
                    .get_run("ns", "job", "1700000000")
                    .expect("get")
                    .expect("row")
                    .phase,
                "Pending"
            );
            assert_eq!(
                scalar_i64(
                    &index,
                    "SELECT COUNT(*) FROM runs WHERE metrics_json IS NOT NULL"
                ),
                0
            );
        }
    }

    #[test]
    fn parity_string_stats_retain_sqlite_affinity_in_runs_and_sweeps() {
        let (_dir, index) = open_index();
        let metrics = json!({"request_throughput": {"avg": "12.5", "p50": "not numeric", "p99": true, "unit": 7}});
        complete_metrics(&index, &json!({"metrics": metrics})).expect("complete");
        index
            .upsert_sweep_variation(
                "ns",
                "sweep",
                "1700000000",
                0,
                &json!({}),
                "INDEPENDENT",
                Some("Succeeded"),
                &metrics,
                None,
                &zstd_compress_json(&json!({})).expect("summary blob"),
            )
            .expect("sweep");
        for table in ["runs", "sweep_variations"] {
            let conn = index.lock();
            let values: (f64, String, f64, String) = conn.query_row(
                &format!("SELECT request_throughput_avg, request_throughput_p50, request_throughput_p99, request_throughput_unit FROM {table}"),
                [], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
            )
            .expect("SQLite affinity values, not NULL");
            assert_eq!(
                values,
                (12.5, "not numeric".to_owned(), 1.0, "7".to_owned())
            );
        }
    }

    #[test]
    fn parity_telemetry_shape_errors_match_python_get_boundaries() {
        for telemetry in [
            json!(5),
            json!({"endpoints": {"ep": 5}}),
            json!({"endpoints": {"ep": {"gpus": {"0": 5}}}}),
        ] {
            let (_dir, index) = open_index();
            assert!(
                complete_metrics(&index, &json!({"telemetry_data": telemetry})).is_err(),
                "invalid telemetry must fail: {telemetry}"
            );
            assert_eq!(scalar_i64(&index, "SELECT COUNT(*) FROM runs"), 0);
        }
        for telemetry in [
            json!({"endpoints": 5}),
            json!({"endpoints": {"ep": {"gpus": 5}}}),
            json!({"endpoints": {"ep": false}}),
        ] {
            let (_dir, index) = open_index();
            complete_metrics(&index, &json!({"telemetry_data": telemetry}))
                .expect("Python tolerates this shape");
        }
    }

    #[cfg(unix)]
    #[test]
    fn parity_unreadable_directory_aborts_bootstrap_and_clears_completeness() {
        use std::os::unix::fs::PermissionsExt;
        for relative in ["blocked", "ns/job", "ns/sweeps", "ns/sweeps/sweep"] {
            let (_dir, index) = open_index();
            let base = tempfile::tempdir().expect("base");
            std::fs::create_dir_all(base.path().join("healthy/job")).expect("healthy namespace");
            let blocked = base.path().join(relative);
            std::fs::create_dir_all(&blocked).expect("blocked directory");
            assert!(mark_catalog_complete(base.path()));
            std::fs::set_permissions(&blocked, std::fs::Permissions::from_mode(0o000))
                .expect("deny listing");
            let cannot_list = std::fs::read_dir(&blocked).is_err();
            let result = index.bootstrap(base.path(), false);
            std::fs::set_permissions(&blocked, std::fs::Permissions::from_mode(0o700))
                .expect("restore permissions");
            if !cannot_list {
                eprintln!("skipping mode-000 case: this process can still list the directory");
                continue;
            }
            assert!(
                result.is_err(),
                "unreadable {relative} must abort bootstrap"
            );
            assert!(
                !catalog_is_complete(base.path()),
                "unreadable {relative} must not certify completeness"
            );
        }
    }

    #[test]
    fn parity_null_legacy_sweep_values_skip_only_the_bad_group() {
        let (_dir, index) = open_index();
        let base = tempfile::tempdir().expect("base");
        let epoch = base.path().join("ns/sweeps/sweep/1700000000");
        std::fs::create_dir_all(&epoch).expect("epoch");
        std::fs::write(
            epoch.join("aggregate.json"),
            serde_json::to_vec(&json!({"per_combination_metrics": [
                {"variation_idx": 0, "variation_values": null},
                {"variation_idx": 1}
            ]}))
            .expect("json"),
        )
        .expect("aggregate");
        assert_eq!(
            index
                .bootstrap(base.path(), false)
                .expect("bootstrap")
                .sweep_variations_indexed,
            1
        );
        assert_eq!(
            scalar_i64(&index, "SELECT variation_idx FROM sweep_variations"),
            1
        );
    }

    /// Linked namespace and job directories are never followed or imported,
    /// but one planted link must not abort the whole rebuild: the entry is
    /// skipped, real sibling runs are still indexed, and the catalog is
    /// marked incomplete.
    #[cfg(unix)]
    #[test]
    fn bootstrap_skips_linked_directories_without_importing_or_aborting() {
        use std::os::unix::fs::symlink;
        let (_dir, index) = open_index();
        let base = tempfile::tempdir().expect("base");
        let storage = tempfile::tempdir().expect("storage");
        let run = base.path().join("ns/job/1700000000");
        std::fs::create_dir_all(&run).expect("run");
        std::fs::write(run.join(READY_MARKER), b"{}").expect("ready");
        std::fs::write(storage.path().join("summary.json"), b"{\"metrics\":{}}").expect("summary");
        symlink(
            storage.path().join("summary.json"),
            run.join(layout::SUMMARY_JSON_NAME),
        )
        .expect("summary link");
        std::fs::write(storage.path().join("artifact"), b"artifact").expect("artifact");
        symlink(storage.path().join("artifact"), run.join("artifact.txt")).expect("artifact link");
        ready_run_with_summary(base.path(), "1700000002", b"{\"metrics\":{}}");
        std::fs::create_dir(storage.path().join("job")).expect("external job directory");
        symlink(storage.path().join("job"), base.path().join("ns/linked")).expect("job link");
        symlink(&run, storage.path().join("job/1700000001")).expect("epoch link");
        symlink(storage.path(), base.path().join("linked-ns")).expect("namespace link");
        assert!(mark_catalog_complete(base.path()));

        let stats = index
            .bootstrap(base.path(), false)
            .expect("one linked entry must not abort the rebuild");

        assert!(!stats.catalog_complete);
        assert!(!catalog_is_complete(base.path()));
        assert_eq!(stats.runs_indexed, 1, "the real sibling run is indexed");
        assert!(
            index
                .get_run("ns", "job", "1700000002")
                .expect("get")
                .is_some()
        );
        for (namespace, job, epoch) in [
            ("ns", "linked", "1700000000"),
            ("ns", "linked", "1700000001"),
            ("linked-ns", "job", "1700000000"),
        ] {
            assert!(
                index.get_run(namespace, job, epoch).expect("get").is_none(),
                "{namespace}/{job}/{epoch} must not be imported through a link"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn bootstrap_refuses_symlinked_run_ancestors() {
        use std::os::unix::fs::symlink;
        let (_dir, index) = open_index();
        let base = tempfile::tempdir().expect("base");
        let storage = tempfile::tempdir().expect("storage");
        let run = storage.path().join("job/1700000000");
        std::fs::create_dir_all(&run).expect("external run");
        std::fs::write(
            run.join(READY_MARKER),
            br#"{"ready":true,"terminal_phase":"Succeeded"}"#,
        )
        .expect("external success");
        std::fs::write(run.join(layout::SUMMARY_JSON_NAME), b"{\"metrics\":{}}").expect("summary");
        std::fs::create_dir_all(base.path().join("ns")).expect("namespace");
        symlink(storage.path().join("job"), base.path().join("ns/job")).expect("job link");
        assert_eq!(
            index
                .bootstrap(base.path(), false)
                .expect("bootstrap")
                .runs_indexed,
            0
        );
        assert!(!catalog_is_complete(base.path()));
    }

    #[cfg(unix)]
    #[test]
    fn bootstrap_refuses_a_symlinked_ready_marker() {
        use std::os::unix::fs::symlink;
        let (_dir, index) = open_index();
        let base = tempfile::tempdir().expect("base");
        let run = base.path().join("ns/job/1700000000");
        std::fs::create_dir_all(&run).expect("run");
        std::fs::write(run.join(layout::SUMMARY_JSON_NAME), b"{\"metrics\":{}}").expect("summary");
        let external = base.path().join("external.json");
        std::fs::write(&external, br#"{"ready":true,"terminal_phase":"Succeeded"}"#)
            .expect("external success");
        symlink(&external, run.join(READY_MARKER)).expect("marker link");
        for force in [false, true] {
            let stats = index.bootstrap(base.path(), force).expect("bootstrap");
            assert_eq!(stats.runs_indexed, 0);
            assert!(!stats.catalog_complete);
            assert!(!catalog_is_complete(base.path()));
            // The next pass must also refuse a dangling marker link.
            if external.exists() {
                std::fs::remove_file(&external).expect("remove link target");
            }
        }
        std::fs::remove_file(run.join(READY_MARKER)).expect("remove marker link");
        std::fs::write(
            run.join(READY_MARKER),
            br#"{"ready":true,"terminal_phase":"Succeeded"}"#,
        )
        .expect("regular marker control");
        let stats = index.bootstrap(base.path(), false).expect("safe bootstrap");
        assert_eq!(stats.runs_indexed, 1);
        assert!(stats.catalog_complete);
        assert_eq!(phase_row(&index, "1700000000").0, "Succeeded");
    }

    /// A ready run directory at `<base>/ns/job/<epoch>` carrying `summary`.
    fn ready_run_with_summary(base: &Path, epoch: &str, summary: &[u8]) {
        let run = base.join("ns").join("job").join(epoch);
        std::fs::create_dir_all(&run).expect("run dir");
        std::fs::write(run.join(READY_MARKER), b"{\"ready\": true}").expect("ready marker");
        std::fs::write(run.join(layout::SUMMARY_JSON_NAME), summary).expect("summary");
    }

    /// A *valid* JSON object whose serialized form is `bytes` long.
    ///
    /// Validity is what makes the bound tests non-vacuous: a summary that is
    /// merely unparseable is already skipped by the JSON parse, so it would
    /// pass against the unbounded read too. Only a summary the index would
    /// otherwise ingest can prove the bound is what refuses it.
    pub(crate) fn padded_json_object(bytes: usize) -> Vec<u8> {
        let head = b"{\"metrics\":{},\"pad\":\"";
        let tail = b"\"}";
        assert!(
            bytes > head.len() + tail.len(),
            "fixture must fit its own JSON"
        );
        let mut payload = Vec::with_capacity(bytes);
        payload.extend_from_slice(head);
        payload.resize(bytes - tail.len(), b'x');
        payload.extend_from_slice(tail);
        payload
    }

    /// A summary past the artifact bound is skipped, not allocated.
    ///
    /// The fixture is *valid* JSON, so only the bound can refuse it. The
    /// in-bound control run is what proves the harness would otherwise ingest
    /// it, so the skip is the bound and not an unrelated fixture problem.
    #[test]
    fn bootstrap_skips_a_run_whose_summary_exceeds_the_artifact_bound() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::bootstrap_skips_a_run_whose_summary_exceeds_the_artifact_bound"
            ),
            &[],
        ) {
            return;
        }
        let (_dir, index) = open_index();
        let base = tempfile::tempdir().expect("base");
        ready_run_with_summary(base.path(), "1700000001", &padded_json_object(1024));
        ready_run_with_summary(
            base.path(),
            "1700000000",
            &padded_json_object(MAX_ARTIFACT_BYTES as usize + 1),
        );

        assert!(mark_catalog_complete(base.path()));
        let (report, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            index.bootstrap(base.path(), false).expect("bootstrap")
        });
        assert!(!catalog_is_complete(base.path()));
        let path = base
            .path()
            .join("ns/job/1700000000")
            .join(layout::SUMMARY_JSON_NAME);
        assert!(logs.contains(&path.display().to_string()), "{logs}");
        assert!(
            logs.contains("results-volume artifact exceeds 67108864 bytes"),
            "{logs}"
        );
        assert!(logs.contains("catalog degraded: incomplete"), "{logs}");
        assert_eq!(
            report.runs_indexed, 1,
            "only the in-bound control run may be ingested"
        );
        assert!(
            index
                .get_run("ns", "job", "1700000000")
                .expect("get")
                .is_none(),
            "the skipped run must not have a row"
        );
        assert!(
            index
                .get_run("ns", "job", "1700000001")
                .expect("get")
                .is_some(),
            "the in-bound control run must still be ingested"
        );
    }

    /// A compressed summary whose *decoded* size is past the bound is skipped.
    ///
    /// The frame itself is tiny, so the stored-side bound passes and only the
    /// decoded-side bound can stop it — the case a stored-only bound would miss.
    /// The decoded content is valid JSON, so the parse cannot be what refuses it.
    #[test]
    fn bootstrap_skips_a_run_whose_compressed_summary_decodes_past_the_bound() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::bootstrap_skips_a_run_whose_compressed_summary_decodes_past_the_bound"
            ),
            &[],
        ) {
            return;
        }
        let (_dir, index) = open_index();
        let base = tempfile::tempdir().expect("base");
        let stored = zstd_compress_bytes(&padded_json_object(MAX_ARTIFACT_BYTES as usize + 1))
            .expect("compress summary");
        assert!(
            stored.len() as u64 <= MAX_ARTIFACT_BYTES,
            "the fixture must fit the stored bound, or it would not exercise the decoded one"
        );
        let run = base.path().join("ns").join("job").join("1700000000");
        std::fs::create_dir_all(&run).expect("run dir");
        std::fs::write(run.join(READY_MARKER), b"{\"ready\": true}").expect("ready marker");
        std::fs::write(
            run.join(format!("{}.zst", layout::SUMMARY_JSON_NAME)),
            &stored,
        )
        .expect("summary");

        let control = base.path().join("ns/job/1700000001");
        std::fs::create_dir_all(&control).expect("control dir");
        std::fs::write(control.join(READY_MARKER), b"{}").expect("control marker");
        std::fs::write(
            control.join(format!("{}.zst", layout::SUMMARY_JSON_NAME)),
            zstd_compress_bytes(&padded_json_object(1024)).expect("control compressed summary"),
        )
        .expect("control summary");
        assert!(mark_catalog_complete(base.path()));
        let (report, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            index.bootstrap(base.path(), false).expect("bootstrap")
        });
        assert_eq!(
            report.runs_indexed, 1,
            "only the compressed control survives"
        );
        assert!(
            index
                .get_run("ns", "job", "1700000000")
                .expect("get")
                .is_none()
        );
        assert!(
            index
                .get_run("ns", "job", "1700000001")
                .expect("get")
                .is_some()
        );
        assert!(!catalog_is_complete(base.path()));
        let path = run.join(format!("{}.zst", layout::SUMMARY_JSON_NAME));
        assert!(logs.contains(&path.display().to_string()), "{logs}");
        assert!(
            logs.contains("decoded results-volume artifact exceeds 67108864 bytes"),
            "{logs}"
        );
        assert!(logs.contains("catalog degraded: incomplete"), "{logs}");
    }

    #[test]
    fn artifact_read_policy_keeps_absence_quiet_and_reports_real_io_errors() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::artifact_read_policy_keeps_absence_quiet_and_reports_real_io_errors"
            ),
            &[],
        ) {
            return;
        }
        let dir = tempfile::tempdir().expect("dir");
        let missing = dir.path().join("removed-summary.json");
        let (value, logs) =
            aiperf_test_support::tracing_capture::capture_logs(|| read_stored_artifact(&missing));
        assert!(value.is_none());
        assert!(
            logs.is_empty(),
            "expected retention absence is quiet: {logs}"
        );
        let (value, logs) =
            aiperf_test_support::tracing_capture::capture_logs(|| read_stored_artifact(dir.path()));
        assert!(value.is_none());
        assert!(logs.contains(&dir.path().display().to_string()), "{logs}");
        assert!(logs.contains("stage=\"stored\""), "{logs}");
        assert!(logs.contains("error="), "{logs}");
    }

    #[test]
    fn refused_ready_markers_cannot_publish_succeeded_and_warn_with_the_cause() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::refused_ready_markers_cannot_publish_succeeded_and_warn_with_the_cause"
            ),
            &[],
        ) {
            return;
        }
        let (_dir, index) = open_index();
        let base = tempfile::tempdir().expect("base");
        ready_run_with_summary(base.path(), "1700000000", b"{\"metrics\":{}}");
        ready_run_with_summary(base.path(), "1700000001", b"{\"metrics\":{}}");
        let marker = base.path().join("ns/job/1700000000").join(READY_MARKER);
        let control_marker = base.path().join("ns/job/1700000001").join(READY_MARKER);
        std::fs::write(&control_marker, b"{\"was_cancelled\":true}").expect("cancelled marker");
        for (bytes, cause) in [
            (b"not json".to_vec(), "expected ident"),
            (b"null".to_vec(), "ready marker must be a JSON object"),
            (b"[]".to_vec(), "ready marker must be a JSON object"),
            (
                padded_json_object(MAX_ARTIFACT_BYTES as usize + 1),
                "results-volume artifact exceeds 67108864 bytes",
            ),
        ] {
            std::fs::write(&marker, bytes).expect("refused marker");
            assert!(mark_catalog_complete(base.path()));
            let (report, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
                index.bootstrap(base.path(), false).expect("bootstrap")
            });
            assert_eq!(report.runs_indexed, 1);
            assert!(
                index
                    .get_run("ns", "job", "1700000000")
                    .expect("get")
                    .is_none()
            );
            let control = index
                .get_run("ns", "job", "1700000001")
                .expect("get")
                .expect("control");
            assert_eq!(control.phase, "Cancelled");
            assert!(!catalog_is_complete(base.path()));
            assert!(logs.contains(&marker.display().to_string()), "{logs}");
            assert!(logs.contains(cause), "{logs}");
            assert!(logs.contains("catalog degraded: incomplete"), "{logs}");
        }
        std::fs::write(
            &marker,
            b"{\"terminal_phase\":\"Failed\",\"terminal_error\":\"export failed\"}",
        )
        .expect("failed marker");
        let (report, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            index
                .bootstrap(base.path(), false)
                .expect("repaired bootstrap")
        });
        assert_eq!(report.runs_indexed, 2);
        let repaired = index
            .get_run("ns", "job", "1700000000")
            .expect("get")
            .expect("repaired row");
        assert_eq!(repaired.phase, "Failed");
        assert_eq!(repaired.error.as_deref(), Some("export failed"));
        assert!(catalog_is_complete(base.path()));
        assert!(logs.is_empty(), "valid terminal markers: {logs}");
        std::fs::write(&marker, b"null").expect("unreadable terminal state");
        let (report, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            index
                .bootstrap(base.path(), false)
                .expect("subsequent bootstrap")
        });
        assert_eq!(report.runs_indexed, 1);
        let retained = index
            .get_run("ns", "job", "1700000000")
            .expect("get")
            .expect("retained terminal row");
        assert_eq!(retained.phase, "Failed");
        assert_eq!(retained.error.as_deref(), Some("export failed"));
        assert!(!catalog_is_complete(base.path()));
        assert!(
            logs.contains("ready marker must be a JSON object"),
            "{logs}"
        );
    }

    fn scalar_i64(index: &RunsIndex, sql: &str) -> i64 {
        let conn = index.lock();
        conn.query_row(sql, [], |row| row.get(0)).expect("scalar")
    }

    /// The exact `runs` column list, derived from `_SCHEMA_V1`.
    fn expected_runs_columns() -> Vec<(&'static str, &'static str, bool)> {
        let mut columns: Vec<(&'static str, &'static str, bool)> = vec![
            ("namespace", "TEXT", true),
            ("job_id", "TEXT", true),
            ("epoch", "TEXT", true),
            ("phase", "TEXT", true),
            ("is_latest", "INTEGER", true),
            ("start_time", "TEXT", false),
            ("end_time", "TEXT", false),
            ("created_unix", "INTEGER", true),
            ("mtime_epoch", "INTEGER", false),
            ("error", "TEXT", false),
            ("model", "TEXT", false),
            ("endpoint", "TEXT", false),
            ("gpu_count", "INTEGER", true),
            ("gpu_name", "TEXT", false),
            ("file_count", "INTEGER", true),
            ("total_size_bytes", "INTEGER", true),
            ("spec_json", "BLOB", false),
        ];
        for name in NARROW_METRICS {
            for stat in NARROW_STATS {
                columns.push((
                    Box::leak(format!("{name}_{stat}").into_boxed_str()),
                    "REAL",
                    false,
                ));
            }
            columns.push((
                Box::leak(format!("{name}_unit").into_boxed_str()),
                "TEXT",
                false,
            ));
        }
        columns.extend([
            ("metrics_json", "BLOB", false),
            ("sweep_namespace", "TEXT", false),
            ("sweep_name", "TEXT", false),
            ("sweep_epoch", "TEXT", false),
            ("sweep_variation_idx", "INTEGER", false),
            // Added by the writer's additive migration, after the parity DDL.
            (RUNS_PHASE_SOURCE_COLUMN, "TEXT", false),
        ]);
        columns
    }

    fn table_columns(index: &RunsIndex, table: &str) -> Vec<(String, String, bool, i64)> {
        let conn = index.lock();
        let mut statement = conn
            .prepare(&format!("PRAGMA table_info({table})"))
            .expect("prepare table_info");
        statement
            .query_map([], |row| {
                Ok((
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, i64>(3)? != 0,
                    row.get::<_, i64>(5)?,
                ))
            })
            .expect("query table_info")
            .collect::<Result<Vec<_>, _>>()
            .expect("collect table_info")
    }

    fn object_names(index: &RunsIndex, kind: &str) -> Vec<String> {
        let conn = index.lock();
        let mut statement = conn
            .prepare("SELECT name FROM sqlite_master WHERE type = ?1 AND name NOT LIKE 'sqlite_%' ORDER BY name")
            .expect("prepare sqlite_master");
        statement
            .query_map([kind], |row| row.get::<_, String>(0))
            .expect("query sqlite_master")
            .collect::<Result<Vec<_>, _>>()
            .expect("collect sqlite_master")
    }

    #[test]
    fn schema_matches_the_python_ddl() {
        let (_dir, index) = open_index();

        assert_eq!(
            object_names(&index, "table"),
            ["meta", "runs", "sweep_variations"]
        );
        assert_eq!(object_names(&index, "view"), ["runs_latest"]);
        assert_eq!(
            object_names(&index, "index"),
            [
                "runs_model",
                "runs_one_latest",
                "runs_start_time",
                "runs_sweep_link",
                "sweep_variations_best",
                "sweep_variations_pareto",
            ]
        );

        let runs = table_columns(&index, "runs");
        let expected = expected_runs_columns();
        assert_eq!(runs.len(), expected.len(), "runs column count");
        for (actual, want) in runs.iter().zip(expected.iter()) {
            assert_eq!(actual.0, want.0, "runs column name");
            assert_eq!(actual.1, want.1, "runs column type for {}", want.0);
            assert_eq!(actual.2, want.2, "runs notnull for {}", want.0);
        }
        assert_eq!(
            runs.iter()
                .filter(|column| column.3 > 0)
                .map(|column| column.0.clone())
                .collect::<Vec<_>>(),
            ["namespace", "job_id", "epoch"]
        );

        let sweeps = table_columns(&index, "sweep_variations");
        assert_eq!(
            sweeps
                .iter()
                .map(|column| column.0.clone())
                .collect::<Vec<_>>(),
            [
                "namespace",
                "sweep_name",
                "sweep_epoch",
                "variation_idx",
                "variation_values_json",
                "mode",
                "phase",
                "pareto_rank",
                "is_best",
                "child_namespace",
                "child_job_id",
                "child_epoch",
                "request_throughput_avg",
                "request_throughput_p50",
                "request_throughput_p99",
                "request_throughput_unit",
                "request_latency_avg",
                "request_latency_p50",
                "request_latency_p99",
                "request_latency_unit",
                "time_to_first_token_avg",
                "time_to_first_token_p50",
                "time_to_first_token_p99",
                "time_to_first_token_unit",
                "output_token_throughput_avg",
                "output_token_throughput_p50",
                "output_token_throughput_p99",
                "output_token_throughput_unit",
                "output_token_throughput_per_user_avg",
                "output_token_throughput_per_user_p50",
                "output_token_throughput_per_user_p99",
                "output_token_throughput_per_user_unit",
                "inter_token_latency_avg",
                "inter_token_latency_p50",
                "inter_token_latency_p99",
                "inter_token_latency_unit",
                "metrics_json",
            ]
        );
        assert_eq!(
            sweeps
                .iter()
                .filter(|column| column.3 > 0)
                .map(|column| column.0.clone())
                .collect::<Vec<_>>(),
            ["namespace", "sweep_name", "sweep_epoch", "variation_idx"]
        );
        assert_eq!(
            table_columns(&index, "meta")
                .iter()
                .map(|column| column.0.clone())
                .collect::<Vec<_>>(),
            ["key", "value"]
        );

        // The partial unique index is the concurrency guarantee; its predicate
        // must survive any edit to the DDL.
        let conn = index.lock();
        let sql: String = conn
            .query_row(
                "SELECT sql FROM sqlite_master WHERE name = 'runs_one_latest'",
                [],
                |row| row.get(0),
            )
            .expect("runs_one_latest sql");
        assert!(
            sql.contains("UNIQUE"),
            "runs_one_latest must be unique: {sql}"
        );
        assert!(
            sql.contains("WHERE is_latest = 1"),
            "runs_one_latest must be partial: {sql}"
        );
    }

    #[test]
    fn open_records_schema_version_and_rejects_a_newer_one() {
        let (_dir, index) = open_index();
        assert_eq!(
            index.get_meta(META_SCHEMA_VERSION).expect("meta"),
            Some("1".to_owned())
        );

        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("future.sqlite");
        {
            let conn = Connection::open(&path).expect("open raw");
            conn.execute_batch(
                "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);\
                 INSERT INTO meta(key, value) VALUES ('schema_version', '2');",
            )
            .expect("seed future db");
        }
        let error = RunsIndex::open(&path).expect_err("must refuse a newer schema");
        assert!(matches!(
            error,
            IndexError::SchemaTooNew { existing: 2, .. }
        ));
    }

    #[test]
    fn upsert_run_created_preserves_completed_fields_via_coalesce() {
        let (_dir, index) = open_index();
        let spec = json!({
            "benchmark": {
                "endpoint": {"urls": ["https://user:secret@host/v1?api_key=abc"], "headers": {"Authorization": "Bearer x"}},
                "models": {"items": [{"name": "llama"}]}
            }
        });
        index
            .upsert_run_created("ns", "job", "1700000000", &spec)
            .expect("create");

        let row = index
            .get_run("ns", "job", "1700000000")
            .expect("get")
            .expect("row");
        assert_eq!(row.phase, "Pending");
        assert!(!row.is_latest);
        assert_eq!(row.model.as_deref(), Some("llama"));
        assert_eq!(
            row.endpoint.as_deref(),
            Some("https://<redacted>@host/v1?api_key=<redacted>")
        );
        let stored = index
            .get_run_spec("ns", "job", Some("1700000000"))
            .expect("spec")
            .expect("stored spec");
        assert_eq!(
            stored["benchmark"]["endpoint"]["headers"]["Authorization"],
            json!("<redacted>")
        );
        assert_eq!(
            stored["benchmark"]["endpoint"]["apiKey"],
            Value::Null,
            "apiKey absent stays absent"
        );

        // A completion writes metrics; a later create event must not erase them.
        index
            .upsert_run_completed(
                "ns",
                "job",
                "1700000000",
                &zstd_compress_json(&json!({})).expect("summary blob"),
                &json!({"metrics": {"request_throughput": {"avg": 12.5, "unit": "req/s"}}}),
                &["a".to_owned(), "b".to_owned()],
                1_700_000_100,
                Some("2026-01-01T00:00:00+00:00"),
                Some("2026-01-01T00:01:00+00:00"),
                4096,
                "Succeeded",
                None,
            )
            .expect("completed");
        index
            .upsert_run_created("ns", "job", "1700000000", &spec)
            .expect("re-create");

        let row = index
            .get_run("ns", "job", "1700000000")
            .expect("get")
            .expect("row");
        assert_eq!(
            row.phase, "Succeeded",
            "create must not reset a completed phase"
        );
        assert_eq!(row.file_count, 2);
        assert_eq!(row.total_size_bytes, 4096);
        let conn = index.lock();
        let throughput: f64 = conn
            .query_row(
                "SELECT request_throughput_avg FROM runs WHERE epoch = '1700000000'",
                [],
                |row| row.get(0),
            )
            .expect("narrow value");
        assert_eq!(throughput, 12.5);
        let unit: String = conn
            .query_row(
                "SELECT request_throughput_unit FROM runs WHERE epoch = '1700000000'",
                [],
                |row| row.get(0),
            )
            .expect("unit");
        assert_eq!(unit, "req/s");
    }

    #[test]
    fn cancelled_phase_is_monotonic_across_every_write_path() {
        let (_dir, index) = open_index();
        index
            .upsert_run_created("ns", "job", "1700000000", &json!({}))
            .expect("create");
        index
            .upsert_run_phase("ns", "job", "1700000000", "Cancelled")
            .expect("cancel");
        index
            .upsert_run_phase("ns", "job", "1700000000", "Running")
            .expect("late phase");
        assert_eq!(
            index
                .get_run("ns", "job", "1700000000")
                .expect("get")
                .expect("row")
                .phase,
            "Cancelled"
        );

        // A completion must not undo Cancelled, and must not resurrect an error.
        index
            .upsert_run_completed(
                "ns",
                "job",
                "1700000000",
                &zstd_compress_json(&json!({})).expect("summary blob"),
                &json!({}),
                &[],
                1,
                None,
                None,
                0,
                "Succeeded",
                Some("boom"),
            )
            .expect("completed");
        let row = index
            .get_run("ns", "job", "1700000000")
            .expect("get")
            .expect("row");
        assert_eq!(row.phase, "Cancelled");
        assert_eq!(row.error, None);
        assert_eq!(
            phase_row(&index, "1700000000").2.as_deref(),
            Some(PHASE_SOURCE_OPERATOR)
        );

        // A failure must not undo Cancelled either, but does stamp end_time.
        index
            .upsert_run_failed("ns", "job", "1700000000", "boom", "Failed")
            .expect("failed");
        let row = index
            .get_run("ns", "job", "1700000000")
            .expect("get")
            .expect("row");
        assert_eq!(row.phase, "Cancelled");
        assert_eq!(row.error, None);
        assert!(row.end_time.is_some(), "end_time is stamped regardless");
    }

    #[test]
    fn successful_completion_does_not_attest_a_legacy_cancellation() {
        let dir = tempfile::tempdir().expect("temp dir");
        let db = dir.path().join("index.sqlite");
        {
            let conn = Connection::open(&db).expect("raw open");
            conn.execute_batch(SCHEMA_V1).expect("schema");
            conn.execute(
                "INSERT INTO runs (namespace, job_id, epoch, phase, created_unix) \
                 VALUES ('ns', 'job', '1700000000', 'Cancelled', 1)",
                [],
            )
            .expect("legacy cancelled row");
        }
        let index = RunsIndex::open(&db).expect("migrating open");
        index
            .upsert_run_completed(
                "ns",
                "job",
                "1700000000",
                &zstd_compress_json(&json!({})).expect("compressed summary"),
                &json!({}),
                &[],
                1,
                None,
                None,
                0,
                "Succeeded",
                None,
            )
            .expect("successful completion");
        assert_eq!(
            phase_row(&index, "1700000000"),
            (
                "Cancelled".to_owned(),
                None,
                Some(PHASE_SOURCE_LEGACY.to_owned())
            )
        );
    }

    #[test]
    fn upsert_run_phase_inserts_a_stub_and_clears_error_on_cancel() {
        let (_dir, index) = open_index();
        index
            .upsert_run_phase("ns", "stub", "1700000000", "Running")
            .expect("stub");
        let row = index
            .get_run("ns", "stub", "1700000000")
            .expect("get")
            .expect("row");
        assert_eq!(row.phase, "Running");

        index
            .upsert_run_failed("ns", "stub", "1700000000", "boom", "Failed")
            .expect("failed");
        assert_eq!(
            index
                .get_run("ns", "stub", "1700000000")
                .expect("get")
                .expect("row")
                .error
                .as_deref(),
            Some("boom")
        );
        index
            .upsert_run_phase("ns", "stub", "1700000000", "Cancelled")
            .expect("cancel");
        let row = index
            .get_run("ns", "stub", "1700000000")
            .expect("get")
            .expect("row");
        assert_eq!(row.phase, "Cancelled");
        assert_eq!(row.error, None, "a Cancelled phase clears the error");
    }

    #[test]
    fn set_latest_keeps_exactly_one_row_and_the_index_enforces_it() {
        let (_dir, index) = open_index();
        for epoch in ["1700000000", "1700000001"] {
            index
                .upsert_run_created("ns", "job", epoch, &json!({}))
                .expect("create");
        }
        index
            .set_latest("ns", "job", "1700000000")
            .expect("latest a");
        assert_eq!(
            scalar_i64(&index, "SELECT COUNT(*) FROM runs WHERE is_latest = 1"),
            1
        );
        index
            .set_latest("ns", "job", "1700000001")
            .expect("latest b");
        assert_eq!(
            scalar_i64(&index, "SELECT COUNT(*) FROM runs WHERE is_latest = 1"),
            1
        );
        assert_eq!(
            index
                .get_latest_run("ns", "job")
                .expect("latest")
                .expect("row")
                .epoch,
            "1700000001"
        );

        // The partial unique index turns a dual-latest race into a hard error.
        let conn = index.lock();
        let result = conn.execute("UPDATE runs SET is_latest = 1", []);
        assert!(
            result.is_err(),
            "the partial unique index must reject two latest rows"
        );

        drop(conn);
        index.clear_latest("ns", "job").expect("clear");
        assert_eq!(
            scalar_i64(&index, "SELECT COUNT(*) FROM runs WHERE is_latest = 1"),
            0
        );
    }

    #[test]
    fn delete_run_removes_only_the_targeted_row() {
        let (_dir, index) = open_index();
        for epoch in ["1700000000", "1700000001"] {
            index
                .upsert_run_created("ns", "job", epoch, &json!({}))
                .expect("create");
        }
        index.delete_run("ns", "job", "1700000000").expect("delete");
        assert_eq!(scalar_i64(&index, "SELECT COUNT(*) FROM runs"), 1);
        assert!(
            index
                .get_run("ns", "job", "1700000000")
                .expect("get")
                .is_none()
        );
    }

    #[test]
    fn sweep_variation_round_trip_and_pareto_marks() {
        let (_dir, index) = open_index();
        let metrics =
            json!({"request_throughput": {"avg": 4.0, "p50": 3.0, "p99": 9.0, "unit": "req/s"}});
        index
            .upsert_sweep_variation(
                "ns",
                "sweep",
                "1700000000",
                0,
                &json!({"batch_size": 8}),
                "INDEPENDENT",
                Some("Succeeded"),
                &metrics,
                Some(("ns", "child", "1700000001")),
                &zstd_compress_json(&json!({})).expect("metrics blob"),
            )
            .expect("variation 0");
        index
            .upsert_sweep_variation(
                "ns",
                "sweep",
                "1700000000",
                1,
                &json!({"batch_size": 16}),
                "INDEPENDENT",
                Some("Succeeded"),
                &metrics,
                None,
                &zstd_compress_json(&json!({})).expect("metrics blob"),
            )
            .expect("variation 1");

        let rows = index
            .list_sweep_variations("ns", "sweep", "1700000000")
            .expect("list");
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].variation_idx, 0);
        assert_eq!(rows[0].mode, "INDEPENDENT");
        assert_eq!(rows[0].child_job_id.as_deref(), Some("child"));
        assert_eq!(rows[0].pareto_rank, None);
        assert!(!rows[0].is_best);

        index
            .mark_sweep_pareto(
                "ns",
                "sweep",
                "1700000000",
                &[(0, Some(0), true), (1, None, false)],
            )
            .expect("pareto");
        let rows = index
            .list_sweep_variations("ns", "sweep", "1700000000")
            .expect("list");
        assert_eq!(rows[0].pareto_rank, Some(0));
        assert!(rows[0].is_best);
        assert_eq!(rows[1].pareto_rank, None);
        assert!(!rows[1].is_best);

        assert_eq!(
            index
                .list_sweep_epochs_for_sweep("ns", "sweep")
                .expect("epochs"),
            ["1700000000"]
        );

        // Re-upserting the same key updates in place rather than duplicating.
        index
            .upsert_sweep_variation(
                "ns",
                "sweep",
                "1700000000",
                0,
                &json!({"batch_size": 32}),
                "ADAPTIVE",
                Some("Succeeded"),
                &metrics,
                None,
                &zstd_compress_json(&json!({})).expect("metrics blob"),
            )
            .expect("re-upsert");
        let rows = index
            .list_sweep_variations("ns", "sweep", "1700000000")
            .expect("list");
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].mode, "ADAPTIVE");

        index
            .delete_sweep_epoch("ns", "sweep", "1700000000")
            .expect("delete epoch");
        assert!(
            index
                .list_sweep_variations("ns", "sweep", "1700000000")
                .expect("list")
                .is_empty()
        );
    }

    /// The bootstrap sweep walk must mark the variations that the aggregate's
    /// OBJECT-shaped `best_configurations` names. The oracle
    /// (`_sweep_rankings` -> `_best_parameter_keys`, aiperf @ a56e9873,
    /// `src/aiperf/operator/runs_index.py:1834-1920`) hashes each value's
    /// `parameters` sub-dict; a list-only read of that field finds nothing and
    /// silently leaves every `is_best` at 0.
    ///
    /// The native sweep writes its aggregate at
    /// `sweep_aggregate/profile_export_aiperf_sweep.json`, so this exercises
    /// the strategy-row path, whose rows carry `parameters`.
    #[test]
    fn index_sweep_from_disk_marks_best_configuration_variations() {
        let (dir, index) = open_index();
        let base = dir.path();
        let epoch_dir = base
            .join("ns")
            .join("sweeps")
            .join("sweep")
            .join("1700000000");
        std::fs::create_dir_all(epoch_dir.join("sweep_aggregate")).expect("epoch dir");
        // Row collection requires the parent aggregate to exist; the strategy
        // archive then supplies both the rows and the analysis.
        std::fs::write(epoch_dir.join("aggregate.json"), b"{}").expect("aggregate.json");
        std::fs::write(
            epoch_dir
                .join("sweep_aggregate")
                .join("profile_export_aiperf_sweep.json"),
            serde_json::to_vec(&json!({
                "metadata": {"sweep_mode": "INDEPENDENT"},
                "per_combination_metrics": [
                    {
                        "parameters": {"concurrency": 1},
                        "metrics": {
                            "request_throughput_avg": {"mean": 10.0},
                            "time_to_first_token_p99": {"mean": 5.0},
                        },
                    },
                    {
                        "parameters": {"concurrency": 2},
                        "metrics": {
                            "request_throughput_avg": {"mean": 20.0},
                            "time_to_first_token_p99": {"mean": 8.0},
                        },
                    },
                ],
                "best_configurations": {
                    "best_throughput": {
                        "parameters": {"concurrency": 2},
                        "metric": 20.0,
                        "unit": "requests/sec",
                    },
                    "best_latency_p99": {
                        "parameters": {"concurrency": 1},
                        "metric": 5.0,
                        "unit": "ms",
                    },
                },
                "pareto_optimal": [{"concurrency": 1}, {"concurrency": 2}],
            }))
            .expect("aggregate bytes"),
        )
        .expect("profile_export_aiperf_sweep.json");

        let indexed = index
            .index_sweep_from_disk(base, "ns", "sweep", "1700000000")
            .expect("index sweep");
        assert_eq!(indexed, 2);
        let rows = index
            .list_sweep_variations("ns", "sweep", "1700000000")
            .expect("list");
        assert_eq!(rows.len(), 2);
        assert!(
            rows.iter().all(|row| row.is_best),
            "both variations are named by best_configurations: {:?}",
            rows.iter()
                .map(|row| (row.variation_idx, row.is_best))
                .collect::<Vec<_>>()
        );
    }

    /// A strategy aggregate row names no child, so the epoch's `children.json`
    /// is the only per-variation linkage those rows have. The variation takes
    /// the phase its manifest children share instead of resolving to
    /// `Unknown`; a variation the manifest does not link has no attested
    /// outcome and stays `NULL` (censused `Unknown`), never assumed
    /// successful.
    #[test]
    fn strategy_sweep_variation_takes_its_manifest_children_phase() {
        let (dir, index) = open_index();
        let base = dir.path();
        let sweep_epoch = "1700000000";
        let epoch_dir = base
            .join("ns")
            .join("sweeps")
            .join("sweep")
            .join(sweep_epoch);
        std::fs::create_dir_all(epoch_dir.join("sweep_aggregate")).expect("epoch dir");
        std::fs::write(epoch_dir.join("aggregate.json"), b"{}").expect("aggregate.json");
        std::fs::write(
            epoch_dir
                .join("sweep_aggregate")
                .join("profile_export_aiperf_sweep.json"),
            serde_json::to_vec(&json!({
                "metadata": {"sweep_mode": "INDEPENDENT"},
                "per_combination_metrics": [
                    {
                        "parameters": {"concurrency": 1},
                        "metrics": {"request_throughput_avg": {"mean": 10.0}},
                    },
                    {"parameters": {"concurrency": 2}, "metrics": {}},
                ],
            }))
            .expect("aggregate bytes"),
        )
        .expect("profile_export_aiperf_sweep.json");
        // Variation 0 links two children and both succeeded; variation 1 is
        // linked to no child at all.
        std::fs::write(
            epoch_dir.join("children.json"),
            serde_json::to_vec(&json!({
                "sweep_run_epoch": sweep_epoch,
                "children": [
                    {
                        "variation_index": 0, "namespace": "ns", "name": "job-a",
                        "variation_label": "concurrency=1",
                        "variation_values": "{\"concurrency\":1}",
                        "trial_index": null,
                        "child_run_epoch": "1700000001",
                    },
                    {
                        "variation_index": 0, "namespace": "ns", "name": "job-b",
                        "variation_label": "concurrency=1",
                        "variation_values": "{\"concurrency\":1}",
                        "trial_index": null,
                        "child_run_epoch": "1700000002",
                    },
                ],
            }))
            .expect("manifest bytes"),
        )
        .expect("children.json");
        for (job, epoch) in [("job-a", "1700000001"), ("job-b", "1700000002")] {
            write_ready_run(
                base,
                "ns",
                job,
                epoch,
                r#"{"ready":true,"terminal_phase":"Succeeded"}"#,
            );
        }

        index
            .index_sweep_from_disk(base, "ns", "sweep", sweep_epoch)
            .expect("index sweep");
        let rows = index
            .list_sweep_variations("ns", "sweep", sweep_epoch)
            .expect("list");
        let phase = |idx: i64| {
            rows.iter()
                .find(|row| row.variation_idx == idx)
                .and_then(|row| row.phase.clone())
        };
        assert_eq!(
            phase(0),
            Some("Succeeded".to_owned()),
            "the variation takes the phase its manifest children share"
        );
        assert_eq!(
            phase(1),
            None,
            "an unlinked variation has no attested outcome"
        );
    }

    #[test]
    fn meta_upsert_and_stats_round_trip() {
        let (_dir, index) = open_index();
        assert_eq!(index.get_meta("missing").expect("meta"), None);
        index
            .set_meta(META_LAST_BOOTSTRAP_UNIX, "1700000000")
            .expect("set");
        index
            .set_meta(META_LAST_BOOTSTRAP_UNIX, "1700000001")
            .expect("overwrite");
        assert_eq!(
            index.get_meta(META_LAST_BOOTSTRAP_UNIX).expect("meta"),
            Some("1700000001".to_owned())
        );
        index
            .upsert_run_created("ns", "job", "1700000000", &json!({}))
            .expect("create");
        let stats = index.stats().expect("stats");
        assert_eq!(stats.runs_count, 1);
        assert_eq!(stats.sweep_variations_count, 0);
        assert_eq!(stats.last_bootstrap_unix, Some(1_700_000_001));
        assert_eq!(stats.schema_version, SCHEMA_VERSION);
        assert!(stats.db_bytes > 0);
    }

    #[test]
    fn read_projections_return_the_expected_shapes() {
        let (_dir, index) = open_index();
        let summary_blob = zstd_compress_json(&json!({"metrics": {}})).expect("compressed summary");
        index
            .upsert_run_created("ns", "job", "1700000000", &json!({}))
            .expect("create");
        index
            .upsert_run_completed(
                "ns",
                "job",
                "1700000000",
                &summary_blob,
                &json!({
                    "telemetry_data": {"endpoints": {"e": {"gpus": {"0": {"gpu_name": "H100"}}}}},
                    "metrics": {"request_throughput": {"avg": 7.0, "p50": 6.0, "p99": 8.0, "unit": "req/s"}}
                }),
                &["f".to_owned()],
                1_700_000_100,
                None,
                Some("2026-01-01T00:00:00+00:00"),
                10,
                "Succeeded",
                None,
            )
            .expect("completed");
        index.set_latest("ns", "job", "1700000000").expect("latest");

        let row = index
            .get_run("ns", "job", "1700000000")
            .expect("get")
            .expect("row");
        assert_eq!(row.gpu_count, 1);
        assert_eq!(row.gpu_name.as_deref(), Some("H100"));

        let narrow = index
            .get_run_narrow_metrics("ns", "job", None)
            .expect("narrow")
            .expect("row");
        assert_eq!(narrow["epoch"], json!("1700000000"));
        assert_eq!(narrow["phase"], json!("Succeeded"));
        assert_eq!(narrow["request_throughput_avg"], json!(7.0));
        assert_eq!(narrow["request_throughput_p99"], json!(8.0));
        assert_eq!(narrow["request_latency_avg"], Value::Null);

        assert_eq!(
            index
                .get_summary_blob("ns", "job", "1700000000")
                .expect("blob"),
            Some(summary_blob)
        );

        let scatter = index.scatter_data().expect("scatter");
        assert_eq!(scatter.len(), 1);
        assert_eq!(scatter[0]["request_throughput_avg"], json!(7.0));

        let latest = index.list_all_latest().expect("latest list");
        assert_eq!(latest.len(), 1);
        assert_eq!(latest[0].epoch, "1700000000");

        let for_job = index.list_runs_for_job("ns", "job").expect("list");
        assert_eq!(for_job.len(), 1);
    }

    #[test]
    fn zstd_round_trip_handles_the_streaming_frame_shape() {
        let payload = json!({"a": 1, "b": [1, 2, 3]});
        let blob = zstd_compress_json(&payload).expect("compress");
        let decoded = zstd_decompress(&blob).expect("decompress");
        assert_eq!(
            serde_json::from_slice::<Value>(&decoded).expect("json"),
            payload
        );
    }

    #[test]
    fn integrity_check_and_corruption_recovery() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join(".aiperf_index.sqlite");
        {
            let _index = RunsIndex::open(&path).expect("open");
        }
        assert!(integrity_check(&path), "a healthy database passes");
        assert_eq!(
            recover_corrupt_database(&path).expect("recover"),
            None,
            "a healthy database is left alone"
        );

        std::fs::write(&path, b"this is not a sqlite database at all").expect("corrupt");
        std::fs::write(dir.path().join(".aiperf_index.sqlite-wal"), b"stale").expect("stale wal");
        std::fs::write(dir.path().join(".aiperf_index.sqlite-shm"), b"stale").expect("stale shm");
        assert!(
            !integrity_check(&path),
            "a corrupt database fails the check"
        );

        let broken = recover_corrupt_database(&path)
            .expect("recover")
            .expect("quarantined");
        assert!(!path.exists(), "the corrupt file is renamed aside");
        assert!(broken.exists(), "the quarantine file exists");
        assert!(
            broken
                .file_name()
                .expect("name")
                .to_string_lossy()
                .starts_with(".aiperf_index.sqlite.broken-"),
            "quarantine name carries the .broken-<unix> suffix"
        );
        assert!(!dir.path().join(".aiperf_index.sqlite-wal").exists());
        assert!(!dir.path().join(".aiperf_index.sqlite-shm").exists());
    }

    #[test]
    fn bootstrap_ingests_ready_runs_and_prunes_vanished_dirs() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::bootstrap_ingests_ready_runs_and_prunes_vanished_dirs"
            ),
            &[],
        ) {
            return;
        }
        let dir = tempfile::tempdir().expect("temp dir");
        let base = dir.path();
        let epoch = "1700000000";
        let run_dir = base.join("ns").join("job").join(epoch);
        std::fs::create_dir_all(&run_dir).expect("run dir");
        std::fs::write(
            run_dir.join("profile_export_aiperf.json"),
            serde_json::to_vec(&json!({
                "input_config": {"benchmark": {"endpoint": {}}},
                "start_time": "2026-01-01T00:00:00+00:00",
                "end_time": "2026-01-01T00:01:00+00:00",
                "metrics": {"request_throughput": {"avg": 3.0, "unit": "req/s"}}
            }))
            .expect("summary bytes"),
        )
        .expect("summary");
        std::fs::write(
            run_dir.join(READY_MARKER),
            b"{\"ready\": true, \"terminal_phase\": \"Succeeded\"}",
        )
        .expect("ready marker");
        std::fs::write(base.join("ns").join("job").join(LATEST_POINTER), epoch).expect("latest");

        let index = RunsIndex::open(&base.join(".aiperf_index.sqlite")).expect("open");
        let (stats, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            index.bootstrap(base, false).expect("bootstrap")
        });
        assert_eq!(stats.runs_indexed, 1, "{logs}");
        assert_eq!(stats.sweep_variations_indexed, 0);

        let row = index
            .get_run("ns", "job", epoch)
            .expect("get")
            .expect("row");
        assert_eq!(row.phase, "Succeeded");
        assert!(row.is_latest, "latest.txt selects the latest row");
        assert_eq!(row.model, None);
        assert!(
            catalog_is_complete(base),
            "a complete walk marks the catalog"
        );

        // A row that recorded artifacts but whose directory vanished is pruned;
        // a Pending stub with no artifacts survives.
        index
            .upsert_run_phase("ns", "job", "1799999999", "Running")
            .expect("stub");
        index
            .upsert_run_completed(
                "ns",
                "job",
                "1799999998",
                &zstd_compress_json(&json!({})).expect("summary blob"),
                &json!({}),
                &[],
                1,
                None,
                None,
                0,
                "Succeeded",
                None,
            )
            .expect("orphan row");
        let stats = index.bootstrap(base, false).expect("re-bootstrap");
        assert_eq!(stats.runs_indexed, 1);
        assert!(
            index
                .get_run("ns", "job", "1799999998")
                .expect("get")
                .is_none(),
            "the vanished run dir is pruned"
        );
        assert!(
            index
                .get_run("ns", "job", "1799999999")
                .expect("get")
                .is_some(),
            "a Pending stub with no artifacts survives the prune"
        );
    }

    /// A run authored with `benchmark.artifacts.prefix` writes its summary as
    /// `<prefix>.json`, never the default `profile_export_aiperf.json`, so the
    /// default-only lookup never ingested it and the results service reported
    /// the run as `Unknown`. The bootstrap walk must ingest it.
    #[test]
    fn bootstrap_ingests_a_run_authored_with_an_export_prefix() {
        let dir = tempfile::tempdir().expect("temp dir");
        let base = dir.path();
        let epoch = "1700000000";
        let run_dir = base.join("ns").join("job").join(epoch);
        std::fs::create_dir_all(&run_dir).expect("run dir");
        std::fs::write(
            run_dir.join("job_spec.json"),
            serde_json::to_vec(&json!({
                "benchmark": {"artifacts": {"prefix": "bench"}},
            }))
            .expect("job spec bytes"),
        )
        .expect("job spec");
        std::fs::write(
            run_dir.join("bench.json"),
            serde_json::to_vec(&json!({
                "input_config": {"benchmark": {"endpoint": {}}},
                "start_time": "2026-01-01T00:00:00+00:00",
                "end_time": "2026-01-01T00:01:00+00:00",
                "metrics": {"request_throughput": {"avg": 3.0, "unit": "req/s"}}
            }))
            .expect("summary bytes"),
        )
        .expect("summary");
        std::fs::write(
            run_dir.join(READY_MARKER),
            b"{\"ready\": true, \"terminal_phase\": \"Succeeded\"}",
        )
        .expect("ready marker");

        let index = RunsIndex::open(&base.join(".aiperf_index.sqlite")).expect("open");
        let stats = index.bootstrap(base, false).expect("bootstrap");
        assert_eq!(stats.runs_indexed, 1, "the prefixed run must be ingested");

        let row = index
            .get_run("ns", "job", epoch)
            .expect("get")
            .expect("row");
        assert_eq!(row.phase, "Succeeded");
        assert!(catalog_is_complete(base));
    }

    /// A run that left a ready marker and a summary but no operator row — an
    /// operator restart, a lost completion patch, or a rebuild after the CR was
    /// deleted — must not be served as successful. Disk state proves artifacts
    /// exist, never that the run finished.
    #[test]
    fn bootstrap_never_defaults_an_unattested_run_to_succeeded() {
        let dir = tempfile::tempdir().expect("temp dir");
        let base = dir.path();
        let epoch = "1700000000";
        let run_dir = base.join("ns").join("job").join(epoch);
        std::fs::create_dir_all(&run_dir).expect("run dir");
        std::fs::write(
            run_dir.join(layout::SUMMARY_JSON_NAME),
            serde_json::to_vec(&json!({
                "input_config": {"benchmark": {"endpoint": {}}},
                "metrics": {"request_throughput": {"avg": 3.0, "unit": "req/s"}}
            }))
            .expect("summary bytes"),
        )
        .expect("summary");
        // The salvage-style marker: readable artifacts, no attested outcome.
        std::fs::write(run_dir.join(READY_MARKER), b"{\"ready\": true}").expect("ready marker");

        let index = RunsIndex::open(&base.join(".aiperf_index.sqlite")).expect("open");
        let stats = index.bootstrap(base, false).expect("bootstrap");
        assert_eq!(stats.runs_indexed, 1);
        let row = index
            .get_run("ns", "job", epoch)
            .expect("get")
            .expect("row");
        assert_eq!(row.phase, "Unknown");
        assert_ne!(row.phase, "Succeeded");

        // Idempotent: a second pass keeps the same explicit label.
        index.bootstrap(base, false).expect("re-bootstrap");
        assert_eq!(
            index
                .get_run("ns", "job", epoch)
                .expect("get")
                .expect("row")
                .phase,
            "Unknown"
        );

        // A genuine marker attestation replaces the unattested label.
        std::fs::write(
            run_dir.join(READY_MARKER),
            b"{\"ready\": true, \"terminal_phase\": \"Succeeded\"}",
        )
        .expect("attested marker");
        index.bootstrap(base, false).expect("attested bootstrap");
        assert_eq!(
            index
                .get_run("ns", "job", epoch)
                .expect("get")
                .expect("row")
                .phase,
            "Succeeded",
            "a marker that attests success still succeeds"
        );
    }

    /// An operator-recorded terminal phase wins over whatever the ready marker
    /// says, in both directions; a marker never overrides the operator.
    #[test]
    fn bootstrap_keeps_the_operator_terminal_phase_over_the_ready_marker() {
        let dir = tempfile::tempdir().expect("temp dir");
        let base = dir.path();
        let index = RunsIndex::open(&base.join(".aiperf_index.sqlite")).expect("open");

        let cases = [
            (
                "1700000000",
                "Failed",
                Some("benchmark failed"),
                "Succeeded",
            ),
            ("1700000001", "Succeeded", None, "Failed"),
            ("1700000002", "Cancelled", None, "Succeeded"),
        ];
        for (epoch, operator_phase, operator_error, marker_phase) in cases {
            let run_dir = base.join("ns").join("job").join(epoch);
            std::fs::create_dir_all(&run_dir).expect("run dir");
            std::fs::write(
                run_dir.join(layout::SUMMARY_JSON_NAME),
                serde_json::to_vec(&json!({"metrics": {}})).expect("summary bytes"),
            )
            .expect("summary");
            std::fs::write(
                run_dir.join(READY_MARKER),
                serde_json::to_vec(&json!({
                    "ready": true,
                    "terminal_phase": marker_phase,
                    "terminal_error": "marker error",
                }))
                .expect("marker bytes"),
            )
            .expect("ready marker");
            index
                .upsert_run_completed(
                    "ns",
                    "job",
                    epoch,
                    &zstd_compress_json(&json!({})).expect("compressed summary"),
                    &json!({}),
                    &[],
                    1,
                    None,
                    None,
                    0,
                    operator_phase,
                    operator_error,
                )
                .expect("operator row");
        }

        index.bootstrap(base, false).expect("bootstrap");
        for (epoch, operator_phase, operator_error, _) in cases {
            let row = index
                .get_run("ns", "job", epoch)
                .expect("get")
                .expect("row");
            assert_eq!(row.phase, operator_phase, "operator phase wins");
            assert_eq!(row.error.as_deref(), operator_error);
        }
    }

    /// A sweep variation carries its child run's real phase — never a blanket
    /// `Succeeded`. A child with no attestation surfaces as unattested.
    #[test]
    fn bootstrap_sweep_variations_inherit_the_child_run_phase() {
        let dir = tempfile::tempdir().expect("temp dir");
        let base = dir.path();
        let sweep_epoch = "1714069323";
        let epoch_dir = base
            .join("ns")
            .join("sweeps")
            .join("sweep")
            .join(sweep_epoch);
        std::fs::create_dir_all(&epoch_dir).expect("epoch dir");
        std::fs::write(epoch_dir.join("aggregate.json"), b"{}").expect("aggregate.json");
        let children: Vec<Value> = ["child-a", "child-b", "child-c", "child-d"]
            .iter()
            .enumerate()
            .map(|(idx, name)| {
                json!({
                    "variation_index": idx,
                    "namespace": "ns",
                    "name": name,
                    "variation_label": format!("concurrency={idx}"),
                    "variation_values": format!("{{\"concurrency\":{idx}}}"),
                    "trial_index": null,
                    "child_run_epoch": format!("17140695{idx:02}"),
                })
            })
            .collect();
        std::fs::write(
            epoch_dir.join("children.json"),
            serde_json::to_vec(&json!({
                "sweep_run_epoch": sweep_epoch,
                "children": children,
            }))
            .expect("children bytes"),
        )
        .expect("children.json");
        for (name, epoch, marker) in [
            ("child-a", "1714069500", r#"{"terminal_phase":"Failed"}"#),
            ("child-b", "1714069501", r#"{"terminal_phase":"Succeeded"}"#),
            (
                "child-c",
                "1714069502",
                r#"{"ready":true,"was_cancelled":true}"#,
            ),
            // Readable artifacts, no attested outcome.
            ("child-d", "1714069503", r#"{"ready":true}"#),
        ] {
            let child_dir = base.join("ns").join(name).join(epoch);
            std::fs::create_dir_all(&child_dir).expect("child dir");
            std::fs::write(
                child_dir.join(layout::SUMMARY_JSON_NAME),
                serde_json::to_vec(&json!({"metrics": {}})).expect("summary bytes"),
            )
            .expect("child summary");
            std::fs::write(child_dir.join(READY_MARKER), marker).expect("child marker");
        }

        let index = RunsIndex::open(&base.join(".aiperf_index.sqlite")).expect("open");
        let stats = index.bootstrap(base, false).expect("bootstrap");
        assert_eq!(stats.sweep_variations_indexed, 4);
        let phases: Vec<(i64, Option<String>)> = index
            .list_sweep_variations("ns", "sweep", sweep_epoch)
            .expect("list")
            .into_iter()
            .map(|row| (row.variation_idx, row.phase))
            .collect();
        assert_eq!(
            phases,
            vec![
                (0, Some("Failed".to_owned())),
                (1, Some("Succeeded".to_owned())),
                (2, Some("Cancelled".to_owned())),
                (3, Some("Unknown".to_owned())),
            ]
        );

        // Idempotent: a second rebuild resolves the same phases.
        index.bootstrap(base, false).expect("re-bootstrap");
        let rephased: Vec<(i64, Option<String>)> = index
            .list_sweep_variations("ns", "sweep", sweep_epoch)
            .expect("list")
            .into_iter()
            .map(|row| (row.variation_idx, row.phase))
            .collect();
        assert_eq!(rephased, phases);
    }

    /// Write one ready run directory with a minimal summary and `marker`.
    fn write_ready_run(base: &Path, namespace: &str, job: &str, epoch: &str, marker: &str) {
        let run_dir = base.join(namespace).join(job).join(epoch);
        std::fs::create_dir_all(&run_dir).expect("run dir");
        std::fs::write(
            run_dir.join(layout::SUMMARY_JSON_NAME),
            serde_json::to_vec(&json!({"metrics": {}})).expect("summary bytes"),
        )
        .expect("summary");
        std::fs::write(run_dir.join(READY_MARKER), marker).expect("ready marker");
    }

    /// One run's `(phase, error, phase_source)` straight from the table.
    fn phase_row(index: &RunsIndex, epoch: &str) -> (String, Option<String>, Option<String>) {
        let conn = index.lock();
        conn.query_row(
            "SELECT phase, error, phase_source FROM runs \
             WHERE namespace = 'ns' AND job_id = 'job' AND epoch = ?1",
            [epoch],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .expect("phase row")
    }

    /// Write a legacy `aggregate.json` whose rows link the given children.
    fn write_legacy_sweep(base: &Path, sweep_epoch: &str, rows: &[Value]) {
        let epoch_dir = base
            .join("ns")
            .join("sweeps")
            .join("sweep")
            .join(sweep_epoch);
        std::fs::create_dir_all(&epoch_dir).expect("epoch dir");
        std::fs::write(
            epoch_dir.join("aggregate.json"),
            serde_json::to_vec(&json!({"per_combination_metrics": rows})).expect("aggregate"),
        )
        .expect("aggregate.json");
    }

    /// Write a legacy aggregate and the exact typed lineage its outcomes require.
    fn write_attested_legacy_sweep(
        base: &Path,
        sweep_epoch: &str,
        rows: &[Value],
        lineage: &[(i64, &str, &str)],
    ) {
        write_legacy_sweep(base, sweep_epoch, rows);
        let children = lineage
            .iter()
            .map(|(variation_index, name, child_run_epoch)| {
                aiperf_results::results_layout::SweepChild {
                    namespace: "ns".to_owned(),
                    name: (*name).to_owned(),
                    variation_index: *variation_index,
                    variation_label: format!("concurrency={variation_index}"),
                    variation_values: format!("{{\"concurrency\":{variation_index}}}"),
                    trial_index: None,
                    child_run_epoch: (*child_run_epoch).to_owned(),
                }
            })
            .collect();
        aiperf_results::results_layout::write_children_manifest(
            base,
            "ns",
            "sweep",
            sweep_epoch,
            &aiperf_results::results_layout::ChildrenManifest {
                sweep_run_epoch: sweep_epoch.to_owned(),
                children,
            },
        )
        .expect("typed child lineage");
    }

    /// A legacy aggregate row for `idx`, linking `child`.
    fn legacy_row(idx: i64, trial: i64, child: Value) -> Value {
        json!({
            "variation_idx": idx,
            "variation_values": {"concurrency": idx, "trial_index": trial},
            "metrics": {"request_throughput": {"avg": 1.0, "unit": "req/s"}},
            "child": child,
        })
    }

    fn variation_phases(index: &RunsIndex, sweep_epoch: &str) -> Vec<(i64, Option<String>)> {
        index
            .list_sweep_variations("ns", "sweep", sweep_epoch)
            .expect("list")
            .into_iter()
            .map(|row| (row.variation_idx, row.phase))
            .collect()
    }

    /// A child outcome the variation already recorded survives the child's
    /// own retention: sweep epochs outlive child epochs, and once the child
    /// directory and its run row are gone the child resolves to `Unknown`,
    /// which must not downgrade the recorded terminal phase.
    #[test]
    fn bootstrap_keeps_a_variation_terminal_phase_after_child_retention() {
        let dir = tempfile::tempdir().expect("temp dir");
        let base = dir.path();
        let sweep_epoch = "1714069323";
        write_attested_legacy_sweep(
            base,
            sweep_epoch,
            &[
                legacy_row(
                    0,
                    0,
                    json!({"namespace": "ns", "name": "child-a", "child_run_epoch": "1714069500"}),
                ),
                legacy_row(
                    1,
                    0,
                    json!({"namespace": "ns", "name": "child-b", "child_run_epoch": "1714069501"}),
                ),
            ],
            &[(0, "child-a", "1714069500"), (1, "child-b", "1714069501")],
        );
        write_ready_run(
            base,
            "ns",
            "child-a",
            "1714069500",
            r#"{"ready":true,"terminal_phase":"Failed"}"#,
        );
        write_ready_run(
            base,
            "ns",
            "child-b",
            "1714069501",
            r#"{"ready":true,"terminal_phase":"Succeeded"}"#,
        );

        let index = RunsIndex::open(&base.join(".aiperf_index.sqlite")).expect("open");
        index.bootstrap(base, false).expect("bootstrap");
        let recorded = vec![
            (0, Some("Failed".to_owned())),
            (1, Some("Succeeded".to_owned())),
        ];
        assert_eq!(variation_phases(&index, sweep_epoch), recorded);

        // Retention removes both child epochs; the next pass prunes their rows.
        std::fs::remove_dir_all(base.join("ns").join("child-a")).expect("rm child-a");
        std::fs::remove_dir_all(base.join("ns").join("child-b")).expect("rm child-b");
        index.bootstrap(base, false).expect("re-bootstrap");
        assert!(
            index
                .get_run("ns", "child-a", "1714069500")
                .expect("get")
                .is_none(),
            "the retained-away child row is pruned"
        );
        assert_eq!(
            variation_phases(&index, sweep_epoch),
            recorded,
            "a recorded terminal variation phase is never downgraded"
        );

        // The SQL guard alone, without the recorded-phase hint: a direct
        // non-terminal or NULL write cannot replace a terminal phase, while a
        // terminal one still can.
        for phase in [None, Some("Unknown")] {
            index
                .upsert_sweep_variation(
                    "ns",
                    "sweep",
                    sweep_epoch,
                    0,
                    &json!({}),
                    "INDEPENDENT",
                    phase,
                    &json!({}),
                    None,
                    &zstd_compress_json(&json!({})).expect("compressed summary"),
                )
                .expect("upsert");
        }
        index
            .upsert_sweep_variation(
                "ns",
                "sweep",
                sweep_epoch,
                1,
                &json!({}),
                "INDEPENDENT",
                Some("Failed"),
                &json!({}),
                None,
                &zstd_compress_json(&json!({})).expect("compressed summary"),
            )
            .expect("upsert");
        assert_eq!(
            variation_phases(&index, sweep_epoch),
            vec![
                (0, Some("Failed".to_owned())),
                (1, Some("Failed".to_owned()))
            ]
        );
    }

    /// A child reference copied verbatim from a workload-written aggregate is
    /// fenced before it drives a read: an absolute or `..` component must not
    /// redirect the marker read outside the results base, where another
    /// run's marker would make this variation present as `Succeeded`.
    #[test]
    fn bootstrap_rejects_an_unsafe_sweep_child_reference() {
        let dir = tempfile::tempdir().expect("temp dir");
        let base = dir.path().join("results");
        let sweep_epoch = "1714069323";
        // A decoy outside the results base that attests success.
        write_ready_run(
            dir.path(),
            "escape",
            "job",
            "1714069500",
            r#"{"ready":true,"terminal_phase":"Succeeded"}"#,
        );
        let decoy_ns = dir.path().join("escape");
        let rows = [
            legacy_row(
                0,
                0,
                json!({"namespace": "..", "name": "escape", "child_run_epoch": "1714069500"}),
            ),
            legacy_row(
                1,
                0,
                json!({
                    "namespace": decoy_ns.to_string_lossy(),
                    "name": "job",
                    "child_run_epoch": "1714069500",
                }),
            ),
            legacy_row(
                2,
                0,
                json!({"namespace": "ns", "name": "a/b", "child_run_epoch": "1714069500"}),
            ),
            legacy_row(
                3,
                0,
                json!({"namespace": "ns", "name": "job", "child_run_epoch": "../1714069500"}),
            ),
        ];
        write_legacy_sweep(&base, sweep_epoch, &rows);

        let index = RunsIndex::open(&base.join(".aiperf_index.sqlite")).expect("open");
        index.bootstrap(&base, false).expect("bootstrap");
        let variations = index
            .list_sweep_variations("ns", "sweep", sweep_epoch)
            .expect("list");
        assert_eq!(variations.len(), 4, "the variations themselves still index");
        for row in variations {
            assert_eq!(
                row.phase, None,
                "variation {} claims no phase",
                row.variation_idx
            );
            assert_eq!(row.child_namespace, None);
            assert_eq!(row.child_job_id, None);
            assert_eq!(row.child_epoch, None);
        }
        for row_blob in rows {
            assert_eq!(sweep::child_ref_from_row_blob(&row_blob), None);
        }
        assert_eq!(
            sweep::child_ref_from_row_blob(&legacy_row(
                0,
                0,
                json!({"namespace": "ns", "name": "job", "child_run_epoch": "1714069500"}),
            )),
            Some(("ns".to_owned(), "job".to_owned(), "1714069500".to_owned()))
        );
    }

    /// Multiple trials collapse to one variation row with no top-level child,
    /// by design; each trial still records its own child's phase in the blob,
    /// and the row carries the phase every trial shares.
    #[test]
    fn bootstrap_multi_trial_variations_keep_each_trial_phase() {
        let dir = tempfile::tempdir().expect("temp dir");
        let base = dir.path();
        let sweep_epoch = "1714069323";
        let child = |name: &str, epoch: &str| json!({"namespace": "ns", "name": name, "child_run_epoch": epoch});
        write_attested_legacy_sweep(
            base,
            sweep_epoch,
            &[
                legacy_row(0, 0, child("a0", "1714069500")),
                legacy_row(0, 1, child("a1", "1714069501")),
                legacy_row(1, 0, child("b0", "1714069502")),
                legacy_row(1, 1, child("b1", "1714069503")),
            ],
            &[
                (0, "a0", "1714069500"),
                (0, "a1", "1714069501"),
                (1, "b0", "1714069502"),
                (1, "b1", "1714069503"),
            ],
        );
        for (name, epoch, phase) in [
            ("a0", "1714069500", "Succeeded"),
            ("a1", "1714069501", "Succeeded"),
            ("b0", "1714069502", "Succeeded"),
            ("b1", "1714069503", "Failed"),
        ] {
            write_ready_run(
                base,
                "ns",
                name,
                epoch,
                &format!(r#"{{"ready":true,"terminal_phase":"{phase}"}}"#),
            );
        }

        let index = RunsIndex::open(&base.join(".aiperf_index.sqlite")).expect("open");
        index.bootstrap(base, false).expect("bootstrap");
        assert_eq!(
            variation_phases(&index, sweep_epoch),
            vec![(0, Some("Succeeded".to_owned())), (1, None)],
            "a shared trial phase is the row phase; disagreeing trials claim none"
        );
        let blob: Vec<u8> = {
            let conn = index.lock();
            conn.query_row(
                "SELECT metrics_json FROM sweep_variations WHERE variation_idx = 1",
                [],
                |row| row.get(0),
            )
            .expect("blob")
        };
        let doc: Value =
            serde_json::from_slice(&zstd_decompress(&blob).expect("decode")).expect("json");
        let trial_phases: Vec<(&str, &str)> = doc["trials"]
            .as_array()
            .expect("trials")
            .iter()
            .map(|trial| {
                (
                    trial["child_ref"]["job_id"].as_str().expect("child"),
                    trial["phase"].as_str().expect("trial phase"),
                )
            })
            .collect();
        assert_eq!(trial_phases, vec![("b0", "Succeeded"), ("b1", "Failed")]);

        // Retention of one trial's child keeps that trial's recorded phase.
        std::fs::remove_dir_all(base.join("ns").join("b1")).expect("rm b1");
        index.bootstrap(base, false).expect("re-bootstrap");
        let blob: Vec<u8> = {
            let conn = index.lock();
            conn.query_row(
                "SELECT metrics_json FROM sweep_variations WHERE variation_idx = 1",
                [],
                |row| row.get(0),
            )
            .expect("blob")
        };
        let doc: Value =
            serde_json::from_slice(&zstd_decompress(&blob).expect("decode")).expect("json");
        assert_eq!(doc["trials"][1]["phase"], json!("Failed"));
    }

    /// A marker cancellation is monotonic, matching `honor_cancel_intent` and
    /// the `Cancelled` SQL guards: it wins over an operator-recorded terminal
    /// phase. The operator rewrites the marker after publication when a late
    /// cancel lands (`fenced_mark_ready_marker_cancelled` in
    /// `operator_handlers/lifecycle.rs` sets `was_cancelled: true` and
    /// `terminal_phase: "Cancelled"`), while its own index write for the
    /// cancel is best-effort.
    #[test]
    fn bootstrap_a_marker_cancellation_wins_over_an_operator_terminal_phase() {
        let dir = tempfile::tempdir().expect("temp dir");
        let base = dir.path();
        let index = RunsIndex::open(&base.join(".aiperf_index.sqlite")).expect("open");
        for (epoch, operator_phase) in [("1700000000", "Succeeded"), ("1700000001", "Failed")] {
            write_ready_run(
                base,
                "ns",
                "job",
                epoch,
                r#"{"ready":true,"was_cancelled":true}"#,
            );
            index
                .upsert_run_completed(
                    "ns",
                    "job",
                    epoch,
                    &zstd_compress_json(&json!({})).expect("compressed summary"),
                    &json!({}),
                    &[],
                    1,
                    None,
                    None,
                    0,
                    operator_phase,
                    Some("operator error"),
                )
                .expect("operator row");
        }
        index.bootstrap(base, false).expect("bootstrap");
        for epoch in ["1700000000", "1700000001"] {
            assert_eq!(
                phase_row(&index, epoch),
                (
                    "Cancelled".to_owned(),
                    None,
                    Some(PHASE_SOURCE_READY_MARKER.to_owned())
                ),
            );
        }
    }

    #[test]
    fn reconcile_revalidates_a_cancellation_that_lands_after_marker_collection() {
        let dir = tempfile::tempdir().expect("temp dir");
        let base = dir.path().to_path_buf();
        let epoch = "1700000000";
        write_ready_run(
            &base,
            "ns",
            "job",
            epoch,
            r#"{"ready":true,"terminal_phase":"Succeeded"}"#,
        );
        let index = RunsIndex::open(&base.join(".aiperf_index.sqlite")).expect("open");
        index
            .upsert_run_phase("ns", "job", epoch, "Succeeded")
            .expect("stale operator success");
        let marker = base.join("ns/job").join(epoch).join(READY_MARKER);
        assert!(
            crate::runs_index::bootstrap::index_run_from_disk_with_test_options(
                &index,
                &base,
                "ns",
                "job",
                epoch,
                true,
                crate::runs_index::bootstrap::ReconcileTestOptions {
                    mode: crate::runs_index::bootstrap::ReconcileTransactionMode::Immediate,
                    after_phase_read: Some(Box::new(move || {
                        std::fs::write(
                            marker,
                            br#"{"ready":true,"was_cancelled":true,"terminal_phase":"Cancelled"}"#,
                        )
                        .expect("late durable cancellation");
                    })),
                },
            )
            .expect("reconcile")
        );
        assert_eq!(
            phase_row(&index, epoch),
            (
                "Cancelled".to_owned(),
                None,
                Some(PHASE_SOURCE_READY_MARKER.to_owned())
            ),
            "a durable cancellation after collection must not require a restart"
        );
    }

    /// An operator write is forced between the reconciler's phase read and its
    /// upsert. The split read/write control proves that exact interleaving
    /// downgrades the row to `Unknown`; the production `BEGIN IMMEDIATE` blocks
    /// the operator until the reconciler commits, and the terminal row survives.
    #[test]
    fn reconcile_never_overwrites_a_concurrent_operator_terminal_phase() {
        use std::sync::{Arc, Barrier, mpsc};

        static BLOCKED_SENDER: std::sync::Mutex<Option<mpsc::Sender<()>>> =
            std::sync::Mutex::new(None);
        fn notify_blocked(_: i32) -> bool {
            if let Some(sender) = BLOCKED_SENDER
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .as_ref()
            {
                let _ = sender.send(());
            }
            true
        }

        fn interleave(
            mode: crate::runs_index::bootstrap::ReconcileTransactionMode,
        ) -> (String, Option<String>, Option<String>) {
            let dir = tempfile::tempdir().expect("temp dir");
            let base = dir.path().to_path_buf();
            let path = base.join(".aiperf_index.sqlite");
            write_ready_run(&base, "ns", "job", "1700000000", r#"{"ready":true}"#);
            let operator = RunsIndex::open(&path).expect("operator index");
            let reconciler = RunsIndex::open(&path).expect("reconciler index");
            let observer = RunsIndex::open(&path).expect("observer index");
            let phase_read = Arc::new(Barrier::new(2));
            let release_reconcile = Arc::new(Barrier::new(2));
            let hook_phase_read = Arc::clone(&phase_read);
            let hook_release = Arc::clone(&release_reconcile);
            let reconcile_base = base.clone();
            let reconcile = std::thread::spawn(move || {
                crate::runs_index::bootstrap::index_run_from_disk_with_test_options(
                    &reconciler,
                    &reconcile_base,
                    "ns",
                    "job",
                    "1700000000",
                    true,
                    crate::runs_index::bootstrap::ReconcileTestOptions {
                        mode,
                        after_phase_read: Some(Box::new(move || {
                            hook_phase_read.wait();
                            hook_release.wait();
                        })),
                    },
                )
            });
            phase_read.wait();

            let (blocked_tx, blocked_rx) = mpsc::channel();
            *BLOCKED_SENDER
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(blocked_tx);
            operator
                .lock()
                .busy_handler(Some(notify_blocked))
                .expect("install operator busy probe");
            let writer = std::thread::spawn(move || {
                operator
                    .upsert_run_phase("ns", "job", "1700000000", "Failed")
                    .expect("operator phase write");
            });
            match mode {
                crate::runs_index::bootstrap::ReconcileTransactionMode::Immediate => {
                    blocked_rx.recv().expect(
                        "the operator write must reach SQLite and block on BEGIN IMMEDIATE",
                    );
                    release_reconcile.wait();
                    assert!(
                        reconcile
                            .join()
                            .expect("reconcile thread")
                            .expect("guarded reconcile")
                    );
                    writer.join().expect("operator thread");
                }
                crate::runs_index::bootstrap::ReconcileTransactionMode::SplitReadAndWrite => {
                    writer.join().expect("operator thread");
                    release_reconcile.wait();
                    assert!(
                        reconcile
                            .join()
                            .expect("reconcile thread")
                            .expect("split control reconcile")
                    );
                }
            }
            phase_row(&observer, "1700000000")
        }

        assert_eq!(
            interleave(crate::runs_index::bootstrap::ReconcileTransactionMode::SplitReadAndWrite,),
            (
                UNATTESTED_RUN_PHASE.to_owned(),
                None,
                Some(PHASE_SOURCE_UNATTESTED.to_owned())
            ),
            "CONTROL: removing the immediate transaction must reproduce the overwrite"
        );
        assert_eq!(
            interleave(crate::runs_index::bootstrap::ReconcileTransactionMode::Immediate),
            (
                "Failed".to_owned(),
                None,
                Some(PHASE_SOURCE_OPERATOR.to_owned())
            ),
            "the immediate transaction must close the demonstrated overwrite"
        );
    }

    #[test]
    fn disk_recovery_fills_only_absent_matching_operator_causes() {
        for (operator_phase, cause, marker, expected_phase, expected_cause) in [
            (
                "Failed",
                None,
                json!({"ready": true, "terminal_phase": "Failed", "terminal_error": "marker cause"}),
                "Failed",
                Some("marker cause"),
            ),
            (
                "Failed",
                Some(""),
                json!({"ready": true, "terminal_phase": "Failed", "terminal_error": "marker cause"}),
                "Failed",
                Some("marker cause"),
            ),
            (
                "Failed",
                Some("operator cause"),
                json!({"ready": true, "terminal_phase": "Failed", "terminal_error": "marker cause"}),
                "Failed",
                Some("operator cause"),
            ),
            (
                "Failed",
                None,
                json!({"ready": true, "terminal_phase": "PartiallyFailed", "terminal_error": "unrelated cause"}),
                "Failed",
                None,
            ),
            (
                "PartiallyFailed",
                None,
                json!({"ready": true, "terminal_phase": "PartiallyFailed", "terminal_error": "partial cause"}),
                "PartiallyFailed",
                Some("partial cause"),
            ),
            (
                "Succeeded",
                None,
                json!({"ready": true, "terminal_phase": "Failed", "terminal_error": "unrelated cause"}),
                "Succeeded",
                None,
            ),
            (
                "Failed",
                None,
                json!({"ready": true, "terminal_error": "unattested cause"}),
                "Failed",
                None,
            ),
            (
                "Cancelled",
                None,
                json!({"ready": true, "terminal_phase": "Failed", "terminal_error": "unrelated cause"}),
                "Cancelled",
                None,
            ),
            (
                "Failed",
                Some("operator cause"),
                json!({"ready": true, "was_cancelled": true}),
                "Cancelled",
                None,
            ),
        ] {
            let root = tempfile::tempdir().unwrap();
            let epoch = "1700000000";
            write_ready_run(root.path(), "ns", "job", epoch, &marker.to_string());
            let index = RunsIndex::open(&root.path().join("index.sqlite")).unwrap();
            index
                .upsert_run_completed(
                    "ns",
                    "job",
                    epoch,
                    &zstd_compress_bytes(b"{}").unwrap(),
                    &json!({}),
                    &[],
                    0,
                    None,
                    None,
                    0,
                    operator_phase,
                    cause,
                )
                .unwrap();
            assert!(
                index
                    .index_run_from_disk(root.path(), "ns", "job", epoch)
                    .unwrap()
            );
            let expected_source = if expected_phase == "Cancelled" && operator_phase != "Cancelled"
            {
                PHASE_SOURCE_READY_MARKER
            } else {
                PHASE_SOURCE_OPERATOR
            };
            let expected = (
                expected_phase.to_owned(),
                expected_cause.map(str::to_owned),
                Some(expected_source.to_owned()),
            );
            assert_eq!(
                phase_row(&index, epoch),
                expected,
                "lazy recovery: {operator_phase} / {cause:?} / {marker}"
            );
            index.bootstrap(root.path(), false).unwrap();
            assert_eq!(
                phase_row(&index, epoch),
                expected,
                "bootstrap preserves the first cause: {marker}"
            );
        }
    }

    /// A phase a reconcile took from the marker is re-resolved from the
    /// marker every pass, so a corrected marker is never shadowed by it; an
    /// operator-recorded phase keeps its own provenance.
    #[test]
    fn bootstrap_records_and_re_resolves_phase_provenance() {
        let dir = tempfile::tempdir().expect("temp dir");
        let base = dir.path();
        let epoch = "1700000000";
        write_ready_run(
            base,
            "ns",
            "job",
            epoch,
            r#"{"ready":true,"terminal_phase":"Succeeded"}"#,
        );
        let index = RunsIndex::open(&base.join(".aiperf_index.sqlite")).expect("open");
        index.bootstrap(base, false).expect("bootstrap");
        assert_eq!(
            phase_row(&index, epoch),
            (
                "Succeeded".to_owned(),
                None,
                Some(PHASE_SOURCE_READY_MARKER.to_owned())
            )
        );

        write_ready_run(
            base,
            "ns",
            "job",
            epoch,
            r#"{"ready":true,"terminal_phase":"Failed","terminal_error":"boom"}"#,
        );
        index.bootstrap(base, false).expect("re-bootstrap");
        assert_eq!(
            phase_row(&index, epoch),
            (
                "Failed".to_owned(),
                Some("boom".to_owned()),
                Some(PHASE_SOURCE_READY_MARKER.to_owned())
            ),
            "a corrected marker replaces a marker-derived phase"
        );

        write_ready_run(base, "ns", "job", epoch, r#"{"ready":true}"#);
        index.bootstrap(base, false).expect("unattested bootstrap");
        assert_eq!(
            phase_row(&index, epoch),
            (
                UNATTESTED_RUN_PHASE.to_owned(),
                None,
                Some(PHASE_SOURCE_UNATTESTED.to_owned())
            )
        );

        index
            .upsert_run_phase("ns", "job", epoch, "Succeeded")
            .expect("operator phase");
        index.bootstrap(base, false).expect("operator bootstrap");
        assert_eq!(
            phase_row(&index, epoch),
            (
                "Succeeded".to_owned(),
                None,
                Some(PHASE_SOURCE_OPERATOR.to_owned())
            ),
            "an operator-recorded phase wins over an unattested marker"
        );
    }

    #[test]
    fn reconcile_preserves_operator_partial_failure() {
        let dir = tempfile::tempdir().expect("temp dir");
        let base = dir.path();
        let epoch = "1700000000";
        write_ready_run(base, "ns", "job", epoch, r#"{"ready":true}"#);
        let index = RunsIndex::open(&base.join(".aiperf_index.sqlite")).expect("open");
        index
            .upsert_run_phase("ns", "job", epoch, "PartiallyFailed")
            .expect("operator partial failure");
        index.bootstrap(base, false).expect("bootstrap");
        assert_eq!(
            phase_row(&index, epoch),
            (
                "PartiallyFailed".to_owned(),
                None,
                Some(PHASE_SOURCE_OPERATOR.to_owned())
            )
        );
    }

    /// A database written before provenance was recorded gains the column in
    /// place on open, every existing row reading `NULL`. A reconcile then
    /// keeps a pre-provenance `Failed`/`Cancelled` (earlier writers only
    /// derived those from evidence) and re-derives a pre-provenance
    /// `Succeeded`, which earlier reconciles defaulted for unattested runs.
    #[test]
    fn open_migrates_a_pre_provenance_database_and_bootstrap_heals_it() {
        let dir = tempfile::tempdir().expect("temp dir");
        let base = dir.path();
        let db = base.join(".aiperf_index.sqlite");
        {
            let conn = Connection::open(&db).expect("raw open");
            conn.execute_batch(SCHEMA_V1).expect("v1 schema");
            conn.execute(
                "INSERT INTO meta(key, value) VALUES ('schema_version', '1')",
                [],
            )
            .expect("version");
            for (epoch, phase, error) in [
                ("1700000000", "Succeeded", None),
                ("1700000001", "Succeeded", None),
                ("1700000002", "Failed", Some("legacy failure")),
                ("1700000003", "Cancelled", None),
            ] {
                conn.execute(
                    "INSERT INTO runs (namespace, job_id, epoch, phase, error, created_unix, \
                     metrics_json) VALUES ('ns', 'job', ?1, ?2, ?3, 1, x'00')",
                    rusqlite::params![epoch, phase, error],
                )
                .expect("legacy row");
            }
            for (idx, phase) in [(0, "Succeeded"), (1, "Failed")] {
                conn.execute(
                    "INSERT INTO sweep_variations (namespace, sweep_name, sweep_epoch, \
                     variation_idx, variation_values_json, mode, phase) \
                     VALUES ('ns', 'sweep', '1700000000', ?1, x'7b7d', 'grid', ?2)",
                    rusqlite::params![idx, phase],
                )
                .expect("legacy sweep row");
            }
        }
        // 0: an old reconcile's defaulted success, no attestation.
        write_ready_run(base, "ns", "job", "1700000000", r#"{"ready":true}"#);
        // 1: a success the marker itself attests as a failure.
        write_ready_run(
            base,
            "ns",
            "job",
            "1700000001",
            r#"{"ready":true,"terminal_phase":"Failed"}"#,
        );
        write_ready_run(base, "ns", "job", "1700000002", r#"{"ready":true}"#);
        write_ready_run(base, "ns", "job", "1700000003", r#"{"ready":true}"#);

        let index = RunsIndex::open(&db).expect("migrating open");
        assert_eq!(
            phase_row(&index, "1700000000").2,
            None,
            "pre-existing rows read NULL"
        );
        assert_eq!(
            index
                .get_meta(META_SCHEMA_VERSION)
                .expect("meta")
                .as_deref(),
            Some("1"),
            "the additive column leaves the schema version alone"
        );
        assert_eq!(
            variation_phases(&index, "1700000000"),
            vec![(0, None), (1, Some("Failed".to_owned()))],
            "only fabricated legacy successes are cleared"
        );
        // Re-opening is idempotent and cannot clear a newly attested success.
        drop(index);
        {
            let conn = Connection::open(&db).expect("post-migration writer");
            conn.execute(
                "UPDATE sweep_variations SET phase = 'Succeeded' WHERE variation_idx = 0",
                [],
            )
            .expect("new attested success");
        }
        let index = RunsIndex::open(&db).expect("re-open");
        assert_eq!(
            variation_phases(&index, "1700000000")[0].1.as_deref(),
            Some("Succeeded"),
            "the persistent sentinel prevents another legacy wipe"
        );

        index.bootstrap(base, false).expect("bootstrap");
        assert_eq!(
            phase_row(&index, "1700000000"),
            (
                UNATTESTED_RUN_PHASE.to_owned(),
                None,
                Some(PHASE_SOURCE_UNATTESTED.to_owned())
            )
        );
        assert_eq!(
            phase_row(&index, "1700000001"),
            (
                "Failed".to_owned(),
                None,
                Some(PHASE_SOURCE_READY_MARKER.to_owned())
            )
        );
        assert_eq!(
            phase_row(&index, "1700000002"),
            (
                "Failed".to_owned(),
                Some("legacy failure".to_owned()),
                Some(PHASE_SOURCE_LEGACY.to_owned())
            )
        );
        assert_eq!(
            phase_row(&index, "1700000003"),
            (
                "Cancelled".to_owned(),
                None,
                Some(PHASE_SOURCE_LEGACY.to_owned())
            )
        );
    }

    /// The disk-aggregation gap for prefixed sweep children, exercised end to
    /// end through bootstrap. A private sweep child writes `<prefix>.json` and
    /// no `job_spec.json`, so bootstrap's sweep walk ingests no variation row
    /// for it, and the ready child run itself cannot be certified either (its
    /// summary is not found). This pins the current behavior — a prefixed child
    /// with no export-name record is dropped, so a fix that makes it
    /// discoverable from the run directory alone trips it — not a
    /// recorded-stem record, which this fixture never writes.
    /// The live completion path indexes the same child from the verified run's
    /// `export_stem`.
    #[test]
    fn bootstrap_drops_a_prefixed_sweep_child_with_no_job_spec() {
        let dir = tempfile::tempdir().expect("temp dir");
        let base = dir.path();
        let epoch_dir = base
            .join("ns")
            .join("sweeps")
            .join("sweepname")
            .join("1714069323");
        std::fs::create_dir_all(&epoch_dir).expect("epoch dir");
        // No `per_combination_metrics`, so the sweep walk falls through to the
        // `children.json` path this test exercises.
        std::fs::write(epoch_dir.join("aggregate.json"), b"{}").expect("aggregate.json");
        std::fs::write(
            epoch_dir.join("children.json"),
            serde_json::to_vec(&json!({
                "children": [{
                    "variation_index": 0, "namespace": "ns", "name": "job",
                    "child_run_epoch": "1714069500",
                }],
            }))
            .expect("children bytes"),
        )
        .expect("children.json");
        let child_dir = base.join("ns").join("job").join("1714069500");
        std::fs::create_dir_all(&child_dir).expect("child dir");
        std::fs::write(child_dir.join("sweep-e2e.json"), b"{}").expect("prefixed summary");
        std::fs::write(child_dir.join(READY_MARKER), b"{\"ready\": true}").expect("ready marker");

        let index = RunsIndex::open(&base.join(".aiperf_index.sqlite")).expect("open");
        let stats = index.bootstrap(base, false).expect("bootstrap");
        assert_eq!(
            stats.sweep_variations_indexed, 0,
            "a prefixed child with no job_spec.json is not aggregated from disk"
        );
        assert!(
            index
                .list_sweep_variations("ns", "sweepname", "1714069323")
                .expect("list")
                .is_empty()
        );
        assert!(
            !catalog_is_complete(base),
            "the ready-but-unfound child run also blocks catalog completeness"
        );
    }

    #[test]
    fn bootstrap_on_a_missing_base_reports_unavailable_and_does_not_prune() {
        let dir = tempfile::tempdir().expect("temp dir");
        let base = dir.path().join("results");
        let index = RunsIndex::open(&dir.path().join("idx.sqlite")).expect("open");
        index
            .upsert_run_completed(
                "ns",
                "job",
                "1700000000",
                &zstd_compress_json(&json!({})).expect("summary blob"),
                &json!({}),
                &[],
                1,
                None,
                None,
                0,
                "Succeeded",
                None,
            )
            .expect("row");
        assert!(index.bootstrap(&base, false).is_err());
        assert!(
            index
                .get_run("ns", "job", "1700000000")
                .expect("get")
                .is_some(),
            "an unmounted base must not be read as everything deleted"
        );
    }

    #[test]
    fn bootstrap_force_clears_the_tables_before_walking() {
        let dir = tempfile::tempdir().expect("temp dir");
        let base = dir.path();
        let index = RunsIndex::open(&base.join(".aiperf_index.sqlite")).expect("open");
        index
            .upsert_run_created("ns", "job", "1700000000", &json!({}))
            .expect("create");
        let stats = index.bootstrap(base, true).expect("force bootstrap");
        assert_eq!(stats.runs_indexed, 0);
        assert_eq!(scalar_i64(&index, "SELECT COUNT(*) FROM runs"), 0);
    }

    #[test]
    fn readonly_open_serves_rows_and_refuses_writes() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("idx.sqlite");
        {
            let writer = RunsIndex::open(&path).expect("open writer");
            writer
                .upsert_run_created("ns", "job", "1700000000", &json!({}))
                .expect("create");
        }
        let reader = RunsIndex::open_readonly(&path).expect("open reader");
        assert!(reader.is_readonly());
        assert_eq!(
            reader
                .get_run("ns", "job", "1700000000")
                .expect("get")
                .expect("row")
                .phase,
            "Pending"
        );
        assert!(matches!(
            reader.set_meta("k", "v"),
            Err(IndexError::ReadOnly)
        ));
        assert!(matches!(
            reader.delete_run("ns", "job", "1700000000"),
            Err(IndexError::ReadOnly)
        ));
    }

    #[test]
    fn production_ready_artifacts_without_terminal_evidence_do_not_imply_success() {
        let (_dir, index) = open_index();
        let base = tempfile::tempdir().expect("base");
        ready_run_with_summary(base.path(), "1700000000", b"{\"metrics\":{}}");
        index.bootstrap(base.path(), false).expect("bootstrap");
        let row = index
            .get_run("ns", "job", "1700000000")
            .expect("get")
            .expect("row");
        assert_eq!(
            row.phase, "Unknown",
            "readiness proves publication, not success after DB loss"
        );
    }

    #[test]
    fn production_bootstrap_retires_latest_when_pointer_moves_to_unready_epoch() {
        let (_dir, index) = open_index();
        let base = tempfile::tempdir().expect("base");
        ready_run_with_summary(base.path(), "1700000000", b"{\"metrics\":{}}");
        let pointer = base.path().join("ns/job/latest.txt");
        std::fs::write(&pointer, "1700000000").expect("pointer");
        index.bootstrap(base.path(), false).expect("bootstrap");
        assert!(index.get_latest_run("ns", "job").expect("get").is_some());
        std::fs::create_dir_all(base.path().join("ns/job/1700000001")).expect("new incarnation");
        std::fs::write(&pointer, "1700000001").expect("pointer");
        index.bootstrap(base.path(), false).expect("bootstrap");
        assert!(index.get_latest_run("ns", "job").expect("get").is_none());
        std::fs::remove_file(pointer).expect("remove pointer");
        index.bootstrap(base.path(), false).expect("bootstrap");
        assert!(index.get_latest_run("ns", "job").expect("get").is_none());
    }

    #[test]
    fn production_missing_base_force_rebuild_refuses_without_erasing_rows() {
        let (dir, index) = open_index();
        index
            .upsert_run_created("ns", "job", "1700000000", &json!({}))
            .expect("create");
        assert!(
            index
                .bootstrap(&dir.path().join("unmounted"), true)
                .is_err()
        );
        assert!(
            index
                .get_run("ns", "job", "1700000000")
                .expect("get")
                .is_some()
        );
    }

    #[cfg(unix)]
    #[test]
    fn production_stats_reports_a_lost_database_as_unavailable() {
        let (_dir, index) = open_index();
        std::fs::remove_file(index.path()).expect("remove DB while connection remains open");
        assert!(
            index.stats().is_err(),
            "an open SQLite handle is not proof its database still exists"
        );
    }

    #[test]
    fn production_specs_redact_recursive_metadata_and_reredact_old_rows() {
        let (_dir, index) = open_index();
        let spec = json!({"benchmark": {
            "dataset": {"path": "host/data?token=dataset-private", "options": {
                "nested": [{"client_secret": ["option-private"], "url": "host/data?token=url-private"}]
            }},
            "metadata": {"nested": [{"custom_secret": {"value": "metadata-private"}}]},
            "endpoint": {"url": "http://localhost/v1"}
        }});
        index
            .upsert_run_created("ns", "job", "1700000000", &spec)
            .expect("create");
        let stored: Vec<u8> = index
            .lock()
            .query_row("SELECT spec_json FROM runs", [], |row| row.get(0))
            .expect("blob");
        let safe = String::from_utf8(zstd_decompress(&stored).expect("decode")).expect("text");
        for secret in [
            "dataset-private",
            "option-private",
            "url-private",
            "metadata-private",
        ] {
            assert!(!safe.contains(secret), "persisted {secret}: {safe}");
        }
        index
            .lock()
            .execute(
                "UPDATE runs SET spec_json = ?1",
                [zstd_compress_json(&spec).expect("old blob")],
            )
            .expect("legacy row");
        let safe = index
            .get_run_spec("ns", "job", Some("1700000000"))
            .expect("get")
            .expect("spec")
            .to_string();
        for secret in [
            "dataset-private",
            "option-private",
            "url-private",
            "metadata-private",
        ] {
            assert!(!safe.contains(secret), "read leaked {secret}: {safe}");
        }
    }

    #[test]
    fn production_stub_spec_is_absent_not_an_unavailable_index() {
        let (_dir, index) = open_index();
        index
            .upsert_run_phase("ns", "job", "1700000000", "Running")
            .expect("phase");
        assert_eq!(
            index
                .get_run_spec("ns", "job", Some("1700000000"))
                .expect("nullable spec"),
            None
        );
    }

    #[test]
    fn writer_and_reader_pragmas_match_the_contract() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("idx.sqlite");
        let index = RunsIndex::open(&path).expect("open writer");
        {
            let conn = index.lock();
            let journal_mode: String = conn
                .query_row("PRAGMA journal_mode", [], |row| row.get(0))
                .expect("journal_mode");
            assert_eq!(journal_mode.to_ascii_lowercase(), "wal");
            let synchronous: i64 = conn
                .query_row("PRAGMA synchronous", [], |row| row.get(0))
                .expect("synchronous");
            assert_eq!(synchronous, 1, "1 is NORMAL");
            let busy_timeout: i64 = conn
                .query_row("PRAGMA busy_timeout", [], |row| row.get(0))
                .expect("busy_timeout");
            assert_eq!(busy_timeout, 5000);
        }
        index.close();

        let reader = RunsIndex::open_readonly(&path).expect("open reader");
        {
            let conn = reader.lock();
            let query_only: i64 = conn
                .query_row("PRAGMA query_only", [], |row| row.get(0))
                .expect("query_only");
            assert_eq!(query_only, 1);
            let busy_timeout: i64 = conn
                .query_row("PRAGMA busy_timeout", [], |row| row.get(0))
                .expect("busy_timeout");
            assert_eq!(busy_timeout, 5000);
        }
    }
}
