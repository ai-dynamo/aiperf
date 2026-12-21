// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The runs-index schema: the byte-exact DDL, its version, and the shared
//! column vocabulary.
//!
//! The DDL is a parity contract, not an internal API. Python readers, the
//! results-server sidecar, and the already-shipped native reader in
//! the `aiperf` binary's kube roles module all bind by column name, so the table,
//! column, index, and view names and types must stay identical to
//! the Python AIPerf operator's `_SCHEMA_V1`. `SCHEMA_VERSION` stays `1`
//! until a forward migration is written in both languages.

/// The on-disk schema version recorded in the `meta` table.
///
/// Both readers refuse a database whose recorded version is greater than this,
/// so bumping it requires a forward migration in both languages in one change.
pub const SCHEMA_VERSION: i64 = 1;

/// The `meta` key holding [`SCHEMA_VERSION`].
pub const META_SCHEMA_VERSION: &str = "schema_version";

/// The `meta` key holding the last successful bootstrap's unix timestamp.
pub const META_LAST_BOOTSTRAP_UNIX: &str = "last_bootstrap_unix";

/// The readiness marker whose presence makes a run dir eligible for ingestion.
pub const READY_MARKER: &str = ".aiperf_results_ready.json";

/// The generation-bearing file proving bootstrap covered every visible ready
/// run on disk. It proves catalog coverage, not successful executor exit.
pub const CATALOG_COMPLETE_MARKER: &str = ".aiperf_index_complete";

/// The directory holding one empty file per in-flight result publication.
pub const CATALOG_PENDING_DIR: &str = ".aiperf_index_pending";

/// The additive `runs` column recording where a row's `phase` came from.
///
/// It is not part of [`SCHEMA_V1`]: the writer adds it with an idempotent
/// `ALTER TABLE` on open, so a database created before provenance was recorded
/// gains it in place and every pre-existing row reads `NULL` — "written before
/// provenance was recorded" ([`PHASE_SOURCE_LEGACY`] semantics). Readers must
/// probe for it ([`crate::runs_index::runs_record_phase_source`]) because a
/// read-only reader can meet a database no upgraded writer has opened yet.
/// The column is additive and nullable, so an older binary that never selects
/// it keeps reading the same database, and [`SCHEMA_VERSION`] is unchanged.
pub const RUNS_PHASE_SOURCE_COLUMN: &str = "phase_source";

/// `phase_source`: an operator lifecycle handler recorded the phase.
pub const PHASE_SOURCE_OPERATOR: &str = "operator";

/// `phase_source`: a disk reconcile took the phase from the run's ready
/// marker attestation (`was_cancelled` or `terminal_phase`). Re-resolved from
/// the marker on every reconcile, so a corrected marker is never shadowed.
pub const PHASE_SOURCE_READY_MARKER: &str = "ready-marker";

/// `phase_source`: a `Failed`/`Cancelled` phase written before provenance was
/// recorded: they were derived only from an operator row or a marker
/// attestation, so they are kept; a pre-provenance `Succeeded` is not, because
/// disk reconciles defaulted unattested runs to it.
pub const PHASE_SOURCE_LEGACY: &str = "legacy";

/// `phase_source`: the run's artifacts are readable but nothing — no operator
/// row, no marker attestation — records its terminal outcome. The phase is
/// [`UNATTESTED_RUN_PHASE`].
pub const PHASE_SOURCE_UNATTESTED: &str = "unattested";

/// The phase recorded for a run whose artifacts are readable but whose
/// terminal outcome nothing attests.
///
/// It is deliberately not a terminal phase, so a crashed run that left a ready
/// marker and a summary but no operator row is never served as successful.
pub const UNATTESTED_RUN_PHASE: &str = "Unknown";

/// The six metrics flattened into the 24 narrow `runs`/`sweep_variations`
/// columns as `{metric}_{avg|p50|p99|unit}`.
pub const NARROW_METRICS: [&str; 6] = [
    "request_throughput",
    "request_latency",
    "time_to_first_token",
    "output_token_throughput",
    "output_token_throughput_per_user",
    "inter_token_latency",
];

/// The narrow metric statistics, in the order the columns were declared.
pub const NARROW_STATS: [&str; 3] = ["avg", "p50", "p99"];

pub const SCHEMA_V1: &str = r#"
CREATE TABLE IF NOT EXISTS runs (
    namespace             TEXT    NOT NULL,
    job_id                TEXT    NOT NULL,
    epoch                 TEXT    NOT NULL,
    phase                 TEXT    NOT NULL,
    is_latest             INTEGER NOT NULL DEFAULT 0,
    start_time            TEXT,
    end_time              TEXT,
    created_unix          INTEGER NOT NULL,
    mtime_epoch           INTEGER,
    error                 TEXT,
    model                 TEXT,
    endpoint              TEXT,
    gpu_count             INTEGER NOT NULL DEFAULT 0,
    gpu_name              TEXT,
    file_count            INTEGER NOT NULL DEFAULT 0,
    total_size_bytes      INTEGER NOT NULL DEFAULT 0,
    spec_json             BLOB,
    request_throughput_avg                       REAL,
    request_throughput_p50                       REAL,
    request_throughput_p99                       REAL,
    request_throughput_unit                      TEXT,
    request_latency_avg                          REAL,
    request_latency_p50                          REAL,
    request_latency_p99                          REAL,
    request_latency_unit                         TEXT,
    time_to_first_token_avg                      REAL,
    time_to_first_token_p50                      REAL,
    time_to_first_token_p99                      REAL,
    time_to_first_token_unit                     TEXT,
    output_token_throughput_avg                  REAL,
    output_token_throughput_p50                  REAL,
    output_token_throughput_p99                  REAL,
    output_token_throughput_unit                 TEXT,
    output_token_throughput_per_user_avg         REAL,
    output_token_throughput_per_user_p50         REAL,
    output_token_throughput_per_user_p99         REAL,
    output_token_throughput_per_user_unit        TEXT,
    inter_token_latency_avg                      REAL,
    inter_token_latency_p50                      REAL,
    inter_token_latency_p99                      REAL,
    inter_token_latency_unit                     TEXT,
    metrics_json          BLOB,
    sweep_namespace       TEXT,
    sweep_name            TEXT,
    sweep_epoch           TEXT,
    sweep_variation_idx   INTEGER,
    PRIMARY KEY (namespace, job_id, epoch)
);

CREATE UNIQUE INDEX IF NOT EXISTS runs_one_latest
    ON runs(namespace, job_id) WHERE is_latest = 1;
CREATE INDEX IF NOT EXISTS runs_model        ON runs(model);
CREATE INDEX IF NOT EXISTS runs_start_time   ON runs(start_time);
CREATE INDEX IF NOT EXISTS runs_sweep_link   ON runs(sweep_namespace, sweep_name, sweep_epoch);

CREATE VIEW IF NOT EXISTS runs_latest AS
    SELECT * FROM runs WHERE is_latest = 1;

CREATE TABLE IF NOT EXISTS sweep_variations (
    namespace             TEXT    NOT NULL,
    sweep_name            TEXT    NOT NULL,
    sweep_epoch           TEXT    NOT NULL,
    variation_idx         INTEGER NOT NULL,
    variation_values_json BLOB    NOT NULL,
    mode                  TEXT    NOT NULL,
    phase                 TEXT,
    pareto_rank           INTEGER,
    is_best               INTEGER NOT NULL DEFAULT 0,
    child_namespace       TEXT,
    child_job_id          TEXT,
    child_epoch           TEXT,
    request_throughput_avg                       REAL,
    request_throughput_p50                       REAL,
    request_throughput_p99                       REAL,
    request_throughput_unit                      TEXT,
    request_latency_avg                          REAL,
    request_latency_p50                          REAL,
    request_latency_p99                          REAL,
    request_latency_unit                         TEXT,
    time_to_first_token_avg                      REAL,
    time_to_first_token_p50                      REAL,
    time_to_first_token_p99                      REAL,
    time_to_first_token_unit                     TEXT,
    output_token_throughput_avg                  REAL,
    output_token_throughput_p50                  REAL,
    output_token_throughput_p99                  REAL,
    output_token_throughput_unit                 TEXT,
    output_token_throughput_per_user_avg         REAL,
    output_token_throughput_per_user_p50         REAL,
    output_token_throughput_per_user_p99         REAL,
    output_token_throughput_per_user_unit        TEXT,
    inter_token_latency_avg                      REAL,
    inter_token_latency_p50                      REAL,
    inter_token_latency_p99                      REAL,
    inter_token_latency_unit                     TEXT,
    metrics_json          BLOB,
    PRIMARY KEY (namespace, sweep_name, sweep_epoch, variation_idx)
);

CREATE INDEX IF NOT EXISTS sweep_variations_best   ON sweep_variations(sweep_name, is_best);
CREATE INDEX IF NOT EXISTS sweep_variations_pareto ON sweep_variations(pareto_rank);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"#;
