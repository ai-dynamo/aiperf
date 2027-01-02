// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Errors raised by the runs index.

use std::path::PathBuf;

use thiserror::Error;

/// A runs-index operation failed.
#[derive(Debug, Error)]
pub enum IndexError {
    /// The SQLite layer reported an error.
    #[error("runs index sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    /// A filesystem operation on the index or its results tree failed.
    #[error("runs index filesystem error at {path}: {source}")]
    Io {
        /// The path the failing operation targeted.
        path: PathBuf,
        /// The underlying I/O error.
        source: std::io::Error,
    },

    /// The index was used before [`crate::runs_index::RunsIndex::open`] succeeded.
    #[error("runs index has not been opened")]
    NotOpen,

    /// A method that requires the single writer was called on a read-only
    /// connection.
    #[error("runs index is open read-only; this operation requires the writer")]
    ReadOnly,

    /// The database records a schema version this build cannot serve.
    #[error(
        "runs index at {path} has schema_version={existing} but this build only knows up to {supported}. Refusing to open."
    )]
    SchemaTooNew {
        /// The database path.
        path: PathBuf,
        /// The version recorded in `meta.schema_version`.
        existing: i64,
        /// The highest version this build supports.
        supported: i64,
    },

    /// The database has no `meta.schema_version` row.
    #[error("runs index at {path} is missing schema_version")]
    MissingSchemaVersion {
        /// The database path.
        path: PathBuf,
    },

    /// The index exists on disk but this process cannot open it for reading.
    ///
    /// SQLite in WAL mode requires every reader to create or attach the
    /// `-wal`/`-shm` sidecars, so a read-only filesystem mount fails the open
    /// outright whenever the writer is not concurrently holding those sidecars
    /// alive. The fix is a read-write mount, not `immutable=1`: the operator
    /// writes this file concurrently, and `immutable=1` promises SQLite the
    /// opposite, which yields stale or torn reads instead of an error.
    #[error(
        "runs index at {path} could not be opened read-only ({detail}). A WAL-mode SQLite reader needs to create the -wal/-shm sidecars; mount the results volume read-write in this container."
    )]
    ReadOnlyMount {
        /// The database path.
        path: PathBuf,
        /// The underlying SQLite message.
        detail: String,
    },

    /// A stored blob could not be decompressed or decoded.
    #[error("runs index payload error: {0}")]
    Payload(String),
}
