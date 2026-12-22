// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Ownership-aware cleanup for the private server-metrics Parquet wire.

use std::path::Path;

/// Private per-run wire input consumed by the local or controller Parquet sink.
pub const SERVER_METRICS_PARQUET_WIRE_FILENAME: &str = ".aiperf-server-metrics-parquet-wire.jsonl";

/// Best-effort removal of a private wire unless a controller still needs it.
///
/// Removal never follows a link to its target. An absent file is already clean;
/// other failures remain diagnostic instead of changing the run's outcome.
pub fn remove_server_metrics_parquet_wire(wire_path: &Path, preserve: bool) {
    if preserve {
        return;
    }
    if let Err(error) = std::fs::remove_file(wire_path)
        && error.kind() != std::io::ErrorKind::NotFound
    {
        tracing::debug!(
            "server-metrics parquet: could not remove wire file {}: {error}",
            wire_path.display()
        );
    }
}
