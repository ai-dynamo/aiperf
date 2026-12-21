// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Durable on-disk results layout for the AIPerf operator.
//!
//! Port of the Python owners: the Python AIPerf operator's results layout,
//! its results markers, and the operator-side sweep archive
//! writers (the Python AIPerf operator's sweep archive plus its harvest
//! sentinel). The crate owns the
//! `<base>/<namespace>/<job>/<epoch>/` directory grammar, the `latest.txt`
//! pointer discipline, the readiness/cancellation marker contract, the sweep
//! archive files, and count/age retention pruning. The authored artifact
//! export-prefix normalization is owned by
//! `aiperf_core::model::report::export_prefix`.
//!
//! Pure synchronous I/O: no Kubernetes client, no async runtime, no SQLite.
//!
//! Deliberate exclusions, owned by other slices of the operator port:
//!
//! - The SQLite runs index and its lazy-backfill / index-drop
//!   scheduling hooks. [`list_runs`] here is the pure filesystem walk; the
//!   index-first read paths converge on it.
//! - Sweep display-label redaction.
//!   [`write_child_sweep_marker`] persists the label it is given; callers must
//!   apply the shared redactor first, exactly as the Python writer does
//!   internally.
//!
//! Known byte-shape divergence: extreme floating-point values (a magnitude of
//! 1e16 or more, or exponents below -4) serialize with Rust's
//! shortest-roundtrip exponent spelling (`1e20`) where orjson pads and signs
//! the exponent (`1e+20`). No marker field and no realistic aggregate metric
//! reaches that range; every value round-trips to the identical JSON number.

pub mod artifact_path;
mod epoch;
mod layout;
mod markers;
#[cfg(test)]
mod staged_name_tests;
mod sweep;

/// Directory-entry durability helper shared by the results-layout markers and
/// the `inputs.json` publisher, so both commit through the same fsync policy.
pub(crate) use markers::fsync_directory;
#[cfg(any(test, feature = "test-util"))]
pub use markers::inject_directory_sync_failure;

use std::path::PathBuf;

use aiperf_core::cpython_compat::repr::python_repr_str;

pub use epoch::{epoch_key_from_body, epoch_key_seconds, is_epoch_key, validate_epoch};
pub use layout::{
    LATEST_POINTER, RetentionPolicy, RunEntry, enforce_retention, enforce_retention_at,
    is_real_dir, is_run_ready, job_dir, list_run_epochs, list_runs, list_sweep_epochs,
    reconcile_latest, reconcile_sweep_latest, resolve_latest, resolve_run_dir, resolve_sweep_dir,
    resolve_sweep_latest, run_dir, sweep_dir, sweep_epoch_dir, write_latest, write_sweep_latest,
};
pub use markers::{
    CHECKPOINTS_DIR_NAME, MAX_READY_MARKER_BYTES, PROCESSING_MARKER_NAME, READY_MARKER_NAME,
    ReadyMarkerOptions, ResultFileUnavailable, SWEEP_HARVEST_SENTINEL_NAME, checkpoints_dir,
    clear_cancel_intent, clear_processing_marker, collect_ready_artifacts,
    fenced_has_cancel_intent, fenced_mark_ready_marker_cancelled, has_cancel_intent,
    mark_ready_marker_cancelled, not_ready_detail, processing_marker_path, read_ready_marker_info,
    read_run_ready_marker, ready_marker_path, resolve_result_file, safe_resolve,
    sweep_harvest_sentinel_path, write_processing_marker, write_ready_marker,
    write_sweep_harvest_sentinel,
};
pub use sweep::{
    ChildSweepMarker, ChildrenManifest, MAX_SWEEP_ARCHIVE_BYTES, SWEEP_AGGREGATE_NAME,
    SWEEP_CHILDREN_MANIFEST_NAME, SWEEP_CONDITIONS_NAME, SWEEP_LINKAGE_MARKER_NAME, SweepChild,
    is_single_safe_component, read_bounded_archive, read_child_sweep_marker,
    read_children_manifest, write_child_sweep_marker, write_children_manifest,
    write_sweep_aggregate,
};

/// The error type for layout and marker operations.
///
/// Where the Python owner raises `ValueError` (validation, marker-shape
/// refusals) this returns a dedicated variant; `OSError` maps to
/// [`LayoutError::Io`].
#[derive(Debug, thiserror::Error)]
pub enum LayoutError {
    /// An epoch string failed the `\A\d{9,10}(\d{6})?\Z` grammar.
    ///
    /// Mirrors `results_layout._validate_epoch`, including the repr-quoted
    /// offending value.
    #[error("epoch must be 9-10 decimal digits, optionally followed by a 6-digit suffix, got {}", python_repr_str(.epoch))]
    InvalidEpoch {
        /// The rejected epoch value.
        epoch: String,
    },
    /// A cancellation-intent path was requested for a directory whose name is
    /// not an epoch. Mirrors `results_markers._cancel_intent_path`.
    #[error("Invalid run epoch for cancellation intent: {0}")]
    InvalidCancelIntentEpoch(String),
    /// A namespace or name supplied for a results path is not a single safe
    /// path component. The sweep harvest reads both from the
    /// controller-served `children.json` — tenant-controlled input — and
    /// joining them unchecked would let a `..` escape the results tree; the
    /// retention walk builds a *deletion* root from the same kinds of strings,
    /// where a `..` namespace would select directories outside the results
    /// root. The Python writers have no such fence; the port adds it because
    /// the pod serving the manifest runs the tenant's image and because a
    /// deletion walk must not be steered by unchecked input.
    #[error("unsafe results path component: {}", python_repr_str(.0))]
    UnsafePathComponent(String),
    /// A `children.json` manifest records a different sweep epoch than the
    /// directory it is being written into. The Python owner derives the
    /// recorded field from the path argument, so a mismatch is unrepresentable
    /// there; this port refuses it rather than persist a manifest that
    /// describes another generation.
    #[error(
        "children manifest records sweep epoch {} but is written into the {} directory",
        python_repr_str(.manifest_epoch),
        python_repr_str(.path_epoch)
    )]
    ManifestEpochMismatch {
        /// The epoch named by the target directory.
        path_epoch: String,
        /// The epoch recorded inside the manifest.
        manifest_epoch: String,
    },
    /// The cancellation intent file exists but is not a regular file.
    #[error("Cancellation intent is not a regular file")]
    CancelIntentNotRegularFile,
    /// The cancellation intent file does not hold the exact accepted bytes.
    #[error("Invalid cancellation intent")]
    InvalidCancelIntent,
    /// A ready marker about to be written exceeds the 16 MiB bound.
    #[error("Results-ready marker exceeds 16 MiB")]
    ReadyMarkerTooLarge,
    /// A ready marker being read exceeds the 16 MiB bound.
    #[error("Results-ready marker exceeds 16 MiB: {}", .0.display())]
    ReadyMarkerReadTooLarge(PathBuf),
    /// A results-volume artifact exceeded
    /// [`MAX_SWEEP_ARCHIVE_BYTES`]. The bound is enforced while reading, not by
    /// a prior metadata check, so a file that grows between the check and the
    /// read cannot bypass it.
    #[error(
        "results-volume artifact exceeds {} bytes: {}",
        MAX_SWEEP_ARCHIVE_BYTES,
        .0.display()
    )]
    ArchiveTooLarge(PathBuf),
    /// A cancelled-marker rewrite would exceed the 16 MiB bound.
    #[error("Cancelled results-ready marker exceeds 16 MiB: {}", .0.display())]
    CancelledReadyMarkerTooLarge(PathBuf),
    /// A ready marker is missing, malformed, or not marked ready where the
    /// contract requires one. Mirrors the `ValueError` in
    /// `results_markers.mark_ready_marker_cancelled`.
    #[error("Invalid results-ready marker: {}", .0.display())]
    InvalidReadyMarker(PathBuf),
    /// `metadata.creationTimestamp` (or `metadata` itself) is absent from a
    /// body passed to [`epoch_key_from_body`]. Python raises `KeyError`.
    #[error("metadata.creationTimestamp is required to derive a run epoch")]
    MissingCreationTimestamp,
    /// `metadata.creationTimestamp` did not parse. Python raises the
    /// `datetime.fromisoformat` `ValueError`. This port accepts RFC 3339 input
    /// — the only shape the Kubernetes API server emits.
    #[error("metadata.creationTimestamp is not a parseable RFC 3339 timestamp: {}", python_repr_str(.value))]
    InvalidCreationTimestamp {
        /// The rejected timestamp value.
        value: String,
    },
    /// Marker serialization failed. Only reachable for values that did not
    /// come from a successful parse (e.g. a non-finite float injected by a
    /// caller).
    #[error("failed to serialize marker JSON: {0}")]
    MarkerSerialize(#[from] serde_json::Error),
    /// A filesystem operation failed.
    #[error(transparent)]
    Io(#[from] std::io::Error),
}
