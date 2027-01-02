// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fail-closed readiness markers for an exported results directory.
//!
//! Port of the Python AIPerf operator's results markers plus the sweep-harvest
//! sentinel writer. The controller, the
//! records manager, the operator's results API, and the Kubernetes results
//! sidecar all agree on this on-disk contract: top-level result files stay
//! hidden from consumers until [`write_ready_marker`] commits, and a crash
//! mid-export leaves the processing marker behind so the directory reads as
//! not-ready rather than partially-ready.
//!
//! The cancel-publication lock is an `flock` on the run's parent directory and
//! exists on Unix only; on other platforms the lock is a no-op and the port
//! does not claim that serialization (the operator's supported deployment is
//! Linux). All other fail-closed behavior — staging, fsync, rename, rollback —
//! is platform-independent.
//!
//! # The operator's lifecycle fence
//!
//! [`fenced_has_cancel_intent`] and [`fenced_mark_ready_marker_cancelled`] are
//! the operator lifecycle handlers' entry points. They own the
//! descriptor-relative no-follow traversal that a path-string containment
//! check can only approximate: a resolve-then-compare fence on the
//! path string has a check/use window — an actor that swaps a namespace, job,
//! or run ancestor for a symlink between the resolution and the marker I/O
//! redirects the operator's write outside the results root. The fenced entry
//! points have no such window: the configured root is canonicalized once and
//! pinned by a no-follow directory open, every component of
//! `<base>/<namespace>/<name>/<epoch>` is opened relative to its parent's
//! descriptor with `O_NOFOLLOW`, and all marker I/O is descriptor-relative
//! from there, so a swapped ancestor fails the walk (`ELOOP`/`ENOTDIR`)
//! instead of redirecting it. On non-Unix platforms the fence keeps a
//! resolve-then-compare shape; the operator's supported deployment
//! is Linux.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};

use serde::Serialize;

use aiperf_core::cpython_compat::repr::{python_repr_str, value_is_truthy, value_str};

use crate::results_layout::LayoutError;
use crate::results_layout::epoch::is_epoch_key;

/// Sidecar readiness marker name: `.aiperf_results_ready.json`.
pub const READY_MARKER_NAME: &str = ".aiperf_results_ready.json";
/// Sidecar processing marker name: `.aiperf_results_processing.json`.
pub const PROCESSING_MARKER_NAME: &str = ".aiperf_results_processing.json";
/// Bound on a ready marker's serialized size.
pub const MAX_READY_MARKER_BYTES: usize = 16 * 1024 * 1024;
/// Cancel-intent file prefix: `.{prefix}<epoch>.json` in the job directory.
pub(crate) const CANCEL_INTENT_PREFIX: &str = ".aiperf_cancelled_";
/// The exact accepted cancel-intent payload; reads compare all 18 bytes.
const CANCEL_INTENT_BYTES: &[u8] = b"{\"cancelled\":true}";
/// Exact bytes of the processing marker (`orjson.dumps({"processing": True})`).
const PROCESSING_MARKER_BYTES: &[u8] = b"{\"processing\":true}";
/// Incremental-checkpoint directory name; its artifacts bypass the ready gate.
pub const CHECKPOINTS_DIR_NAME: &str = "checkpoints";
/// Sweep harvest sentinel name: `.aiperf_sweep_harvest_complete.json`.
///
/// Dotfile written next to `aggregate.json` after a FULL harvest. Its presence
/// is the positive evidence that every file the sidecar advertised for this
/// epoch landed on the operator's PVC — a parseable `aggregate.json` alone
/// also matches a PARTIAL harvest, which must never be treated as done while
/// the controller pod's emptyDir still holds the only other copy.
pub const SWEEP_HARVEST_SENTINEL_NAME: &str = ".aiperf_sweep_harvest_complete.json";
/// Private staging sibling used before atomic harvest-sentinel publication.
pub(super) const SWEEP_HARVEST_STAGING_NAME: &str = ".aiperf_sweep_harvest_complete.tmp";

/// Marker names that are never servable as result artifacts.
const RESERVED_MARKER_NAMES: [&str; 2] = [READY_MARKER_NAME, PROCESSING_MARKER_NAME];

/// Bounded-read `<base>/<namespace>/<name>/<epoch>/.aiperf_results_ready.json`
/// under descriptor-relative no-follow custody.
///
/// The configured root is canonicalized once; every result-owned component and
/// the marker itself are then opened relative to their pinned parent. A symlink,
/// special file, marker larger than `limit`, or marker that changes during the
/// read is refused rather than allowed to attest another run's outcome.
pub fn read_run_ready_marker(
    base: &Path,
    namespace: &str,
    name: &str,
    epoch: &str,
    limit: u64,
) -> Result<Vec<u8>, LayoutError> {
    if !crate::results_layout::sweep::is_single_safe_component(namespace) {
        return Err(LayoutError::UnsafePathComponent(namespace.to_owned()));
    }
    if !crate::results_layout::sweep::is_single_safe_component(name) {
        return Err(LayoutError::UnsafePathComponent(name.to_owned()));
    }
    crate::results_layout::epoch::validate_epoch(epoch)?;
    let resolved = fs::canonicalize(base)?;
    let io_other = |error: anyhow::Error| io::Error::other(error.to_string());
    let mut directory = aiperf_core::fsio::artifact_file::open_directory_no_follow_read(&resolved)
        .map_err(io_other)?;
    for component in [namespace, name, epoch] {
        directory = aiperf_core::fsio::artifact_file::open_directory_at_read(&directory, component)
            .map_err(io_other)?;
    }
    let file =
        aiperf_core::fsio::artifact_file::open_regular_file_at(&directory, READY_MARKER_NAME)
            .map_err(io_other)?;
    aiperf_core::fsio::artifact_file::read_open_file_bounded(file, limit).map_err(|error| {
        let path = resolved
            .join(namespace)
            .join(name)
            .join(epoch)
            .join(READY_MARKER_NAME);
        match error {
            aiperf_core::fsio::artifact_file::BoundedReadError::TooLarge { .. } => {
                LayoutError::Io(io::Error::other(format!(
                    "results-volume artifact exceeds {limit} bytes: {}",
                    path.display()
                )))
            }
            other => LayoutError::Io(io::Error::other(other.to_string())),
        }
    })
}

/// The ready-marker payload, serialized compactly in declaration order to
/// match the Python dict insertion order (`ready`, `was_cancelled`,
/// `partial`, then the optional fields).
#[derive(Serialize)]
struct ReadyMarkerPayload {
    ready: bool,
    was_cancelled: bool,
    partial: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    terminal_phase: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    terminal_error: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    failed_exporters: Vec<String>,
}

/// Options for [`write_ready_marker`], mirroring the Python keyword
/// arguments (all default to a clean, complete, uncancelled publication).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ReadyMarkerOptions {
    /// Whether the run was cancelled.
    pub was_cancelled: bool,
    /// Terminal phase to record (e.g. `"Cancelled"`, `"Failed"`).
    pub terminal_phase: Option<String>,
    /// Terminal error text; truncated to 4096 characters when it exceeds
    /// 65536 characters, with a ` [truncated from N characters]` suffix.
    pub terminal_error: Option<String>,
    /// Publish readiness even though at least one exporter failed.
    pub partial: bool,
    /// Exporters that failed while a sibling's artifact is stable on disk.
    pub failed_exporters: Vec<String>,
    /// Honor a durable cancellation verdict recorded in the job directory, so
    /// an accepted CR cancellation wins a late export.
    pub honor_cancel_intent: bool,
}

/// Return the sidecar readiness marker path.
#[must_use]
pub fn ready_marker_path(base_dir: &Path) -> PathBuf {
    base_dir.join(READY_MARKER_NAME)
}

/// Return the sidecar processing marker path.
#[must_use]
pub fn processing_marker_path(base_dir: &Path) -> PathBuf {
    base_dir.join(PROCESSING_MARKER_NAME)
}

/// Return the checkpoint directory under the results directory.
#[must_use]
pub fn checkpoints_dir(base_dir: &Path) -> PathBuf {
    base_dir.join(CHECKPOINTS_DIR_NAME)
}

/// Return the harvest-complete sentinel path for an epoch's aggregate.
#[must_use]
pub fn sweep_harvest_sentinel_path(aggregate_path: &Path) -> PathBuf {
    aggregate_path
        .parent()
        .unwrap_or_else(|| Path::new(""))
        .join(SWEEP_HARVEST_SENTINEL_NAME)
}

/// Whether the controller has finished exporting results.
fn is_ready(base_dir: &Path) -> bool {
    ready_marker_path(base_dir).is_file()
}

/// Whether the controller is still exporting results.
fn is_processing(base_dir: &Path) -> bool {
    processing_marker_path(base_dir).is_file()
}

/// Persist directory-entry changes when directory fsync is supported.
///
/// Matches the Python owner: a directory that cannot be opened is tolerated
/// (unsupported filesystems, and every directory on Windows, where the
/// Python `os.open` fails and is swallowed), while an fsync failure on an
/// opened directory propagates.
pub(crate) fn fsync_directory(directory: &Path) -> io::Result<()> {
    #[cfg(any(test, feature = "test-util"))]
    if FAIL_DIRECTORY_SYNC.with(std::cell::Cell::get) {
        return Err(io::Error::other("injected directory sync failure"));
    }
    #[cfg(unix)]
    {
        let dir = match File::open(directory) {
            Ok(dir) => dir,
            Err(_) => return Ok(()),
        };
        dir.sync_all()
    }
    #[cfg(not(unix))]
    {
        let _ = directory;
        Ok(())
    }
}

#[cfg(any(test, feature = "test-util"))]
thread_local! {
    static FAIL_DIRECTORY_SYNC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Test-only: force `fsync_directory` to report a failure, so a caller's
/// post-rename durability handling can be exercised.
#[cfg(any(test, feature = "test-util"))]
pub fn inject_directory_sync_failure(fail: bool) {
    FAIL_DIRECTORY_SYNC.with(|flag| flag.set(fail));
}

/// Install a fully written, fsynced marker with one atomic rename.
///
/// Stages to `.{name}.{pid}-{ordinal}.tmp` with `O_WRONLY|O_CREAT|O_EXCL, 0o600`
/// (a taken name advances to the next ordinal), fsyncs, renames onto `path`, then fsyncs the directory. On failure both
/// the staged file AND the target are removed (fail closed: a half-installed
/// marker must never read as ready), then the error is returned.
fn atomic_write_marker(path: &Path, payload: &[u8]) -> Result<(), LayoutError> {
    let file_name = path
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .ok_or_else(|| {
            LayoutError::Io(io::Error::new(
                io::ErrorKind::InvalidInput,
                "marker path has no file name",
            ))
        })?;
    let (temporary_name, file) = match create_staged_marker(path, file_name) {
        Ok(created) => created,
        Err(error) => {
            best_effort_remove_marker(path);
            return Err(error.into());
        }
    };
    let temporary = path.with_file_name(temporary_name);
    let result = (|| -> io::Result<()> {
        // Moved in so the handle closes before any failure cleanup unlinks it.
        let mut file = file;
        file.write_all(payload)?;
        file.sync_all()?;
        fs::rename(&temporary, path)?;
        fsync_directory(path.parent().unwrap_or_else(|| Path::new("")))?;
        Ok(())
    })();
    if result.is_err() {
        best_effort_remove_marker(&temporary);
        best_effort_remove_marker(path);
    }
    result.map_err(Into::into)
}

/// Exclusively create the private (`0o600` on Unix) staging sibling of
/// `target` under the first free `<pid>-<ordinal>` name for `stem`.
fn create_staged_marker(target: &Path, stem: &str) -> io::Result<(String, File)> {
    aiperf_core::fsio::staging_name::create_staged(stem, |name| {
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        options.open(target.with_file_name(name))
    })
}

/// Remove a failed marker installation without masking its original error.
fn best_effort_remove_marker(path: &Path) {
    if fs::remove_file(path).is_ok() {
        let _ = fsync_directory(path.parent().unwrap_or_else(|| Path::new("")));
    }
}

/// Open a marker for reading without following symlinks or blocking on a
/// FIFO (`O_RDONLY | O_NOFOLLOW | O_NONBLOCK`).
///
/// On non-Unix platforms the no-follow flag has no std equivalent here and
/// the open is plain; the operator's supported deployment is Linux.
fn open_marker_nofollow(path: &Path) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC);
    }
    options.open(path)
}

/// Serialize accepted cancellation with operator ready-marker publication.
///
/// Unix: an exclusive `flock` on the run's parent directory (created if
/// absent), opened `O_RDONLY | O_DIRECTORY | O_NOFOLLOW`. Non-Unix: a no-op
/// guard — see the module docs; nothing here claims that serialization.
#[cfg(unix)]
struct CancelPublicationLock {
    descriptor: File,
}

#[cfg(unix)]
impl Drop for CancelPublicationLock {
    fn drop(&mut self) {
        use std::os::unix::io::AsRawFd;
        // SAFETY: flock on a live directory descriptor owned by this guard.
        unsafe {
            libc::flock(self.descriptor.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

#[cfg(unix)]
impl CancelPublicationLock {
    /// Take the exclusive flock on an already-pinned directory descriptor.
    fn lock(descriptor: File) -> io::Result<Self> {
        use std::os::unix::io::AsRawFd;
        // SAFETY: flock on a live directory descriptor owned by this guard.
        if unsafe { libc::flock(descriptor.as_raw_fd(), libc::LOCK_EX) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { descriptor })
    }
}

#[cfg(unix)]
fn cancel_publication_lock(base_dir: &Path) -> io::Result<CancelPublicationLock> {
    use std::os::unix::fs::OpenOptionsExt;
    let directory = base_dir.parent().unwrap_or_else(|| Path::new(""));
    fs::create_dir_all(directory)?;
    let descriptor = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(directory)?;
    CancelPublicationLock::lock(descriptor)
}

#[cfg(not(unix))]
struct CancelPublicationLock;

#[cfg(not(unix))]
fn cancel_publication_lock(base_dir: &Path) -> io::Result<CancelPublicationLock> {
    fs::create_dir_all(base_dir.parent().unwrap_or_else(|| Path::new("")))?;
    Ok(CancelPublicationLock)
}

/// The cancel-intent path for a run directory: `<job>/.aiperf_cancelled_<epoch>.json`.
///
/// Refuses a run directory whose name is not epoch-shaped, mirroring the
/// Python `ValueError`.
fn cancel_intent_path(base_dir: &Path) -> Result<PathBuf, LayoutError> {
    let name = base_dir
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or("");
    if !is_epoch_key(name) {
        return Err(LayoutError::InvalidCancelIntentEpoch(name.to_owned()));
    }
    Ok(base_dir
        .parent()
        .unwrap_or_else(|| Path::new(""))
        .join(format!("{CANCEL_INTENT_PREFIX}{name}.json")))
}

/// Whether this run has an accepted, durable cancellation verdict.
///
/// The intent file must be a regular file holding exactly
/// `{"cancelled":true}` (18 bytes, no whitespace); anything else is an error,
/// mirroring the Python `ValueError` refusals. A missing intent is `false`.
pub fn has_cancel_intent(base_dir: &Path) -> Result<bool, LayoutError> {
    let path = cancel_intent_path(base_dir)?;
    let file = match open_marker_nofollow(&path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error.into()),
    };
    read_cancel_intent_file(file)
}

/// The exact-bytes intent verdict for an opened marker file: a regular file
/// holding exactly `{"cancelled":true}`, mirroring the Python `ValueError`
/// refusals for any other shape.
fn read_cancel_intent_file(file: File) -> Result<bool, LayoutError> {
    if !file.metadata()?.is_file() {
        return Err(LayoutError::CancelIntentNotRegularFile);
    }
    // Read at most len+1 bytes; equality with the exact bytes is required.
    let mut buffer = Vec::with_capacity(CANCEL_INTENT_BYTES.len() + 1);
    file.take(CANCEL_INTENT_BYTES.len() as u64 + 1)
        .read_to_end(&mut buffer)?;
    if buffer != CANCEL_INTENT_BYTES {
        return Err(LayoutError::InvalidCancelIntent);
    }
    Ok(true)
}

/// Stage and fsync the cancel intent before the final rename, unless it is
/// already present. A crash may leave a harmless temporary file, never a
/// corrupt authoritative intent that blocks retry.
fn commit_cancel_intent(base_dir: &Path) -> Result<(), LayoutError> {
    if !has_cancel_intent(base_dir)? {
        atomic_write_marker(&cancel_intent_path(base_dir)?, CANCEL_INTENT_BYTES)?;
    }
    Ok(())
}

/// Remove an epoch's cancellation intent after retention removes its run.
pub fn clear_cancel_intent(base_dir: &Path) -> Result<(), LayoutError> {
    let _lock = cancel_publication_lock(base_dir)?;
    let path = cancel_intent_path(base_dir)?;
    match fs::remove_file(&path) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    }
    fsync_directory(base_dir.parent().unwrap_or_else(|| Path::new("")))?;
    Ok(())
}

/// Durably publish readiness after every result artifact is stable.
///
/// `partial`/`failed_exporters` let the controller publish readiness even
/// when one exporter failed while a sibling exporter's artifact is already
/// stable on disk: consumers can still serve the successful files instead of
/// the whole run reading as unavailable. With `honor_cancel_intent`, a
/// durable cancellation verdict recorded under the same lock forces
/// `was_cancelled`/`terminal_phase="Cancelled"` and drops any terminal error.
///
/// The processing marker is cleared only after the ready marker commits; on
/// any failure the fail-closed processing state is restored before the error
/// is returned.
pub fn write_ready_marker(
    base_dir: &Path,
    options: &ReadyMarkerOptions,
) -> Result<PathBuf, LayoutError> {
    let marker = ready_marker_path(base_dir);
    fs::create_dir_all(base_dir)?;
    let lock = if options.honor_cancel_intent {
        Some(cancel_publication_lock(base_dir)?)
    } else {
        None
    };
    let result = commit_ready_marker(base_dir, &marker, options);
    if result.is_err() {
        // The rollback runs under the cancel lock, as in the Python owner, so
        // an accepted cancellation cannot interleave with the restore.
        rollback_failed_ready_commit(base_dir);
    }
    if let Some(_lock) = lock {}
    result?;
    Ok(marker)
}

fn commit_ready_marker(
    base_dir: &Path,
    marker: &Path,
    options: &ReadyMarkerOptions,
) -> Result<(), LayoutError> {
    let mut was_cancelled = options.was_cancelled;
    let mut terminal_phase = options.terminal_phase.clone();
    let mut terminal_error = options.terminal_error.clone();
    if options.honor_cancel_intent && has_cancel_intent(base_dir)? {
        was_cancelled = true;
        terminal_phase = Some("Cancelled".to_owned());
        terminal_error = None;
    }
    if let Some(error) = terminal_error.as_mut()
        && let std::borrow::Cow::Owned(bounded) =
            aiperf_core::fsio::results_root::bound_terminal_error(error)
    {
        *error = bounded;
    }
    let payload = ReadyMarkerPayload {
        ready: true,
        was_cancelled,
        partial: options.partial,
        terminal_phase,
        terminal_error,
        failed_exporters: options.failed_exporters.clone(),
    };
    let encoded = serde_json::to_vec(&payload)?;
    if encoded.len() > MAX_READY_MARKER_BYTES {
        return Err(LayoutError::ReadyMarkerTooLarge);
    }
    atomic_write_marker(marker, &encoded)?;
    clear_processing_marker(base_dir)?;
    Ok(())
}

/// Best-effort rollback that restores the fail-closed processing state.
fn rollback_failed_ready_commit(base_dir: &Path) {
    best_effort_remove_marker(&ready_marker_path(base_dir));
    let processing = processing_marker_path(base_dir);
    if processing.is_file() {
        return;
    }
    // Readiness is already absent, so even a failed status-marker restore
    // leaves the results sidecar closed to top-level artifacts.
    if let Err(error) = atomic_write_marker(&processing, PROCESSING_MARKER_BYTES) {
        tracing::warn!(
            %error,
            "failed to restore the processing marker after rolling back readiness"
        );
    }
}

/// Begin a fail-closed result-export transaction.
///
/// Any ready marker from an earlier attempt is removed and persisted before
/// the processing marker is installed. A crash at any point before the new
/// ready marker commits therefore leaves top-level result files hidden.
pub fn write_processing_marker(base_dir: &Path) -> Result<PathBuf, LayoutError> {
    let marker = processing_marker_path(base_dir);
    fs::create_dir_all(base_dir)?;
    let stale_ready = ready_marker_path(base_dir);
    match fs::remove_file(&stale_ready) {
        Ok(()) => fsync_directory(base_dir)?,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    atomic_write_marker(&marker, PROCESSING_MARKER_BYTES)?;
    Ok(marker)
}

/// Remove the processing marker once final exports are stable.
pub fn clear_processing_marker(base_dir: &Path) -> Result<(), LayoutError> {
    let marker = processing_marker_path(base_dir);
    match fs::remove_file(&marker) {
        Ok(()) => fsync_directory(base_dir).map_err(Into::into),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

/// Persist CR cancellation and update an existing ready marker if present.
///
/// An absent marker is not made ready: the intent in the job directory
/// instead makes any later operator publication cancelled under the same
/// lock. Returns whether an existing marker was updated.
pub fn mark_ready_marker_cancelled(base_dir: &Path) -> Result<bool, LayoutError> {
    let marker = ready_marker_path(base_dir);
    let _lock = cancel_publication_lock(base_dir)?;
    commit_cancel_intent(base_dir)?;
    let existing = match open_marker_nofollow(&marker) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error.into()),
    };
    if !existing.metadata()?.is_file() {
        return Err(LayoutError::InvalidReadyMarker(marker));
    }
    let mut raw = Vec::with_capacity(256);
    existing
        .take(MAX_READY_MARKER_BYTES as u64 + 1)
        .read_to_end(&mut raw)?;
    if raw.len() > MAX_READY_MARKER_BYTES {
        return Err(LayoutError::ReadyMarkerReadTooLarge(marker));
    }
    let encoded = cancelled_ready_marker_payload(&raw, &marker)?;
    let (temporary_name, staged) = create_staged_marker(&marker, READY_MARKER_NAME)?;
    let temporary = marker.with_file_name(temporary_name);
    let result = (|| -> io::Result<()> {
        // Moved in so the handle closes before the staged file is unlinked.
        let mut staged = staged;
        staged.write_all(&encoded)?;
        staged.sync_all()?;
        fs::rename(&temporary, &marker)?;
        fsync_directory(base_dir)?;
        Ok(())
    })();
    // The Python `finally` unlinks the staged file unconditionally.
    let _ = fs::remove_file(&temporary);
    result?;
    Ok(true)
}

/// Parse a ready marker, require the Python `ready is True` identity, and
/// return the cancelled re-encoding — the payload half shared by both
/// `mark_ready_marker_cancelled` entry points. `marker` only labels the
/// path-carrying error variants.
fn cancelled_ready_marker_payload(raw: &[u8], marker: &Path) -> Result<Vec<u8>, LayoutError> {
    let Ok(mut payload) = serde_json::from_slice::<serde_json::Value>(raw) else {
        return Err(LayoutError::InvalidReadyMarker(marker.to_path_buf()));
    };
    // Python: `payload.get("ready") is not True` — identity, so a JSON 1 or
    // "true" string is refused exactly like a false.
    let Some(map) = payload.as_object_mut() else {
        return Err(LayoutError::InvalidReadyMarker(marker.to_path_buf()));
    };
    if map.get("ready") != Some(&serde_json::Value::Bool(true)) {
        return Err(LayoutError::InvalidReadyMarker(marker.to_path_buf()));
    }
    map.insert("was_cancelled".to_owned(), serde_json::Value::Bool(true));
    map.insert(
        "terminal_phase".to_owned(),
        serde_json::Value::String("Cancelled".to_owned()),
    );
    map.remove("terminal_error");
    let encoded = serde_json::to_vec(&payload)?;
    if encoded.len() > MAX_READY_MARKER_BYTES {
        return Err(LayoutError::CancelledReadyMarkerTooLarge(
            marker.to_path_buf(),
        ));
    }
    Ok(encoded)
}

// ============================================================================
// Descriptor-relative run fence (Unix)
// ============================================================================
//
// See the module docs for the threat model. One path string is still trusted:
// the configured results root, which is canonicalized (a legitimately
// symlinked configured root resolves, as it did for the resolve-then-compare
// fence) and then opened `O_DIRECTORY | O_NOFOLLOW`. Components above the
// root are operator-controlled mount configuration, not tenant-writable
// results content. Every component below the root is opened relative to its
// parent's descriptor, so the check IS the use and a swapped ancestor fails
// with `ELOOP` instead of redirecting the write.

/// One NUL-terminated path component for the `*at` calls.
///
/// NUL is already excluded for the fenced components (RFC 1123 names by the
/// component fence, ASCII digits by the epoch grammar, fixed marker names), so
/// this maps the unreachable case to `InvalidInput` rather than unwrapping.
#[cfg(unix)]
fn c_name(name: &str) -> io::Result<std::ffi::CString> {
    std::ffi::CString::new(name)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path component contains NUL"))
}

/// Open one directory component relative to `parent` without following a
/// symlink (`O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`).
#[cfg(unix)]
fn open_dir_nofollow(parent: &File, name: &std::ffi::CStr) -> io::Result<File> {
    use std::os::unix::io::{AsRawFd, FromRawFd};
    // SAFETY: parent is live and name is one NUL-terminated component.
    let descriptor = unsafe {
        libc::openat(
            parent.as_raw_fd(),
            name.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if descriptor < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: a successful openat returns a uniquely owned descriptor.
    Ok(unsafe { File::from_raw_fd(descriptor) })
}

/// [`open_dir_nofollow`], creating the component on absence the way
/// `create_dir_all` would (`mkdirat`, umask-filtered 0o777). A losing creator
/// race (`EEXIST`) re-opens no-follow, so a symlink planted in that window
/// still fails the open.
#[cfg(unix)]
fn open_dir_nofollow_or_create(parent: &File, name: &std::ffi::CStr) -> io::Result<File> {
    use std::os::unix::io::AsRawFd;
    match open_dir_nofollow(parent, name) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            // SAFETY: parent is live and name is one NUL-terminated component.
            if unsafe { libc::mkdirat(parent.as_raw_fd(), name.as_ptr(), 0o777) } != 0 {
                let error = io::Error::last_os_error();
                if error.kind() != io::ErrorKind::AlreadyExists {
                    return Err(error);
                }
            }
            open_dir_nofollow(parent, name)
        }
        outcome => outcome,
    }
}

/// [`open_marker_nofollow`] relative to a pinned directory descriptor.
#[cfg(unix)]
fn open_marker_nofollow_at(parent: &File, name: &std::ffi::CStr) -> io::Result<File> {
    use std::os::unix::io::{AsRawFd, FromRawFd};
    // SAFETY: parent is live and name is one NUL-terminated component.
    let descriptor = unsafe {
        libc::openat(
            parent.as_raw_fd(),
            name.as_ptr(),
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
        )
    };
    if descriptor < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: a successful openat returns a uniquely owned descriptor.
    Ok(unsafe { File::from_raw_fd(descriptor) })
}

/// Create the exclusive, no-follow staging file (`O_WRONLY | O_CREAT |
/// O_EXCL | O_NOFOLLOW`, mode 0o600) relative to a pinned directory.
#[cfg(unix)]
fn create_staging_file_at(parent: &File, name: &std::ffi::CStr) -> io::Result<File> {
    use std::os::unix::io::{AsRawFd, FromRawFd};
    // SAFETY: parent is live and name is one NUL-terminated component.
    let descriptor = unsafe {
        libc::openat(
            parent.as_raw_fd(),
            name.as_ptr(),
            libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            0o600,
        )
    };
    if descriptor < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: a successful openat returns a uniquely owned descriptor.
    Ok(unsafe { File::from_raw_fd(descriptor) })
}

/// Plain `renameat` between two names in one pinned directory: substitutes
/// the staged leaf for any existing destination without following it.
#[cfg(unix)]
fn renameat_replace(
    parent: &File,
    source: &std::ffi::CStr,
    destination: &std::ffi::CStr,
) -> io::Result<()> {
    use std::os::unix::io::AsRawFd;
    // SAFETY: both names are single-component C strings and parent is live.
    let result = unsafe {
        libc::renameat(
            parent.as_raw_fd(),
            source.as_ptr(),
            parent.as_raw_fd(),
            destination.as_ptr(),
        )
    };
    if result == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// [`best_effort_remove_marker`] relative to a pinned directory.
#[cfg(unix)]
fn remove_marker_at(parent: &File, name: &std::ffi::CStr) {
    use std::os::unix::io::AsRawFd;
    // SAFETY: parent is live and name is one NUL-terminated component.
    if unsafe { libc::unlinkat(parent.as_raw_fd(), name.as_ptr(), 0) } == 0 {
        let _ = parent.sync_all();
    }
}

/// Exclusively create the no-follow staging file for `stem` relative to a
/// pinned directory under the first free `<pid>-<ordinal>` name, returning the
/// name for the later rename and cleanup.
#[cfg(unix)]
fn create_staged_marker_at(parent: &File, stem: &str) -> io::Result<(std::ffi::CString, File)> {
    let (_, created) = aiperf_core::fsio::staging_name::create_staged(stem, |name| {
        let staged = std::ffi::CString::new(name)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
        let file = create_staging_file_at(parent, &staged)?;
        Ok((staged, file))
    })?;
    Ok(created)
}

/// [`atomic_write_marker`] relative to a pinned directory descriptor: stage
/// under a `<pid>-<ordinal>` name, fsync, rename onto the target, fsync the directory. On
/// failure both the staged file AND the target are removed (fail closed).
#[cfg(unix)]
fn atomic_write_marker_at(parent: &File, name: &str, payload: &[u8]) -> Result<(), LayoutError> {
    let target = c_name(name)?;
    let (staged, file) = match create_staged_marker_at(parent, name) {
        Ok(created) => created,
        Err(error) => {
            remove_marker_at(parent, &target);
            return Err(error.into());
        }
    };
    let result = (|| -> io::Result<()> {
        let mut file = file;
        file.write_all(payload)?;
        file.sync_all()?;
        renameat_replace(parent, &staged, &target)?;
        parent.sync_all()
    })();
    if result.is_err() {
        remove_marker_at(parent, &staged);
        remove_marker_at(parent, &target);
    }
    result.map_err(Into::into)
}

/// Whether a directory-component open failed because the component is not a
/// real directory: `ELOOP` or `ENOTDIR`, depending on the kernel's flag
/// ordering for an unfollowed symlink under `O_DIRECTORY | O_NOFOLLOW`. Both
/// are the fence refusal — the walk never reports what a swapped ancestor
/// points at, only that it is not a real directory.
#[cfg(unix)]
fn is_dir_fence_refusal(error: &io::Error) -> bool {
    matches!(
        error.raw_os_error(),
        Some(libc::ELOOP) | Some(libc::ENOTDIR)
    )
}

/// The descriptor-pinned job directory, or why the walk stopped.
#[cfg(unix)]
enum FencedJobDir {
    /// `<base>/<namespace>/<name>` pinned open.
    Open(File),
    /// A symlinked or non-directory ancestor (`ELOOP`/`ENOTDIR`): the fence
    /// refuses the operation, with no window between resolution and use.
    Refused,
    /// A component is absent on a non-creating walk: no marker can exist.
    Missing,
}

/// Pin `<base>/<namespace>/<name>` descriptor-relatively, creating missing
/// components when `create` holds (the path-based lock's `create_dir_all`
/// parity for an intent committed before any export).
#[cfg(unix)]
fn open_fenced_job_dir(
    base: &Path,
    namespace: &str,
    name: &str,
    create: bool,
) -> Result<FencedJobDir, LayoutError> {
    if !crate::results_layout::sweep::is_single_safe_component(namespace) {
        return Err(LayoutError::UnsafePathComponent(namespace.to_owned()));
    }
    if !crate::results_layout::sweep::is_single_safe_component(name) {
        return Err(LayoutError::UnsafePathComponent(name.to_owned()));
    }
    if create {
        fs::create_dir_all(base)?;
    }
    let resolved = match fs::canonicalize(base) {
        Ok(resolved) => resolved,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(FencedJobDir::Missing),
        Err(error) => return Err(error.into()),
    };
    let root = {
        use std::os::unix::fs::OpenOptionsExt;
        let mut options = OpenOptions::new();
        options
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC);
        match options.open(&resolved) {
            Ok(root) => root,
            Err(error) if is_dir_fence_refusal(&error) => {
                return Ok(FencedJobDir::Refused);
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return Ok(FencedJobDir::Missing);
            }
            Err(error) => return Err(error.into()),
        }
    };
    let mut directory = root;
    for component in [c_name(namespace)?, c_name(name)?] {
        let next = if create {
            open_dir_nofollow_or_create(&directory, &component)
        } else {
            open_dir_nofollow(&directory, &component)
        };
        match next {
            Ok(next) => directory = next,
            Err(error) if is_dir_fence_refusal(&error) => {
                return Ok(FencedJobDir::Refused);
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return Ok(FencedJobDir::Missing);
            }
            Err(error) => return Err(error.into()),
        }
    }
    Ok(FencedJobDir::Open(directory))
}

/// The intent read relative to a pinned job directory.
#[cfg(unix)]
fn read_cancel_intent_at(job_dir: &File, epoch: &str) -> Result<bool, LayoutError> {
    let name = c_name(&format!("{CANCEL_INTENT_PREFIX}{epoch}.json"))?;
    let file = match open_marker_nofollow_at(job_dir, &name) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error.into()),
    };
    read_cancel_intent_file(file)
}

/// [`commit_cancel_intent`] relative to a pinned job directory.
#[cfg(unix)]
fn commit_cancel_intent_at(job_dir: &File, epoch: &str) -> Result<(), LayoutError> {
    if !read_cancel_intent_at(job_dir, epoch)? {
        atomic_write_marker_at(
            job_dir,
            &format!("{CANCEL_INTENT_PREFIX}{epoch}.json"),
            CANCEL_INTENT_BYTES,
        )?;
    }
    Ok(())
}

/// [`has_cancel_intent`] behind the descriptor-relative fence: the intent
/// read is relative to the pinned job directory, so a namespace or job
/// ancestor swapped for a symlink after the caller's identity checks cannot
/// redirect it.
///
/// `Ok(None)` is the fence refusal (a symlinked ancestor). `Ok(Some(false))`
/// covers an absent intent, including absent ancestor directories.
#[cfg(unix)]
pub fn fenced_has_cancel_intent(
    base: &Path,
    namespace: &str,
    name: &str,
    epoch: &str,
) -> Result<Option<bool>, LayoutError> {
    if !is_epoch_key(epoch) {
        return Err(LayoutError::InvalidCancelIntentEpoch(epoch.to_owned()));
    }
    match open_fenced_job_dir(base, namespace, name, false)? {
        FencedJobDir::Refused => Ok(None),
        FencedJobDir::Missing => Ok(Some(false)),
        FencedJobDir::Open(job_dir) => read_cancel_intent_at(&job_dir, epoch).map(Some),
    }
}

/// [`mark_ready_marker_cancelled`] behind the descriptor-relative fence: the
/// job directory is pinned open (created when absent, matching the path-based
/// lock's `create_dir_all`), the intent commits relative to it, and the
/// ready-marker rewrite is relative to the pinned run directory.
///
/// `Ok(None)` is the fence refusal (a symlinked namespace, job, or run
/// ancestor). A swapped RUN directory refuses only the marker rewrite: the
/// intent in the real job directory is already durable at that point, which
/// is the fail-closed cancellation record.
#[cfg(unix)]
pub fn fenced_mark_ready_marker_cancelled(
    base: &Path,
    namespace: &str,
    name: &str,
    epoch: &str,
) -> Result<Option<bool>, LayoutError> {
    if !is_epoch_key(epoch) {
        return Err(LayoutError::InvalidCancelIntentEpoch(epoch.to_owned()));
    }
    let job_dir = match open_fenced_job_dir(base, namespace, name, true)? {
        FencedJobDir::Open(job_dir) => job_dir,
        // A creating walk never reports Missing.
        FencedJobDir::Refused | FencedJobDir::Missing => return Ok(None),
    };
    let _lock = CancelPublicationLock::lock(job_dir.try_clone()?)?;
    commit_cancel_intent_at(&job_dir, epoch)?;
    let run_dir = match open_dir_nofollow(&job_dir, &c_name(epoch)?) {
        Ok(run_dir) => run_dir,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Some(false)),
        Err(error) if is_dir_fence_refusal(&error) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let marker_name = c_name(READY_MARKER_NAME)?;
    let existing = match open_marker_nofollow_at(&run_dir, &marker_name) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Some(false)),
        Err(error) => return Err(error.into()),
    };
    // Diagnostic spelling for the path-carrying error variants; every read
    // and write is descriptor-relative.
    let marker = crate::results_layout::layout::run_dir(base, namespace, name, epoch)
        .join(READY_MARKER_NAME);
    if !existing.metadata()?.is_file() {
        return Err(LayoutError::InvalidReadyMarker(marker));
    }
    let mut raw = Vec::with_capacity(256);
    existing
        .take(MAX_READY_MARKER_BYTES as u64 + 1)
        .read_to_end(&mut raw)?;
    if raw.len() > MAX_READY_MARKER_BYTES {
        return Err(LayoutError::ReadyMarkerReadTooLarge(marker));
    }
    let encoded = cancelled_ready_marker_payload(&raw, &marker)?;
    let (staged, file) = create_staged_marker_at(&run_dir, READY_MARKER_NAME)?;
    let result = (|| -> io::Result<()> {
        let mut file = file;
        file.write_all(&encoded)?;
        file.sync_all()?;
        renameat_replace(&run_dir, &staged, &marker_name)?;
        run_dir.sync_all()
    })();
    // The Python `finally` unlinks the staged file unconditionally.
    remove_marker_at(&run_dir, &staged);
    result?;
    Ok(Some(true))
}

/// The non-Unix fence uses the path-based shape: resolve both spellings,
/// compare containment, then run the path-based operation. The check/use
/// window remains there; the operator's supported deployment is Linux, where
/// the descriptor-relative fence above closes it.
#[cfg(not(unix))]
fn fenced_run_path(
    base: &Path,
    namespace: &str,
    name: &str,
    epoch: &str,
) -> Result<Option<PathBuf>, LayoutError> {
    if !is_epoch_key(epoch) {
        return Err(LayoutError::InvalidCancelIntentEpoch(epoch.to_owned()));
    }
    if !crate::results_layout::sweep::is_single_safe_component(namespace) {
        return Err(LayoutError::UnsafePathComponent(namespace.to_owned()));
    }
    if !crate::results_layout::sweep::is_single_safe_component(name) {
        return Err(LayoutError::UnsafePathComponent(name.to_owned()));
    }
    let run = crate::results_layout::layout::run_dir(base, namespace, name, epoch);
    let contained = match (resolve_lenient(base), resolve_lenient(&run)) {
        (Ok(root), Ok(resolved)) => resolved.starts_with(&root),
        _ => false,
    };
    Ok(contained.then_some(run))
}

/// `fenced_has_cancel_intent` without descriptor-relative traversal; see
/// [`fenced_run_path`].
#[cfg(not(unix))]
pub fn fenced_has_cancel_intent(
    base: &Path,
    namespace: &str,
    name: &str,
    epoch: &str,
) -> Result<Option<bool>, LayoutError> {
    match fenced_run_path(base, namespace, name, epoch)? {
        None => Ok(None),
        Some(run) => has_cancel_intent(&run).map(Some),
    }
}

/// `fenced_mark_ready_marker_cancelled` without descriptor-relative
/// traversal; see [`fenced_run_path`].
#[cfg(not(unix))]
pub fn fenced_mark_ready_marker_cancelled(
    base: &Path,
    namespace: &str,
    name: &str,
    epoch: &str,
) -> Result<Option<bool>, LayoutError> {
    match fenced_run_path(base, namespace, name, epoch)? {
        None => Ok(None),
        Some(run) => mark_ready_marker_cancelled(&run).map(Some),
    }
}

/// Return `(partial, failed_exporters)` recorded on the ready marker.
///
/// Best-effort: a missing, unreadable, or malformed marker reports a clean
/// (non-partial) result rather than raising, since the marker's mere
/// existence — not its optional fields — is what gates readiness.
#[must_use]
pub fn read_ready_marker_info(base_dir: &Path) -> (bool, Vec<String>) {
    if !is_ready(base_dir) {
        return (false, Vec::new());
    }
    let Ok(raw) = fs::read(ready_marker_path(base_dir)) else {
        return (false, Vec::new());
    };
    let Ok(payload) = serde_json::from_slice::<serde_json::Value>(&raw) else {
        return (false, Vec::new());
    };
    let Some(map) = payload.as_object() else {
        return (false, Vec::new());
    };
    let partial = map.get("partial").is_some_and(value_is_truthy);
    // `payload.get("failed_exporters") or []`: falsy values read as absent.
    let failed_exporters = match map.get("failed_exporters") {
        Some(value) if value_is_truthy(value) => value,
        _ => return (partial, Vec::new()),
    };
    let Some(items) = failed_exporters.as_array() else {
        return (partial, Vec::new());
    };
    (partial, items.iter().map(value_str).collect())
}

/// Record that a full `downloaded == listed` harvest reached the PVC.
///
/// Written from the full-success path and from the pre-sentinel recovery path
/// immediately before `latest.txt` and the JobSet delete, so an operator that
/// crashes between them converges on the next tick. A write failure aborts
/// the commit and preserves the controller pod's emptyDir for a retry.
/// Staged under [`SWEEP_HARVEST_STAGING_NAME`]
/// (`.aiperf_sweep_harvest_complete.tmp`), no fsync — the Python parity. The
/// operator's harvest commit calls this writer, so the staging name here is the
/// one the artifact-path grammar hides.
pub fn write_sweep_harvest_sentinel(
    aggregate_path: &Path,
    downloaded: u64,
    listed: u64,
) -> Result<(), LayoutError> {
    #[derive(Serialize)]
    struct HarvestSentinel {
        #[serde(rename = "harvestComplete")]
        harvest_complete: bool,
        downloaded: u64,
        listed: u64,
    }

    let sentinel = sweep_harvest_sentinel_path(aggregate_path);
    let temporary = sentinel.with_file_name(SWEEP_HARVEST_STAGING_NAME);
    let payload = serde_json::to_vec(&HarvestSentinel {
        harvest_complete: true,
        downloaded,
        listed,
    })?;
    let result = (|| -> io::Result<()> {
        fs::write(&temporary, &payload)?;
        fs::rename(&temporary, &sentinel)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result.map_err(Into::into)
}

/// A requested result file cannot be served.
///
/// Transport-neutral so the marker policy stays importable without an HTTP
/// stack; adapters translate `status_code`/`detail` verbatim.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[error("{detail}")]
pub struct ResultFileUnavailable {
    /// HTTP status the serving layer should answer.
    pub status_code: u16,
    /// Detail string served verbatim.
    pub detail: String,
}

/// Resolve a path under `base_dir`, rejecting traversal.
///
/// Refuses NUL bytes, POSIX-absolute and Windows-absolute spellings, then
/// resolves symlinks and requires the result to stay under the resolved base.
/// A symlink loop or other resolution failure also reads as a refusal
/// (`None`), matching the Python `except (ValueError, OSError)`.
#[must_use]
pub fn safe_resolve(base_dir: &Path, filename: &str) -> Option<PathBuf> {
    resolve_under_base(base_dir, filename).map(|(_, resolved)| resolved)
}

/// [`safe_resolve`] plus the resolved base, so callers need not re-resolve
/// (and race) the base directory.
fn resolve_under_base(base_dir: &Path, filename: &str) -> Option<(PathBuf, PathBuf)> {
    if filename.contains('\0') || filename.starts_with('/') || is_windows_absolute(filename) {
        return None;
    }
    let base = resolve_lenient(base_dir).ok()?;
    let resolved = resolve_lenient(&base_dir.join(filename)).ok()?;
    resolved.strip_prefix(&base).ok()?;
    Some((base, resolved))
}

/// Windows absolute-path detection matching `PureWindowsPath.is_absolute()`:
/// drive-rooted (`C:\x`) or UNC (`\\server\share`). A drive-relative (`C:x`)
/// or root-only (`\x`) spelling is not absolute there, so it is not one here.
fn is_windows_absolute(filename: &str) -> bool {
    let normalized = filename.replace('/', "\\");
    let bytes = normalized.as_bytes();
    if bytes.len() >= 3 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' && bytes[2] == b'\\' {
        return true;
    }
    if let Some(rest) = normalized.strip_prefix("\\\\") {
        let mut parts = rest.split('\\').filter(|part| !part.is_empty());
        return parts.next().is_some() && parts.next().is_some();
    }
    false
}

/// `Path.resolve(strict=False)`: canonicalize the longest existing prefix,
/// then fold the remaining components lexically.
///
/// `..` is resolved by the kernel while any prefix exists, so a symlinked
/// component is accounted for before a `..` can climb past it; once nothing
/// exists the tail is collapsed lexically against the canonical (and
/// therefore symlink-free) prefix, which is exactly `os.path.realpath`'s
/// rule. A dangling symlink is an error, not a missing directory.
fn resolve_lenient(path: &Path) -> io::Result<PathBuf> {
    let mut prefix = path.to_path_buf();
    let mut suffix: Vec<std::ffi::OsString> = Vec::new();
    loop {
        match fs::canonicalize(&prefix) {
            Ok(mut canonical) => {
                for component in suffix.iter().rev() {
                    if component == ".." {
                        canonical.pop();
                    } else if component != "." {
                        canonical.push(component);
                    }
                }
                return Ok(canonical);
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                if fs::symlink_metadata(&prefix).is_ok() {
                    return Err(error);
                }
                match prefix.components().next_back() {
                    Some(Component::Normal(name)) => {
                        suffix.push(name.to_os_string());
                        prefix.pop();
                    }
                    Some(Component::ParentDir) => {
                        suffix.push(std::ffi::OsString::from(".."));
                        prefix.pop();
                    }
                    Some(Component::CurDir) => {
                        prefix.pop();
                    }
                    _ => return Err(error),
                }
            }
            Err(error) => return Err(error),
        }
    }
}

/// Whether a resolved path points at a checkpoint artifact under the results
/// dir. Checkpoint artifacts bypass the ready gate because they are written
/// incrementally by design.
fn is_checkpoint_path(base_resolved: &Path, path: &Path) -> bool {
    let Ok(relative) = path.strip_prefix(base_resolved) else {
        return false;
    };
    relative.components().next()
        == Some(Component::Normal(std::ffi::OsStr::new(
            CHECKPOINTS_DIR_NAME,
        )))
}

/// Return the 404 detail served while an export is still in flight.
#[must_use]
pub fn not_ready_detail(base_dir: &Path) -> String {
    let processing_detail = if is_processing(base_dir) {
        " export still processing;"
    } else {
        ""
    };
    let name = base_dir
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    format!(
        "Results not ready for {name};{processing_detail} marker file {READY_MARKER_NAME} not present — retry after completion"
    )
}

/// Resolve a downloadable result file, or explain the refusal.
///
/// Enforces the same fail-closed policy on both results surfaces: traversal
/// and marker names are rejected outright (400), top-level artifacts stay
/// hidden until the ready marker commits (404), and checkpoint artifacts
/// bypass that gate because they are written incrementally by design.
pub fn resolve_result_file(
    base_dir: &Path,
    filename: &str,
) -> Result<PathBuf, ResultFileUnavailable> {
    let resolved = resolve_under_base(base_dir, filename);
    let reserved = resolved
        .as_ref()
        .and_then(|(_, path)| path.file_name())
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|name| RESERVED_MARKER_NAMES.contains(&name));
    let Some((base_resolved, file_path)) = resolved.filter(|_| !reserved) else {
        return Err(ResultFileUnavailable {
            status_code: 400,
            detail: format!(
                "Invalid filename {}: path traversal or reserved marker name",
                python_repr_str(filename)
            ),
        });
    };
    if !is_ready(base_dir) && !is_checkpoint_path(&base_resolved, &file_path) {
        return Err(ResultFileUnavailable {
            status_code: 404,
            detail: not_ready_detail(base_dir),
        });
    }
    Ok(file_path)
}

/// List paths without hiding I/O failures behind an empty artifact inventory.
/// This best-effort read model keeps serving readable siblings after warning.
fn read_dir_paths_reporting(directory: &Path) -> Vec<PathBuf> {
    match fs::read_dir(directory) {
        Ok(entries) => entries
            .filter_map(|entry| match entry {
                Ok(entry) => Some(entry),
                Err(error) => {
                    tracing::warn!(directory = %directory.display(), %error, "failed to read artifact directory entry");
                    None
                }
            })
            .map(|entry| entry.path())
            .collect(),
        Err(error) => {
            if error.kind() != std::io::ErrorKind::NotFound {
                tracing::warn!(directory = %directory.display(), %error, "failed to list artifact directory");
            }
            Vec::new()
        }
    }
}

/// Enumerate `(relative_name, size)` pairs for downloadable artifacts.
///
/// Top-level artifacts are gated on the ready marker; checkpoint artifacts
/// under `checkpoints/` are always listed so an in-flight run's checkpoint
/// stream stays fetchable. Marker files are never listed, and files that
/// vanish mid-walk are skipped rather than failing the whole listing.
///
/// `recursive` selects the surface's intended scope: the in-process router
/// lists only the run's own top-level artifacts, while the sidecar walks its
/// whole `/results` volume so nested sweep harvests surface too. The walk
/// does not descend into directory symlinks; a symlink that resolves to a
/// file is listed under its own path.
#[must_use]
pub fn collect_ready_artifacts(base_dir: &Path, recursive: bool) -> Vec<(String, u64)> {
    let cp_dir = checkpoints_dir(base_dir);
    let mut files: Vec<(String, u64)> = Vec::new();
    let mut append = |entry: &Path| {
        if let Ok(metadata) = entry.metadata()
            && let Ok(relative) = entry.strip_prefix(base_dir)
        {
            let name = relative
                .components()
                .map(|component| component.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            files.push((name, metadata.len()));
        }
    };
    if is_ready(base_dir) {
        let mut stack: Vec<PathBuf> = read_dir_paths_reporting(base_dir);
        while let Some(entry) = stack.pop() {
            let Ok(file_type) = entry
                .symlink_metadata()
                .map(|metadata| metadata.file_type())
            else {
                continue;
            };
            if file_type.is_dir() {
                if recursive {
                    stack.extend(read_dir_paths_reporting(&entry));
                }
                continue;
            }
            // Path.is_file() follows a final symlink; only regular files are
            // listed, markers are never listed, and checkpoint artifacts are
            // listed by the checkpoint pass below.
            if !entry.is_file()
                || entry
                    .file_name()
                    .and_then(std::ffi::OsStr::to_str)
                    .is_some_and(|name| RESERVED_MARKER_NAMES.contains(&name))
                || entry.starts_with(&cp_dir)
            {
                continue;
            }
            append(&entry);
        }
    }
    if cp_dir.is_dir() {
        let mut stack: Vec<PathBuf> = vec![cp_dir.clone()];
        while let Some(dir) = stack.pop() {
            for path in read_dir_paths_reporting(&dir) {
                if path
                    .symlink_metadata()
                    .is_ok_and(|metadata| metadata.file_type().is_dir())
                {
                    stack.push(path);
                } else if path.is_file() {
                    append(&path);
                }
            }
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    files
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tempdir() -> tempfile::TempDir {
        tempfile::tempdir().unwrap()
    }

    fn make_run_dir(base: &Path, epoch: &str) -> PathBuf {
        let dir = base.join(epoch);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn ready_marker_bytes_match_the_reference_shape() {
        let dir = tempdir();
        let marker = write_ready_marker(dir.path(), &ReadyMarkerOptions::default()).unwrap();
        assert_eq!(
            fs::read(&marker).unwrap(),
            br#"{"ready":true,"was_cancelled":false,"partial":false}"#
        );
    }

    #[test]
    fn ready_marker_keeps_the_python_key_order_and_optional_fields() {
        let dir = tempdir();
        let options = ReadyMarkerOptions {
            was_cancelled: true,
            terminal_phase: Some("Failed".to_owned()),
            terminal_error: Some("boom".to_owned()),
            partial: true,
            failed_exporters: vec!["json".to_owned(), "csv".to_owned()],
            honor_cancel_intent: false,
        };
        let marker = write_ready_marker(dir.path(), &options).unwrap();
        assert_eq!(
            fs::read(&marker).unwrap(),
            br#"{"ready":true,"was_cancelled":true,"partial":true,"terminal_phase":"Failed","terminal_error":"boom","failed_exporters":["json","csv"]}"#
        );
        // An empty exporter list is omitted, matching `if failed_exporters:`.
        let dir2 = tempdir();
        let marker = write_ready_marker(
            dir2.path(),
            &ReadyMarkerOptions {
                failed_exporters: Vec::new(),
                ..ReadyMarkerOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            fs::read(&marker).unwrap(),
            br#"{"ready":true,"was_cancelled":false,"partial":false}"#
        );
    }

    #[test]
    fn terminal_error_truncates_only_above_65536_characters() {
        let exact = "y".repeat(aiperf_core::fsio::results_root::MAX_TERMINAL_ERROR_CHARS);
        let dir = tempdir();
        let marker = write_ready_marker(
            dir.path(),
            &ReadyMarkerOptions {
                terminal_error: Some(exact.clone()),
                ..ReadyMarkerOptions::default()
            },
        )
        .unwrap();
        let payload: serde_json::Value =
            serde_json::from_slice(&fs::read(&marker).unwrap()).unwrap();
        assert_eq!(payload["terminal_error"].as_str().unwrap(), exact);

        let over = "x".repeat(aiperf_core::fsio::results_root::MAX_TERMINAL_ERROR_CHARS + 1);
        let dir2 = tempdir();
        let marker = write_ready_marker(
            dir2.path(),
            &ReadyMarkerOptions {
                terminal_error: Some(over),
                ..ReadyMarkerOptions::default()
            },
        )
        .unwrap();
        let payload: serde_json::Value =
            serde_json::from_slice(&fs::read(&marker).unwrap()).unwrap();
        assert_eq!(
            payload["terminal_error"].as_str().unwrap(),
            format!(
                "{} [truncated from 65537 characters]",
                "x".repeat(aiperf_core::fsio::results_root::TERMINAL_ERROR_KEPT_CHARS)
            )
        );
    }

    #[test]
    fn an_oversized_marker_is_refused_and_restores_the_processing_state() {
        let dir = tempdir();
        let options = ReadyMarkerOptions {
            failed_exporters: vec!["x".repeat(MAX_READY_MARKER_BYTES)],
            ..ReadyMarkerOptions::default()
        };
        let error = write_ready_marker(dir.path(), &options)
            .expect_err("a marker beyond 16 MiB must be refused");
        assert_eq!(error.to_string(), "Results-ready marker exceeds 16 MiB");
        assert!(!ready_marker_path(dir.path()).exists());
        // The rollback restores the fail-closed processing marker.
        assert_eq!(
            fs::read(processing_marker_path(dir.path())).unwrap(),
            PROCESSING_MARKER_BYTES
        );
    }

    #[test]
    fn processing_marker_installs_and_displaces_a_stale_ready_marker() {
        let dir = tempdir();
        let ready = write_ready_marker(dir.path(), &ReadyMarkerOptions::default()).unwrap();
        assert!(ready.is_file());
        let processing = write_processing_marker(dir.path()).unwrap();
        assert_eq!(fs::read(&processing).unwrap(), PROCESSING_MARKER_BYTES);
        assert!(!ready.exists());
        clear_processing_marker(dir.path()).unwrap();
        assert!(!processing.exists());
        // Clearing an absent marker is a no-op.
        clear_processing_marker(dir.path()).unwrap();
    }

    #[test]
    fn read_ready_marker_info_round_trips_and_tolerates_garbage() {
        let dir = tempdir();
        assert_eq!(read_ready_marker_info(dir.path()), (false, Vec::new()));
        write_ready_marker(
            dir.path(),
            &ReadyMarkerOptions {
                partial: true,
                failed_exporters: vec!["csv".to_owned(), "json".to_owned()],
                ..ReadyMarkerOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            read_ready_marker_info(dir.path()),
            (true, vec!["csv".to_owned(), "json".to_owned()])
        );

        // Malformed and non-dict markers report a clean result.
        let broken = tempdir();
        fs::write(ready_marker_path(broken.path()), b"not json").unwrap();
        assert_eq!(read_ready_marker_info(broken.path()), (false, Vec::new()));
        fs::write(ready_marker_path(broken.path()), b"[1, 2]").unwrap();
        assert_eq!(read_ready_marker_info(broken.path()), (false, Vec::new()));
        // A non-list failed_exporters still reports partial.
        fs::write(
            ready_marker_path(broken.path()),
            br#"{"ready":true,"partial":1,"failed_exporters":"csv"}"#,
        )
        .unwrap();
        assert_eq!(read_ready_marker_info(broken.path()), (true, Vec::new()));
        // Python truthiness and str() coercion on scalar entries.
        fs::write(
            ready_marker_path(broken.path()),
            br#"{"ready":true,"partial":0,"failed_exporters":[1,true,null]}"#,
        )
        .unwrap();
        assert_eq!(
            read_ready_marker_info(broken.path()),
            (
                false,
                vec!["1".to_owned(), "True".to_owned(), "None".to_owned()]
            )
        );
    }

    #[test]
    fn cancel_intent_is_exact_bytes_and_fail_closed() {
        let dir = tempdir();
        let run = make_run_dir(dir.path(), "1714069323");
        assert!(!has_cancel_intent(&run).unwrap());

        // Cancelling without a ready marker commits the intent only.
        assert!(!mark_ready_marker_cancelled(&run).unwrap());
        assert!(has_cancel_intent(&run).unwrap());
        let intent_path = dir.path().join(".aiperf_cancelled_1714069323.json");
        assert_eq!(fs::read(&intent_path).unwrap(), br#"{"cancelled":true}"#);

        // The intent must be exactly 18 bytes; a trailing newline is invalid.
        fs::write(&intent_path, b"{\"cancelled\":true}\n").unwrap();
        assert!(matches!(
            has_cancel_intent(&run),
            Err(LayoutError::InvalidCancelIntent)
        ));

        // A non-epoch run directory name is refused outright.
        assert!(matches!(
            has_cancel_intent(Path::new("not-an-epoch")),
            Err(LayoutError::InvalidCancelIntentEpoch(_))
        ));

        fs::write(&intent_path, br#"{"cancelled":true}"#).unwrap();
        clear_cancel_intent(&run).unwrap();
        assert!(!intent_path.exists());
        // Clearing twice is a no-op.
        clear_cancel_intent(&run).unwrap();
    }

    #[test]
    fn mark_ready_marker_cancelled_rewrites_an_existing_marker_in_place() {
        let dir = tempdir();
        let run = make_run_dir(dir.path(), "1714069323");
        let marker = ready_marker_path(&run);
        fs::write(
            &marker,
            br#"{"ready":true,"was_cancelled":false,"partial":true,"custom":[1],"terminal_error":"x"}"#,
        )
        .unwrap();
        assert!(mark_ready_marker_cancelled(&run).unwrap());
        // Existing keys keep their positions; terminal_error is dropped;
        // terminal_phase appends. Unknown keys survive.
        assert_eq!(
            fs::read(&marker).unwrap(),
            br#"{"ready":true,"was_cancelled":true,"partial":true,"custom":[1],"terminal_phase":"Cancelled"}"#
        );
    }

    #[test]
    fn mark_ready_marker_cancelled_refuses_a_not_ready_marker() {
        let dir = tempdir();
        let run = make_run_dir(dir.path(), "1714069323");
        // A JSON 1 is not the Python `is True` identity check.
        fs::write(ready_marker_path(&run), br#"{"ready":1}"#).unwrap();
        assert!(matches!(
            mark_ready_marker_cancelled(&run),
            Err(LayoutError::InvalidReadyMarker(_))
        ));
        fs::write(ready_marker_path(&run), b"garbage").unwrap();
        assert!(matches!(
            mark_ready_marker_cancelled(&run),
            Err(LayoutError::InvalidReadyMarker(_))
        ));
    }

    #[cfg(unix)]
    fn make_fenced_run(base: &Path, namespace: &str, name: &str, epoch: &str) -> PathBuf {
        let dir = crate::results_layout::layout::run_dir(base, namespace, name, epoch);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[cfg(unix)]
    #[test]
    fn fenced_cancel_commits_intent_and_rewrites_the_ready_marker() {
        let dir = tempdir();
        let run = make_fenced_run(dir.path(), "bench", "job-a", "1714069323");
        fs::write(
            ready_marker_path(&run),
            br#"{"ready":true,"was_cancelled":false,"partial":false}"#,
        )
        .unwrap();
        assert_eq!(
            fenced_mark_ready_marker_cancelled(dir.path(), "bench", "job-a", "1714069323").unwrap(),
            Some(true)
        );
        assert_eq!(
            fs::read(ready_marker_path(&run)).unwrap(),
            br#"{"ready":true,"was_cancelled":true,"partial":false,"terminal_phase":"Cancelled"}"#
        );
        assert_eq!(
            fenced_has_cancel_intent(dir.path(), "bench", "job-a", "1714069323").unwrap(),
            Some(true)
        );
    }

    #[cfg(unix)]
    #[test]
    fn fenced_cancel_creates_a_missing_job_directory() {
        // Cancel-before-export parity with the path-based lock's
        // `create_dir_all`: the job dir is created, the intent commits, and
        // there is no ready marker to rewrite.
        let dir = tempdir();
        assert_eq!(
            fenced_mark_ready_marker_cancelled(dir.path(), "bench", "job-b", "1714069323").unwrap(),
            Some(false)
        );
        assert_eq!(
            fs::read(
                dir.path()
                    .join("bench")
                    .join("job-b")
                    .join(".aiperf_cancelled_1714069323.json")
            )
            .unwrap(),
            br#"{"cancelled":true}"#
        );
        assert_eq!(
            fenced_has_cancel_intent(dir.path(), "bench", "job-b", "1714069323").unwrap(),
            Some(true)
        );
    }

    #[cfg(unix)]
    #[test]
    fn fenced_intent_reads_false_when_nothing_exists() {
        let dir = tempdir();
        assert_eq!(
            fenced_has_cancel_intent(dir.path(), "bench", "ghost", "1714069323").unwrap(),
            Some(false)
        );
        // The read path creates nothing.
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    /// The race a resolve-then-check fence could not hold: a
    /// namespace ancestor swapped for a symlink between "validation" and the
    /// marker write. The descriptor-relative fence has no check/use window —
    /// the no-follow open itself refuses, and nothing lands outside the root.
    #[cfg(unix)]
    #[test]
    fn a_swapped_namespace_symlink_cannot_redirect_the_marker_write() {
        let dir = tempdir();
        let outside = tempdir();
        let run = make_fenced_run(dir.path(), "bench", "job-c", "1714069323");
        fs::write(
            ready_marker_path(&run),
            br#"{"ready":true,"was_cancelled":false,"partial":false}"#,
        )
        .unwrap();
        // The swap: `<base>/bench` becomes a symlink into the attacker's tree,
        // which holds a lookalike job dir with its own ready marker.
        let outside_job = outside.path().join("bench").join("job-c");
        let outside_run = outside_job.join("1714069323");
        fs::create_dir_all(&outside_run).unwrap();
        fs::write(
            outside_run.join(READY_MARKER_NAME),
            br#"{"ready":true,"was_cancelled":false,"partial":false}"#,
        )
        .unwrap();
        fs::remove_dir_all(dir.path().join("bench")).unwrap();
        std::os::unix::fs::symlink(outside.path().join("bench"), dir.path().join("bench")).unwrap();

        assert_eq!(
            fenced_mark_ready_marker_cancelled(dir.path(), "bench", "job-c", "1714069323").unwrap(),
            None,
            "a symlinked namespace ancestor is a fence refusal"
        );
        // Nothing escaped: no intent file and no marker rewrite outside.
        assert!(
            !outside_job
                .join(".aiperf_cancelled_1714069323.json")
                .exists()
        );
        assert_eq!(
            fs::read(outside_run.join(READY_MARKER_NAME)).unwrap(),
            br#"{"ready":true,"was_cancelled":false,"partial":false}"#
        );
        // The intent read refuses too — a planted outside verdict is not
        // honored.
        assert_eq!(
            fenced_has_cancel_intent(dir.path(), "bench", "job-c", "1714069323").unwrap(),
            None
        );
    }

    /// A swapped RUN directory refuses only the marker rewrite; the
    /// cancellation intent still commits to the real job directory.
    #[cfg(unix)]
    #[test]
    fn a_swapped_run_symlink_refuses_the_rewrite_but_keeps_the_intent() {
        let dir = tempdir();
        let outside = tempdir();
        let run = make_fenced_run(dir.path(), "bench", "job-d", "1714069323");
        fs::write(
            ready_marker_path(&run),
            br#"{"ready":true,"was_cancelled":false,"partial":false}"#,
        )
        .unwrap();
        let outside_run = outside.path().join("1714069323");
        fs::create_dir_all(&outside_run).unwrap();
        fs::write(
            outside_run.join(READY_MARKER_NAME),
            br#"{"ready":true,"was_cancelled":false,"partial":false}"#,
        )
        .unwrap();
        fs::remove_dir_all(&run).unwrap();
        std::os::unix::fs::symlink(&outside_run, &run).unwrap();

        assert_eq!(
            fenced_mark_ready_marker_cancelled(dir.path(), "bench", "job-d", "1714069323").unwrap(),
            None,
            "a symlinked run directory is a fence refusal"
        );
        // Fail closed: the intent is durable in the REAL job directory...
        assert_eq!(
            fs::read(
                dir.path()
                    .join("bench")
                    .join("job-d")
                    .join(".aiperf_cancelled_1714069323.json")
            )
            .unwrap(),
            br#"{"cancelled":true}"#
        );
        // ...and the outside marker is untouched.
        assert_eq!(
            fs::read(outside_run.join(READY_MARKER_NAME)).unwrap(),
            br#"{"ready":true,"was_cancelled":false,"partial":false}"#
        );
    }

    /// An inside-root symlink is refused too: the resolve-then-compare fence
    /// accepted it (containment held), but no honest writer creates one — the
    /// deletion walks refuse symlinked directories for the same reason.
    #[cfg(unix)]
    #[test]
    fn an_inside_root_symlinked_ancestor_is_refused() {
        let dir = tempdir();
        let real = make_fenced_run(dir.path(), "real", "job-e", "1714069323");
        fs::write(
            ready_marker_path(&real),
            br#"{"ready":true,"was_cancelled":false,"partial":false}"#,
        )
        .unwrap();
        std::os::unix::fs::symlink(dir.path().join("real"), dir.path().join("alias")).unwrap();
        assert_eq!(
            fenced_mark_ready_marker_cancelled(dir.path(), "alias", "job-e", "1714069323").unwrap(),
            None
        );
        assert_eq!(
            fenced_has_cancel_intent(dir.path(), "alias", "job-e", "1714069323").unwrap(),
            None
        );
        // Nothing was written through the alias.
        assert!(
            !dir.path()
                .join("real")
                .join("job-e")
                .join(".aiperf_cancelled_1714069323.json")
                .exists()
        );
    }

    #[test]
    fn honored_cancel_intent_forces_a_cancelled_publication() {
        let dir = tempdir();
        let run = make_run_dir(dir.path(), "1714069323");
        assert!(!mark_ready_marker_cancelled(&run).unwrap());
        let marker = write_ready_marker(
            &run,
            &ReadyMarkerOptions {
                terminal_error: Some("late failure".to_owned()),
                honor_cancel_intent: true,
                ..ReadyMarkerOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            fs::read(&marker).unwrap(),
            br#"{"ready":true,"was_cancelled":true,"partial":false,"terminal_phase":"Cancelled"}"#
        );
    }

    #[test]
    fn harvest_sentinel_writes_compact_bytes_next_to_the_aggregate() {
        let dir = tempdir();
        let aggregate = dir.path().join("aggregate.json");
        fs::write(&aggregate, b"{}").unwrap();
        write_sweep_harvest_sentinel(&aggregate, 5, 5).unwrap();
        assert_eq!(
            fs::read(dir.path().join(SWEEP_HARVEST_SENTINEL_NAME)).unwrap(),
            br#"{"harvestComplete":true,"downloaded":5,"listed":5}"#
        );
        // The staged .tmp sibling is gone after the rename.
        assert!(
            !dir.path()
                .join(".aiperf_sweep_harvest_complete.tmp")
                .exists()
        );
    }

    #[test]
    fn safe_resolve_rejects_traversal_absolute_paths_and_nul() {
        let dir = tempdir();
        fs::write(dir.path().join("real.json"), b"{}").unwrap();
        fs::create_dir(dir.path().join("nested")).unwrap();
        let canonical = fs::canonicalize(dir.path()).unwrap();

        assert_eq!(
            safe_resolve(dir.path(), "real.json"),
            Some(canonical.join("real.json"))
        );
        // A lexical ".." that stays inside is accepted.
        assert_eq!(
            safe_resolve(dir.path(), "nested/../real.json"),
            Some(canonical.join("real.json"))
        );
        // A ".." through a not-yet-existing component is collapsed lexically.
        assert_eq!(
            safe_resolve(dir.path(), "missing/../real.json"),
            Some(canonical.join("real.json"))
        );
        for bad in [
            "/etc/passwd",
            "C:\\Windows\\system32\\x",
            "\\\\server\\share\\f",
            "nul\0byte",
            "../outside",
            "a/../../outside",
        ] {
            assert_eq!(
                safe_resolve(dir.path(), bad),
                None,
                "{bad:?} must be refused"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn safe_resolve_rejects_escaping_symlinks_but_not_internal_ones() {
        let dir = tempdir();
        let outside = tempdir();
        fs::write(dir.path().join("real.json"), b"{}").unwrap();
        fs::write(outside.path().join("evil.json"), b"x").unwrap();
        std::os::unix::fs::symlink(outside.path(), dir.path().join("link")).unwrap();
        std::os::unix::fs::symlink(dir.path().join("real.json"), dir.path().join("alink")).unwrap();
        assert_eq!(safe_resolve(dir.path(), "link/evil.json"), None);
        assert_eq!(
            safe_resolve(dir.path(), "alink"),
            Some(fs::canonicalize(dir.path().join("real.json")).unwrap())
        );
    }

    #[test]
    fn resolve_result_file_gates_on_readiness_and_rejects_reserved_names() {
        let dir = tempdir();
        fs::write(dir.path().join("real.json"), b"{}").unwrap();
        fs::create_dir(dir.path().join(CHECKPOINTS_DIR_NAME)).unwrap();
        fs::write(
            dir.path().join(CHECKPOINTS_DIR_NAME).join("c.parquet"),
            b"123",
        )
        .unwrap();
        let name = dir
            .path()
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned();

        // Top-level artifacts are hidden until the ready marker commits.
        let error = resolve_result_file(dir.path(), "real.json").unwrap_err();
        assert_eq!(error.status_code, 404);
        assert_eq!(
            error.detail,
            format!(
                "Results not ready for {name}; marker file {READY_MARKER_NAME} not present — retry after completion"
            )
        );
        // Traversal and reserved marker names are a 400.
        let error = resolve_result_file(dir.path(), "../x").unwrap_err();
        assert_eq!(error.status_code, 400);
        assert_eq!(
            error.detail,
            "Invalid filename '../x': path traversal or reserved marker name"
        );
        assert_eq!(
            resolve_result_file(dir.path(), READY_MARKER_NAME)
                .unwrap_err()
                .status_code,
            400
        );
        // Checkpoint artifacts bypass the gate.
        assert!(
            resolve_result_file(dir.path(), "checkpoints/c.parquet").is_ok(),
            "checkpoint artifacts bypass the ready gate"
        );
        // The processing marker names the in-flight export in the 404 detail.
        write_processing_marker(dir.path()).unwrap();
        let error = resolve_result_file(dir.path(), "real.json").unwrap_err();
        assert_eq!(error.status_code, 404);
        assert!(
            error.detail.contains(" export still processing;"),
            "{}",
            error.detail
        );
        // Ready marker opens the top level.
        write_ready_marker(dir.path(), &ReadyMarkerOptions::default()).unwrap();
        assert!(resolve_result_file(dir.path(), "real.json").is_ok());
    }

    #[test]
    fn collect_ready_artifacts_gates_top_level_and_always_lists_checkpoints() {
        let dir = tempdir();
        fs::write(dir.path().join("a.json"), b"1").unwrap();
        fs::create_dir(dir.path().join("sub")).unwrap();
        fs::write(dir.path().join("sub").join("b.json"), b"22").unwrap();
        fs::create_dir(dir.path().join(CHECKPOINTS_DIR_NAME)).unwrap();
        fs::write(
            dir.path().join(CHECKPOINTS_DIR_NAME).join("c.parquet"),
            b"333",
        )
        .unwrap();

        // Not ready: only checkpoint artifacts are listed.
        assert_eq!(
            collect_ready_artifacts(dir.path(), true),
            vec![("checkpoints/c.parquet".to_owned(), 3)]
        );
        write_ready_marker(dir.path(), &ReadyMarkerOptions::default()).unwrap();
        // Non-recursive: top level plus checkpoints; the marker is never listed.
        assert_eq!(
            collect_ready_artifacts(dir.path(), false),
            vec![
                ("a.json".to_owned(), 1),
                ("checkpoints/c.parquet".to_owned(), 3),
            ]
        );
        // Recursive: nested files too, sorted by relative name.
        assert_eq!(
            collect_ready_artifacts(dir.path(), true),
            vec![
                ("a.json".to_owned(), 1),
                ("checkpoints/c.parquet".to_owned(), 3),
                ("sub/b.json".to_owned(), 2),
            ]
        );
    }
}
