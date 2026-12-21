// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Directory grammar, `latest.txt` pointers, and retention pruning.
//!
//! Port of the Python AIPerf operator's results-layout module. The scheme is
//! `<base>/<namespace>/<job>/{latest.txt, sweep.json,
//! .aiperf_cancelled_<epoch>.json, <epoch>/}` for runs and
//! `<base>/<namespace>/sweeps/<name>/{latest.txt, <epoch>/}` for sweep
//! archives.
//!
//! The Python module's index-coupled entry points (`list_runs_async`,
//! `list_sweep_epochs_async`, `schedule_index_drops`, and the lazy-backfill
//! hook inside `list_runs`) depend on the SQLite runs index, which is a
//! separate slice; this port provides the pure filesystem walk they all
//! converge on.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use crate::results_layout::LayoutError;
use crate::results_layout::epoch::{
    epoch_key_int, epoch_wall_seconds, is_epoch_key, validate_epoch,
};
use crate::results_layout::markers::READY_MARKER_NAME;

/// Name of the per-job and per-sweep latest-epoch pointer file.
pub const LATEST_POINTER: &str = "latest.txt";

/// Directory name under a namespace that holds sweep archives.
const SWEEPS_DIR_NAME: &str = "sweeps";

/// One run directory with summary metadata.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RunEntry {
    /// Epoch key of the run directory.
    pub epoch: String,
    /// Whole-second mtime of the run directory.
    pub mtime_epoch: i64,
    /// Number of listed artifacts (see [`list_runs`] / [`list_sweep_epochs`]).
    pub file_count: u64,
    /// Sum of listed regular-file sizes.
    pub total_size_bytes: u64,
    /// Whether this epoch is the current `latest.txt` target.
    pub is_latest: bool,
}

/// Return `<base>/<namespace>/<name>` — the per-job root.
#[must_use]
pub fn job_dir(base: &Path, namespace: &str, name: &str) -> PathBuf {
    base.join(namespace).join(name)
}

/// Return `<base>/<namespace>/<name>/<epoch>` — one benchmark run.
#[must_use]
pub fn run_dir(base: &Path, namespace: &str, name: &str, epoch: &str) -> PathBuf {
    job_dir(base, namespace, name).join(epoch)
}

/// Return `<base>/<namespace>/sweeps/<name>` — the per-sweep archive root.
#[must_use]
pub fn sweep_dir(base: &Path, namespace: &str, name: &str) -> PathBuf {
    base.join(namespace).join(SWEEPS_DIR_NAME).join(name)
}

/// Return `<base>/<namespace>/sweeps/<name>/<epoch>` — one sweep archive.
#[must_use]
pub fn sweep_epoch_dir(base: &Path, namespace: &str, name: &str, epoch: &str) -> PathBuf {
    sweep_dir(base, namespace, name).join(epoch)
}

/// Return whether final run artifacts have been durably published.
#[must_use]
pub fn is_run_ready(run_path: &Path) -> bool {
    run_path.join(READY_MARKER_NAME).is_file()
}

/// Truncate a `SystemTime` to whole epoch seconds, matching Python's
/// `int(stat.st_mtime)` (truncation toward zero in both directions).
fn system_time_to_epoch_seconds(time: SystemTime) -> i64 {
    match time.duration_since(SystemTime::UNIX_EPOCH) {
        Ok(duration) => i64::try_from(duration.as_secs()).unwrap_or(i64::MAX),
        Err(error) => -i64::try_from(error.duration().as_secs()).unwrap_or(i64::MAX),
    }
}

/// Whole-second mtime of `path`, following symlinks like `Path.stat()`.
fn mtime_epoch(path: &Path) -> io::Result<i64> {
    Ok(system_time_to_epoch_seconds(path.metadata()?.modified()?))
}

/// Enumerate all run dirs under `<base>/<ns>/<name>/`, newest first.
///
/// Returns an empty list if no run dirs exist. The entry flagged
/// `is_latest=true` matches `latest.txt` when the pointer is present and its
/// target exists on disk. `file_count`/`total_size_bytes` cover regular files
/// only, excluding the ready marker by name. A run directory whose stat fails
/// (permission, race) is silently skipped rather than aborting the walk.
///
/// Unlike the Python owner this does not schedule a runs-index lazy backfill;
/// the SQLite index is a separate slice, and its bootstrap reconciles from
/// this same walk.
pub fn list_runs(base: &Path, namespace: &str, name: &str) -> Result<Vec<RunEntry>, LayoutError> {
    let parent = job_dir(base, namespace, name);
    if !parent.is_dir() {
        return Ok(Vec::new());
    }
    let latest = resolve_latest(base, namespace, name)?;
    let mut runs: Vec<RunEntry> = Vec::new();
    for entry in fs::read_dir(&parent)? {
        let entry = entry?;
        let path = entry.path();
        let Some(epoch) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        // is_dir() follows symlinks, matching Path.is_dir().
        if !path.is_dir() || !is_epoch_key(&epoch) {
            continue;
        }
        let Ok(mtime) = mtime_epoch(&path) else {
            continue;
        };
        let mut file_count = 0_u64;
        let mut total_size_bytes = 0_u64;
        let mut unreadable = false;
        let children = match fs::read_dir(&path) {
            Ok(children) => children,
            Err(_) => continue,
        };
        for child in children {
            // An iteration error aborts this run dir only (Python: the
            // iterdir/stat storm is inside one try/except OSError).
            let child = match child {
                Ok(child) => child,
                Err(_) => {
                    unreadable = true;
                    break;
                }
            };
            let child_path = child.path();
            // is_file() swallows stat errors, matching Path.is_file().
            if !child_path.is_file() || child.file_name() == READY_MARKER_NAME {
                continue;
            }
            match child_path.metadata() {
                Ok(metadata) => {
                    file_count += 1;
                    total_size_bytes += metadata.len();
                }
                Err(_) => {
                    unreadable = true;
                    break;
                }
            }
        }
        if unreadable {
            continue;
        }
        runs.push(RunEntry {
            is_latest: latest.as_deref() == Some(epoch.as_str()),
            epoch,
            mtime_epoch: mtime,
            file_count,
            total_size_bytes,
        });
    }
    // Newest first by (mtime, int(epoch)); both directions are a stable sort,
    // matching Python's `sort(key=..., reverse=True)`.
    runs.sort_by(|a, b| {
        b.mtime_epoch
            .cmp(&a.mtime_epoch)
            .then_with(|| epoch_key_int(&b.epoch).cmp(&epoch_key_int(&a.epoch)))
    });
    Ok(runs)
}

/// Return every epoch-shaped subdirectory of the job dir, sorted
/// lexicographically (character-for-character Python's `sorted` on the name
/// strings).
pub fn list_run_epochs(
    base: &Path,
    namespace: &str,
    name: &str,
) -> Result<Vec<String>, LayoutError> {
    let root = job_dir(base, namespace, name);
    if !root.is_dir() {
        return Ok(Vec::new());
    }
    let mut epochs = Vec::new();
    for entry in fs::read_dir(&root)? {
        let entry = entry?;
        if !entry.path().is_dir() {
            continue;
        }
        if let Some(name) = entry.file_name().to_str()
            && is_epoch_key(name)
        {
            epochs.push(name.to_owned());
        }
    }
    epochs.sort();
    Ok(epochs)
}

/// List sweep epochs under `<base>/<ns>/sweeps/<name>/`, ascending by epoch
/// string (lexicographic, matching the Python owner's `sorted`).
///
/// Each entry carries its own `is_latest` flag, determined against
/// `latest.txt`. `file_count` is the count of ALL immediate children under
/// the epoch dir (files and directories); `total_size_bytes` sums regular-file
/// sizes only. Directories whose stat fails are silently skipped.
pub fn list_sweep_epochs(
    base: &Path,
    namespace: &str,
    name: &str,
) -> Result<Vec<RunEntry>, LayoutError> {
    let sweep_root = sweep_dir(base, namespace, name);
    if !sweep_root.is_dir() {
        return Ok(Vec::new());
    }
    let latest = resolve_sweep_latest(base, namespace, name)?;
    let mut out = Vec::new();
    for entry in fs::read_dir(&sweep_root)? {
        let entry = entry?;
        let path = entry.path();
        let Some(epoch) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if !path.is_dir() || !is_epoch_key(&epoch) {
            continue;
        }
        if let Some(entry) = sweep_epoch_entry(&path, latest.as_deref()) {
            out.push(entry);
        }
    }
    out.sort_by(|a, b| a.epoch.cmp(&b.epoch));
    Ok(out)
}

/// Build one sweep archive listing entry, skipping unreadable directories.
fn sweep_epoch_entry(path: &Path, latest: Option<&str>) -> Option<RunEntry> {
    let mtime = mtime_epoch(path).ok()?;
    let mut file_count = 0_u64;
    let mut total_size_bytes = 0_u64;
    let children = match fs::read_dir(path) {
        Ok(children) => children,
        Err(error) => {
            if error.kind() != std::io::ErrorKind::NotFound {
                tracing::warn!(directory = %path.display(), %error, "failed to list sweep epoch");
            }
            return None;
        }
    };
    for child in children {
        let child = match child {
            Ok(child) => child,
            Err(error) => {
                tracing::warn!(directory = %path.display(), %error, "failed to read sweep epoch directory entry");
                return None;
            }
        };
        // Every immediate child counts toward file_count, directories
        // included; only regular files contribute size (Python parity).
        file_count += 1;
        let child_path = child.path();
        if child_path.is_file() {
            // is_file() succeeded, so a stat failure here is a mid-walk race
            // and skips the whole entry, as in the Python owner.
            total_size_bytes += child_path.metadata().ok()?.len();
        }
    }
    let epoch = path.file_name()?.to_str()?.to_owned();
    Some(RunEntry {
        is_latest: latest == Some(epoch.as_str()),
        epoch,
        mtime_epoch: mtime,
        file_count,
        total_size_bytes,
    })
}

/// Atomically replace `root/latest.txt` with `epoch`.
///
/// Stages to an exclusively created `<pid>-<ordinal>` temporary name (a taken
/// name advances to the next ordinal) so concurrent writers (two operator
/// workers, or a job completion racing a retention reconcile) never clobber
/// each other's staged file before the rename. No fsync — deliberate
/// parity with the Python owner; a crash can lose the pointer while the run
/// dir survives, and [`reconcile_latest`] is the repair path.
fn write_pointer_atomic(root: &Path, epoch: &str) -> Result<(), LayoutError> {
    let pointer = root.join(LATEST_POINTER);
    let (staged_name, mut file) =
        aiperf_core::fsio::staging_name::create_staged(LATEST_POINTER, |name| {
            fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(root.join(name))
        })?;
    let staged = root.join(staged_name);
    let result = (|| -> io::Result<()> {
        // write_text semantics: exact bytes, no trailing newline.
        io::Write::write_all(&mut file, epoch.as_bytes())?;
        drop(file);
        fs::rename(&staged, &pointer)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&staged);
    }
    result.map_err(Into::into)
}

/// Return True if `pointer` already names a wall-clock-newer epoch.
///
/// A delayed older completion must not roll `latest.txt` backward from a
/// newer run. The comparison is on the leading whole-seconds component, not
/// the full collision-suffixed key, so a later fractional-second run is never
/// mistaken for older than an earlier uid-suffixed one. A missing or corrupt
/// pointer is treated as "not newer" so the candidate wins.
fn existing_pointer_is_newer(pointer: &Path, epoch: &str) -> Result<bool, LayoutError> {
    if !pointer.is_file() {
        return Ok(false);
    }
    let current = fs::read_to_string(pointer)?.trim().to_owned();
    if !is_epoch_key(&current) {
        return Ok(false);
    }
    Ok(epoch_wall_seconds(&current) > epoch_wall_seconds(epoch))
}

/// Atomically record `epoch` as the current run for a job.
///
/// Rejects epochs that do not match the grammar so a symbolic value
/// (`"latest"`), a path-traversal segment (`"../escaped"`), or an out-of-range
/// length can never be persisted into `latest.txt` where [`resolve_latest`]
/// would later hand it back to a path join. A delayed older completion is
/// ignored: if the current pointer already names a wall-clock-newer epoch the
/// write is a no-op.
pub fn write_latest(
    base: &Path,
    namespace: &str,
    name: &str,
    epoch: &str,
) -> Result<(), LayoutError> {
    validate_epoch(epoch)?;
    let target = job_dir(base, namespace, name);
    if existing_pointer_is_newer(&target.join(LATEST_POINTER), epoch)? {
        return Ok(());
    }
    fs::create_dir_all(&target)?;
    write_pointer_atomic(&target, epoch)
}

/// Persist `<base>/<ns>/sweeps/<name>/latest.txt` with the given epoch.
///
/// Creates the sweep root if absent. Mirrors [`write_latest`] for the sweep
/// side: rejects non-epoch values and refuses to roll the pointer back to a
/// wall-clock-older epoch.
pub fn write_sweep_latest(
    base: &Path,
    namespace: &str,
    name: &str,
    epoch: &str,
) -> Result<(), LayoutError> {
    validate_epoch(epoch)?;
    let sweep_root = sweep_dir(base, namespace, name);
    if existing_pointer_is_newer(&sweep_root.join(LATEST_POINTER), epoch)? {
        return Ok(());
    }
    fs::create_dir_all(&sweep_root)?;
    write_pointer_atomic(&sweep_root, epoch)
}

/// Return the epoch recorded in a job's `latest.txt` or `None` if absent.
///
/// The contents are returned unvalidated (only stripped and emptied-checked);
/// callers that join the value into a path must validate it themselves, as
/// [`resolve_run_dir`] does.
pub fn resolve_latest(
    base: &Path,
    namespace: &str,
    name: &str,
) -> Result<Option<String>, LayoutError> {
    let pointer = job_dir(base, namespace, name).join(LATEST_POINTER);
    if !pointer.is_file() {
        return Ok(None);
    }
    let value = fs::read_to_string(&pointer)?.trim().to_owned();
    Ok((!value.is_empty()).then_some(value))
}

/// Read `<base>/<ns>/sweeps/<name>/latest.txt` or return `None`.
///
/// Returns `None` when the pointer file is absent or its contents do not
/// match the epoch grammar — corrupt pointer files are treated as "no latest
/// known" rather than propagated as garbage. (Note the asymmetry with
/// [`resolve_latest`], which returns the raw contents; both behaviors are the
/// Python owner's.)
pub fn resolve_sweep_latest(
    base: &Path,
    namespace: &str,
    name: &str,
) -> Result<Option<String>, LayoutError> {
    let pointer = sweep_dir(base, namespace, name).join(LATEST_POINTER);
    if !pointer.is_file() {
        return Ok(None);
    }
    let epoch = fs::read_to_string(&pointer)?.trim().to_owned();
    Ok(is_epoch_key(&epoch).then_some(epoch))
}

/// Resolve a run directory, defaulting to the latest-pointer target.
///
/// If `epoch` is `None` or `"latest"`, reads `latest.txt` to pick the run.
/// Returns `None` when the epoch is not grammar-shaped or the resolved
/// directory does not exist on disk — callers should treat this as "no
/// results yet".
pub fn resolve_run_dir(
    base: &Path,
    namespace: &str,
    name: &str,
    epoch: Option<&str>,
) -> Result<Option<PathBuf>, LayoutError> {
    let epoch = match epoch {
        None | Some("latest") => match resolve_latest(base, namespace, name)? {
            Some(resolved) => resolved,
            None => return Ok(None),
        },
        Some(epoch) => epoch.to_owned(),
    };
    if !is_epoch_key(&epoch) {
        return Ok(None);
    }
    let candidate = run_dir(base, namespace, name, &epoch);
    Ok(candidate.is_dir().then_some(candidate))
}

/// Return `<base>/<ns>/sweeps/<name>/<epoch>/` or fall through to
/// `latest.txt`.
///
/// Mirrors [`resolve_run_dir`] for sweeps, with one deliberate asymmetry the
/// Python owner keeps: only `None` consults the pointer — an explicit
/// `"latest"` string fails the epoch grammar and yields `None`. An absent
/// sweep root, an out-of-shape epoch, or a pointer at a missing epoch dir all
/// yield `None` rather than raising.
pub fn resolve_sweep_dir(
    base: &Path,
    namespace: &str,
    name: &str,
    epoch: Option<&str>,
) -> Result<Option<PathBuf>, LayoutError> {
    let sweep_root = sweep_dir(base, namespace, name);
    if !sweep_root.is_dir() {
        return Ok(None);
    }
    let epoch = match epoch {
        None => match resolve_sweep_latest(base, namespace, name)? {
            Some(resolved) => resolved,
            None => return Ok(None),
        },
        Some(epoch) => epoch.to_owned(),
    };
    if !is_epoch_key(&epoch) {
        return Ok(None);
    }
    let candidate = sweep_root.join(&epoch);
    Ok(candidate.is_dir().then_some(candidate))
}

/// Point `root/latest.txt` at the newest epoch, or remove it.
fn reconcile_latest_pointer(root: &Path, epochs: &[String]) -> Result<Option<String>, LayoutError> {
    let pointer = root.join(LATEST_POINTER);
    if epochs.is_empty() {
        match fs::remove_file(&pointer) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
        return Ok(None);
    }
    // max by (wall_seconds, value): wall-clock first, full key as tiebreak.
    // Keys are unique directory names, so the Python first-maximal vs Rust
    // last-maximal tie rule never engages.
    let epoch = epochs
        .iter()
        .max_by(|a, b| {
            epoch_wall_seconds(a)
                .cmp(&epoch_wall_seconds(b))
                .then_with(|| a.cmp(b))
        })
        .cloned();
    match epoch {
        Some(epoch) => {
            write_pointer_atomic(root, &epoch)?;
            Ok(Some(epoch))
        }
        None => Ok(None),
    }
}

/// Point `latest.txt` at the newest surviving epoch, or remove it.
///
/// Unlike [`write_latest`], reconciliation is allowed to move the pointer
/// backward after retention deletes the previously latest epoch. Replacement
/// selection uses the epoch key's wall-clock component, not mutable directory
/// mtime. Returns the selected epoch, or `None` when no run directories
/// survive.
pub fn reconcile_latest(
    base: &Path,
    namespace: &str,
    name: &str,
) -> Result<Option<String>, LayoutError> {
    let target = job_dir(base, namespace, name);
    reconcile_latest_pointer(&target, &list_run_epochs(base, namespace, name)?)
}

/// Point a sweep's latest pointer at its newest surviving epoch.
///
/// Retention is allowed to move the pointer backward after deleting the
/// previously latest archive. Returns the selected epoch, or `None` after
/// removing the pointer when no archive epochs survive.
pub fn reconcile_sweep_latest(
    base: &Path,
    namespace: &str,
    name: &str,
) -> Result<Option<String>, LayoutError> {
    let sweep_root = sweep_dir(base, namespace, name);
    let epochs: Vec<String> = list_sweep_epochs(base, namespace, name)?
        .into_iter()
        .map(|entry| entry.epoch)
        .collect();
    reconcile_latest_pointer(&sweep_root, &epochs)
}

/// Whether `path` is a directory whose final component is not a symlink.
///
/// `Path::is_dir` follows symlinks, so it answers "is there a directory at
/// the end of this path" rather than "is this path a directory of ours". For
/// a deletion walk the second question is the one that matters: a symlinked
/// directory would let the walk leave the results root while every path it
/// builds still looks contained, and `remove_dir_all` below would land
/// outside the root.
///
/// Deliberate hardening over the Python owner, whose walks follow symlinks
/// (`.is_dir()`): every retention
/// deletion walk — the per-job walk here and the sweep reaper in
/// `aiperf-operator-handlers` — shares this predicate so the two never
/// disagree about the same tree.
#[must_use]
pub fn is_real_dir(path: &Path) -> bool {
    path.symlink_metadata()
        .is_ok_and(|metadata| metadata.is_dir())
}

/// Policy inputs for [`enforce_retention`].
///
/// A run is deleted only when BOTH enabled policies agree to reap it (unless
/// `protect_epoch` overrides): the count policy keeps the `keep` newest by
/// mtime, and the age policy keeps runs whose mtime is within `retain_days`
/// days. `retain_days=0` disables the age protection, so behavior falls back
/// to count-only. `protect_epoch` is always retained when provided — the
/// active run must never be deleted out from under the writer.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct RetentionPolicy {
    /// Number of newest runs kept by the count policy.
    pub keep: usize,
    /// Epoch that must never be reaped (the in-flight run).
    pub protect_epoch: Option<String>,
    /// Age bound in days; 0 disables the age policy.
    pub retain_days: u64,
    /// Evaluate and report the reap plan without touching the filesystem.
    pub dry_run: bool,
}

/// Prune old run dirs by count and optionally age (conservative intersection).
///
/// Returns the list of deleted (or would-be-deleted, when
/// [`RetentionPolicy::dry_run`]) epoch strings, newest first. I/O failures on
/// individual deletions are logged and swallowed so one corrupt dir never
/// blocks retention on the rest; a stat failure while ranking candidates
/// propagates, as in the Python owner.
///
/// Pure filesystem work only. The Python owner companions each deleted epoch
/// with a fire-and-forget runs-index drop scheduled by the caller; the SQLite
/// index is a separate slice, and its bootstrap prunes rows whose run dir no
/// longer exists.
pub fn enforce_retention(
    base: &Path,
    namespace: &str,
    name: &str,
    policy: &RetentionPolicy,
) -> Result<Vec<String>, LayoutError> {
    enforce_retention_at(base, namespace, name, policy, SystemTime::now())
}

/// [`enforce_retention`] with an explicit reference instant.
///
/// The age policy is a deletion deadline, so the instant is a scheduling input
/// and belongs to the caller's injected clock rather than the wall clock. A
/// caller that reads `SystemTime::now` would reap epochs that are young on the
/// engine's timeline whenever the two disagree — under a simulated clock, or
/// across a wall-clock jump.
pub fn enforce_retention_at(
    base: &Path,
    namespace: &str,
    name: &str,
    policy: &RetentionPolicy,
    now: SystemTime,
) -> Result<Vec<String>, LayoutError> {
    // The deletion root is built from unchecked strings. A `..` namespace or a
    // separator-bearing name would select a directory outside `base`, and
    // [`is_real_dir`] rejects symlinks but not parent traversal, so a numeric
    // epoch directory under the escaped root would become a deletion
    // candidate. Fence both to single safe components before constructing or
    // inspecting the root.
    //
    // An empty namespace is the explicit flat layout contract: job
    // directories sit directly under `base` (`<base>/<name>`), with no
    // namespace level to inspect. Any non-empty namespace must be one safe
    // component.
    if !namespace.is_empty() && !crate::results_layout::sweep::is_single_safe_component(namespace) {
        return Err(LayoutError::UnsafePathComponent(namespace.to_owned()));
    }
    if !crate::results_layout::sweep::is_single_safe_component(name) {
        return Err(LayoutError::UnsafePathComponent(name.to_owned()));
    }
    let root = job_dir(base, namespace, name);
    // No-follow at every level below the configured root ([`is_real_dir`]),
    // matching the sweep reaper's walk: a deletion walk must not follow a
    // symlinked namespace or job directory out of the results root, and a
    // symlinked epoch leaf is never a candidate. Deliberate hardening over
    // the Python owner, which follows symlinks here.
    if !is_real_dir(&root) || (!namespace.is_empty() && !is_real_dir(&base.join(namespace))) {
        return Ok(Vec::new());
    }
    let mut candidates: Vec<(String, PathBuf)> = Vec::new();
    for entry in fs::read_dir(&root)? {
        let entry = entry?;
        let path = entry.path();
        if !is_real_dir(&path) {
            continue;
        }
        let Some(epoch) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if is_epoch_key(&epoch) {
            candidates.push((epoch, path));
        }
    }
    if candidates.is_empty() {
        return Ok(Vec::new());
    }

    // Sort newest-first by (mtime, int(name)). Stat failures here propagate:
    // the Python owner stats inside the sort key, outside any try.
    let mut keyed: Vec<(i64, u64, String, PathBuf)> = Vec::with_capacity(candidates.len());
    for (epoch, path) in candidates {
        keyed.push((mtime_epoch(&path)?, epoch_key_int(&epoch), epoch, path));
    }
    // Two-tuple key exactly as Python; equal keys keep directory order through
    // the stable sort.
    keyed.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    let count_keepers: std::collections::HashSet<&str> = keyed
        .iter()
        .take(policy.keep)
        .map(|candidate| candidate.2.as_str())
        .collect();
    let now_seconds = match now.duration_since(SystemTime::UNIX_EPOCH) {
        Ok(duration) => duration.as_secs_f64(),
        Err(_) => 0.0,
    };
    let age_cutoff =
        (policy.retain_days > 0).then_some(now_seconds - policy.retain_days as f64 * 86_400.0);

    let mut deleted: Vec<String> = Vec::new();
    for (_, _, epoch, path) in &keyed {
        if policy.protect_epoch.as_deref() == Some(epoch.as_str()) {
            continue;
        }
        let count_reap = !count_keepers.contains(epoch.as_str());
        let age_reap = match age_cutoff {
            None => true,
            // A second stat, as in the Python loop body; a vanishing dir
            // surfaces as an error here rather than a silent skip.
            Some(cutoff) => (mtime_epoch(path)? as f64) < cutoff,
        };
        if !(count_reap && age_reap) {
            continue;
        }
        if policy.dry_run {
            deleted.push(epoch.clone());
            continue;
        }
        match fs::remove_dir_all(path) {
            Ok(()) => {
                deleted.push(epoch.clone());
            }
            Err(error) => {
                tracing::warn!(
                    namespace,
                    name,
                    epoch = epoch.as_str(),
                    %error,
                    "retention: failed to remove run directory"
                );
                continue;
            }
        }
        if let Err(error) = crate::results_layout::markers::clear_cancel_intent(path) {
            tracing::warn!(
                path = %path.display(),
                %error,
                "retention: failed to clear cancellation intent"
            );
        }
    }
    Ok(deleted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use filetime::FileTime;

    fn tempdir() -> tempfile::TempDir {
        tempfile::tempdir().unwrap()
    }

    fn set_mtime(path: &Path, seconds: i64) {
        filetime::set_file_mtime(path, FileTime::from_unix_time(seconds, 0)).unwrap();
    }

    fn make_run(base: &Path, namespace: &str, name: &str, epoch: &str, mtime: i64) -> PathBuf {
        let dir = run_dir(base, namespace, name, epoch);
        fs::create_dir_all(&dir).unwrap();
        set_mtime(&dir, mtime);
        dir
    }

    #[test]
    fn directory_grammar_derivation() {
        let base = Path::new("/data");
        assert_eq!(
            job_dir(base, "bench", "warmup-7f2a"),
            PathBuf::from("/data/bench/warmup-7f2a")
        );
        assert_eq!(
            run_dir(base, "bench", "warmup-7f2a", "1714069323"),
            PathBuf::from("/data/bench/warmup-7f2a/1714069323")
        );
        assert_eq!(
            sweep_dir(base, "bench", "satsweep"),
            PathBuf::from("/data/bench/sweeps/satsweep")
        );
        assert_eq!(
            sweep_epoch_dir(base, "bench", "satsweep", "1714069323"),
            PathBuf::from("/data/bench/sweeps/satsweep/1714069323")
        );
    }

    #[test]
    fn write_latest_round_trips_and_refuses_unshaped_epochs() {
        let dir = tempdir();
        write_latest(dir.path(), "bench", "job", "1714069323").unwrap();
        assert_eq!(
            resolve_latest(dir.path(), "bench", "job")
                .unwrap()
                .as_deref(),
            Some("1714069323")
        );
        // Plain-text pointer, no trailing newline.
        assert_eq!(
            fs::read(dir.path().join("bench/job/latest.txt")).unwrap(),
            b"1714069323"
        );
        for invalid in ["latest", "../escaped", "123", "1714069323\n"] {
            assert!(matches!(
                write_latest(dir.path(), "bench", "job", invalid),
                Err(LayoutError::InvalidEpoch { .. })
            ));
            assert!(matches!(
                write_sweep_latest(dir.path(), "bench", "sweep", invalid),
                Err(LayoutError::InvalidEpoch { .. })
            ));
        }
    }

    #[test]
    fn write_latest_never_rolls_back_to_an_older_wall_second() {
        let dir = tempdir();
        write_latest(dir.path(), "bench", "job", "1714069400").unwrap();
        // A delayed older completion is a no-op.
        write_latest(dir.path(), "bench", "job", "1714069300").unwrap();
        assert_eq!(
            resolve_latest(dir.path(), "bench", "job")
                .unwrap()
                .as_deref(),
            Some("1714069400")
        );
        // The comparison is on the leading whole-seconds component, not the
        // full suffixed key: an equal wall second is NOT newer, so the write
        // proceeds even though 1714069400000001 < 1714069400000002.
        write_latest(dir.path(), "bench", "job", "1714069400000002").unwrap();
        write_latest(dir.path(), "bench", "job", "1714069400000001").unwrap();
        assert_eq!(
            resolve_latest(dir.path(), "bench", "job")
                .unwrap()
                .as_deref(),
            Some("1714069400000001")
        );
        // A genuinely later fractional run wins over an earlier uid-suffixed
        // one with a larger suffix.
        write_latest(dir.path(), "bench", "job", "1714069401999999").unwrap();
        write_latest(dir.path(), "bench", "job", "1714069400000003").unwrap();
        assert_eq!(
            resolve_latest(dir.path(), "bench", "job")
                .unwrap()
                .as_deref(),
            Some("1714069401999999")
        );
    }

    #[test]
    fn a_corrupt_pointer_is_treated_as_not_newer() {
        let dir = tempdir();
        let target = job_dir(dir.path(), "bench", "job");
        fs::create_dir_all(&target).unwrap();
        fs::write(target.join(LATEST_POINTER), "garbage").unwrap();
        write_latest(dir.path(), "bench", "job", "1714069323").unwrap();
        assert_eq!(
            resolve_latest(dir.path(), "bench", "job")
                .unwrap()
                .as_deref(),
            Some("1714069323")
        );
    }

    #[test]
    fn reconcile_latest_moves_backward_and_removes_an_orphaned_pointer() {
        let dir = tempdir();
        make_run(dir.path(), "bench", "job", "1714069300", 100);
        make_run(dir.path(), "bench", "job", "1714069400", 200);
        write_latest(dir.path(), "bench", "job", "1714069400").unwrap();
        fs::remove_dir_all(run_dir(dir.path(), "bench", "job", "1714069400")).unwrap();
        // Reconciliation may move backward; write_latest may not.
        assert_eq!(
            reconcile_latest(dir.path(), "bench", "job")
                .unwrap()
                .as_deref(),
            Some("1714069300")
        );
        fs::remove_dir_all(run_dir(dir.path(), "bench", "job", "1714069300")).unwrap();
        assert_eq!(reconcile_latest(dir.path(), "bench", "job").unwrap(), None);
        assert!(
            !job_dir(dir.path(), "bench", "job")
                .join(LATEST_POINTER)
                .exists()
        );
    }

    #[test]
    fn reconcile_prefers_wall_seconds_then_the_full_key() {
        let dir = tempdir();
        make_run(dir.path(), "bench", "job", "1714069300", 300);
        make_run(dir.path(), "bench", "job", "1714069400000001", 200);
        make_run(dir.path(), "bench", "job", "1714069400000002", 100);
        // Wall seconds beat mtime; equal wall seconds take the higher key.
        assert_eq!(
            reconcile_latest(dir.path(), "bench", "job")
                .unwrap()
                .as_deref(),
            Some("1714069400000002")
        );
    }

    #[test]
    fn sweep_pointers_mirror_the_run_side() {
        let dir = tempdir();
        assert_eq!(
            resolve_sweep_latest(dir.path(), "bench", "satsweep").unwrap(),
            None
        );
        write_sweep_latest(dir.path(), "bench", "satsweep", "1714069323").unwrap();
        assert_eq!(
            resolve_sweep_latest(dir.path(), "bench", "satsweep")
                .unwrap()
                .as_deref(),
            Some("1714069323")
        );
        write_sweep_latest(dir.path(), "bench", "satsweep", "1714069300").unwrap();
        assert_eq!(
            resolve_sweep_latest(dir.path(), "bench", "satsweep")
                .unwrap()
                .as_deref(),
            Some("1714069323")
        );
        // A corrupt sweep pointer reads as "no latest known" (unlike the run
        // side, which returns the raw contents).
        let pointer = sweep_dir(dir.path(), "bench", "satsweep").join(LATEST_POINTER);
        fs::write(&pointer, "garbage").unwrap();
        assert_eq!(
            resolve_sweep_latest(dir.path(), "bench", "satsweep").unwrap(),
            None
        );
        // Reconcile sweeps: select the newest surviving epoch, remove when empty.
        fs::remove_file(&pointer).unwrap();
        make_sweep_epoch(dir.path(), "bench", "satsweep", "1714069300");
        make_sweep_epoch(dir.path(), "bench", "satsweep", "1714069400");
        assert_eq!(
            reconcile_sweep_latest(dir.path(), "bench", "satsweep")
                .unwrap()
                .as_deref(),
            Some("1714069400")
        );
    }

    fn make_sweep_epoch(base: &Path, namespace: &str, name: &str, epoch: &str) -> PathBuf {
        let dir = sweep_epoch_dir(base, namespace, name, epoch);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn resolve_run_dir_honors_the_latest_sentinel_and_missing_dirs() {
        let dir = tempdir();
        assert_eq!(
            resolve_run_dir(dir.path(), "bench", "job", None).unwrap(),
            None
        );
        let run = make_run(dir.path(), "bench", "job", "1714069323", 100);
        assert_eq!(
            resolve_run_dir(dir.path(), "bench", "job", None).unwrap(),
            None
        );
        write_latest(dir.path(), "bench", "job", "1714069323").unwrap();
        assert_eq!(
            resolve_run_dir(dir.path(), "bench", "job", None)
                .unwrap()
                .as_deref(),
            Some(run.as_path())
        );
        assert_eq!(
            resolve_run_dir(dir.path(), "bench", "job", Some("latest"))
                .unwrap()
                .as_deref(),
            Some(run.as_path())
        );
        assert_eq!(
            resolve_run_dir(dir.path(), "bench", "job", Some("1714069323"))
                .unwrap()
                .as_deref(),
            Some(run.as_path())
        );
        // Out-of-shape epochs and missing dirs yield None, never an error.
        assert_eq!(
            resolve_run_dir(dir.path(), "bench", "job", Some("../x")).unwrap(),
            None
        );
        assert_eq!(
            resolve_run_dir(dir.path(), "bench", "job", Some("1714069999")).unwrap(),
            None
        );
    }

    #[test]
    fn resolve_sweep_dir_keeps_its_deliberate_asymmetries() {
        let dir = tempdir();
        // Missing sweep root resolves to None even for a pinned epoch.
        assert_eq!(
            resolve_sweep_dir(dir.path(), "bench", "satsweep", Some("1714069323")).unwrap(),
            None
        );
        let epoch_dir = make_sweep_epoch(dir.path(), "bench", "satsweep", "1714069323");
        write_sweep_latest(dir.path(), "bench", "satsweep", "1714069323").unwrap();
        assert_eq!(
            resolve_sweep_dir(dir.path(), "bench", "satsweep", None)
                .unwrap()
                .as_deref(),
            Some(epoch_dir.as_path())
        );
        // The sweep side does NOT treat the literal "latest" as a sentinel.
        assert_eq!(
            resolve_sweep_dir(dir.path(), "bench", "satsweep", Some("latest")).unwrap(),
            None
        );
        assert_eq!(
            resolve_sweep_dir(dir.path(), "bench", "satsweep", Some("1714069999")).unwrap(),
            None
        );
    }

    #[test]
    fn list_runs_walks_newest_first_and_excludes_the_ready_marker() {
        let dir = tempdir();
        let older = make_run(dir.path(), "bench", "job", "1714069300", 100);
        let newer = make_run(dir.path(), "bench", "job", "1714069400", 200);
        fs::write(older.join("profile_export_aiperf.json"), b"0123456789").unwrap();
        fs::write(older.join(READY_MARKER_NAME), b"{}").unwrap();
        fs::write(newer.join("a.csv"), b"12").unwrap();
        fs::write(newer.join(READY_MARKER_NAME), b"{}").unwrap();
        // Non-epoch siblings are ignored.
        fs::create_dir(job_dir(dir.path(), "bench", "job").join("not-an-epoch")).unwrap();
        fs::write(
            job_dir(dir.path(), "bench", "job").join("1714069500"),
            b"file",
        )
        .unwrap();
        // Restating mtimes after writing contents makes the ordering input exact.
        set_mtime(&older, 100);
        set_mtime(&newer, 200);
        write_latest(dir.path(), "bench", "job", "1714069300").unwrap();

        let runs = list_runs(dir.path(), "bench", "job").unwrap();
        assert_eq!(runs.len(), 2);
        assert_eq!(runs[0].epoch, "1714069400");
        assert_eq!(runs[0].mtime_epoch, 200);
        assert_eq!(runs[0].file_count, 1);
        assert_eq!(runs[0].total_size_bytes, 2);
        assert!(!runs[0].is_latest);
        assert_eq!(runs[1].epoch, "1714069300");
        assert_eq!(runs[1].file_count, 1);
        assert_eq!(runs[1].total_size_bytes, 10);
        assert!(runs[1].is_latest);
        assert!(is_run_ready(&older));

        assert!(
            list_runs(dir.path(), "bench", "missing")
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn list_run_epochs_sorts_lexicographically() {
        let dir = tempdir();
        // 9-digit keys sort after 10-digit keys as STRINGS — the
        // Python owner applies sorted() to the name strings.
        make_run(dir.path(), "bench", "job", "999999999", 100);
        make_run(dir.path(), "bench", "job", "1714064523", 200);
        assert_eq!(
            list_run_epochs(dir.path(), "bench", "job").unwrap(),
            vec!["1714064523".to_owned(), "999999999".to_owned()]
        );
    }

    #[test]
    fn list_sweep_epochs_counts_all_children_and_sorts_ascending() {
        let dir = tempdir();
        let epoch = make_sweep_epoch(dir.path(), "bench", "satsweep", "1714069323");
        fs::write(epoch.join("aggregate.json"), b"{}").unwrap();
        fs::create_dir(epoch.join("sweep_aggregate")).unwrap();
        let older = make_sweep_epoch(dir.path(), "bench", "satsweep", "1714069300");
        fs::write(older.join("aggregate.json"), b"1234").unwrap();
        write_sweep_latest(dir.path(), "bench", "satsweep", "1714069323").unwrap();

        let epochs = list_sweep_epochs(dir.path(), "bench", "satsweep").unwrap();
        assert_eq!(epochs.len(), 2);
        assert_eq!(epochs[0].epoch, "1714069300");
        assert_eq!(epochs[0].file_count, 1);
        assert_eq!(epochs[0].total_size_bytes, 4);
        assert!(!epochs[0].is_latest);
        // The subdirectory counts toward file_count but contributes no size.
        assert_eq!(epochs[1].epoch, "1714069323");
        assert_eq!(epochs[1].file_count, 2);
        assert_eq!(epochs[1].total_size_bytes, 2);
        assert!(epochs[1].is_latest);
    }

    #[test]
    fn retention_count_policy_keeps_the_newest_and_clears_cancel_intent() {
        let dir = tempdir();
        make_run(dir.path(), "bench", "job", "1714069100", 100);
        make_run(dir.path(), "bench", "job", "1714069200", 200);
        make_run(dir.path(), "bench", "job", "1714069300", 300);
        make_run(dir.path(), "bench", "job", "1714069400", 400);
        fs::write(
            job_dir(dir.path(), "bench", "job").join(".aiperf_cancelled_1714069100.json"),
            b"{\"cancelled\":true}",
        )
        .unwrap();
        let policy = RetentionPolicy {
            keep: 2,
            protect_epoch: None,
            retain_days: 0,
            dry_run: false,
        };
        let deleted = enforce_retention_at(
            dir.path(),
            "bench",
            "job",
            &policy,
            SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000),
        )
        .unwrap();
        // Deleted newest-first among the reaped.
        assert_eq!(
            deleted,
            vec!["1714069200".to_owned(), "1714069100".to_owned()]
        );
        assert!(run_dir(dir.path(), "bench", "job", "1714069400").is_dir());
        assert!(run_dir(dir.path(), "bench", "job", "1714069300").is_dir());
        assert!(!run_dir(dir.path(), "bench", "job", "1714069200").exists());
        assert!(!run_dir(dir.path(), "bench", "job", "1714069100").exists());
        // The cancel intent for a reaped epoch is cleared with its run.
        assert!(
            !job_dir(dir.path(), "bench", "job")
                .join(".aiperf_cancelled_1714069100.json")
                .exists()
        );
    }

    #[test]
    fn retention_requires_both_policies_to_agree() {
        let dir = tempdir();
        let now = SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000);
        make_run(dir.path(), "bench", "job", "1714069100", 900_000); // old
        make_run(dir.path(), "bench", "job", "1714069200", 950_000); // recent
        // Age policy alone never reaps: the count policy keeps everything.
        let count_only_keeps = RetentionPolicy {
            keep: 10,
            protect_epoch: None,
            retain_days: 1,
            dry_run: false,
        };
        assert!(
            enforce_retention_at(dir.path(), "bench", "job", &count_only_keeps, now)
                .unwrap()
                .is_empty()
        );
        // Count policy alone never reaps recent runs outside the keep set:
        // with the age policy disabled nothing is old.
        // With both enabled, the old run outside the keep set goes.
        let both = RetentionPolicy {
            keep: 1,
            protect_epoch: None,
            retain_days: 1,
            dry_run: false,
        };
        assert_eq!(
            enforce_retention_at(dir.path(), "bench", "job", &both, now).unwrap(),
            vec!["1714069100".to_owned()]
        );
        assert!(run_dir(dir.path(), "bench", "job", "1714069200").is_dir());
    }

    #[test]
    fn retention_protects_the_active_epoch_and_reports_dry_runs() {
        let dir = tempdir();
        let now = SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000);
        make_run(dir.path(), "bench", "job", "1714069100", 100);
        make_run(dir.path(), "bench", "job", "1714069200", 200);
        let protect = RetentionPolicy {
            keep: 0,
            protect_epoch: Some("1714069100".to_owned()),
            retain_days: 0,
            dry_run: false,
        };
        let deleted = enforce_retention_at(dir.path(), "bench", "job", &protect, now).unwrap();
        assert_eq!(deleted, vec!["1714069200".to_owned()]);
        assert!(run_dir(dir.path(), "bench", "job", "1714069100").is_dir());

        let dry = RetentionPolicy {
            keep: 0,
            protect_epoch: None,
            retain_days: 0,
            dry_run: true,
        };
        let planned = enforce_retention_at(dir.path(), "bench", "job", &dry, now).unwrap();
        assert_eq!(planned, vec!["1714069100".to_owned()]);
        // A dry run touches nothing.
        assert!(run_dir(dir.path(), "bench", "job", "1714069100").is_dir());
    }

    #[test]
    fn retention_on_a_missing_job_dir_is_empty() {
        let dir = tempdir();
        let policy = RetentionPolicy {
            keep: 1,
            protect_epoch: None,
            retain_days: 0,
            dry_run: false,
        };
        assert!(
            enforce_retention(dir.path(), "bench", "missing", &policy)
                .unwrap()
                .is_empty()
        );
    }

    /// The deletion root is built from unchecked strings. A `..` namespace or
    /// a separator-bearing name would select a directory outside `base`, and
    /// `is_real_dir` rejects symlinks but not parent traversal, so an outside
    /// epoch directory would become a deletion candidate. Every such input is
    /// refused before the root is constructed or inspected.
    #[test]
    fn retention_refuses_traversal_components_before_touching_the_root() {
        let dir = tempdir();
        let outside = tempdir();
        // <outside>/job/1714069100 is a real epoch directory outside `base`.
        let external_epoch = outside.path().join("job").join("1714069100");
        fs::create_dir_all(&external_epoch).unwrap();
        fs::write(external_epoch.join("data.txt"), b"x").unwrap();
        // base/../job is exactly the `..` namespace's deletion root when
        // `outside` is the parent of `dir`; use a nested base so `..` lands on
        // a controlled directory.
        let nested = dir.path().join("results");
        fs::create_dir_all(&nested).unwrap();
        let parent_epoch = dir.path().join("job").join("1714069100");
        fs::create_dir_all(&parent_epoch).unwrap();
        fs::write(parent_epoch.join("data.txt"), b"x").unwrap();

        let policy = RetentionPolicy {
            keep: 0,
            protect_epoch: None,
            retain_days: 0,
            dry_run: false,
        };
        let now = SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000);
        for (namespace, name) in [
            ("..", "job"),
            ("../..", "job"),
            ("a/b", "job"),
            ("/tmp/outside", "job"),
            ("C:outside", "job"),
            ("bench", ".."),
            ("bench", "../job"),
            ("bench", "a/b"),
            ("bench", "/tmp/job"),
            ("bench", "C:job"),
            ("bench", ""),
            (".. ", "job"),
        ] {
            let result = enforce_retention_at(&nested, namespace, name, &policy, now);
            assert!(
                matches!(result, Err(LayoutError::UnsafePathComponent(_))),
                "{namespace:?}/{name:?} must be refused, got {result:?}"
            );
        }
        // Nothing outside the results root was deleted.
        assert!(parent_epoch.join("data.txt").exists());
        assert!(external_epoch.join("data.txt").exists());
    }

    /// An empty namespace is the explicit flat layout contract: job dirs sit
    /// directly under `base`, and retention still prunes them.
    #[test]
    fn retention_allows_the_empty_namespace_legacy_layout() {
        let dir = tempdir();
        let epoch = dir.path().join("job").join("1714069100");
        fs::create_dir_all(&epoch).unwrap();
        fs::write(epoch.join("data.txt"), b"x").unwrap();
        let policy = RetentionPolicy {
            keep: 0,
            protect_epoch: None,
            retain_days: 0,
            dry_run: false,
        };
        let deleted = enforce_retention_at(
            dir.path(),
            "",
            "job",
            &policy,
            SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000),
        )
        .unwrap();
        assert_eq!(deleted, vec!["1714069100".to_owned()]);
        assert!(!epoch.exists());
    }

    /// Both retention deletion walks refuse symlinked directories: a walk
    /// must never leave the results root through a symlink, and the per-job
    /// walk must agree with the sweep reaper's no-follow policy.
    #[cfg(unix)]
    #[test]
    fn retention_skips_a_symlinked_epoch_dir() {
        use std::os::unix::fs::symlink;
        let dir = tempdir();
        let outside = tempdir();
        let external_epoch = outside.path().join("1714069100");
        fs::create_dir_all(&external_epoch).unwrap();
        fs::write(external_epoch.join("data.txt"), b"x").unwrap();
        make_run(dir.path(), "bench", "job", "1714069200", 200);
        // The epoch leaf itself is a symlink out of the results root.
        symlink(
            outside.path(),
            run_dir(dir.path(), "bench", "job", "1714069100"),
        )
        .unwrap();
        let now = SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000);
        // The dry-run plan never lists a symlinked epoch ...
        let dry = RetentionPolicy {
            keep: 0,
            protect_epoch: None,
            retain_days: 0,
            dry_run: true,
        };
        let planned = enforce_retention_at(dir.path(), "bench", "job", &dry, now).unwrap();
        assert_eq!(planned, vec!["1714069200".to_owned()]);
        // ... and a live run leaves the link and its target untouched.
        let policy = RetentionPolicy {
            keep: 0,
            protect_epoch: None,
            retain_days: 0,
            dry_run: false,
        };
        let deleted = enforce_retention_at(dir.path(), "bench", "job", &policy, now).unwrap();
        assert_eq!(deleted, vec!["1714069200".to_owned()]);
        assert!(!run_dir(dir.path(), "bench", "job", "1714069200").exists());
        let link = run_dir(dir.path(), "bench", "job", "1714069100");
        assert!(link.symlink_metadata().unwrap().file_type().is_symlink());
        assert!(external_epoch.join("data.txt").exists());
    }

    /// A symlinked namespace directory must stop the walk before any
    /// deletion: paths under it resolve outside the results root.
    #[cfg(unix)]
    #[test]
    fn retention_refuses_a_namespace_reached_through_a_symlink() {
        use std::os::unix::fs::symlink;
        let dir = tempdir();
        let outside = tempdir();
        // <outside>/job/1714069100 lives entirely outside the results root.
        let external_epoch = outside.path().join("job").join("1714069100");
        fs::create_dir_all(&external_epoch).unwrap();
        fs::write(external_epoch.join("data.txt"), b"x").unwrap();
        // <base>/bench -> <outside>
        symlink(outside.path(), dir.path().join("bench")).unwrap();
        let policy = RetentionPolicy {
            keep: 0,
            protect_epoch: None,
            retain_days: 0,
            dry_run: false,
        };
        let deleted = enforce_retention_at(
            dir.path(),
            "bench",
            "job",
            &policy,
            SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000),
        )
        .unwrap();
        assert!(deleted.is_empty());
        assert!(external_epoch.join("data.txt").exists());
    }

    /// A symlinked job directory under a real namespace directory must stop
    /// the walk the same way.
    #[cfg(unix)]
    #[test]
    fn retention_refuses_a_symlinked_job_dir() {
        use std::os::unix::fs::symlink;
        let dir = tempdir();
        let outside = tempdir();
        let external_epoch = outside.path().join("job").join("1714069100");
        fs::create_dir_all(&external_epoch).unwrap();
        fs::write(external_epoch.join("data.txt"), b"x").unwrap();
        fs::create_dir_all(dir.path().join("bench")).unwrap();
        // <base>/bench/job -> <outside>/job
        symlink(
            outside.path().join("job"),
            dir.path().join("bench").join("job"),
        )
        .unwrap();
        let policy = RetentionPolicy {
            keep: 0,
            protect_epoch: None,
            retain_days: 0,
            dry_run: false,
        };
        let deleted = enforce_retention_at(
            dir.path(),
            "bench",
            "job",
            &policy,
            SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000),
        )
        .unwrap();
        assert!(deleted.is_empty());
        assert!(external_epoch.join("data.txt").exists());
    }
}
