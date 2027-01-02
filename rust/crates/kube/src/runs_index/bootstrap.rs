// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The reconcile-from-disk pass: converge the index on the PVC's truth.
//!
//! Mirrors `runs_index.bootstrap` and its helpers. The walk is bidirectional —
//! a reverse prune drops rows whose durable directory vanished (a retention
//! `rmtree` whose scheduled index drop was lost to an operator crash), and a
//! forward walk ingests every ready run and sweep epoch. Per-entry failures
//! are isolated so one corrupt directory cannot abort the whole pass.

use std::path::Path;

use aiperf_core::cpython_compat::repr::value_is_truthy;
use serde_json::{Map, Value};
use tracing::warn;

use crate::runs_index::error::IndexError;
use crate::runs_index::layout::{
    directory_entries, find_summary_path, is_run_ready, resolve_latest, try_list_run_epochs,
};
use crate::runs_index::schema::{
    PHASE_SOURCE_LEGACY, PHASE_SOURCE_OPERATOR, PHASE_SOURCE_READY_MARKER, PHASE_SOURCE_UNATTESTED,
    READY_MARKER, UNATTESTED_RUN_PHASE,
};
use crate::runs_index::sweep::{
    ChildRef, SweepRow, aggregate_sweep_rows, collect_sweep_rows_from_disk, group_sweep_rows,
    manifest_children_by_variation, results_base_from_sweep_epoch_dir, sweep_mode, sweep_rankings,
};
use crate::runs_index::{
    IndexedPhase, RunCompletion, RunsIndex, decode_artifact, execute_run_completed,
    execute_run_created, indexed_phase_on, parse_artifact_json, read_stored_artifact,
    zstd_compress_bytes,
};

/// The phases that record a run's terminal outcome.
const TERMINAL_RUN_PHASES: [&str; 4] = ["Succeeded", "Failed", "Cancelled", "PartiallyFailed"];

/// Where a resolved run phase came from; persisted as `runs.phase_source`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PhaseSource {
    /// A terminal phase an operator lifecycle handler recorded.
    Operator,
    /// A `Failed`/`Cancelled` phase recorded before provenance was, kept
    /// because earlier writers never derived those two without evidence.
    Legacy,
    /// The ready marker's own attestation (`was_cancelled` or
    /// `terminal_phase`).
    Marker,
    /// No authoritative terminal outcome: the row is labelled
    /// [`UNATTESTED_RUN_PHASE`] instead of being assumed successful.
    Unattested,
}

impl PhaseSource {
    /// The persisted `phase_source` value, also the diagnostic label.
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Operator => PHASE_SOURCE_OPERATOR,
            Self::Legacy => PHASE_SOURCE_LEGACY,
            Self::Marker => PHASE_SOURCE_READY_MARKER,
            Self::Unattested => PHASE_SOURCE_UNATTESTED,
        }
    }
}

/// One run's resolved terminal phase, its error, and where it came from.
#[derive(Debug, PartialEq)]
pub(crate) struct ResolvedPhase {
    pub(crate) phase: String,
    pub(crate) error: Option<String>,
    pub(crate) source: PhaseSource,
}

/// The terminal phase a ready marker attests, with its error.
///
/// Only the JSON boolean `was_cancelled: true` or a string `terminal_phase` in
/// [`TERMINAL_RUN_PHASES`] attests anything; no other field is read.
pub(crate) fn marker_attestation(marker: &Value) -> Option<(String, Option<String>)> {
    let marker = marker.as_object()?;
    if marker
        .get("was_cancelled")
        .is_some_and(|value| value.as_bool() == Some(true))
    {
        return Some(("Cancelled".to_owned(), None));
    }
    let phase = marker
        .get("terminal_phase")
        .and_then(Value::as_str)
        .filter(|phase| TERMINAL_RUN_PHASES.contains(phase))?;
    let error = (phase != "Succeeded")
        .then(|| marker.get("terminal_error").and_then(Value::as_str))
        .flatten()
        .map(str::to_owned);
    Some((phase.to_owned(), error))
}

/// Resolve a run's terminal phase from its indexed row and its ready marker.
///
/// In order:
///
/// 1. A marker cancellation wins over everything. Cancellation is monotonic
///    (`honor_cancel_intent`, the `Cancelled` SQL guards), and the operator
///    rewrites the marker after publication when a late cancel lands:
///    `fenced_mark_ready_marker_cancelled` (`operator_handlers/lifecycle.rs`)
///    sets `was_cancelled: true` and `terminal_phase: "Cancelled"` on the
///    published marker, in the same handler whose own index write for the
///    cancel is best-effort (`upsert_run_phase`, warning only on failure).
/// 2. A terminal phase an operator handler recorded is kept. Its first nonempty
///    cause wins; an absent cause may be filled only by a marker attesting the
///    same phase. This is independent of callback scheduling and file arrival.
/// 3. A `Failed`/`Cancelled` row recorded without provenance is kept as [`PhaseSource::Legacy`].
/// 4. The marker's own `terminal_phase` attestation. This also re-resolves a
///    row an earlier reconcile took from the marker, so a corrected marker is
///    never shadowed, and it is the only thing that can confirm a
///    pre-provenance `Succeeded` — earlier reconciles defaulted unattested
///    runs to it.
/// 5. Otherwise [`UNATTESTED_RUN_PHASE`]. An exported summary on disk proves
///    artifacts exist, never that the run succeeded.
pub(crate) fn resolve_run_phase(existing: Option<IndexedPhase>, marker: &Value) -> ResolvedPhase {
    let attested = marker_attestation(marker);
    if let Some((phase, error)) = attested.as_ref()
        && phase == "Cancelled"
    {
        return ResolvedPhase {
            phase: phase.clone(),
            error: error.clone(),
            source: PhaseSource::Marker,
        };
    }
    if let Some(row) = existing
        && TERMINAL_RUN_PHASES.contains(&row.phase.as_str())
    {
        match row.source.as_deref() {
            Some(PHASE_SOURCE_OPERATOR) => {
                // A phase mirror can precede artifact availability or overtake
                // a retrying recovery. Keep its verdict/provenance, but a
                // cause-less stub must not hide matching durable evidence.
                let error = row.error.filter(|error| !error.is_empty()).or_else(|| {
                    attested
                        .as_ref()
                        .filter(|(phase, _)| phase == &row.phase)
                        .and_then(|(_, error)| error.as_ref())
                        .filter(|error| !error.is_empty())
                        .cloned()
                });
                return ResolvedPhase {
                    phase: row.phase,
                    error,
                    source: PhaseSource::Operator,
                };
            }
            None | Some(PHASE_SOURCE_LEGACY) if row.phase != "Succeeded" => {
                return ResolvedPhase {
                    phase: row.phase,
                    error: row.error,
                    source: PhaseSource::Legacy,
                };
            }
            _ => {}
        }
    }
    match attested {
        Some((phase, error)) => ResolvedPhase {
            phase,
            error,
            source: PhaseSource::Marker,
        },
        None => ResolvedPhase {
            phase: UNATTESTED_RUN_PHASE.to_owned(),
            error: None,
            source: PhaseSource::Unattested,
        },
    }
}

/// Read a run's ready marker, or `Null` when it is absent or not an object.
fn read_ready_marker(base: &Path, namespace: &str, job_id: &str, epoch: &str) -> Value {
    aiperf_results::results_layout::read_run_ready_marker(
        base,
        namespace,
        job_id,
        epoch,
        crate::runs_index::MAX_ARTIFACT_BYTES,
    )
    .ok()
    .and_then(|bytes| serde_json::from_slice(&bytes).ok())
    .unwrap_or(Value::Null)
}

/// Everything read from one run directory before it is written to the index.
struct CollectedRunFiles {
    metrics: Value,
    summary_blob: Vec<u8>,
    files: Vec<String>,
    total_size: i64,
    mtime_epoch: i64,
    marker: Value,
    spec: Value,
}

/// Collect all filesystem data for one run dir, or `None` when unready or
/// unreadable.
fn collect_run_files(
    base: &Path,
    namespace: &str,
    job_id: &str,
    epoch: &str,
) -> Option<CollectedRunFiles> {
    let run_path = base.join(namespace).join(job_id).join(epoch);
    if !is_run_ready(&run_path) {
        return None;
    }
    let summary_path = find_summary_path(&run_path)?;
    let raw = read_stored_artifact(&summary_path)?;
    let (metrics, summary_blob) = if summary_path.extension().is_some_and(|ext| ext == "zst") {
        let decoded = decode_artifact(&summary_path, &raw)?;
        (parse_artifact_json(&summary_path, &decoded)?, raw)
    } else {
        let metrics = parse_artifact_json(&summary_path, &raw)?;
        (metrics, zstd_compress_bytes(&raw).ok()?)
    };

    let mut files = Vec::new();
    let mut total_size = 0i64;
    for entry in directory_entries(&run_path).ok()? {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name == READY_MARKER {
            continue;
        }
        if let Ok(metadata) = std::fs::metadata(entry.path())
            && metadata.is_file()
        {
            total_size += metadata.len() as i64;
            files.push(name);
        }
    }
    // A vanished/unstatable ready run is incomplete, never a fabricated epoch-0
    // row. The caller keeps index-only reads gated until a later pass succeeds.
    let modified = std::fs::metadata(&run_path).ok()?.modified().ok()?;
    let mtime_epoch = match modified.duration_since(std::time::UNIX_EPOCH) {
        Ok(duration) => duration.as_secs() as i64,
        Err(error) => -(error.duration().as_secs() as i64),
    };
    let marker_path = run_path.join(READY_MARKER);
    let marker = match aiperf_results::results_layout::read_run_ready_marker(
        base,
        namespace,
        job_id,
        epoch,
        crate::runs_index::MAX_ARTIFACT_BYTES,
    ) {
        Ok(bytes) => match serde_json::from_slice::<Value>(&bytes) {
            Ok(marker) => marker,
            Err(error) => {
                warn!(
                    path = %marker_path.display(),
                    %error,
                    "runs index: refusing ready marker: invalid JSON"
                );
                return None;
            }
        },
        Err(error) => {
            warn!(
                path = %marker_path.display(),
                %error,
                "runs index: refusing ready marker: read failed"
            );
            return None;
        }
    };
    if !marker.is_object() {
        warn!(
            path = %marker_path.display(),
            "runs index: refusing ready marker: ready marker must be a JSON object"
        );
        return None;
    }
    let spec = metrics
        .get("input_config")
        .filter(|value| value_is_truthy(value))
        .cloned()
        .unwrap_or_else(|| Value::Object(Map::new()));

    Some(CollectedRunFiles {
        metrics,
        summary_blob,
        files,
        total_size,
        mtime_epoch,
        marker,
        spec,
    })
}

/// Read one run's summary and upsert its row. Returns `false` when the
/// readiness marker or summary is absent or unreadable.
pub(crate) fn index_run_from_disk(
    index: &RunsIndex,
    base: &Path,
    namespace: &str,
    job_id: &str,
    epoch: &str,
    is_latest: bool,
) -> Result<bool, IndexError> {
    index_run_from_disk_impl(
        index,
        base,
        namespace,
        job_id,
        epoch,
        is_latest,
        #[cfg(test)]
        ReconcileTestOptions {
            mode: ReconcileTransactionMode::Immediate,
            after_phase_read: None,
        },
    )
}

#[cfg(test)]
#[derive(Clone, Copy)]
pub(crate) enum ReconcileTransactionMode {
    Immediate,
    SplitReadAndWrite,
}

#[cfg(test)]
pub(crate) struct ReconcileTestOptions {
    pub(crate) mode: ReconcileTransactionMode,
    pub(crate) after_phase_read: Option<Box<dyn FnOnce() + Send>>,
}

#[cfg(test)]
pub(crate) fn index_run_from_disk_with_test_options(
    index: &RunsIndex,
    base: &Path,
    namespace: &str,
    job_id: &str,
    epoch: &str,
    is_latest: bool,
    options: ReconcileTestOptions,
) -> Result<bool, IndexError> {
    index_run_from_disk_impl(index, base, namespace, job_id, epoch, is_latest, options)
}

fn index_run_from_disk_impl(
    index: &RunsIndex,
    base: &Path,
    namespace: &str,
    job_id: &str,
    epoch: &str,
    is_latest: bool,
    #[cfg(test)] test_options: ReconcileTestOptions,
) -> Result<bool, IndexError> {
    let Some(collected) = collect_run_files(base, namespace, job_id, epoch) else {
        return Ok(false);
    };

    // An exported summary on disk proves artifacts exist, NOT that the run
    // succeeded; `resolve_run_phase` decides from the indexed row and the
    // ready marker. The read and the write share one immediate transaction, so
    // an operator handler cannot record a terminal phase between them that
    // this write would then overwrite with a stale or unattested one.
    let mut spec = Map::new();
    spec.insert("benchmark".to_owned(), collected.spec);
    let spec = Value::Object(spec);
    let apply = |conn: &rusqlite::Connection, existing: Option<IndexedPhase>, marker: &Value| {
        let resolved = resolve_run_phase(existing, marker);
        execute_run_created(conn, namespace, job_id, epoch, &spec)?;
        execute_run_completed(
            conn,
            namespace,
            job_id,
            epoch,
            &RunCompletion {
                summary_blob: &collected.summary_blob,
                metrics: &collected.metrics,
                files: &collected.files,
                mtime_epoch: collected.mtime_epoch,
                start_time: collected.metrics.get("start_time").and_then(Value::as_str),
                end_time: collected.metrics.get("end_time").and_then(Value::as_str),
                total_size_bytes: collected.total_size,
                phase: &resolved.phase,
                error: resolved.error.as_deref(),
                phase_source: resolved.source.label(),
            },
        )?;
        Ok(resolved)
    };
    #[cfg(not(test))]
    let mut resolved = index.write_transaction(|conn| {
        let existing = indexed_phase_on(conn, namespace, job_id, epoch)?;
        apply(conn, existing, &collected.marker)
    })?;
    #[cfg(test)]
    let mut resolved = {
        let mut after_phase_read = test_options.after_phase_read;
        match test_options.mode {
            ReconcileTransactionMode::Immediate => index.write_transaction(|conn| {
                let existing = indexed_phase_on(conn, namespace, job_id, epoch)?;
                if let Some(hook) = after_phase_read.take() {
                    hook();
                }
                apply(conn, existing, &collected.marker)
            })?,
            ReconcileTransactionMode::SplitReadAndWrite => {
                let existing = index.indexed_phase(namespace, job_id, epoch)?;
                if let Some(hook) = after_phase_read.take() {
                    hook();
                }
                let conn = index.writer()?;
                apply(&conn, existing, &collected.marker)?
            }
        }
    };
    // The database transaction excludes an operator write, not a late durable
    // marker rewrite. Re-read after the guarded write so a cancellation that
    // landed after collection wins without waiting for the next bootstrap. A
    // non-cancellation never triggers a second write, so stale success cannot
    // replace an operator or already-recorded failure/cancellation.
    let post_write_marker = read_ready_marker(base, namespace, job_id, epoch);
    if resolved.phase != "Cancelled"
        && marker_attestation(&post_write_marker).is_some_and(|(phase, _)| phase == "Cancelled")
    {
        resolved = index.write_transaction(|conn| {
            let existing = indexed_phase_on(conn, namespace, job_id, epoch)?;
            apply(conn, existing, &post_write_marker)
        })?;
    }
    tracing::debug!(
        namespace,
        job_id,
        epoch,
        phase = %resolved.phase,
        source = resolved.source.label(),
        "runs index: resolved run phase from disk"
    );
    if is_latest {
        index.set_latest(namespace, job_id, epoch)?;
    }
    Ok(true)
}

/// Drop `runs` rows whose on-disk run dir no longer exists.
///
/// Restricted to rows that recorded on-disk artifacts, so a `Pending` stub and
/// a pre-result `Failed` row survive.
pub(crate) fn prune_stale_run_rows(index: &RunsIndex, base: &Path) -> Result<usize, IndexError> {
    let rows = index.run_rows_with_artifacts()?;
    if rows.is_empty() {
        return Ok(0);
    }
    let stale: Vec<(String, String, String)> = rows
        .into_iter()
        .filter(|(namespace, job, epoch)| !base.join(namespace).join(job).join(epoch).is_dir())
        .collect();
    for (namespace, job, epoch) in &stale {
        index.delete_run(namespace, job, epoch)?;
    }
    Ok(stale.len())
}

/// Drop sweep variation rows whose durable epoch dir no longer exists.
pub(crate) fn prune_stale_sweep_rows(index: &RunsIndex, base: &Path) -> Result<usize, IndexError> {
    let rows = index.sweep_epoch_keys()?;
    if rows.is_empty() {
        return Ok(0);
    }
    let stale: Vec<(String, String, String)> = rows
        .into_iter()
        .filter(|(namespace, sweep_name, epoch)| {
            !base
                .join(namespace)
                .join("sweeps")
                .join(sweep_name)
                .join(epoch)
                .is_dir()
        })
        .collect();
    for (namespace, sweep_name, epoch) in &stale {
        index.delete_sweep_epoch(namespace, sweep_name, epoch)?;
    }
    Ok(stale.len())
}

/// How bootstrap treats one directory entry, classified without following a
/// link.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BootstrapEntry {
    /// A real directory to descend into.
    Directory,
    /// A link (or an entry whose type cannot be read): never followed, logged,
    /// and skipped so one planted link cannot abort the whole rebuild.
    Skipped,
    /// A regular file or other non-directory, ignored as before.
    Other,
}

/// Classify `entry` for the bootstrap walk without traversing a link.
pub(crate) fn classify_entry(entry: &std::fs::DirEntry) -> BootstrapEntry {
    match entry.file_type() {
        Ok(kind) if kind.is_dir() => BootstrapEntry::Directory,
        Ok(kind) if !kind.is_symlink() => BootstrapEntry::Other,
        Ok(_) => {
            warn!(
                path = %entry.path().display(),
                "runs index bootstrap: skipping linked entry; links are never followed"
            );
            BootstrapEntry::Skipped
        }
        Err(error) => {
            warn!(
                path = %entry.path().display(),
                %error,
                "runs index bootstrap: skipping entry whose type cannot be read"
            );
            BootstrapEntry::Skipped
        }
    }
}

/// Ingest every run epoch under `<ns>/<job>/`, excluding `<ns>/sweeps/`.
///
/// Returns the number of runs indexed and whether every ready run was indexed.
pub(crate) fn bootstrap_namespace_runs(
    index: &RunsIndex,
    base: &Path,
    ns_dir: &Path,
) -> Result<(usize, bool), IndexError> {
    let namespace = ns_dir
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default()
        .to_owned();
    let mut runs_count = 0;
    let mut catalog_complete = true;
    for entry in directory_entries(ns_dir)? {
        match classify_entry(&entry) {
            BootstrapEntry::Directory => {}
            BootstrapEntry::Skipped => {
                // Its runs stay unindexed, so index-only reads are not complete.
                catalog_complete = false;
                continue;
            }
            BootstrapEntry::Other => continue,
        }
        let job = entry.file_name().to_string_lossy().into_owned();
        if job == "sweeps" {
            continue;
        }
        let latest_epoch = resolve_latest(base, &namespace, &job);
        // The pointer may now identify an unready/unindexed incarnation (or be
        // absent). Never leave a previous ready row marked current in that case.
        index.clear_latest(&namespace, &job)?;
        for epoch in try_list_run_epochs(base, &namespace, &job)? {
            // A refused marker is not an absent publication. In particular,
            // `is_run_ready` rejects symlinks, including dangling ones, but
            // their presence must still withhold catalog completeness.
            let marker_path = base
                .join(&namespace)
                .join(&job)
                .join(&epoch)
                .join(READY_MARKER);
            let ready = match std::fs::symlink_metadata(&marker_path) {
                Ok(_) => true,
                Err(error) => error.kind() != std::io::ErrorKind::NotFound,
            };
            let is_latest = latest_epoch.as_deref() == Some(epoch.as_str());
            match index_run_from_disk(index, base, &namespace, &job, &epoch, is_latest) {
                Ok(true) => {
                    runs_count += 1;
                    crate::runs_index::layout::finish_catalog_update(Some(
                        &crate::runs_index::layout::catalog_update_marker(
                            base, &namespace, &job, &epoch,
                        ),
                    ));
                }
                Ok(false) => {
                    if ready {
                        warn!(path = %marker_path.display(),
                            "runs index bootstrap: ready run refused; catalog incomplete");
                        catalog_complete = false;
                    }
                }
                Err(error) => {
                    warn!(
                        namespace = %namespace,
                        job = %job,
                        epoch = %epoch,
                        error = %error,
                        "runs index bootstrap: skipping run"
                    );
                    if ready {
                        catalog_complete = false;
                    }
                }
            }
        }
    }
    Ok((runs_count, catalog_complete))
}

/// Ingest every sweep-variation epoch under `<ns>/sweeps/`.
pub(crate) fn bootstrap_namespace_sweeps(
    index: &RunsIndex,
    ns_dir: &Path,
) -> Result<usize, IndexError> {
    let namespace = ns_dir
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default()
        .to_owned();
    let sweeps_root = ns_dir.join("sweeps");
    match std::fs::symlink_metadata(&sweeps_root) {
        Ok(metadata) if metadata.file_type().is_dir() => {}
        Ok(metadata) if metadata.file_type().is_symlink() => {
            warn!(
                path = %sweeps_root.display(),
                "runs index bootstrap: skipping linked sweeps directory; links are never followed"
            );
            return Ok(0);
        }
        _ => return Ok(0),
    }
    let mut sweep_count = 0;
    for sweep_entry in directory_entries(&sweeps_root)? {
        if classify_entry(&sweep_entry) != BootstrapEntry::Directory {
            continue;
        }
        let sweep_name = sweep_entry.file_name().to_string_lossy().into_owned();
        for epoch_entry in directory_entries(&sweep_entry.path())? {
            if classify_entry(&epoch_entry) != BootstrapEntry::Directory {
                continue;
            }
            let epoch = epoch_entry.file_name().to_string_lossy().into_owned();
            if !crate::runs_index::layout::is_epoch(&epoch) {
                continue;
            }
            match index_sweep_from_disk(index, &namespace, &sweep_name, &epoch, &epoch_entry.path())
            {
                Ok(indexed) => sweep_count += indexed,
                Err(error) => warn!(
                    namespace = %namespace,
                    sweep = %sweep_name,
                    epoch = %epoch,
                    error = %error,
                    "runs index bootstrap: skipping sweep epoch"
                ),
            }
        }
    }
    Ok(sweep_count)
}

/// Ingest `<ns>/sweeps/<name>/<epoch>/` — variations plus Pareto if present.
///
/// The results base is derived from `epoch_dir` rather than passed alongside
/// it, so the child-marker reads and the child-summary reads cannot disagree
/// about where the base is.
///
/// Returns the number of variation rows indexed.
pub(crate) fn index_sweep_from_disk(
    index: &RunsIndex,
    namespace: &str,
    sweep_name: &str,
    sweep_epoch: &str,
    epoch_dir: &Path,
) -> Result<usize, IndexError> {
    let Some(base) = results_base_from_sweep_epoch_dir(epoch_dir) else {
        warn!(
            path = %epoch_dir.display(),
            "runs index: sweep epoch dir is not <base>/<ns>/sweeps/<name>/<epoch>; skipping"
        );
        return Ok(0);
    };
    let Some((source_agg, rows)) = collect_sweep_rows_from_disk(epoch_dir) else {
        return Ok(0);
    };
    // Strategy aggregate rows name no child, so the epoch's manifest is the
    // only per-variation child linkage they have. Read it once per epoch.
    let manifest_children = manifest_children_by_variation(epoch_dir);
    let grouped = group_sweep_rows(rows);
    let indexed_rows = upsert_grouped_sweep_rows(
        index,
        &base,
        namespace,
        sweep_name,
        sweep_epoch,
        &source_agg,
        grouped,
        &manifest_children,
    );
    let rankings = sweep_rankings(&source_agg, &indexed_rows);
    if !rankings.is_empty() {
        index.mark_sweep_pareto(namespace, sweep_name, sweep_epoch, &rankings)?;
    }
    Ok(indexed_rows.len())
}

/// Upsert every grouped variation, isolating one bad row from the rest.
#[allow(clippy::too_many_arguments)]
fn upsert_grouped_sweep_rows(
    index: &RunsIndex,
    base: &Path,
    namespace: &str,
    sweep_name: &str,
    sweep_epoch: &str,
    source_agg: &Value,
    grouped_rows: std::collections::BTreeMap<i64, Vec<SweepRow>>,
    manifest_children: &std::collections::BTreeMap<i64, Vec<ChildRef>>,
) -> Vec<(i64, Value)> {
    let mode = sweep_mode(source_agg);
    let mut indexed_rows = Vec::with_capacity(grouped_rows.len());
    for (variation_idx, variation_rows) in grouped_rows {
        let children = manifest_children
            .get(&variation_idx)
            .map(Vec::as_slice)
            .unwrap_or_default();
        let upserted = upsert_one_sweep_variation(
            index,
            base,
            namespace,
            sweep_name,
            sweep_epoch,
            &mode,
            variation_idx,
            &variation_rows,
            children,
        );
        match upserted {
            Ok(variation_values) => indexed_rows.push((variation_idx, variation_values)),
            Err(error) => warn!(
                namespace = %namespace,
                sweep = %sweep_name,
                epoch = %sweep_epoch,
                idx = variation_idx,
                error = %error,
                "sweep variation: skipping index upsert"
            ),
        }
    }
    indexed_rows
}

/// Aggregate and upsert one variation, returning its stable values.
///
/// A variation's phase is its child run's real phase — per trial for a
/// multi-trial variation — resolved from the same inputs the run walk uses.
/// `manifest_children` is the fallback linkage for a row that names no child
/// (a strategy aggregate row): the phase is then the one its manifest children
/// share. A variation that links no child at all has no phase to record and
/// resolves to `Unknown` — the archive row proves a coordinate was aggregated,
/// never that it succeeded, and nothing is defaulted to success. A child
/// outcome this row already recorded as terminal is kept when the child now
/// resolves to nothing terminal: sweep epochs outlive child epochs, so
/// retention removing the child must not erase the outcome it had.
#[allow(clippy::too_many_arguments)]
fn upsert_one_sweep_variation(
    index: &RunsIndex,
    base: &Path,
    namespace: &str,
    sweep_name: &str,
    sweep_epoch: &str,
    mode: &str,
    variation_idx: i64,
    variation_rows: &[SweepRow],
    manifest_children: &[ChildRef],
) -> Result<Value, IndexError> {
    let recorded =
        index.recorded_variation_child_phases(namespace, sweep_name, sweep_epoch, variation_idx)?;
    let mut child_phase = |child: &ChildRef| -> Result<String, IndexError> {
        let current = child_run_phase(index, base, child)?;
        Ok(keep_recorded_terminal(current, recorded.get(child)))
    };
    let aggregated = aggregate_sweep_rows(
        variation_idx,
        variation_rows,
        &mut child_phase,
        manifest_children,
    )?;
    // Explicit archive lifecycle observations join with the child-derived
    // projection. Metric presence alone never contributes success evidence.
    let observed = sweep_group_phase(variation_rows);
    let phase = [aggregated.phase.as_deref(), observed.as_deref()]
        .into_iter()
        .flatten()
        .max_by_key(|phase| super::phase_rank(phase));
    index.upsert_sweep_variation(
        namespace,
        sweep_name,
        sweep_epoch,
        variation_idx,
        &aggregated.variation_values,
        mode,
        phase,
        &aggregated.metrics,
        aggregated
            .child_ref
            .as_ref()
            .map(|(ns, job, epoch)| (ns.as_str(), job.as_str(), epoch.as_str())),
        &aggregated.metrics_blob,
    )?;
    Ok(aggregated.variation_values)
}

/// `current`, unless it is not terminal and `recorded` is.
fn keep_recorded_terminal(current: String, recorded: Option<&String>) -> String {
    match recorded {
        Some(recorded)
            if !TERMINAL_RUN_PHASES.contains(&current.as_str())
                && TERMINAL_RUN_PHASES.contains(&recorded.as_str()) =>
        {
            recorded.clone()
        }
        _ => current,
    }
}

/// Resolve a sweep child's real phase from its index row and its own ready
/// marker on disk.
///
/// The disk read keeps the result independent of the namespace walk order, so
/// a child that lives in a namespace ingested later is still resolved. The
/// reference was fenced by
/// [`crate::runs_index::sweep::child_ref_from_row_blob`], so the join stays
/// under `base`. An index read error is returned, never mistaken for "no
/// operator row" — that would hand the decision to a possibly stale marker.
fn child_run_phase(
    index: &RunsIndex,
    base: &Path,
    (namespace, job_id, epoch): &ChildRef,
) -> Result<String, IndexError> {
    let existing = index.indexed_phase(namespace, job_id, epoch)?;
    let marker = read_ready_marker(base, namespace, job_id, epoch);
    let resolved = resolve_run_phase(existing, &marker);
    tracing::debug!(
        namespace,
        job_id,
        epoch,
        phase = %resolved.phase,
        source = resolved.source.label(),
        "runs index: resolved sweep child phase"
    );
    Ok(resolved.phase)
}

/// Join a child's recorded observations; a publication-only marker cannot
/// erase a stronger manifest/index lifecycle observation for the same child.
fn observed_sweep_phase(row: &SweepRow) -> &str {
    [
        row.row_blob.get("terminal_phase"),
        row.row_blob.pointer("/child/phase"),
        row.row_blob.get("phase"),
    ]
    .into_iter()
    .flatten()
    .filter_map(Value::as_str)
    .max_by_key(|phase| super::phase_rank(phase))
    .unwrap_or("Unknown")
}

/// A metric row is not terminal-success evidence. A group's explicit failure
/// or cancellation survives aggregation; success requires every trial's proof.
///
/// Mixed adverse verdicts join through the shared phase precedence, the same
/// order the warm `sweep_variations` upsert applies, so a cold rebuild and a
/// warm index agree on a group holding both a failed and a cancelled trial.
fn sweep_group_phase(rows: &[SweepRow]) -> Option<String> {
    let phases = rows.iter().map(observed_sweep_phase).collect::<Vec<_>>();
    let adverse = phases
        .iter()
        .copied()
        .filter(|phase| matches!(*phase, "PartiallyFailed" | "Failed" | "Cancelled"))
        .max_by_key(|phase| super::phase_rank(phase));
    if let Some(phase) = adverse {
        Some(phase.to_owned())
    } else if !phases.is_empty() && phases.iter().all(|phase| *phase == "Succeeded") {
        Some("Succeeded".to_owned())
    } else {
        None
    }
}

/// Inspect each refresh traversal component without following links. One
/// refused branch degrades catalog coverage, not refreshes of safe siblings.
fn refresh_directory(base: &Path, path: &Path) -> Result<bool, IndexError> {
    let metadata = match std::fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(source) => {
            return Err(IndexError::Io {
                path: path.to_path_buf(),
                source,
            });
        }
    };
    if metadata.file_type().is_symlink() {
        crate::runs_index::mark_catalog_incomplete(base);
        warn!(path = %path.display(), "runs index: skipping linked parent-refresh directory; catalog incomplete");
        return Ok(false);
    }
    Ok(metadata.is_dir())
}

/// A late child export can make a previously missing variation ingestible.
/// Match manifests too, not only existing DB links: a cold/partial index has no
/// link for exactly the parent that needs this retry.
pub(crate) fn refresh_sweeps_for_child(
    index: &RunsIndex,
    base: &Path,
    child_namespace: &str,
    child_job: &str,
    child_epoch: &str,
) -> Result<(), IndexError> {
    for namespace_entry in directory_entries(base)? {
        if !refresh_directory(base, &namespace_entry.path())? {
            continue;
        }
        let namespace = namespace_entry.file_name().to_string_lossy().into_owned();
        let sweeps = namespace_entry.path().join("sweeps");
        if !refresh_directory(base, &sweeps)? {
            continue;
        }
        for sweep_entry in directory_entries(&sweeps)? {
            if !refresh_directory(base, &sweep_entry.path())? {
                continue;
            }
            let name = sweep_entry.file_name().to_string_lossy().into_owned();
            for epoch_entry in directory_entries(&sweep_entry.path())? {
                if !refresh_directory(base, &epoch_entry.path())? {
                    continue;
                }
                let epoch = epoch_entry.file_name().to_string_lossy().into_owned();
                if !crate::runs_index::is_epoch(&epoch) {
                    continue;
                }
                let Some(manifest) = crate::runs_index::read_json_artifact(
                    &epoch_entry.path().join("children.json"),
                ) else {
                    continue;
                };
                let matches_child = manifest
                    .get("children")
                    .and_then(Value::as_array)
                    .is_some_and(|children| {
                        children.iter().any(|child| {
                            child
                                .get("namespace")
                                .and_then(Value::as_str)
                                .filter(|ns| !ns.is_empty())
                                .unwrap_or(&namespace)
                                == child_namespace
                                && child.get("name").and_then(Value::as_str) == Some(child_job)
                                && child.get("child_run_epoch").and_then(Value::as_str)
                                    == Some(child_epoch)
                        })
                    });
                if matches_child {
                    index_sweep_from_disk(index, &namespace, &name, &epoch, &epoch_entry.path())?;
                }
            }
        }
    }
    Ok(())
}

#[cfg(all(test, unix))]
#[expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "panic-lint ratchet: test module under cfg(all(test, unix)), which clippy does not treat as test code"
)]
mod refresh_path_tests {
    use super::*;
    use serde_json::json;
    use std::os::unix::fs::symlink;

    fn archive(path: &Path) {
        std::fs::create_dir_all(path).expect("archive directory");
        std::fs::write(
            path.join("aggregate.json"),
            serde_json::to_vec(&json!({
                "per_combination_metrics":[{"variation_idx":0,"phase":"Failed","metrics":{}}]
            }))
            .unwrap(),
        )
        .unwrap();
        std::fs::write(path.join("children.json"), serde_json::to_vec(&json!({
            "sweep_run_epoch":"1700000000",
            "children":[{"variation_index":0,"namespace":"ns","name":"child","child_run_epoch":"1700000001"}]
        })).unwrap()).unwrap();
    }

    #[test]
    fn late_child_refresh_refuses_every_linked_sweep_ancestor() {
        for level in ["root", "sweep", "epoch"] {
            let base = tempfile::tempdir().unwrap();
            let outside = tempfile::tempdir().unwrap();
            let external = outside.path().join("sweeps/parent/1700000000");
            archive(&external);
            let sweep_root = base.path().join("ns/sweeps");
            match level {
                "root" => {
                    std::fs::create_dir(base.path().join("ns")).unwrap();
                    symlink(outside.path().join("sweeps"), &sweep_root).unwrap();
                }
                "sweep" => {
                    std::fs::create_dir_all(&sweep_root).unwrap();
                    symlink(
                        outside.path().join("sweeps/parent"),
                        sweep_root.join("parent"),
                    )
                    .unwrap();
                }
                _ => {
                    std::fs::create_dir_all(sweep_root.join("parent")).unwrap();
                    symlink(&external, sweep_root.join("parent/1700000000")).unwrap();
                }
            }
            let index = RunsIndex::open(&base.path().join("index.sqlite")).unwrap();
            assert!(crate::runs_index::mark_catalog_complete(base.path()));
            refresh_sweeps_for_child(&index, base.path(), "ns", "child", "1700000001").unwrap();
            assert!(
                index
                    .list_sweep_variations("ns", "parent", "1700000000")
                    .unwrap()
                    .is_empty(),
                "{level}"
            );
            assert!(
                !crate::runs_index::catalog_is_complete(base.path()),
                "{level}"
            );
        }
    }

    #[test]
    fn unrelated_linked_namespace_does_not_block_safe_parent_refresh() {
        let base = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        archive(&base.path().join("ns/sweeps/parent/1700000000"));
        symlink(outside.path(), base.path().join("aaa-linked")).unwrap();
        let index = RunsIndex::open(&base.path().join("index.sqlite")).unwrap();
        assert!(crate::runs_index::mark_catalog_complete(base.path()));
        refresh_sweeps_for_child(&index, base.path(), "ns", "child", "1700000001").unwrap();
        let rows = index
            .list_sweep_variations("ns", "parent", "1700000000")
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].phase.as_deref(), Some("Failed"));
        assert!(!crate::runs_index::catalog_is_complete(base.path()));
    }
}
