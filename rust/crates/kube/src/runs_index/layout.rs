// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The on-disk results layout and bootstrap markers the index reconciles
//! against.
//!
//! These mirror the parts of the Python AIPerf operator's results-layout and
//! artifact-name modules that the index's bootstrap walk
//! consumes: the epoch grammar, the `latest.txt` pointer, the run-directory
//! enumeration, the readiness marker, the summary-file candidates, and the
//! catalog publication markers. They live here because the index owns the
//! reconcile-from-disk pass. The epoch grammar's owner is
//! `aiperf_results::results_layout` (`is_epoch_key`), which this module delegates to:
//! the results reader rejects anything else, so a name the index accepted
//! but the reader rejected could be indexed and never served.

use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::runs_index::schema::{CATALOG_COMPLETE_MARKER, CATALOG_PENDING_DIR, READY_MARKER};

/// The run pointer file inside a job directory.
pub const LATEST_POINTER: &str = "latest.txt";

/// The native runtime's authoritative summary filename.
pub const SUMMARY_JSON_NAME: &str = "profile_export_aiperf.json";

/// The admitted job spec a run records its authored export prefix in.
const JOB_SPEC_NAME: &str = "job_spec.json";

/// Return whether `name` is an epoch-shaped directory name.
pub fn is_epoch(name: &str) -> bool {
    aiperf_results::results_layout::is_epoch_key(name)
}

/// `<base>/<namespace>/<name>`.
pub fn job_dir(base: &Path, namespace: &str, name: &str) -> PathBuf {
    base.join(namespace).join(name)
}

/// `<base>/<namespace>/sweeps/<name>`.
pub fn sweep_dir(base: &Path, namespace: &str, name: &str) -> PathBuf {
    base.join(namespace).join("sweeps").join(name)
}

/// Return the epoch recorded in `<base>/<ns>/<name>/latest.txt`, or `None`.
///
/// A missing, empty, or whitespace-only pointer resolves to `None`; the
/// symbolic `"latest"` sentinel is never written here. The read is bounded like
/// every other results-volume artifact the index reads: the file is a short
/// epoch string, so an oversized one is not a pointer the index can use.
pub fn resolve_latest(base: &Path, namespace: &str, name: &str) -> Option<String> {
    if !aiperf_results::results_layout::is_single_safe_component(namespace)
        || !aiperf_results::results_layout::is_single_safe_component(name)
    {
        return None;
    }
    let job = job_dir(base, namespace, name);
    if ![base.join(namespace), job.clone()].iter().all(|path| {
        std::fs::symlink_metadata(path).is_ok_and(|metadata| metadata.file_type().is_dir())
    }) {
        return None;
    }
    let pointer = job.join(LATEST_POINTER);
    let bytes = crate::runs_index::read_stored_artifact(&pointer)?;
    let text = match String::from_utf8(bytes) {
        Ok(text) => text,
        Err(error) => {
            tracing::warn!(
                path = %pointer.display(),
                error = %error,
                "runs index: refusing non-UTF-8 latest pointer"
            );
            return None;
        }
    };
    let trimmed = text.trim();
    is_epoch(trimmed).then(|| trimmed.to_owned())
}

/// Whether a cached epoch agrees with the disk pointer and, when known, the
/// live object's current incarnation. A durable old run is not a current run.
pub fn epoch_is_current(
    base: &Path,
    namespace: &str,
    name: &str,
    indexed_epoch: &str,
    current_epoch: Option<&str>,
) -> bool {
    aiperf_results::results_layout::is_single_safe_component(namespace)
        && aiperf_results::results_layout::is_single_safe_component(name)
        && is_epoch(indexed_epoch)
        && current_epoch.is_none_or(|epoch| epoch == indexed_epoch)
        && resolve_latest(base, namespace, name).as_deref() == Some(indexed_epoch)
}

/// Phase and diagnostic evidence for one run. Disk publication alone has
/// phase `Unknown`; a cached observation may also retain a nonterminal phase.
#[derive(Clone, Debug, PartialEq)]
pub struct TerminalRunState {
    /// Observed phase, or `Unknown` when only artifact publication is known.
    pub phase: String,
    /// First available run diagnostic; cancellation always clears it.
    pub error: Option<String>,
}

/// Borrowed index evidence for a scoped merge, without metric/blob hydration.
/// Raw SQL route readers can construct this view directly; typed readers use
/// its conversion from `RunIndexRow` without another database query.
#[derive(Clone, Copy, Debug)]
pub struct IndexedRunState<'a> {
    /// Indexed namespace.
    pub namespace: &'a str,
    /// Indexed job name.
    pub job_id: &'a str,
    /// Exact indexed epoch key, never numerically coerced.
    pub epoch: &'a str,
    /// Indexed lifecycle observation.
    pub phase: &'a str,
    /// Indexed diagnostic, when present.
    pub error: Option<&'a str>,
}

impl<'a> From<&'a crate::runs_index::RunIndexRow> for IndexedRunState<'a> {
    fn from(row: &'a crate::runs_index::RunIndexRow) -> Self {
        Self {
            namespace: &row.namespace,
            job_id: &row.job_id,
            epoch: &row.epoch,
            phase: &row.phase,
            error: row.error.as_deref(),
        }
    }
}

/// Merge an indexed observation with filesystem/live evidence for exactly one
/// namespace, job and epoch. Unknown never weakens a known observation;
/// cancellation wins, otherwise failure/partial/success outrank active phases.
/// The first nonempty indexed cause wins over a later cause; an absent/empty
/// indexed cause falls back to the observation. Cancellation always clears it.
pub fn merge_run_state(
    namespace: &str,
    job_id: &str,
    epoch: &str,
    indexed: Option<IndexedRunState<'_>>,
    observed: &TerminalRunState,
) -> TerminalRunState {
    let indexed = indexed
        .filter(|row| row.namespace == namespace && row.job_id == job_id && row.epoch == epoch);
    let observed_rank = super::phase_rank(&observed.phase);
    let phase = match indexed {
        Some(row) if super::phase_rank(row.phase) > observed_rank => row.phase.to_owned(),
        _ => observed.phase.clone(),
    };
    let indexed_cause = indexed
        .and_then(|row| row.error)
        .filter(|error| !error.is_empty());
    let observed_cause = observed.error.as_deref().filter(|error| !error.is_empty());
    let error = if phase == "Cancelled" {
        None
    } else {
        redacted_cause(indexed_cause.or(observed_cause))
    };
    TerminalRunState { phase, error }
}

fn redacted_cause(error: Option<&str>) -> Option<String> {
    error.filter(|error| !error.is_empty()).map(|error| {
        aiperf_core::model::exchange::redact::redact_url(
            &aiperf_core::model::exchange::redact::redact_string(error),
        )
    })
}

/// Read bounded terminal evidence for disk fallbacks without consulting the DB.
/// Invalid/missing markers provide no state; a valid publication-only marker
/// provides `Unknown`, never fabricated success.
pub fn read_run_terminal_state(run_path: &Path) -> Option<TerminalRunState> {
    if !is_run_ready(run_path) {
        return None;
    }
    terminal_state_from_marker(&crate::runs_index::read_json_artifact(
        &run_path.join(READY_MARKER),
    )?)
}

pub(crate) fn terminal_state_from_marker(marker: &Value) -> Option<TerminalRunState> {
    let marker = marker.as_object()?;
    let phase = if marker.get("was_cancelled") == Some(&Value::Bool(true)) {
        "Cancelled"
    } else {
        marker
            .get("terminal_phase")
            .and_then(Value::as_str)
            .filter(|phase| super::phase_rank(phase) >= 2)
            .unwrap_or("Unknown")
    };
    Some(TerminalRunState {
        phase: phase.to_owned(),
        error: if matches!(phase, "Failed" | "PartiallyFailed") {
            redacted_cause(marker.get("terminal_error").and_then(Value::as_str))
        } else {
            None
        },
    })
}

/// Every epoch-shaped subdirectory of `<base>/<ns>/<name>/`, sorted ascending.
///
/// Read projections return an empty list on I/O failure; bootstrap uses the
/// fallible enumeration so a failed listing cannot certify completeness.
pub fn list_run_epochs(base: &Path, namespace: &str, name: &str) -> Vec<String> {
    try_list_run_epochs(base, namespace, name).unwrap_or_default()
}

/// Read a complete directory listing, retaining both open and iteration errors.
pub(crate) fn directory_entries(
    path: &Path,
) -> Result<Vec<std::fs::DirEntry>, crate::runs_index::IndexError> {
    let io_error = |source| crate::runs_index::IndexError::Io {
        path: path.to_path_buf(),
        source,
    };
    if !std::fs::symlink_metadata(path)
        .map_err(io_error)?
        .file_type()
        .is_dir()
    {
        return Err(io_error(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "results directory is not a real directory",
        )));
    }
    let mut entries = std::fs::read_dir(path)
        .map_err(io_error)?
        .map(|entry| entry.map_err(io_error))
        .collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(std::fs::DirEntry::file_name);
    Ok(entries)
}

/// Enumerate epochs without hiding an unavailable results root or incomplete
/// directory listing. An absent job under an available root is an empty result.
pub fn try_list_run_epochs(
    base: &Path,
    namespace: &str,
    name: &str,
) -> Result<Vec<String>, crate::runs_index::IndexError> {
    let metadata = std::fs::metadata(base).map_err(|source| crate::runs_index::IndexError::Io {
        path: base.to_path_buf(),
        source,
    })?;
    if !metadata.is_dir() {
        return Err(crate::runs_index::IndexError::Payload(
            "results root is not a directory".to_owned(),
        ));
    }
    let root = job_dir(base, namespace, name);
    if !root.is_dir() {
        return Ok(Vec::new());
    }
    let mut epochs: Vec<String> = directory_entries(&root)?
        .into_iter()
        .filter(|entry| entry.path().is_dir())
        .filter_map(|entry| entry.file_name().into_string().ok())
        .filter(|name| is_epoch(name))
        .collect();
    epochs.sort();
    Ok(epochs)
}

/// Return whether final run artifacts have been durably published.
pub fn is_run_ready(run_path: &Path) -> bool {
    std::fs::symlink_metadata(run_path).is_ok_and(|metadata| metadata.file_type().is_dir())
        && std::fs::symlink_metadata(run_path.join(READY_MARKER))
            .is_ok_and(|metadata| metadata.file_type().is_file())
}

/// Return the first materialized summary path for a run.
///
/// The compressed `.zst` form is preferred, matching the native runtime's
/// `compress_on_disk` default. A run whose artifacts were written under an
/// authored `artifacts.prefix` names its summary `<prefix>.json` rather than
/// the default [`SUMMARY_JSON_NAME`], so the run's recorded export prefix —
/// read from its admitted `job_spec.json` — is tried first, with the default
/// name kept as a fallback for runs that recorded no prefix.
pub fn find_summary_path(run_dir: &Path) -> Option<PathBuf> {
    summary_candidates(run_dir)
        .into_iter()
        .find(|candidate| candidate.is_file())
}

/// The summary-file candidates for a run, most specific name first.
///
/// The configured (`<prefix>.json`) name is tried before the default, and for
/// each name the compressed form before the raw one, mirroring the Python
/// AIPerf operator's `artifact_names.summary_candidates`.
fn summary_candidates(run_dir: &Path) -> Vec<PathBuf> {
    let mut names: Vec<String> = Vec::new();
    if let Some(configured) = configured_summary_name(run_dir) {
        names.push(configured);
    }
    if names.first().map(String::as_str) != Some(SUMMARY_JSON_NAME) {
        names.push(SUMMARY_JSON_NAME.to_owned());
    }
    names
        .into_iter()
        .flat_map(|name| [run_dir.join(format!("{name}.zst")), run_dir.join(name)])
        .collect()
}

/// The `<stem>.json` summary name a run recorded via `artifacts.prefix`.
///
/// The admitted `job_spec.json` retains the authored `benchmark.artifacts.prefix`
/// (the CRD applies it to every export, so the summary becomes `<prefix>.json`),
/// mirroring the native archive reader `key_export_names_from_run` in the
/// `aiperf` binary's kube roles module. The stem is normalized by the single owner
/// [`aiperf_core::model::report::export_prefix::normalize_export_prefix`] — the same function the
/// authoring boundary and the archive reader call — so a prefix the runtime
/// accepted cannot be rejected here and drop the run out of the index while the
/// archive serves it. Returns `None` when no prefix is recorded or it does not
/// normalize to a bare filename stem, so the caller falls back to the default.
fn configured_summary_name(run_dir: &Path) -> Option<String> {
    let spec = read_job_spec(run_dir)?;
    let spec = spec.get("spec").unwrap_or(&spec);
    let benchmark = spec.get("benchmark").unwrap_or(spec);
    let prefix = benchmark
        .pointer("/artifacts/prefix")
        .and_then(Value::as_str)?;
    aiperf_core::model::report::export_prefix::normalize_export_prefix(prefix)
        .ok()
        .map(|stem| format!("{stem}.json"))
}

/// Read a run's admitted `job_spec.json`(`.zst`) as JSON, or `None`.
///
/// The compressed form is preferred first, mirroring the native archive
/// reader's resolution order (`read_result_display_file_bounded`). No writer
/// emits a compressed admitted spec today — `persist_admitted_spec_and_index`
/// always writes the raw form — so the `.zst` branch is defensive parity with
/// the archive reader, not a live path.
fn read_job_spec(run_dir: &Path) -> Option<Value> {
    let compressed = run_dir.join(format!("{JOB_SPEC_NAME}.zst"));
    let path = if compressed.is_file() {
        compressed
    } else {
        run_dir.join(JOB_SPEC_NAME)
    };
    crate::runs_index::read_json_artifact(&path)
}

/// The publication marker gating index-only reads while a run becomes visible.
///
/// The name is the SHA-256 hex digest of `namespace\0job_id\0epoch`.
pub fn catalog_update_marker(base: &Path, namespace: &str, job_id: &str, epoch: &str) -> PathBuf {
    let mut hasher = Sha256::new();
    hasher.update(namespace.as_bytes());
    hasher.update([0u8]);
    hasher.update(job_id.as_bytes());
    hasher.update([0u8]);
    hasher.update(epoch.as_bytes());
    let digest = hasher.finalize();
    let hex: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
    base.join(CATALOG_PENDING_DIR).join(hex)
}

/// Touch the publication marker, returning `None` when it cannot be created.
///
/// A failure also clears the completeness marker: without a publication gate,
/// an index-only read could observe a partially published run.
pub fn begin_catalog_update(
    base: &Path,
    namespace: &str,
    job_id: &str,
    epoch: &str,
) -> Option<PathBuf> {
    let marker = catalog_update_marker(base, namespace, job_id, epoch);
    if let Some(parent) = marker.parent()
        && std::fs::create_dir_all(parent).is_err()
    {
        mark_catalog_incomplete(base);
        return None;
    }
    if std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&marker)
        .is_err()
    {
        mark_catalog_incomplete(base);
        return None;
    }
    Some(marker)
}

/// Clear one publication gate after its matching index write succeeds.
pub fn finish_catalog_update(marker: Option<&Path>) {
    let Some(marker) = marker else {
        return;
    };
    // Rotate proof before releasing the gate. Otherwise a pre-query snapshot
    // could survive an entire begin/write/finish cycle between its checks.
    if let Some(base) = marker.parent().and_then(Path::parent)
        && base.join(CATALOG_COMPLETE_MARKER).is_file()
        && !mark_catalog_complete(base)
    {
        mark_catalog_incomplete(base);
        return;
    }
    if let Err(error) = std::fs::remove_file(marker)
        && error.kind() != std::io::ErrorKind::NotFound
    {
        tracing::warn!(path = %marker.display(), %error, "runs index: cannot release publication gate");
    }
}

/// Disable index-only reads before a full catalog rebuild. Returns whether
/// the old proof was removed or already absent; a failed invalidation forbids
/// destructive rebuild work.
pub fn mark_catalog_incomplete(base: &Path) -> bool {
    match std::fs::remove_file(base.join(CATALOG_COMPLETE_MARKER)) {
        Ok(()) => true,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => true,
        Err(error) => {
            tracing::warn!(path = %base.display(), %error, "runs index: cannot invalidate catalog proof");
            false
        }
    }
}

/// Record successful bootstrap proof; pending publications still gate reads.
///
/// Returns `false` when the marker cannot be created.
pub fn mark_catalog_complete(base: &Path) -> bool {
    let generation = format!("{:032x}", rand::random::<u128>());
    let temporary = base.join(format!(".aiperf-catalog-{generation}.tmp"));
    let result = (|| -> std::io::Result<()> {
        std::fs::create_dir_all(base)?;
        let mut file = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&temporary)?;
        file.write_all(generation.as_bytes())?;
        drop(file);
        std::fs::rename(&temporary, base.join(CATALOG_COMPLETE_MARKER))
    })();
    if let Err(error) = result {
        let _ = std::fs::remove_file(&temporary);
        tracing::warn!(path = %base.display(), %error, "runs index: cannot publish catalog proof");
        return false;
    }
    true
}

/// A generation-bound completeness proof captured before an index query.
/// Recheck it after the query, before treating its answer as authoritative.
#[derive(Clone, Debug)]
pub struct CatalogSnapshot(Vec<u8>);

impl CatalogSnapshot {
    /// Whether no rebuild or publication completed during the query and the
    /// catalog still has no pending publication gates.
    pub fn is_current(&self, base: &Path) -> bool {
        catalog_snapshot(base).is_some_and(|current| current.0 == self.0)
    }
}

/// Capture a completeness generation, or `None` for an unavailable/incomplete
/// catalog. Old empty markers cannot establish a generation-bound proof.
pub fn catalog_snapshot(base: &Path) -> Option<CatalogSnapshot> {
    if !catalog_is_complete(base) {
        return None;
    }
    let bytes = crate::runs_index::read_stored_artifact(&base.join(CATALOG_COMPLETE_MARKER))?;
    (bytes.len() == 32 && bytes.iter().all(u8::is_ascii_hexdigit)).then_some(CatalogSnapshot(bytes))
}

/// Return whether the index has proven coverage of the visible disk runs.
///
/// Requires the completeness marker to be a regular file and the pending
/// directory to be absent or empty.
pub fn catalog_is_complete(base: &Path) -> bool {
    if !std::fs::symlink_metadata(base.join(CATALOG_COMPLETE_MARKER))
        .is_ok_and(|metadata| metadata.file_type().is_file())
    {
        return false;
    }
    let pending = base.join(CATALOG_PENDING_DIR);
    match std::fs::symlink_metadata(&pending) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return true,
        Ok(metadata) if metadata.file_type().is_dir() => {}
        _ => return false,
    }
    match std::fs::read_dir(&pending) {
        Ok(mut entries) => entries.next().is_none(),
        Err(_) => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Write a `job_spec.json` recording an authored `artifacts.prefix`.
    fn write_job_spec(run_dir: &Path, prefix: &str) {
        std::fs::write(
            run_dir.join(JOB_SPEC_NAME),
            serde_json::to_vec(&serde_json::json!({
                "benchmark": {"artifacts": {"prefix": prefix}},
            }))
            .expect("job spec bytes"),
        )
        .expect("job spec");
    }

    /// An admitted spec past the artifact bound is not read at all.
    ///
    /// The fixture is *valid* JSON, so only the bound can refuse it: a parse
    /// failure would make this assertion pass against the unbounded read too.
    #[test]
    fn read_job_spec_refuses_a_spec_past_the_artifact_bound() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::read_job_spec_refuses_a_spec_past_the_artifact_bound"
            ),
            &[],
        ) {
            return;
        }
        let dir = tempfile::tempdir().expect("temp dir");
        let mut spec = Vec::with_capacity(crate::runs_index::MAX_ARTIFACT_BYTES as usize + 32);
        spec.extend_from_slice(b"{\"benchmark\":{\"pad\":\"");
        spec.resize(
            spec.len() + crate::runs_index::MAX_ARTIFACT_BYTES as usize,
            b'x',
        );
        spec.extend_from_slice(b"\"}}");
        std::fs::write(dir.path().join(JOB_SPEC_NAME), &spec).expect("job spec");
        let (value, logs) =
            aiperf_test_support::tracing_capture::capture_logs(|| read_job_spec(dir.path()));
        assert!(
            value.is_none(),
            "a spec past the artifact bound must not be read"
        );
        assert!(
            logs.contains(&dir.path().join(JOB_SPEC_NAME).display().to_string()),
            "{logs}"
        );
        assert!(
            logs.contains("results-volume artifact exceeds 67108864 bytes"),
            "{logs}"
        );
    }

    /// A `latest.txt` past the artifact bound resolves to no epoch.
    ///
    /// The pointer is grown with `set_len`, so the fixture is cheap on disk and
    /// the bound is what refuses it.
    #[test]
    fn resolve_latest_refuses_an_oversized_pointer() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::resolve_latest_refuses_an_oversized_pointer"
            ),
            &[],
        ) {
            return;
        }
        let dir = tempfile::tempdir().expect("temp dir");
        let job = dir.path().join("ns").join("job");
        std::fs::create_dir_all(&job).expect("job dir");
        let pointer = job.join(LATEST_POINTER);
        std::fs::write(&pointer, b"1700000000\n").expect("pointer");
        assert_eq!(
            resolve_latest(dir.path(), "ns", "job").as_deref(),
            Some("1700000000")
        );
        std::fs::OpenOptions::new()
            .write(true)
            .open(&pointer)
            .expect("open pointer")
            .set_len(crate::runs_index::MAX_ARTIFACT_BYTES + 1)
            .expect("grow pointer");
        let (value, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            resolve_latest(dir.path(), "ns", "job")
        });
        assert_eq!(
            value, None,
            "an oversized pointer must not resolve an epoch"
        );
        assert!(logs.contains(&pointer.display().to_string()), "{logs}");
        assert!(
            logs.contains("results-volume artifact exceeds 67108864 bytes"),
            "{logs}"
        );
    }

    #[test]
    fn compressed_spec_refusals_report_decode_cause_and_preserve_fallback() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::compressed_spec_refusals_report_decode_cause_and_preserve_fallback"
            ),
            &[],
        ) {
            return;
        }
        let dir = tempfile::tempdir().expect("dir");
        let path = dir.path().join(format!("{JOB_SPEC_NAME}.zst"));
        let summary = dir.path().join(SUMMARY_JSON_NAME);
        std::fs::write(&summary, b"{}").expect("fallback summary");
        for (stored, cause) in [
            (
                crate::runs_index::zstd_compress_bytes(
                    &crate::runs_index::tests::padded_json_object(
                        crate::runs_index::MAX_ARTIFACT_BYTES as usize + 1,
                    ),
                )
                .expect("compress oversized spec"),
                "decoded results-volume artifact exceeds 67108864 bytes",
            ),
            (b"not zstd".to_vec(), "zstd decompression failed"),
        ] {
            std::fs::write(&path, stored).expect("spec");
            let (resolved, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
                find_summary_path(dir.path())
            });
            assert_eq!(resolved.as_deref(), Some(summary.as_path()));
            assert!(logs.contains(&path.display().to_string()), "{logs}");
            assert!(logs.contains(cause), "{logs}");
        }
        write_job_spec(dir.path(), "bench");
        let raw = std::fs::read(dir.path().join(JOB_SPEC_NAME)).expect("raw spec");
        std::fs::write(
            &path,
            crate::runs_index::zstd_compress_bytes(&raw).expect("compress spec"),
        )
        .expect("valid spec");
        let prefixed = dir.path().join("bench.json");
        std::fs::write(&prefixed, b"{}").expect("prefixed summary");
        let (resolved, logs) =
            aiperf_test_support::tracing_capture::capture_logs(|| find_summary_path(dir.path()));
        assert_eq!(resolved.as_deref(), Some(prefixed.as_path()));
        assert!(logs.is_empty(), "valid compressed control: {logs}");
    }

    /// The summary under a recorded export prefix is found, not just the
    /// default name. A prefixed run writes `<prefix>.json`, never
    /// `profile_export_aiperf.json`, so the default-only lookup missed it.
    #[test]
    fn find_summary_path_resolves_a_recorded_export_prefix() {
        let dir = tempfile::tempdir().expect("temp dir");
        let run_dir = dir.path();
        write_job_spec(run_dir, "bench");
        let summary = run_dir.join("bench.json");
        std::fs::write(&summary, b"{}").expect("summary");

        assert_eq!(
            find_summary_path(run_dir).as_deref(),
            Some(summary.as_path())
        );
    }

    /// A space-bearing prefix the runtime accepts must resolve here too.
    /// Resolution goes through the one
    /// shared normalizer, so the index agrees with the runtime and the archive.
    #[test]
    fn find_summary_path_resolves_a_space_bearing_prefix() {
        let dir = tempfile::tempdir().expect("temp dir");
        let run_dir = dir.path();
        write_job_spec(run_dir, "my bench");
        let summary = run_dir.join("my bench.json");
        std::fs::write(&summary, b"{}").expect("summary");

        assert_eq!(
            find_summary_path(run_dir).as_deref(),
            Some(summary.as_path())
        );
    }

    /// A recorded prefix carrying a known export suffix is normalized before
    /// the summary name is derived (`foo_raw.jsonl` -> `foo.json`).
    #[test]
    fn find_summary_path_normalizes_a_suffixed_prefix() {
        let dir = tempfile::tempdir().expect("temp dir");
        let run_dir = dir.path();
        write_job_spec(run_dir, "foo_raw.jsonl");
        let summary = run_dir.join("foo.json");
        std::fs::write(&summary, b"{}").expect("summary");

        assert_eq!(
            find_summary_path(run_dir).as_deref(),
            Some(summary.as_path())
        );
    }

    /// A prefix the shared normalizer rejects (`a..b`) is not a filename stem;
    /// the lookup falls back to the default name rather than deriving a path.
    #[test]
    fn find_summary_path_falls_back_when_the_prefix_is_not_a_file_stem() {
        let dir = tempfile::tempdir().expect("temp dir");
        let run_dir = dir.path();
        write_job_spec(run_dir, "a..b");
        let summary = run_dir.join(SUMMARY_JSON_NAME);
        std::fs::write(&summary, b"{}").expect("summary");

        assert_eq!(
            find_summary_path(run_dir).as_deref(),
            Some(summary.as_path())
        );
    }

    /// The compressed form of a prefixed summary is preferred.
    #[test]
    fn find_summary_path_prefers_the_compressed_prefixed_summary() {
        let dir = tempfile::tempdir().expect("temp dir");
        let run_dir = dir.path();
        write_job_spec(run_dir, "bench");
        std::fs::write(run_dir.join("bench.json"), b"{}").expect("raw summary");
        let compressed = run_dir.join("bench.json.zst");
        std::fs::write(&compressed, b"not-really-zstd").expect("compressed summary");

        assert_eq!(
            find_summary_path(run_dir).as_deref(),
            Some(compressed.as_path())
        );
    }

    /// The compressed admitted spec is read when it is the only recorded
    /// form, matching the runtime's `compress_on_disk` default.
    #[test]
    fn find_summary_path_reads_a_compressed_job_spec() {
        let dir = tempfile::tempdir().expect("temp dir");
        let run_dir = dir.path();
        let payload = serde_json::to_vec(&serde_json::json!({
            "benchmark": {"artifacts": {"prefix": "bench"}},
        }))
        .expect("job spec bytes");
        let compressed =
            crate::runs_index::zstd_compress_bytes(&payload).expect("compress job spec");
        std::fs::write(run_dir.join(format!("{JOB_SPEC_NAME}.zst")), compressed)
            .expect("compressed job spec");
        let summary = run_dir.join("bench.json");
        std::fs::write(&summary, b"{}").expect("summary");

        assert_eq!(
            find_summary_path(run_dir).as_deref(),
            Some(summary.as_path())
        );
    }

    /// A corrupt recorded spec is not an error: the lookup falls back to the
    /// default summary name, for the raw and the compressed form alike.
    #[test]
    fn find_summary_path_falls_back_to_the_default_when_the_job_spec_is_corrupt() {
        let dir = tempfile::tempdir().expect("temp dir");
        let run_dir = dir.path();
        std::fs::write(run_dir.join(JOB_SPEC_NAME), b"not json").expect("corrupt job spec");
        let summary = run_dir.join(SUMMARY_JSON_NAME);
        std::fs::write(&summary, b"{}").expect("summary");

        assert_eq!(
            find_summary_path(run_dir).as_deref(),
            Some(summary.as_path())
        );

        std::fs::write(
            run_dir.join(format!("{JOB_SPEC_NAME}.zst")),
            b"not-really-zstd",
        )
        .expect("corrupt compressed job spec");
        assert_eq!(
            find_summary_path(run_dir).as_deref(),
            Some(summary.as_path())
        );
    }

    /// A run with no recorded prefix still resolves the default summary name.
    #[test]
    fn find_summary_path_still_finds_the_default_named_summary() {
        let dir = tempfile::tempdir().expect("temp dir");
        let run_dir = dir.path();
        let summary = run_dir.join(SUMMARY_JSON_NAME);
        std::fs::write(&summary, b"{}").expect("summary");

        assert_eq!(
            find_summary_path(run_dir).as_deref(),
            Some(summary.as_path())
        );
    }

    /// A recorded prefix whose summary is absent falls back to the default
    /// name when that exists.
    #[test]
    fn find_summary_path_falls_back_to_the_default_when_the_prefix_summary_is_absent() {
        let dir = tempfile::tempdir().expect("temp dir");
        let run_dir = dir.path();
        write_job_spec(run_dir, "bench");
        let summary = run_dir.join(SUMMARY_JSON_NAME);
        std::fs::write(&summary, b"{}").expect("summary");

        assert_eq!(
            find_summary_path(run_dir).as_deref(),
            Some(summary.as_path())
        );
    }

    /// No summary at all is still reported as missing.
    #[test]
    fn find_summary_path_reports_a_missing_summary() {
        let dir = tempfile::tempdir().expect("temp dir");
        assert_eq!(find_summary_path(dir.path()), None);
        write_job_spec(dir.path(), "bench");
        assert_eq!(find_summary_path(dir.path()), None);
    }

    /// The grammar must agree with the owning reader
    /// (`aiperf_results::results_layout`'s `is_epoch_key`): exactly 9, 10, 15, or 16
    /// ASCII digits.
    #[test]
    fn epoch_grammar_accepts_exactly_the_producible_ascii_lengths() {
        for valid in [
            "123456789",
            "1714069323",
            "171406932312345",
            "1714069323123456",
        ] {
            assert!(is_epoch(valid), "{valid} must be accepted");
        }
        for invalid in [
            "",
            "latest",
            "../escaped",
            "12345678",
            "12345678901",
            "12345678901234567",
            "1714069323\n",
            // Unicode digits: the regex crate's `\d` would accept these; the
            // ASCII-only grammar must not, because the results reader
            // rejects them.
            "\u{661}23456789",    // one Arabic-Indic digit, eight ASCII digits
            "１２３４５６７８９", // nine full-width digits
        ] {
            assert!(!is_epoch(invalid), "{invalid:?} must be rejected");
        }
    }
}
