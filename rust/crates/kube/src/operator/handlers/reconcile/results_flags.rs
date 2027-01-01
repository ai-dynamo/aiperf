// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Result-fetch classification, key-artifact validation, and phase-count
//! repair for the completion handler.
//!
//! Ports the pure half of the Python AIPerf operator's completion handler:
//! `_compute_result_flags` with the error-rate gate (arithmetic inlined — the
//! completion verdict and `aiperf kube debug` must not disagree),
//! `_has_key_result_files`, `_key_artifact_valid`,
//! `_key_files_materialized`, `_key_artifact_fingerprint`, the
//! demote/capture helpers, `phase_manifest.json` loading and validation,
//! `_repair_results_phase_counts`, `_reconcile_phases_from_manifest`, and
//! `_select_single_results_phase`.
//!
//! The Python functions derive the run directory from
//! `OperatorEnvironment.RESULTS.DIR` plus namespace/job id/epoch; this port
//! takes the already-resolved `dest_dir` instead, so directory layout stays
//! with the engine lane. Everything here is deterministic and free of
//! Kubernetes, HTTP, and database I/O; the only reads are the operator's own
//! results volume.

use std::borrow::Cow;
use std::path::Path;

use serde_json::{Map, Value};

use aiperf_core::cpython_compat::repr::value_is_truthy;

/// The authoritative native report's file name while no export stem is
/// authored; mirrors `aiperf_core::model::report::export_config::DEFAULT_REPORT_NAME`.
const DEFAULT_REPORT_NAME: &str = "aiperf-v2.json";

/// The native report's stem-relative suffix; mirrors
/// `aiperf_core::model::report::export_config::REPORT_NAME_SUFFIX`.
const REPORT_NAME_SUFFIX: &str = "_aiperf-v2.json";

/// Authoritative result filenames emitted by the native runtime.
///
/// Ports the Python AIPerf operator's `artifact_names.KeyExportNames`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KeyExportNames {
    /// The JSON summary export.
    pub json_name: Cow<'static, str>,
    /// The CSV summary export.
    pub csv_name: Cow<'static, str>,
    /// The authoritative native report, which carries the same cancellation
    /// verdict as the JSON summary under `summary.was_cancelled`. It is not a
    /// key export: a run is authoritative on the summary pair alone, so this
    /// name is resolved for the verdict cross-check and never joins
    /// [`KeyExportNames::names`].
    pub report_name: Cow<'static, str>,
}

impl KeyExportNames {
    /// The summary files that make a completed export authoritative.
    #[must_use]
    pub fn names(&self) -> [&str; 2] {
        [self.json_name.as_ref(), self.csv_name.as_ref()]
    }

    /// Resolve the summary pair using the exporter's authored-stem semantics.
    /// An authored `profile_export` does not acquire the default `_aiperf` infix.
    ///
    /// # Errors
    /// Rejects any stem that the native summary exporter rejects, without
    /// falling back to default filenames or including authored text in errors.
    pub fn from_export_stem(stem: Option<&str>) -> Result<Self, &'static str> {
        let Some(stem) = stem else {
            return Ok(DEFAULT_KEY_EXPORT_NAMES);
        };
        if stem.is_empty()
            || stem.contains('/')
            || stem.contains('\\')
            || stem.contains("..")
            || stem.contains('\0')
        {
            return Err("invalid resolved export stem");
        }
        Ok(Self {
            json_name: Cow::Owned(format!("{stem}.json")),
            csv_name: Cow::Owned(format!("{stem}.csv")),
            report_name: Cow::Owned(format!("{stem}{REPORT_NAME_SUFFIX}")),
        })
    }
}

/// The native runtime's stable export names
/// (`artifact_names.DEFAULT_KEY_EXPORT_NAMES`).
pub const DEFAULT_KEY_EXPORT_NAMES: KeyExportNames = KeyExportNames {
    json_name: Cow::Borrowed("profile_export_aiperf.json"),
    csv_name: Cow::Borrowed("profile_export_aiperf.csv"),
    report_name: Cow::Borrowed(DEFAULT_REPORT_NAME),
};

/// The phase-manifest filename shared with the native exporter.
pub const PHASE_MANIFEST_NAME: &str = "phase_manifest.json";

/// The only `phase_manifest.json` `schema_version` this build validates.
pub const PHASE_MANIFEST_SCHEMA_VERSION: i64 = 1;

/// Derived booleans describing a controller fetch result.
///
/// Ports `completion._ResultFlags`. `benchmark_failure` is set when the
/// fetch succeeded but the benchmark itself failed (e.g. every request
/// errored); it is distinct from `has_error`, which describes the fetch.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ResultFlags {
    /// The fetch returned a non-empty metrics payload.
    pub has_metrics: bool,
    /// At least one authoritative key export is present.
    pub has_files: bool,
    /// The fetch reported an error.
    pub has_error: bool,
    /// The run may terminalize as `Completed`.
    pub success: bool,
    /// The terminal error when the benchmark (not the fetch) failed.
    pub benchmark_failure: Option<String>,
}

/// Return True when the authoritative AIPerf exports are present in `paths`.
///
/// Mirrors `completion._has_key_result_files`: both the raw and the
/// on-disk-compressed (`*.zst`) names are accepted, because the operator
/// stores final artifacts compressed when `COMPRESS_ON_DISK` is enabled but
/// the classifier must still recognize them.
#[must_use]
pub fn has_key_result_files(paths: &[String], key_names: &KeyExportNames) -> bool {
    key_names.names().iter().any(|key| {
        paths
            .iter()
            .any(|path| path == key || path.as_str() == format!("{key}.zst"))
    })
}

/// Decompress `raw` as exactly one complete zstd frame.
///
/// Mirrors the Python validation in `_key_artifact_valid` built on
/// `zstandard.ZstdDecompressor().decompressobj()`: the whole input must be
/// consumed by one frame (`decompressor.eof` with no `unused_data`), and
/// corrupt or truncated input is rejected. A file carrying two concatenated
/// frames is rejected here even though a streaming reader would decode both.
fn decompress_single_frame(raw: &[u8]) -> Option<Vec<u8>> {
    use zstd::stream::raw::{Decoder, InBuffer, Operation, OutBuffer};

    let mut decoder = Decoder::new().ok()?;
    let mut input = InBuffer::around(raw);
    let mut chunk = vec![0u8; 1 << 20];
    let mut decompressed = Vec::new();
    loop {
        let (remaining, filled, consumed) = {
            let mut output = OutBuffer::around(&mut chunk);
            let before = input.pos;
            let remaining = decoder.run(&mut input, &mut output).ok()?;
            (remaining, output.pos(), input.pos - before)
        };
        decompressed.extend_from_slice(&chunk[..filled]);
        if remaining == 0 {
            break;
        }
        if filled == 0 && consumed == 0 {
            // The frame is truncated: the decoder needs input that does not
            // exist, and would otherwise spin without progress.
            return None;
        }
    }
    if input.pos != raw.len() {
        // Bytes past the end of the first frame (`unused_data`).
        return None;
    }
    Some(decompressed)
}

/// Return whether a key result artifact is fully materialized (not
/// truncated).
///
/// Mirrors `completion._key_artifact_valid`: an empty file is invalid; a
/// `.json`/`.json.zst` must decode (as a complete single zstd frame when
/// compressed) and parse to a non-empty JSON object; a `.csv` need only be
/// non-empty; a `.csv.zst` must hold a complete, non-empty frame. A
/// truncated or unparsable JSON export MUST NOT count as materialized, so
/// the operator neither advances `latest.txt` nor serves corrupt results.
#[must_use]
pub fn key_artifact_valid(path: &Path) -> bool {
    let Ok(raw) = std::fs::read(path) else {
        return false;
    };
    if raw.is_empty() {
        return false;
    }
    let is_zst = path.extension().is_some_and(|ext| ext == "zst");
    let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let logical_name = if is_zst {
        path.file_stem().and_then(|s| s.to_str()).unwrap_or("")
    } else {
        file_name
    };
    let raw = if is_zst {
        match decompress_single_frame(&raw) {
            Some(decompressed) if !decompressed.is_empty() => decompressed,
            _ => return false,
        }
    } else {
        raw
    };
    if logical_name.ends_with(".csv") {
        return true;
    }
    matches!(serde_json::from_slice::<Value>(&raw), Ok(Value::Object(map)) if !map.is_empty())
}

/// Return whether an authoritative export is actually on disk under
/// `dest_dir`.
///
/// Mirrors `completion._key_files_materialized`: existence alone is not
/// sufficient (a mid-write disk-full leaves a truncated file), so each
/// candidate must also pass [`key_artifact_valid`]. Returns on the FIRST
/// valid key so a CSV-authoritative run still succeeds without a readable
/// JSON summary.
#[must_use]
pub fn key_files_materialized(dest_dir: &Path, key_names: &KeyExportNames) -> bool {
    if !dest_dir.exists() {
        return false;
    }
    key_names.names().iter().any(|key| {
        [dest_dir.join(key), dest_dir.join(format!("{key}.zst"))]
            .iter()
            .any(|candidate| candidate.is_file() && key_artifact_valid(candidate))
    })
}

/// Stable identity of one valid authoritative artifact on the operator PVC.
///
/// Ports `completion._KeyArtifactFingerprint`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KeyArtifactFingerprint {
    /// The artifact's file name within the run directory.
    pub name: String,
    /// Byte size.
    pub size: u64,
    /// Modification time in nanoseconds since the epoch.
    pub mtime_ns: i64,
}

/// `st_mtime_ns` from portable metadata. Pre-1970 mtimes (which Python
/// reports as negative) saturate; they do not occur for result artifacts.
fn mtime_ns(metadata: &std::fs::Metadata) -> i64 {
    match metadata
        .modified()
        .ok()
        .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
    {
        Some(duration) => i64::try_from(duration.as_nanos()).unwrap_or(i64::MAX),
        None => i64::MIN,
    }
}

/// Return stable fingerprints for every valid JSON-or-CSV key export under
/// `dest_dir`, sorted by file name.
///
/// Mirrors `completion._key_artifact_fingerprint`: only artifacts passing
/// [`key_artifact_valid`] with a non-zero size are captured.
#[must_use]
pub fn key_artifact_fingerprint(
    dest_dir: &Path,
    key_names: &KeyExportNames,
) -> Vec<KeyArtifactFingerprint> {
    let mut fingerprints = Vec::new();
    for key in key_names.names() {
        for candidate in [dest_dir.join(key), dest_dir.join(format!("{key}.zst"))] {
            if !candidate.is_file() || !key_artifact_valid(&candidate) {
                continue;
            }
            let Ok(stat) = candidate.metadata() else {
                continue;
            };
            if stat.len() > 0 {
                fingerprints.push(KeyArtifactFingerprint {
                    name: candidate
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("")
                        .to_owned(),
                    size: stat.len(),
                    mtime_ns: mtime_ns(&stat),
                });
            }
        }
    }
    fingerprints.sort_by(|a, b| a.name.cmp(&b.name));
    fingerprints
}

/// Reject claimed artifacts that were not durably materialized on the
/// operator PVC.
///
/// Mirrors `completion._demote_unmaterialized_result_files`: the
/// controller's `downloaded` list is transport metadata, not durability
/// proof. Keeping `has_files` false routes the result through the bounded
/// transient-retry gate and prevents terminal publication or JobSet deletion
/// until a key export validates on disk.
#[must_use]
pub fn demote_unmaterialized_result_files(
    dest_dir: &Path,
    key_names: &KeyExportNames,
    flags: &ResultFlags,
) -> ResultFlags {
    if !flags.has_files || key_files_materialized(dest_dir, key_names) {
        return flags.clone();
    }
    tracing::warn!(
        dest_dir = %dest_dir.display(),
        "controller reported key exports, but no valid key artifact was materialized; \
         preserving the JobSet for retry"
    );
    ResultFlags {
        has_files: false,
        success: false,
        benchmark_failure: None,
        ..flags.clone()
    }
}

/// Reject claimed artifacts that disappeared before publication starts.
///
/// Ports `completion._demote_missing_publication_artifacts` — the
/// publication-time twin of [`demote_unmaterialized_result_files`], kept
/// separate for its distinct error log: this loss happens AFTER the
/// transient-retry gate, so the JobSet is already gone and the run fails closed.
#[must_use]
pub fn demote_missing_publication_artifacts(
    dest_dir: &Path,
    key_names: &KeyExportNames,
    flags: &ResultFlags,
) -> ResultFlags {
    if !flags.has_files || key_files_materialized(dest_dir, key_names) {
        return flags.clone();
    }
    tracing::error!(
        dest_dir = %dest_dir.display(),
        "key exports disappeared before completion publication"
    );
    ResultFlags {
        has_files: false,
        success: false,
        benchmark_failure: None,
        ..flags.clone()
    }
}

/// Capture the stable key-export snapshot before completion publication.
///
/// Mirrors `completion._capture_publication_artifacts`: returns
/// `(flags, artifacts_materialized, fingerprint)`, demoting the flags when
/// the fetch claimed key files but nothing valid is on disk.
#[must_use]
pub fn capture_publication_artifacts(
    dest_dir: &Path,
    key_names: &KeyExportNames,
    flags: &ResultFlags,
) -> (ResultFlags, bool, Vec<KeyArtifactFingerprint>) {
    let artifacts_materialized = flags.has_files && key_files_materialized(dest_dir, key_names);
    let fingerprint = key_artifact_fingerprint(dest_dir, key_names);
    if !artifacts_materialized || !fingerprint.is_empty() {
        return (flags.clone(), artifacts_materialized, fingerprint);
    }
    (
        demote_missing_publication_artifacts(dest_dir, key_names, flags),
        false,
        fingerprint,
    )
}

/// Read a metrics payload from a raw or `.zst` file, returning `None`
/// unless it decodes to a JSON object.
///
/// Mirrors `completion._load_metrics_payload`; unlike
/// `decompress_single_frame`, the compressed form is read as a stream, so
/// multi-frame archives decode (matching `zstandard.stream_reader`).
#[must_use]
pub fn load_metrics_payload(path: &Path) -> Option<Map<String, Value>> {
    let raw = std::fs::read(path).ok()?;
    let data = if path.extension().is_some_and(|ext| ext == "zst") {
        zstd::stream::decode_all(std::io::Cursor::new(raw)).ok()?
    } else {
        raw
    };
    match serde_json::from_slice::<Value>(&data) {
        Ok(Value::Object(map)) => Some(map),
        _ => None,
    }
}

/// Read a raw or legacy-compressed phase manifest from one run directory.
///
/// Mirrors `completion._load_phase_manifest_payload`: the raw file is tried
/// first, then the `.zst` form; an unreadable candidate is skipped rather
/// than failing the load.
#[must_use]
pub fn load_phase_manifest_payload(dest_dir: &Path) -> Option<Map<String, Value>> {
    for candidate in [
        dest_dir.join(PHASE_MANIFEST_NAME),
        dest_dir.join(format!("{PHASE_MANIFEST_NAME}.zst")),
    ] {
        if !candidate.is_file() {
            continue;
        }
        if let Some(payload) = load_metrics_payload(&candidate) {
            return Some(payload);
        }
    }
    None
}

/// Read `metrics[key]["avg"]` as a finite float, or `None` when unusable.
///
/// Mirrors `_metric_avg_opt`: "absent" and "genuinely
/// zero" stay distinguishable, because reading unknown as zero is exactly
/// how a broken detector reports a healthy run. Python's `float()` coercion
/// also accepts numeric strings, reproduced here except for underscore
/// separators (`float("1_000.0")`), which no metrics payload can contain.
fn metric_avg_opt(metrics: &Map<String, Value>, key: &str) -> Option<f64> {
    let entry = metrics.get(key)?;
    let value = match entry {
        Value::Object(map) => map.get("avg")?,
        other => other,
    };
    finite_f64(value)
}

/// `is_finite_value` for a parsed JSON value: finite numbers only, with
/// Python's numeric-string coercion. Booleans, null, and containers are not
/// metric values.
fn finite_f64(value: &Value) -> Option<f64> {
    match value {
        Value::Number(number) => number.as_f64().filter(|v| v.is_finite()),
        Value::String(text) => text.trim().parse::<f64>().ok().filter(|v| v.is_finite()),
        _ => None,
    }
}

/// Successes + errors, the true error-rate denominator.
///
/// Mirrors `_completed_requests`:
/// `completed_request_count` is preferred (it is defined as exactly that
/// sum); `request_count` alone counts only valid requests and is never the
/// denominator. Python's `int()` truncates toward zero; the values are
/// positive here, so `as i64` matches.
fn completed_requests(metrics: &Map<String, Value>) -> i64 {
    if let Some(completed) = metric_avg_opt(metrics, "completed_request_count")
        && completed > 0.0
    {
        return completed as i64;
    }
    let successes = metric_avg_opt(metrics, "request_count").unwrap_or(0.0);
    let errors = metric_avg_opt(metrics, "error_request_count").unwrap_or(0.0);
    let total = successes + errors;
    if total > 0.0 { total as i64 } else { 0 }
}

/// Python's `round()` on a float: round half to even, then truncate.
fn py_round(value: f64) -> i64 {
    value.round_ties_even() as i64
}

/// Return `(rate, errors, completed)` from a tag-keyed metrics mapping.
///
/// Mirrors `error_rate_from_metrics`. `rate` is a 0..1
/// fraction; `None` means *unknown* — an absent or unusable payload is not
/// evidence of a healthy run. `request_error_rate` (unit: percent) is
/// authoritative because it is the only error signal present on every
/// payload path; `error_request_count / completed` is the fallback for the
/// unfiltered on-disk export.
#[must_use]
pub fn error_rate_from_metrics(metrics: &Map<String, Value>) -> (Option<f64>, i64, i64) {
    let completed = completed_requests(metrics);
    if let Some(percent) = metric_avg_opt(metrics, "request_error_rate") {
        let rate = (percent / 100.0).clamp(0.0, 1.0);
        return (Some(rate), py_round(rate * completed as f64), completed);
    }
    let Some(errors) = metric_avg_opt(metrics, "error_request_count") else {
        return (None, 0, completed);
    };
    if completed <= 0 {
        return (None, 0, completed);
    }
    (
        Some((errors / completed as f64).clamp(0.0, 1.0)),
        errors as i64,
        completed,
    )
}

/// Return `(rate, errors, requests)` from the fetched final metrics payload
/// (`result.metrics`).
///
/// Mirrors `completion._result_error_rate`: the payload's `metrics` member
/// must be an object; anything else is unknown, not healthy.
#[must_use]
pub fn result_error_rate(metrics: Option<&Value>) -> (Option<f64>, i64, i64) {
    let Some(inner) = metrics
        .and_then(|m| m.get("metrics"))
        .and_then(Value::as_object)
    else {
        return (None, 0, 0);
    };
    error_rate_from_metrics(inner)
}

/// `" (errors/completed)"`, or empty when no count was published.
///
/// Mirrors `format_error_counts`: an all-error live run
/// publishes `request_error_rate` but no counter, so a bare `(0/0)` would
/// read as a contradiction of the rate it annotates.
#[must_use]
pub fn format_error_counts(errors: i64, completed: i64) -> String {
    if completed > 0 {
        format!(" ({errors}/{completed})")
    } else {
        String::new()
    }
}

/// Return the fatal server-metrics collection failure, if one was reported.
/// Other diagnostics, including incomplete-phase warnings, do not fail the run.
fn server_metrics_collection_failure(metrics: Option<&Value>) -> Option<String> {
    metrics?
        .get("server_metrics_error_summary")?
        .as_array()?
        .iter()
        .filter_map(|entry| entry.get("error_details"))
        .find(|details| {
            details.get("type").and_then(Value::as_str) == Some("server_metrics_collection_stopped")
        })
        .map(|details| {
            let message = details
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("server metrics collection stopped");
            format!("server_metrics_collection_stopped: {message}")
        })
}

/// Derive the completion verdict from the fetch, run summary, and error rate.
///
/// Mirrors `completion._compute_result_flags`. A partial fetch can set
/// `has_files` while still reporting an error, so the error is
/// authoritative. Files existing is not a success signal either: a run in
/// which every request errored still writes the key exports, so a run at or
/// above `fail_above_error_rate`
/// (`AIPERF_K8S_DIAGNOSIS_FAIL_ABOVE_ERROR_RATE`, default 1.0) is demoted
/// with the exact `benchmark_failure` message. The gate keys on
/// `rate.is_some()`, not on a positive denominator: an all-error run
/// publishes `request_error_rate` with no counter alongside it, and a
/// denominator check would silently pass the very run this gate exists to
/// fail.
#[must_use]
pub fn compute_result_flags(
    metrics: Option<&Value>,
    downloaded: &[String],
    error: &str,
    job_id: &str,
    key_names: &KeyExportNames,
    fail_above_error_rate: f64,
) -> ResultFlags {
    let has_metrics = metrics
        .filter(|m| value_is_truthy(m))
        .and_then(|m| m.get("metrics"))
        .is_some_and(value_is_truthy);
    let has_files = has_key_result_files(downloaded, key_names);
    let has_error = !error.is_empty();
    let mut success = has_files && !has_error;

    let mut benchmark_failure = None;
    // A worker can disappear before all requests finish, leaving a healthy
    // error rate for the subset that made it into the summary.
    if success
        && let Some(summary) = metrics
        && summary.get("is_complete").and_then(Value::as_bool) == Some(false)
    {
        success = false;
        let reason = summary
            .get("incomplete_reason")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|reason| !reason.is_empty())
            .unwrap_or("Benchmark did not complete");
        benchmark_failure = Some(reason.to_owned());
    }
    if success {
        let (rate, errors, requests) = result_error_rate(metrics);
        if let Some(rate) = rate
            && rate >= fail_above_error_rate
        {
            success = false;
            benchmark_failure = Some(format!(
                "Benchmark failed: {:.1}% of requests errored{}",
                rate * 100.0,
                format_error_counts(errors, requests)
            ));
        }
    }
    if success && let Some(message) = server_metrics_collection_failure(metrics) {
        success = false;
        benchmark_failure = Some(message);
    }

    let metrics_keys: Vec<&String> = metrics
        .and_then(Value::as_object)
        .map(|m| m.keys().collect())
        .unwrap_or_default();
    tracing::info!(
        job_id,
        has_metrics,
        has_files,
        metrics_keys = ?metrics_keys,
        "computed result flags"
    );
    ResultFlags {
        has_metrics,
        has_files,
        has_error,
        success,
        benchmark_failure,
    }
}

/// One non-negative integer manifest count.
///
/// Mirrors `completion._manifest_count`: booleans, floats, strings, and
/// negative values are all rejected.
fn manifest_count(entry: &Map<String, Value>, field: &str) -> Option<i64> {
    let value = entry.get(field)?.as_i64()?;
    if value < 0 { None } else { Some(value) }
}

/// Validate a phase-manifest v1 payload and return profiling counts keyed by
/// phase name, in manifest order.
///
/// Mirrors `completion._phase_counts_from_manifest`: any schema violation
/// invalidates the whole manifest (the caller then falls back to the
/// aggregate `request_count` repair path); `warmup` entries carry no counts
/// and are skipped; `total_request_count` must equal
/// `successful_request_count + error_request_count`.
#[must_use]
pub fn phase_counts_from_manifest(manifest: &Value) -> Option<Vec<(String, (i64, i64))>> {
    let manifest = manifest.as_object()?;
    if manifest.get("schema_version")?.as_i64()? != PHASE_MANIFEST_SCHEMA_VERSION {
        return None;
    }
    let entries = manifest.get("phases")?.as_array()?;
    let mut counts: Vec<(String, (i64, i64))> = Vec::new();
    for entry in entries {
        let entry = entry.as_object()?;
        match entry.get("phase_kind").and_then(Value::as_str) {
            Some("warmup") => continue,
            Some("profiling") => {}
            _ => return None,
        }
        let phase_name = entry.get("phase_name").and_then(Value::as_str);
        let successful = manifest_count(entry, "successful_request_count");
        let errors = manifest_count(entry, "error_request_count");
        let total = manifest_count(entry, "total_request_count");
        let (Some(name), Some(successful), Some(errors), Some(total)) =
            (phase_name, successful, errors, total)
        else {
            return None;
        };
        if name.is_empty()
            || Some(total) != successful.checked_add(errors)
            || counts.iter().any(|(existing, _)| existing == name)
        {
            return None;
        }
        counts.push((name.to_owned(), (successful, errors)));
    }
    Some(counts)
}

/// `(results_phase.get(key) or 0)` for the integer counters the controller
/// writes. A missing or non-integer member reads as zero; Python's
/// truthiness-then-compare on a non-numeric value would crash instead, which
/// no typed `PhaseProgress` serialization can produce.
fn counter(results_phase: &Map<String, Value>, key: &str) -> i64 {
    results_phase.get(key).and_then(Value::as_i64).unwrap_or(0)
}

/// Raise one counter to `floor`, never lower it. Returns whether it changed.
fn raise_counter(results_phase: &mut Map<String, Value>, key: &str, floor: i64) -> bool {
    if counter(results_phase, key) < floor {
        results_phase.insert(key.to_owned(), Value::from(floor));
        return true;
    }
    false
}

/// Set one completion flag to `true` unless it is already truthy. Returns
/// whether it changed.
fn ensure_flag(results_phase: &mut Map<String, Value>, key: &str) -> bool {
    if !results_phase.get(key).is_some_and(value_is_truthy) {
        results_phase.insert(key.to_owned(), Value::Bool(true));
        return true;
    }
    false
}

/// Repair lagging status counters from authoritative exported counts.
///
/// Mirrors `completion._repair_results_phase_counts`: counters only rise
/// (live values above the export are kept), `recordsProgressPercent` is
/// pinned to 100 only when `isRecordsComplete` flips, and a phase whose
/// exported `completed` exceeds its declared `requestsTotal` is left
/// untouched (returns `false`) rather than papered over.
pub fn repair_results_phase_counts(
    results_phase: &mut Map<String, Value>,
    successful: i64,
    errors: i64,
) -> bool {
    let completed = successful.saturating_add(errors);
    if let Some(total) = results_phase.get("requestsTotal").and_then(Value::as_i64)
        && total > 0
        && completed > total
    {
        return false;
    }
    let mut changed = false;
    changed |= raise_counter(results_phase, "requestsSent", completed);
    changed |= ensure_flag(results_phase, "sendingComplete");
    changed |= raise_counter(results_phase, "requestsCompleted", completed);
    changed |= raise_counter(results_phase, "requestsErrors", errors);
    changed |= ensure_flag(results_phase, "isRequestsComplete");
    changed |= raise_counter(results_phase, "recordsSuccess", successful);
    changed |= raise_counter(results_phase, "recordsError", errors);
    if ensure_flag(results_phase, "isRecordsComplete") {
        results_phase.insert("recordsProgressPercent".to_owned(), Value::from(100));
        changed = true;
    }
    changed
}

/// Reconcile named profiling phases from a manifest, or return `None` for an
/// invalid manifest.
///
/// Mirrors `completion._reconcile_phases_from_manifest`: a status phase
/// whose own `phaseName`/`phaseKind` disagrees with the manifest entry is
/// skipped rather than repaired with another phase's counts.
#[must_use]
pub fn reconcile_phases_from_manifest(
    phases: &mut Map<String, Value>,
    manifest: &Value,
) -> Option<bool> {
    let counts = phase_counts_from_manifest(manifest)?;
    let mut changed = false;
    for (phase_name, (successful, errors)) in counts {
        let Some(phase) = phases.get_mut(&phase_name).and_then(Value::as_object_mut) else {
            continue;
        };
        if let Some(status_phase_name) = phase.get("phaseName").filter(|v| !v.is_null())
            && status_phase_name.as_str() != Some(phase_name.as_str())
        {
            continue;
        }
        if let Some(status_phase_kind) = phase.get("phaseKind").filter(|v| !v.is_null())
            && status_phase_kind.as_str() != Some("profiling")
        {
            continue;
        }
        changed |= repair_results_phase_counts(phase, successful, errors);
    }
    Some(changed)
}

/// Select one profiling-kind status block by phase name, with legacy
/// compatibility.
///
/// Mirrors `completion._select_single_results_phase`: exactly one entry with
/// `phaseKind == "profiling"` wins; zero explicit kinds fall back to a dict
/// entry named `profiling`, then to exactly one non-`warmup` dict entry; any
/// other entry carrying a non-null `phaseKind` blocks the legacy fallback.
/// The caller mutates `phases[name]`.
#[must_use]
pub fn select_single_results_phase(phases: &Map<String, Value>) -> Option<String> {
    let explicit: Vec<&String> = phases
        .iter()
        .filter(|(_, phase)| {
            phase
                .as_object()
                .and_then(|p| p.get("phaseKind"))
                .and_then(Value::as_str)
                == Some("profiling")
        })
        .map(|(name, _)| name)
        .collect();
    if explicit.len() == 1 {
        return Some(explicit[0].clone());
    }
    if !explicit.is_empty() {
        return None;
    }
    if phases.values().any(|phase| {
        phase
            .as_object()
            .is_some_and(|p| p.get("phaseKind").is_some_and(|k| !k.is_null()))
    }) {
        return None;
    }
    if phases.get("profiling").is_some_and(Value::is_object) {
        return Some("profiling".to_owned());
    }
    let legacy: Vec<&String> = phases
        .iter()
        .filter(|(name, phase)| name.as_str() != "warmup" && phase.is_object())
        .map(|(name, _)| name)
        .collect();
    if legacy.len() == 1 {
        return Some(legacy[0].clone());
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_names_follow_authored_stem_without_default_infix() {
        for (stem, expected) in [
            (None, "profile_export_aiperf"),
            (Some("sweep-e2e"), "sweep-e2e"),
            (Some("profile_export"), "profile_export"),
            (Some("profile_export_aiperf"), "profile_export_aiperf"),
        ] {
            let names = KeyExportNames::from_export_stem(stem).unwrap();
            assert_eq!(names.json_name, format!("{expected}.json"));
            assert_eq!(names.csv_name, format!("{expected}.csv"));
            assert!(has_key_result_files(
                &[format!("{expected}.json.zst")],
                &names
            ));
            if expected != "profile_export_aiperf" {
                assert!(!has_key_result_files(
                    &["profile_export_aiperf.json".into()],
                    &names
                ));
            }
        }
    }

    #[test]
    fn invalid_summary_stems_never_fall_back_to_defaults() {
        for stem in ["", "../escape", "a/b", "a\\b", "a..b", "a\0b"] {
            assert!(KeyExportNames::from_export_stem(Some(stem)).is_err());
        }
    }

    /// The report names in this module mirror the owning rule rather than
    /// reimplementing it, and the report stays out of the key-export set: a run
    /// remains authoritative on the summary pair alone. A drift in the mirror is
    /// silent — the completion verdict cross-check would look for a report the
    /// runtime never wrote and fall back to the JSON export alone.
    #[test]
    fn mirrored_report_names_match_the_owning_rule_and_stay_out_of_the_key_exports() {
        use aiperf_core::model::report::export_config;

        assert_eq!(DEFAULT_REPORT_NAME, export_config::DEFAULT_REPORT_NAME);
        assert_eq!(REPORT_NAME_SUFFIX, export_config::REPORT_NAME_SUFFIX);
        for stem in [None, Some("foo"), Some("my bench"), Some("profile_export")] {
            let names = KeyExportNames::from_export_stem(stem).unwrap();
            assert_eq!(
                names.report_name,
                export_config::report_name(stem),
                "stem {stem:?}"
            );
            assert_eq!(names.names().len(), 2);
            assert!(
                !names.names().contains(&names.report_name.as_ref()),
                "the report must not become a key export"
            );
            assert!(!has_key_result_files(
                &[names.report_name.to_string()],
                &names
            ));
        }
    }
    use serde_json::json;

    fn write(dir: &Path, name: &str, bytes: &[u8]) {
        std::fs::write(dir.join(name), bytes).expect("write fixture");
    }

    fn zstd_frame(bytes: &[u8]) -> Vec<u8> {
        zstd::stream::encode_all(std::io::Cursor::new(bytes), 0).expect("encode fixture")
    }

    #[test]
    fn has_key_result_files_accepts_raw_and_compressed_names() {
        let key_names = &DEFAULT_KEY_EXPORT_NAMES;
        assert!(has_key_result_files(
            &["profile_export_aiperf.json".to_owned()],
            key_names
        ));
        assert!(has_key_result_files(
            &["profile_export_aiperf.csv.zst".to_owned()],
            key_names
        ));
        assert!(!has_key_result_files(
            &["profile_export.jsonl".to_owned()],
            key_names
        ));
        assert!(!has_key_result_files(&[], key_names));
    }

    #[test]
    fn key_artifact_valid_rejects_truncated_and_non_dict_payloads() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();

        write(root, "good.json", br#"{"a": 1}"#);
        assert!(key_artifact_valid(&root.join("good.json")));
        write(root, "empty.json", b"");
        assert!(!key_artifact_valid(&root.join("empty.json")));
        write(root, "empty_dict.json", b"{}");
        assert!(!key_artifact_valid(&root.join("empty_dict.json")));
        write(root, "list.json", b"[1]");
        assert!(!key_artifact_valid(&root.join("list.json")));
        write(root, "garbage.json", b"not json");
        assert!(!key_artifact_valid(&root.join("garbage.json")));
        // A non-empty CSV needs no structural parse.
        write(root, "good.csv", b"a,b\n1,2\n");
        assert!(key_artifact_valid(&root.join("good.csv")));
        assert!(!key_artifact_valid(&root.join("missing.json")));

        write(root, "good.json.zst", &zstd_frame(br#"{"a": 1}"#));
        assert!(key_artifact_valid(&root.join("good.json.zst")));
        write(root, "good.csv.zst", &zstd_frame(b"a,b\n"));
        assert!(key_artifact_valid(&root.join("good.csv.zst")));
        // Truncated, garbage, empty-payload, and double-frame archives are
        // all rejected.
        let frame = zstd_frame(br#"{"a": 1}"#);
        write(root, "truncated.json.zst", &frame[..frame.len() - 2]);
        assert!(!key_artifact_valid(&root.join("truncated.json.zst")));
        write(root, "garbage.json.zst", b"\x28\xb5\x2f\xfd\x00 corrupt");
        assert!(!key_artifact_valid(&root.join("garbage.json.zst")));
        write(root, "empty.json.zst", &zstd_frame(b""));
        assert!(!key_artifact_valid(&root.join("empty.json.zst")));
        let mut double = zstd_frame(br#"{"a": 1}"#);
        double.extend_from_slice(&zstd_frame(br#"{"b": 2}"#));
        write(root, "double.json.zst", &double);
        assert!(!key_artifact_valid(&root.join("double.json.zst")));
    }

    #[test]
    fn key_files_materialized_requires_a_valid_key_export() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        let key_names = &DEFAULT_KEY_EXPORT_NAMES;
        assert!(!key_files_materialized(root, key_names));
        assert!(!key_files_materialized(&root.join("missing"), key_names));
        // A corrupt key artifact does not count.
        write(root, "profile_export_aiperf.json", b"{}");
        assert!(!key_files_materialized(root, key_names));
        write(root, "profile_export_aiperf.csv", b"a,b\n");
        assert!(key_files_materialized(root, key_names));
    }

    #[test]
    fn key_artifact_fingerprint_is_sorted_and_skips_invalid_files() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        write(root, "profile_export_aiperf.json", br#"{"a": 1}"#);
        write(root, "profile_export_aiperf.csv.zst", &zstd_frame(b"a,b\n"));
        write(root, "profile_export.jsonl", b"ignored");
        let fingerprints = key_artifact_fingerprint(root, &DEFAULT_KEY_EXPORT_NAMES);
        assert_eq!(fingerprints.len(), 2);
        assert_eq!(fingerprints[0].name, "profile_export_aiperf.csv.zst");
        assert_eq!(fingerprints[1].name, "profile_export_aiperf.json");
        assert!(fingerprints[0].size > 0);
        assert!(fingerprints[1].mtime_ns != 0);
        // Equal fingerprints compare equal; a byte change breaks the match.
        let again = key_artifact_fingerprint(root, &DEFAULT_KEY_EXPORT_NAMES);
        assert_eq!(fingerprints, again);
        write(root, "profile_export_aiperf.json", br#"{"a": 12}"#);
        assert_ne!(
            fingerprints,
            key_artifact_fingerprint(root, &DEFAULT_KEY_EXPORT_NAMES)
        );
    }

    #[test]
    fn load_phase_manifest_payload_prefers_raw_then_falls_back() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        assert_eq!(load_phase_manifest_payload(root), None);

        let manifest = br#"{"schema_version": 1, "phases": []}"#;
        write(root, "phase_manifest.json.zst", &zstd_frame(manifest));
        assert_eq!(
            load_phase_manifest_payload(root).and_then(|m| m.get("schema_version").cloned()),
            Some(json!(1))
        );
        // An unreadable raw candidate is skipped in favor of the .zst form.
        write(root, "phase_manifest.json", b"corrupt");
        assert_eq!(
            load_phase_manifest_payload(root).and_then(|m| m.get("schema_version").cloned()),
            Some(json!(1))
        );
        // A non-dict raw candidate is likewise skipped in favor of the .zst
        // form (`_load_metrics_payload` returns None without raising, and the
        // caller's `if payload is not None` falls through to the next
        // candidate).
        write(root, "phase_manifest.json", b"[1, 2]");
        assert_eq!(
            load_phase_manifest_payload(root).and_then(|m| m.get("schema_version").cloned()),
            Some(json!(1))
        );
        // With only the non-dict raw candidate left, there is no manifest.
        std::fs::remove_file(root.join("phase_manifest.json.zst")).expect("remove fixture");
        assert_eq!(load_phase_manifest_payload(root), None);
    }

    #[test]
    fn error_rate_matches_the_benchmark_diagnosis_arithmetic() {
        // Export path: raw counters.
        let metrics = json!({
            "error_request_count": {"avg": 300},
            "completed_request_count": {"avg": 300},
            "request_count": {"avg": 0},
        });
        assert_eq!(
            result_error_rate(Some(&json!({"metrics": metrics}))),
            (Some(1.0), 300, 300)
        );
        // Live path: only the percent gauge survives filtering.
        let metrics = json!({"request_error_rate": {"avg": 100.0}});
        assert_eq!(
            result_error_rate(Some(&json!({"metrics": metrics}))),
            (Some(1.0), 0, 0)
        );
        // Partial errors.
        let metrics = json!({
            "error_request_count": {"avg": 60},
            "completed_request_count": {"avg": 300},
        });
        let (rate, errors, requests) = result_error_rate(Some(&json!({"metrics": metrics})));
        assert!((rate.expect("rate") - 0.2).abs() < 1e-9);
        assert_eq!((errors, requests), (60, 300));
        // The gauge is a percent, not a fraction.
        let metrics = json!({"request_error_rate": {"avg": 0.1}});
        let (rate, _, _) = result_error_rate(Some(&json!({"metrics": metrics})));
        assert!((rate.expect("rate") - 0.001).abs() < 1e-12);
        // Absent metrics are unknown, not healthy.
        assert_eq!(result_error_rate(None), (None, 0, 0));
        assert_eq!(result_error_rate(Some(&json!({}))), (None, 0, 0));
        assert_eq!(
            result_error_rate(Some(&json!({"metrics": {}}))),
            (None, 0, 0)
        );
        // A non-finite or unusable gauge falls through to the counters.
        let metrics = json!({
            "request_error_rate": {"avg": "nan"},
            "error_request_count": {"avg": 60},
            "completed_request_count": {"avg": 300},
        });
        let (rate, errors, requests) = result_error_rate(Some(&json!({"metrics": metrics})));
        assert!((rate.expect("rate") - 0.2).abs() < 1e-9);
        assert_eq!((errors, requests), (60, 300));
        // An unusable counter reports unknown with the completed count.
        let metrics = json!({
            "error_request_count": {"avg": "inf"},
            "completed_request_count": {"avg": 100},
        });
        assert_eq!(
            result_error_rate(Some(&json!({"metrics": metrics}))),
            (None, 0, 100)
        );
    }

    #[test]
    fn compute_result_flags_applies_the_error_rate_gate() {
        let key_names = &DEFAULT_KEY_EXPORT_NAMES;
        let downloaded = vec!["profile_export_aiperf.json".to_owned()];

        // Clean run succeeds.
        let metrics = json!({"metrics": {"request_error_rate": {"avg": 0.0}}});
        let flags = compute_result_flags(Some(&metrics), &downloaded, "", "job", key_names, 1.0);
        assert!(flags.success);
        assert_eq!(flags.benchmark_failure, None);
        assert!(flags.has_metrics);
        assert!(flags.has_files);
        assert!(!flags.has_error);

        // A total failure is demoted with the exact message.
        let metrics = json!({"metrics": {"request_error_rate": {"avg": 100.0}}});
        let flags = compute_result_flags(Some(&metrics), &downloaded, "", "job", key_names, 1.0);
        assert!(!flags.success);
        assert!(!flags.has_error, "the fetch itself succeeded");
        assert_eq!(
            flags.benchmark_failure.as_deref(),
            Some("Benchmark failed: 100.0% of requests errored")
        );

        // Counts annotate the message when published.
        let metrics = json!({"metrics": {
            "request_error_rate": {"avg": 100.0},
            "completed_request_count": {"avg": 300},
        }});
        let flags = compute_result_flags(Some(&metrics), &downloaded, "", "job", key_names, 1.0);
        assert_eq!(
            flags.benchmark_failure.as_deref(),
            Some("Benchmark failed: 100.0% of requests errored (300/300)")
        );

        // Heavy but partial errors still complete at the default threshold.
        let metrics = json!({"metrics": {"request_error_rate": {"avg": 99.9}}});
        let flags = compute_result_flags(Some(&metrics), &downloaded, "", "job", key_names, 1.0);
        assert!(flags.success);
        // ... and the threshold is configurable.
        let flags = compute_result_flags(Some(&metrics), &downloaded, "", "job", key_names, 0.05);
        assert!(!flags.success);
        assert_eq!(
            flags.benchmark_failure.as_deref(),
            Some("Benchmark failed: 99.9% of requests errored")
        );

        // An unknown rate never demotes; a fetch error never succeeds.
        let flags = compute_result_flags(None, &downloaded, "", "job", key_names, 1.0);
        assert!(flags.success);
        assert!(!flags.has_metrics);
        let flags = compute_result_flags(None, &downloaded, "boom", "job", key_names, 1.0);
        assert!(!flags.success);
        assert!(flags.has_error);
        // No key files: not a success regardless of metrics.
        let flags = compute_result_flags(Some(&metrics), &[], "", "job", key_names, 1.0);
        assert!(!flags.success);
        assert!(!flags.has_files);
    }

    #[test]
    fn compute_result_flags_fails_only_on_stopped_server_metrics_collection() {
        let key_names = &DEFAULT_KEY_EXPORT_NAMES;
        let downloaded = vec!["profile_export_aiperf.json".to_owned()];
        let metrics = json!({
            "metrics": {"request_error_rate": {"avg": 0.0}},
            "server_metrics_error_summary": [
                {"error_details": {
                    "type": "server_metrics_collection_stopped",
                    "message": "history reached its 1048576-byte budget",
                }},
                {"error_details": {
                    "type": "server_metrics_incomplete_phase",
                    "message": "boundary capture is incomplete",
                }},
            ],
        });
        let flags = compute_result_flags(Some(&metrics), &downloaded, "", "job", key_names, 1.0);
        assert!(!flags.success);
        assert!(flags.has_files);
        assert!(!flags.has_error, "the fetch itself succeeded");
        assert_eq!(
            flags.benchmark_failure.as_deref(),
            Some("server_metrics_collection_stopped: history reached its 1048576-byte budget")
        );

        let metrics = json!({
            "metrics": {"request_error_rate": {"avg": 0.0}},
            "server_metrics_error_summary": [{"error_details": {
                "type": "server_metrics_incomplete_phase",
                "message": "boundary capture is incomplete",
            }}],
        });
        let flags = compute_result_flags(Some(&metrics), &downloaded, "", "job", key_names, 1.0);
        assert!(flags.success);
        assert_eq!(flags.benchmark_failure, None);
    }

    /// Native report diagnostics stay advisory unless their owning terminal
    /// path promotes them. In particular, checkpoint degradation and an
    /// explicitly non-fatal telemetry drain do not fail valid root exports.
    /// This is the native type-based counterpart to Python's `fatal: false`
    /// producer metadata, not a claim that every unflagged report error is safe.
    #[test]
    fn compute_result_flags_keeps_nonfatal_report_diagnostics_advisory() {
        let metrics = json!({
            "metrics": {"request_error_rate": {"avg": 0.0}},
            "error_summary": [
                {"error_details": {
                    "type": "request_checkpoint_incomplete",
                    "message": "checkpoint transport closed during finish",
                }},
                {"error_details": {
                    "type": "TimeoutError",
                    "message": "GPU telemetry drain did not complete",
                    "details": {"fatal": false},
                }},
            ],
            "server_metrics_error_summary": [{"error_details": {
                "type": "server_metrics_incomplete_phase",
                "message": "boundary capture is incomplete",
            }}],
        });
        let flags = compute_result_flags(
            Some(&metrics),
            &["profile_export_aiperf.json".to_owned()],
            "",
            "job",
            &DEFAULT_KEY_EXPORT_NAMES,
            1.0,
        );
        assert!(flags.success);
        assert!(flags.has_files);
        assert!(!flags.has_error);
        assert_eq!(flags.benchmark_failure, None);
    }

    #[test]
    fn format_error_counts_omits_a_missing_denominator() {
        assert_eq!(format_error_counts(60, 300), " (60/300)");
        assert_eq!(format_error_counts(0, 0), "");
    }

    #[test]
    fn phase_counts_from_manifest_validates_schema_v1() {
        let manifest = json!({
            "schema_version": 1,
            "phases": [
                {"phase_kind": "warmup"},
                {
                    "phase_kind": "profiling",
                    "phase_name": "main",
                    "successful_request_count": 185,
                    "error_request_count": 15,
                    "total_request_count": 200,
                },
            ],
        });
        assert_eq!(
            phase_counts_from_manifest(&manifest),
            Some(vec![("main".to_owned(), (185, 15))])
        );

        let invalid = [
            json!({}),                                     // no schema_version
            json!({"schema_version": 2, "phases": []}),    // wrong version
            json!({"schema_version": true, "phases": []}), // bool is not int
            json!({"schema_version": 1.0, "phases": []}),  // float is not int
            json!({"schema_version": 1}),                  // phases missing
            json!({"schema_version": 1, "phases": {}}),    // phases not a list
            json!({"schema_version": 1, "phases": [[]]}),  // entry not a dict
            json!({"schema_version": 1, "phases": [{"phase_kind": "sidecar"}]}),
            json!({"schema_version": 1, "phases": [{"phase_kind": "profiling"}]}),
            json!({"schema_version": 1, "phases": [{
                "phase_kind": "profiling", "phase_name": "",
                "successful_request_count": 1, "error_request_count": 0,
                "total_request_count": 1,
            }]}),
            json!({"schema_version": 1, "phases": [{
                "phase_kind": "profiling", "phase_name": "p",
                "successful_request_count": -1, "error_request_count": 0,
                "total_request_count": 0,
            }]}),
            json!({"schema_version": 1, "phases": [{
                "phase_kind": "profiling", "phase_name": "p",
                "successful_request_count": 1.5, "error_request_count": 0,
                "total_request_count": 2,
            }]}),
            json!({"schema_version": 1, "phases": [{
                "phase_kind": "profiling", "phase_name": "p",
                "successful_request_count": 2, "error_request_count": 1,
                "total_request_count": 4,
            }]}),
            json!({"schema_version": 1, "phases": [
                {"phase_kind": "profiling", "phase_name": "p",
                 "successful_request_count": 1, "error_request_count": 0,
                 "total_request_count": 1},
                {"phase_kind": "profiling", "phase_name": "p",
                 "successful_request_count": 1, "error_request_count": 0,
                 "total_request_count": 1},
            ]}),
        ];
        for (index, manifest) in invalid.iter().enumerate() {
            assert_eq!(
                phase_counts_from_manifest(manifest),
                None,
                "case {index} must be invalid"
            );
        }
    }

    #[test]
    fn repair_results_phase_counts_raises_but_never_lowers() {
        // Lagging counters rise to the exported counts.
        let mut phase = serde_json::Map::new();
        assert!(repair_results_phase_counts(&mut phase, 100, 3));
        assert_eq!(
            Value::Object(phase),
            json!({
                "requestsSent": 103,
                "sendingComplete": true,
                "requestsCompleted": 103,
                "requestsErrors": 3,
                "isRequestsComplete": true,
                "recordsSuccess": 100,
                "recordsError": 3,
                "isRecordsComplete": true,
                "recordsProgressPercent": 100,
            })
        );

        // Live counters above the export are kept, verbatim.
        let mut phase = json!({
            "requestsSent": 200,
            "sendingComplete": true,
            "requestsCompleted": 200,
            "requestsErrors": 9,
            "isRequestsComplete": true,
            "recordsSuccess": 190,
            "recordsError": 9,
            "isRecordsComplete": true,
            "recordsProgressPercent": 55,
        })
        .as_object()
        .expect("object")
        .clone();
        let before = phase.clone();
        assert!(!repair_results_phase_counts(&mut phase, 100, 3));
        assert_eq!(phase, before);

        // Export counts beyond the declared target are not papered over.
        let mut phase = json!({"requestsTotal": 50})
            .as_object()
            .expect("object")
            .clone();
        assert!(!repair_results_phase_counts(&mut phase, 100, 3));
        assert_eq!(Value::Object(phase), json!({"requestsTotal": 50}));
        // ... but a matching target repairs.
        let mut phase = json!({"requestsTotal": 103})
            .as_object()
            .expect("object")
            .clone();
        assert!(repair_results_phase_counts(&mut phase, 100, 3));
        assert_eq!(phase["requestsCompleted"], json!(103));

        // recordsProgressPercent is pinned only when isRecordsComplete flips.
        let mut phase = json!({
            "requestsSent": 100,
            "sendingComplete": true,
            "requestsCompleted": 100,
            "requestsErrors": 0,
            "isRequestsComplete": true,
            "recordsSuccess": 100,
            "recordsError": 0,
            "isRecordsComplete": true,
        })
        .as_object()
        .expect("object")
        .clone();
        assert!(!repair_results_phase_counts(&mut phase, 100, 0));
        assert!(!phase.contains_key("recordsProgressPercent"));
    }

    #[test]
    fn reconcile_phases_from_manifest_repairs_named_phases_only() {
        let manifest = json!({
            "schema_version": 1,
            "phases": [{
                "phase_kind": "profiling",
                "phase_name": "main",
                "successful_request_count": 185,
                "error_request_count": 15,
                "total_request_count": 200,
            }],
        });
        let mut phases = json!({
            "warmup": {"phaseName": "warmup", "phaseKind": "warmup", "requestsCompleted": 10},
            "main": {"phaseKind": "profiling", "requestsCompleted": 190},
        })
        .as_object()
        .expect("object")
        .clone();
        assert_eq!(
            reconcile_phases_from_manifest(&mut phases, &manifest),
            Some(true)
        );
        assert_eq!(phases["main"]["requestsCompleted"], json!(200));
        assert_eq!(phases["warmup"]["requestsCompleted"], json!(10));

        // A status phaseName that disagrees with the manifest key is skipped.
        let mut phases = json!({"main": {"phaseName": "other"}})
            .as_object()
            .expect("object")
            .clone();
        assert_eq!(
            reconcile_phases_from_manifest(&mut phases, &manifest),
            Some(false)
        );
        // A non-profiling status phaseKind is skipped.
        let mut phases = json!({"main": {"phaseKind": "warmup"}})
            .as_object()
            .expect("object")
            .clone();
        assert_eq!(
            reconcile_phases_from_manifest(&mut phases, &manifest),
            Some(false)
        );
        // An invalid manifest is not a reconcile decision.
        assert_eq!(
            reconcile_phases_from_manifest(&mut phases, &json!({})),
            None
        );
    }

    #[test]
    fn select_single_results_phase_prefers_explicit_kinds() {
        // Exactly one explicit profiling phase wins.
        let phases = json!({
            "warmup": {"phaseKind": "warmup"},
            "main": {"phaseKind": "profiling"},
        })
        .as_object()
        .expect("object")
        .clone();
        assert_eq!(
            select_single_results_phase(&phases),
            Some("main".to_owned())
        );
        // Two explicit profiling phases cannot be disambiguated.
        let phases = json!({
            "a": {"phaseKind": "profiling"},
            "b": {"phaseKind": "profiling"},
        })
        .as_object()
        .expect("object")
        .clone();
        assert_eq!(select_single_results_phase(&phases), None);
        // Any other explicit kind blocks the legacy fallback.
        let phases = json!({"warmup": {"phaseKind": "warmup"}, "main": {}})
            .as_object()
            .expect("object")
            .clone();
        assert_eq!(select_single_results_phase(&phases), None);
        // A null phaseKind does not block it.
        let phases = json!({"warmup": {"phaseKind": null}, "main": {}})
            .as_object()
            .expect("object")
            .clone();
        assert_eq!(
            select_single_results_phase(&phases),
            Some("main".to_owned())
        );
        // The legacy `profiling` key wins when it is a dict.
        let phases = json!({"profiling": {"requestsCompleted": 1}, "main": {}})
            .as_object()
            .expect("object")
            .clone();
        assert_eq!(
            select_single_results_phase(&phases),
            Some("profiling".to_owned())
        );
        // ... but a non-dict `profiling` falls through to the single non-warmup entry.
        let phases = json!({"profiling": "x", "main": {"requestsCompleted": 1}})
            .as_object()
            .expect("object")
            .clone();
        assert_eq!(
            select_single_results_phase(&phases),
            Some("main".to_owned())
        );
        // Two non-warmup dicts cannot be disambiguated.
        let phases = json!({"a": {}, "b": {}})
            .as_object()
            .expect("object")
            .clone();
        assert_eq!(select_single_results_phase(&phases), None);
    }

    #[test]
    fn demote_and_capture_follow_materialization() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        let key_names = &DEFAULT_KEY_EXPORT_NAMES;
        let flags = ResultFlags {
            has_metrics: true,
            has_files: true,
            has_error: false,
            success: true,
            benchmark_failure: None,
        };
        // Claimed but absent: demoted by the standalone demotion helper.
        let demoted = demote_unmaterialized_result_files(root, key_names, &flags);
        assert!(!demoted.has_files);
        assert!(!demoted.success);
        assert!(demoted.has_metrics);
        assert_eq!(
            demote_missing_publication_artifacts(root, key_names, &flags),
            demoted
        );
        // Capture does NOT demote when nothing materialized — its `not
        // artifacts_materialized or fingerprint` guard returns the flags
        // unchanged (Python `_capture_publication_artifacts`); its demote
        // covers only the contradictory "materialized but empty fingerprint"
        // window between the two disk reads.
        let (captured, materialized, fingerprint) =
            capture_publication_artifacts(root, key_names, &flags);
        assert!(!materialized);
        assert!(fingerprint.is_empty());
        assert_eq!(captured, flags);

        // Materialized: kept, with a stable fingerprint.
        write(root, "profile_export_aiperf.json", br#"{"a": 1}"#);
        let kept = demote_unmaterialized_result_files(root, key_names, &flags);
        assert_eq!(kept, flags);
        let (captured, materialized, fingerprint) =
            capture_publication_artifacts(root, key_names, &flags);
        assert!(materialized);
        assert_eq!(captured, flags);
        assert_eq!(fingerprint.len(), 1);
        assert_eq!(fingerprint[0].name, "profile_export_aiperf.json");
    }
}
