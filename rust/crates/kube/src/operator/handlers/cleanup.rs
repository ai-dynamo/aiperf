// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Results TTL cleanup, on-delete index cleanup, and the sweep epoch reaper.
//!
//! The port of the Python AIPerf operator's cleanup handler. Three entry points:
//!
//! * [`cleanup_old_results`] — the per-AIPerfJob results TTL timer
//!   (interval/initial/idle from `RESULTS.CLEANUP_*`).
//! * [`reconcile_sweep_results`] — the daily durable-sweep-epoch reaper,
//!   driven from on-disk `aggregate.json` snapshots so
//!   retention survives the short-lived parent AIPerfSweep CR.
//! * [`on_aiperfjob_delete_index_cleanup`] — the `on_delete` companion that
//!   drops every runs-index row for a deleted AIPerfJob.
//!
//! Cleanup composes the results layout (`aiperf_results::results_layout`) and the runs
//! index (`crate::runs_index`). Availability changes are committed to the
//! apiserver under live UID/resourceVersion guards. All
//! blocking filesystem and SQLite work is offloaded with
//! `tokio::task::spawn_blocking`, exactly as the Python operator offloads with
//! `asyncio.to_thread`, so the engine's single thread never stalls on disk.
//!
//! # Clock discipline
//!
//! Age arithmetic reads the injected [`EngineClock`]: both the TTL path here
//! and the completion retention pass call
//! `aiperf_results::results_layout::enforce_retention_at` with a reference instant
//! projected from the engine clock. The Python owner reads the wall clock on
//! the same paths (`time.time()` in the results layout and `datetime.now(UTC)`
//! in the cleanup handler), so under a simulated or jumped clock the two
//! deliberately disagree — a deletion deadline follows the engine's
//! timeline, not the host's.

use std::{
    collections::BTreeSet,
    ffi::OsStr,
    path::{Path, PathBuf},
};

use crate::operator::engine::{
    clock::EngineClock,
    error::HandlerError,
    events::EventType,
    handler::{HandlerArgs, HandlerOutcome},
};
use aiperf_results::results_layout::{
    LayoutError, RetentionPolicy, enforce_retention_at, is_epoch_key, is_real_dir, job_dir,
    list_run_epochs, reconcile_latest, reconcile_sweep_latest, resolve_latest, run_dir,
};
use serde_json::Value;
use tracing::{error, info, warn};

use aiperf_core::kubernetes_contracts::status::ConditionType;

use crate::operator::handlers::{
    context::HandlerContext,
    reconcile::{
        status_builder::StatusBuilder, status_merge::merge_staged_status,
        timestamp::format_timestamp,
    },
};

/// Seconds in one day; the TTL unit throughout this module.
const SECONDS_PER_DAY: f64 = 86_400.0;

/// The current wall-clock time in seconds, from the injected clock.
fn now_seconds(clock: &EngineClock) -> f64 {
    clock.now_utc_ns() as f64 / 1e9
}

/// Whether `status.phase` names a terminal phase.
///
/// The Python owner compares with
/// `status.get("phase") not in (Phase.COMPLETED, Phase.FAILED, Phase.CANCELLED)`.
/// `Phase` is a `CaseInsensitiveStrEnum` whose `__eq__` lowercases both sides
/// and folds dashes to underscores; because the enum
/// is a `str` subclass with its own `__eq__`, Python's subclass-priority rule
/// applies that comparison even when the left operand is a plain status
/// string — `"completed" in (Phase.COMPLETED,)` is `True`. The CRD's status
/// schema is free-form (`status: {}` in `crd-aiperfjob.yaml`), so an
/// out-of-band status writer can set a differently-cased phase and the oracle
/// still reaps it. Normalize exactly like `_normalize_name` — lowercase, then
/// dashes to underscores. (The three terminal values contain no dashes, so
/// the folding can never manufacture a match; it is kept so the predicate
/// stays the oracle's verbatim rule.)
fn is_terminal_phase(phase: &str) -> bool {
    let normalized = phase.to_lowercase().replace('-', "_");
    matches!(normalized.as_str(), "completed" | "failed" | "cancelled")
}

/// The `status` stanza of the handler body as an object, empty when absent.
fn status_map(args: &HandlerArgs) -> serde_json::Map<String, Value> {
    args.status()
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default()
}

/// Python's `Path.resolve(strict=False)`: canonicalize the deepest existing
/// ancestor, then fold the not-yet-existing remainder lexically. A plain
/// `Path::canonicalize` fails on absent paths, which would refuse the guard
/// for a results directory that is already gone — the Python guard still
/// evaluates those, so a stale-but-inside path stays a no-op rather than an
/// error-logged refusal on every timer tick.
fn resolve_lenient(path: &Path) -> PathBuf {
    let mut missing: Vec<std::ffi::OsString> = Vec::new();
    let mut cursor = path.to_path_buf();
    loop {
        if let Ok(base) = cursor.canonicalize() {
            let mut resolved = base;
            for component in missing.iter().rev() {
                if component == ".." {
                    resolved.pop();
                } else if component != "." {
                    resolved.push(component);
                }
            }
            return resolved;
        }
        // `components()` rather than `file_name()`/`parent()`: `file_name()`
        // returns `None` for a path ending in `..`, so the walk would stop at
        // the first `..` and return a path that still contains it instead of
        // folding it into the missing tail.
        match cursor.components().next_back() {
            Some(std::path::Component::Normal(name)) => {
                missing.push(name.to_owned());
                cursor.pop();
            }
            Some(std::path::Component::ParentDir) => {
                missing.push(std::ffi::OsString::from(".."));
                cursor.pop();
            }
            Some(std::path::Component::CurDir) => {
                cursor.pop();
            }
            // A root, a prefix, or an empty path that does not canonicalize
            // resolves to itself.
            _ => return cursor,
        }
    }
}

/// The TTL timer handler.
///
/// Runs for terminal phases only — Failed jobs can leave partial artifacts
/// that would otherwise leak forever. The path guard refuses anything outside
/// the results root before any deletion is considered.
pub async fn cleanup_old_results(ctx: &HandlerContext, args: HandlerArgs) -> HandlerOutcome {
    let status = status_map(&args);
    let Some(phase) = status.get("phase").and_then(Value::as_str) else {
        return Ok(None);
    };
    if !is_terminal_phase(phase) {
        return Ok(None);
    }

    // `status.get("resultsTtlDays", default)`: an absent key takes the
    // operator default. The status schema is free-form (`status: {}`), so a
    // present value is whatever an out-of-band writer left, and Python's
    // `ttl_days <= 0` comparison accepts any int or float — a float like 7.0
    // proceeds — plus `True`/`False` as 1/0 (bool subclasses int). Only a
    // null or string raises TypeError there, which kopf surfaces as an
    // unexpected handler failure. Mirror that: numbers and bools proceed as
    // f64; anything else is an unexpected failure, not a silent default.
    let ttl_days: f64 = match status.get("resultsTtlDays") {
        None => ctx.config().results.ttl_days as f64,
        Some(value) => {
            let number = value
                .as_f64()
                .or_else(|| value.as_bool().map(|flag| if flag { 1.0 } else { 0.0 }));
            match number {
                Some(ttl) => ttl,
                None => {
                    return Err(HandlerError::unexpected(format!(
                        "status.resultsTtlDays is not a number: {value}"
                    )));
                }
            }
        }
    };
    let Some(results_path) = status.get("resultsPath").and_then(Value::as_str) else {
        return Ok(None);
    };
    if results_path.is_empty() {
        return Ok(None);
    }

    let job_id = status
        .get("jobId")
        .and_then(Value::as_str)
        .unwrap_or_else(|| args.name())
        .to_owned();
    let base = ctx.results_dir().to_path_buf();
    let results_dir = PathBuf::from(results_path);
    // Path-traversal guard: the status field is cluster
    // data, not proof the path is ours. Containment is checked against the
    // RESOLVED paths, never lexically: a symlinked job directory
    // (`<base>/<ns>/<job>` pointing outside the root) satisfies a lexical
    // prefix check while the deletion lands outside the results root.
    //
    // The resolution reads the filesystem, so it runs on the blocking pool
    // with the layout classification: a stalled results PVC must not block
    // the engine's single thread.
    let namespace = args.namespace().map(str::to_owned);
    let verdict = {
        let (base, results_dir) = (base.clone(), results_dir.clone());
        let (namespace, job_id) = (namespace.clone(), job_id.clone());
        tokio::task::spawn_blocking(move || {
            classify_result_path(&base, &results_dir, namespace.as_deref(), &job_id)
        })
        .await
    };
    let verdict = match verdict {
        Ok(verdict) => verdict,
        Err(join) => {
            warn!(job_id, %join, "results path resolution task did not complete");
            return Ok(None);
        }
    };
    let deleted_current = match verdict {
        PathVerdict::OutsideRoot => {
            error!(
                results_dir = %results_dir.display(),
                results_root = %base.display(),
                "results path is outside RESULTS_DIR, skipping cleanup"
            );
            return Ok(None);
        }
        PathVerdict::SharedAncestor => {
            error!(
                results_dir = %results_dir.display(),
                results_root = %base.display(),
                "results path is the results root or a shared namespace/job directory, skipping cleanup"
            );
            return Ok(None);
        }
        _ if ttl_days <= 0.0 => false, // 0 = never delete, not never observe.
        PathVerdict::Epoch => {
            let Some(namespace) = namespace.as_deref() else {
                return Ok(None);
            };
            let deleted = cleanup_expired_epochs(ctx, &args, namespace, &job_id, ttl_days).await;
            results_dir
                .file_name()
                .and_then(OsStr::to_str)
                .is_some_and(|epoch| deleted.iter().any(|deleted| deleted == epoch))
        }
        PathVerdict::Legacy => {
            cleanup_legacy_result(
                ctx,
                &args,
                &results_dir,
                namespace.as_deref(),
                &job_id,
                ttl_days,
            )
            .await
        }
    };
    if results_path_is_missing(&results_dir).await {
        let (reason, message) = if deleted_current {
            (
                "ResultsCleaned",
                "Stored results directory was deleted by the results retention policy",
            )
        } else {
            (
                "ResultsMissing",
                "Stored results directory is missing; deletion cause was not established by this cleanup pass",
            )
        };
        record_unavailable_results(ctx, &args, reason, message, !deleted_current).await;
    }
    Ok(None)
}

/// Only a definite absence changes availability; permission and storage I/O
/// errors are not evidence that artifacts were deleted.
async fn results_path_is_missing(path: &Path) -> bool {
    let path = path.to_path_buf();
    tokio::task::spawn_blocking(move || {
        std::fs::symlink_metadata(path)
            .is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound)
    })
    .await
    .unwrap_or(false)
}

/// Demote a previously published availability claim without rewriting the
/// benchmark's terminal outcome or foreign conditions. Missing storage is an
/// observation, not proof that JobSet TTL or results retention deleted it.
async fn record_unavailable_results(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    reason: &str,
    message: &str,
    post_event: bool,
) {
    // Keep the confirmed deletion fact in this invocation across conflicts.
    // Returning a retry to the engine would rerun filesystem cleanup and lose
    // that evidence, mislabelling our own deletion as an external loss.
    for _ in 0..3 {
        match try_record_unavailable_results(ctx, args, reason, message, post_event).await {
            Ok(true) => return,
            Ok(false) => {}
            Err(error) => warn!(%error, "results availability publication attempt failed"),
        }
    }
    let (event_reason, message) = if reason == "ResultsCleaned" {
        (
            "ResultsAvailabilityUpdateFailed",
            "Results retention deleted the published epoch, but its availability status update could not be applied after three attempts",
        )
    } else {
        (
            "ResultsMissingUpdateFailed",
            "The published results directory is missing, but its availability status update could not be applied after three attempts; deletion cause is unconfirmed",
        )
    };
    args.events
        .post(&args.body, EventType::Warning, event_reason, message);
}

/// One fresh read and conditional write. False means a conflict; true means
/// committed or abandoned because the original identity/claim no longer applies.
async fn try_record_unavailable_results(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    reason: &str,
    message: &str,
    post_event: bool,
) -> Result<bool, HandlerError> {
    if !StatusBuilder::new(args.status())
        .conditions()
        .is_true(ConditionType::ResultsAvailable)
    {
        return Ok(true);
    }
    let (Some(namespace), Some(uid)) = (args.namespace(), args.uid()) else {
        return Ok(true);
    };
    let live = match crate::operator::handlers::identity::current_aiperfjob_body(
        ctx,
        namespace,
        args.name(),
        Some(uid),
    )
    .await
    {
        Ok(Some(live)) => live,
        Ok(None) | Err(crate::operator::handlers::identity::IdentityError::Stale(_)) => {
            return Ok(true);
        }
        Err(crate::operator::handlers::identity::IdentityError::Retry(error)) => return Err(error),
    };
    let live_status = live.get("status");
    if live_status.and_then(|status| status.get("resultsPath"))
        != args.status().and_then(|status| status.get("resultsPath"))
        || !live_status
            .and_then(|status| status.get("phase"))
            .and_then(Value::as_str)
            .is_some_and(is_terminal_phase)
    {
        return Ok(true);
    }
    let mut builder = StatusBuilder::new(live_status);
    if !builder
        .conditions()
        .is_true(ConditionType::ResultsAvailable)
    {
        return Ok(true);
    }
    let Some(resource_version) = live
        .pointer("/metadata/resourceVersion")
        .and_then(Value::as_str)
    else {
        return Ok(false);
    };
    let now = format_timestamp(chrono::DateTime::from_timestamp_nanos(
        ctx.clock().now_utc_ns(),
    ));
    builder
        .conditions_mut()
        .set_false(ConditionType::ResultsAvailable, reason, message, &now);
    let mut status = serde_json::Map::new();
    if let Some(conditions) = live_status.and_then(|status| status.get("conditions")) {
        status.insert("conditions".to_owned(), conditions.clone());
    }
    if let Value::Object(overlay) = builder.finalize(&now) {
        merge_staged_status(&mut status, overlay);
    }
    let resource = kube::api::ApiResource::from_gvk_with_plural(
        &kube::core::GroupVersionKind::gvk("aiperf.nvidia.com", "v1alpha1", "AIPerfJob"),
        "aiperfjobs",
    );
    let api: kube::Api<kube::api::DynamicObject> =
        kube::Api::namespaced_with(ctx.client().clone(), namespace, &resource);
    let operations = serde_json::json!([
        {"op":"test", "path":"/metadata/uid", "value":uid},
        {"op":"test", "path":"/metadata/resourceVersion", "value":resource_version},
        {"op":"add", "path":"/status/conditions", "value":status.remove("conditions")}
    ]);
    let operations: json_patch::Patch = serde_json::from_value(operations)
        .map_err(|error| HandlerError::unexpected(format!("results condition patch: {error}")))?;
    match api
        .patch_status(
            args.name(),
            &kube::api::PatchParams::default(),
            &kube::api::Patch::<Value>::Json(operations),
        )
        .await
    {
        Ok(_) => {}
        Err(kube::Error::Api(response)) if response.code == 404 => return Ok(true),
        Err(kube::Error::Api(response)) if response.code == 409 || response.code == 422 => {
            return Ok(false);
        }
        Err(error) => {
            return Err(HandlerError::temporary(
                format!("could not publish results availability: {error}"),
                std::time::Duration::from_secs_f64(
                    ctx.config().reconcile.state_retry_delay_seconds,
                ),
            ));
        }
    }
    if post_event {
        args.events.post(&live, EventType::Warning, reason, message);
    }
    Ok(true)
}

/// The resolved-guard verdict for one `status.resultsPath`.
enum PathVerdict {
    /// Resolves outside the results root: refused before any deletion.
    OutsideRoot,
    /// The root itself or a namespace/job directory shared by other runs.
    SharedAncestor,
    /// The canonical `<base>/<ns>/<job>/<epoch>` layout.
    Epoch,
    /// A pre-epoch-layout result directory inside the root.
    Legacy,
}

fn classify_result_path(
    base: &Path,
    results_dir: &Path,
    namespace: Option<&str>,
    job_id: &str,
) -> PathVerdict {
    let resolved_base = resolve_lenient(base);
    let resolved = resolve_lenient(results_dir);
    if resolved.strip_prefix(&resolved_base).is_err() {
        return PathVerdict::OutsideRoot;
    }
    if resolved == resolved_base
        || namespace.is_some_and(|namespace| {
            resolved == resolve_lenient(&base.join(namespace))
                || resolved == resolve_lenient(&base.join(namespace).join("sweeps"))
                || (resolved == resolve_lenient(&base.join(namespace).join(job_id))
                    && list_run_epochs(base, namespace, job_id)
                        .is_ok_and(|epochs| !epochs.is_empty()))
        })
    {
        return PathVerdict::SharedAncestor;
    }
    match namespace {
        Some(namespace) if is_epoch_result_path(base, results_dir, namespace, job_id) => {
            PathVerdict::Epoch
        }
        _ => PathVerdict::Legacy,
    }
}

/// Whether `results_dir` names the canonical `<base>/<ns>/<job>/<epoch>`
/// layout.
fn is_epoch_result_path(base: &Path, results_dir: &Path, namespace: &str, job_id: &str) -> bool {
    let Some(name) = results_dir.file_name().and_then(OsStr::to_str) else {
        return false;
    };
    if !is_epoch_key(name) {
        return false;
    }
    let expected_job_dir = job_dir(base, namespace, job_id);
    let parent = results_dir.parent().unwrap_or_else(|| Path::new(""));
    resolve_lenient(parent) == resolve_lenient(&expected_job_dir)
}

/// The flat-layout (non-epoch) TTL path.
///
/// `ttl_days` stays a float end to end: Python compares
/// `age_days > ttl_days` with whatever number the status carried.
async fn cleanup_legacy_result(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    results_dir: &Path,
    namespace: Option<&str>,
    job_id: &str,
    ttl_days: f64,
) -> bool {
    let now = now_seconds(ctx.clock());
    let dir = results_dir.to_path_buf();
    // exists/stat/rmtree share one blocking task: the engine's single thread
    // never touches the results volume.
    let outcome = tokio::task::spawn_blocking(move || -> Result<Option<f64>, std::io::Error> {
        if !dir.exists() {
            return Ok(None);
        }
        let mtime = dir
            .metadata()?
            .modified()?
            .duration_since(std::time::SystemTime::UNIX_EPOCH)
            .map(|duration| duration.as_secs_f64())
            .unwrap_or(0.0);
        let age_days = (now - mtime) / SECONDS_PER_DAY;
        if age_days > ttl_days {
            std::fs::remove_dir_all(&dir)?;
        }
        Ok(Some(age_days))
    })
    .await;
    let age_days = match outcome {
        Ok(Ok(Some(age_days))) => age_days,
        Ok(Ok(None)) => return false,
        Ok(Err(error)) => {
            warn!(job_id, %error, "failed to clean up results");
            return false;
        }
        Err(join) => {
            warn!(job_id, %join, "results cleanup task did not complete");
            return false;
        }
    };
    if age_days <= ttl_days {
        return false;
    }
    // Python int(): truncation toward zero.
    let age_days_int = age_days as i64;
    info!(job_id, age_days = age_days_int, "cleaned up old results");
    args.events.post(
        &args.body,
        EventType::Normal,
        "ResultsCleaned",
        &format!("Cleaned up results for {job_id} (age: {age_days_int} days)"),
    );
    if let Some(namespace) = namespace {
        let index = ctx.index_handle();
        let (namespace, job_id, epoch) = (
            namespace.to_owned(),
            job_id.to_owned(),
            results_dir
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default(),
        );
        let dropped =
            tokio::task::spawn_blocking(move || index.delete_run(&namespace, &job_id, &epoch))
                .await;
        match dropped {
            Ok(Ok(())) => {}
            Ok(Err(error)) => warn!(%error, "runs_index.delete_run failed during legacy cleanup"),
            Err(join) => warn!(%join, "runs_index.delete_run task did not complete"),
        }
    }
    true
}

/// The epoch-layout TTL path: reap every expired epoch,
/// then bring the disk pointer and the index back into agreement.
async fn cleanup_expired_epochs(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    namespace: &str,
    job_id: &str,
    ttl_days: f64,
) -> Vec<String> {
    let base = ctx.results_dir().to_path_buf();
    let ages = {
        let base = base.clone();
        let (namespace, job_id) = (namespace.to_owned(), job_id.to_owned());
        let now = now_seconds(ctx.clock());
        tokio::task::spawn_blocking(move || epoch_ages(&base, &namespace, &job_id, now))
            .await
            .unwrap_or_default()
    };

    let deleted = {
        let base = base.clone();
        let (namespace, job_id) = (namespace.to_owned(), job_id.to_owned());
        // The age policy is a deletion deadline, so the reference instant comes
        // from the injected clock rather than `SystemTime::now`. Reading the
        // wall clock here would reap epochs that are young on the engine's
        // timeline whenever the two disagree — under a simulated clock, or
        // across a wall-clock jump.
        let now = std::time::SystemTime::UNIX_EPOCH
            + std::time::Duration::from_nanos(u64::try_from(ctx.clock().now_utc_ns()).unwrap_or(0));
        tokio::task::spawn_blocking(move || {
            enforce_retention_at(
                &base,
                &namespace,
                &job_id,
                &RetentionPolicy {
                    keep: 0,
                    protect_epoch: None,
                    // Python passes the status value through and compares
                    // `age_seconds > ttl_days * 86400` with the float as-is;
                    // the retention policy works in whole days, so round UP —
                    // reaping later than the oracle is fail-safe for a
                    // deletion, reaping earlier is not. Integral values (the
                    // only in-contract spelling) convert exactly, and the
                    // caller has already returned for `ttl_days <= 0`.
                    retain_days: ttl_days.ceil() as u64,
                    dry_run: false,
                },
                now,
            )
        })
        .await
    };
    let deleted = match deleted {
        Ok(Ok(deleted)) => deleted,
        Ok(Err(error)) => {
            warn!(job_id, %error, "failed to clean up results");
            return Vec::new();
        }
        Err(join) => {
            warn!(job_id, %join, "retention task did not complete");
            return Vec::new();
        }
    };

    let (latest_resolved, latest) = reconcile_disk_latest(&base, namespace, job_id).await;
    delete_index_rows(ctx, namespace, job_id, &deleted).await;
    if latest_resolved {
        reconcile_index_latest(ctx, namespace, job_id, latest.as_deref()).await;
    }

    if !deleted.is_empty() {
        // `max((ages.get(epoch, ttl_days) for epoch in deleted), default=ttl_days)`.
        // The age map is integers; a float status TTL only reaches the
        // fallback when a deleted epoch could not be statted, and truncates
        // there like the flat-layout path's `int(age_days)`.
        let max_age = deleted
            .iter()
            .map(|epoch| ages.get(epoch).copied().unwrap_or(ttl_days as i64))
            .max()
            .unwrap_or(ttl_days as i64);
        info!(
            job_id,
            deleted = deleted.len(),
            max_age,
            "cleaned up old result epochs"
        );
        args.events.post(
            &args.body,
            EventType::Normal,
            "ResultsCleaned",
            &format!("Cleaned up results for {job_id} (age: {max_age} days)"),
        );
    }
    deleted
}

/// Epoch ages captured before deletion, for an accurate cleanup event.
fn epoch_ages(
    base: &Path,
    namespace: &str,
    job_id: &str,
    now: f64,
) -> std::collections::HashMap<String, i64> {
    let root = job_dir(base, namespace, job_id);
    let mut ages = std::collections::HashMap::new();
    let Ok(epochs) = list_run_epochs(base, namespace, job_id) else {
        return ages;
    };
    for epoch in epochs {
        let Ok(mtime) = root
            .join(&epoch)
            .metadata()
            .and_then(|metadata| metadata.modified())
        else {
            continue;
        };
        let mtime = mtime
            .duration_since(std::time::SystemTime::UNIX_EPOCH)
            .map(|duration| duration.as_secs_f64())
            .unwrap_or(0.0);
        ages.insert(epoch, ((now - mtime) / SECONDS_PER_DAY) as i64);
    }
    ages
}

/// Resolve a valid pointer or repair it, returning whether resolution
/// succeeded.
async fn reconcile_disk_latest(
    base: &Path,
    namespace: &str,
    job_id: &str,
) -> (bool, Option<String>) {
    let current = {
        let (base, namespace, job_id) =
            (base.to_path_buf(), namespace.to_owned(), job_id.to_owned());
        tokio::task::spawn_blocking(move || valid_latest_epoch(&base, &namespace, &job_id))
            .await
            .unwrap_or(None)
    };
    if current.is_some() {
        return (true, current);
    }
    let (base, namespace, job_id) = (base.to_path_buf(), namespace.to_owned(), job_id.to_owned());
    let logged_job_id = job_id.clone();
    match tokio::task::spawn_blocking(move || reconcile_latest(&base, &namespace, &job_id)).await {
        Ok(Ok(latest)) => (true, latest),
        Ok(Err(error)) => {
            warn!(job_id = logged_job_id, %error, "failed to reconcile latest results");
            (false, None)
        }
        Err(join) => {
            warn!(job_id = logged_job_id, %join, "latest-results reconcile task did not complete");
            (false, None)
        }
    }
}

/// The pointer epoch only when its run directory survives.
fn valid_latest_epoch(base: &Path, namespace: &str, job_id: &str) -> Option<String> {
    let current = resolve_latest(base, namespace, job_id).ok()??;
    if !is_epoch_key(&current) {
        return None;
    }
    run_dir(base, namespace, job_id, &current)
        .is_dir()
        .then_some(current)
}

/// Best-effort drop of every index row whose result directory was removed.
async fn delete_index_rows(
    ctx: &HandlerContext,
    namespace: &str,
    job_id: &str,
    deleted: &[String],
) {
    for epoch in deleted {
        let index = ctx.index_handle();
        let (namespace, job_id, epoch) = (namespace.to_owned(), job_id.to_owned(), epoch.clone());
        let logged_epoch = epoch.clone();
        let outcome =
            tokio::task::spawn_blocking(move || index.delete_run(&namespace, &job_id, &epoch))
                .await;
        match outcome {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                warn!(%error, epoch = logged_epoch, "runs_index.delete_run failed during TTL cleanup")
            }
            Err(join) => {
                warn!(%join, epoch = logged_epoch, "runs_index.delete_run task did not complete")
            }
        }
    }
}

/// Mirror a successfully reconciled disk pointer into the runs index.
async fn reconcile_index_latest(
    ctx: &HandlerContext,
    namespace: &str,
    job_id: &str,
    latest: Option<&str>,
) {
    let index = ctx.index_handle();
    let (namespace, job_id, latest) = (
        namespace.to_owned(),
        job_id.to_owned(),
        latest.map(str::to_owned),
    );
    let outcome = tokio::task::spawn_blocking(move || match &latest {
        Some(latest) => index.set_latest(&namespace, &job_id, latest),
        None => index.clear_latest(&namespace, &job_id),
    })
    .await;
    match outcome {
        Ok(Ok(())) => {}
        Ok(Err(error)) => warn!(%error, "runs_index latest reconciliation failed"),
        Err(join) => warn!(%join, "runs_index latest reconciliation task did not complete"),
    }
}

fn expired_sample_or_report(
    outcome: Result<Vec<(String, String, PathBuf)>, tokio::task::JoinError>,
) -> Vec<(String, String, PathBuf)> {
    // A failed sample deletes nothing in this pass. Continue with latest-pointer
    // reconciliation, and let the periodic retention pass retry expiration.
    outcome.unwrap_or_else(|join| {
        warn!(%join, "sweep epoch expiration sampling task did not complete; retrying next cycle");
        Vec::new()
    })
}

/// Reap expired durable sweep epochs without relying on a parent CR.
///
/// Each archive carries its own `specSnapshot.resultsTtlDays`; missing or
/// legacy snapshots use the operator default, so the policy remains available
/// after Kubernetes has deleted the short-lived parent resource.
///
/// # Errors
///
/// A failure to walk the results root propagates; per-epoch failures are
/// logged and skipped so one bad PVC entry never blocks the pass.
pub async fn reconcile_sweep_results(ctx: &HandlerContext) -> Result<(), LayoutError> {
    let base = ctx.results_dir().to_path_buf();
    let now = now_seconds(ctx.clock());
    let epochs = {
        let base = base.clone();
        tokio::task::spawn_blocking(move || sweep_epoch_dirs(&base)).await
    };
    let epochs = match epochs {
        Ok(Ok(epochs)) => epochs,
        Ok(Err(error)) => return Err(error),
        Err(join) => {
            warn!(%join, "sweep epoch walk task did not complete");
            return Ok(());
        }
    };
    let sweep_roots: BTreeSet<(String, String)> = epochs
        .iter()
        .map(|(namespace, sweep_name, _)| (namespace.clone(), sweep_name.clone()))
        .collect();
    let default_ttl = ctx.config().results.ttl_days;
    // Sample every epoch's TTL and mtime in ONE blocking task rather than per
    // epoch on the engine's single thread. Each sample reads `aggregate.json`
    // and stats the directory, so a slow or large archive on a network PVC
    // would otherwise stall every object's handlers, not just this sweep.
    let expired = {
        let epochs = epochs.clone();
        tokio::task::spawn_blocking(move || {
            epochs
                .into_iter()
                .filter(|(_, _, epoch_dir)| {
                    let ttl_days = sweep_results_ttl_days(epoch_dir, default_ttl);
                    ttl_days > 0 && sweep_epoch_expired(epoch_dir, ttl_days, now)
                })
                .collect()
        })
        .await
    };
    let expired = expired_sample_or_report(expired);
    for (namespace, sweep_name, epoch_dir) in &expired {
        let removed = {
            let epoch_dir = epoch_dir.clone();
            tokio::task::spawn_blocking(move || std::fs::remove_dir_all(&epoch_dir)).await
        };
        match removed {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                warn!(
                    namespace,
                    sweep_name,
                    epoch = epoch_dir
                        .file_name()
                        .map(|name| name.to_string_lossy().into_owned())
                        .unwrap_or_default(),
                    %error,
                    "failed to clean up sweep results"
                );
                continue;
            }
            Err(join) => {
                warn!(%join, "sweep epoch removal task did not complete");
                continue;
            }
        }
        let index = ctx.index_handle();
        let (namespace, sweep_name, epoch) = (
            namespace.clone(),
            sweep_name.clone(),
            epoch_dir
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default(),
        );
        let outcome = tokio::task::spawn_blocking(move || {
            index.delete_sweep_epoch(&namespace, &sweep_name, &epoch)
        })
        .await;
        match outcome {
            Ok(Ok(())) => {}
            Ok(Err(error)) => warn!(%error, "runs_index.delete_sweep_epoch failed"),
            Err(join) => warn!(%join, "runs_index.delete_sweep_epoch task did not complete"),
        }
    }
    for (namespace, sweep_name) in sweep_roots {
        let base = base.clone();
        let outcome = tokio::task::spawn_blocking(move || {
            reconcile_sweep_latest(&base, &namespace, &sweep_name)
        })
        .await;
        match outcome {
            Ok(Ok(_)) => {}
            Ok(Err(error)) => warn!(%error, "failed to reconcile sweep latest pointer"),
            Err(join) => warn!(%join, "sweep latest reconcile task did not complete"),
        }
    }
    Ok(())
}

fn sorted_entry_paths(
    directory: &Path,
    entries: impl IntoIterator<Item = std::io::Result<std::fs::DirEntry>>,
) -> Vec<PathBuf> {
    // Report and skip only the failed entry: aborting the walk would strand
    // unrelated sweeps. The next retention pass retries the affected directory.
    let mut paths: Vec<PathBuf> = entries
        .into_iter()
        .filter_map(|entry| match entry {
            Ok(entry) => Some(entry),
            Err(error) => {
                warn!(directory = %directory.display(), %error, "failed to read sweep results directory entry; skipping it");
                None
            }
        })
        .map(|entry| entry.path())
        .collect();
    paths.sort_by_key(|path| path.file_name().map(|name| name.to_owned()));
    paths
}

fn read_sorted_entry_paths(directory: &Path) -> Result<Vec<PathBuf>, LayoutError> {
    Ok(sorted_entry_paths(directory, std::fs::read_dir(directory)?))
}

/// Discover canonical durable sweep epoch directories deterministically:
/// `<base>/<ns>/sweeps/<sweep>/<epoch>`,
/// sorted by name at every level.
///
/// The walk refuses symlinked directories at every level via
/// [`is_real_dir`] — deliberate hardening over the Python owner, whose walk
/// follows symlinks. The per-job retention walk
/// (`aiperf_results::results_layout::enforce_retention_at`) shares the same predicate,
/// so the two deletion walks never disagree about the same tree.
fn sweep_epoch_dirs(base: &Path) -> Result<Vec<(String, String, PathBuf)>, LayoutError> {
    let mut found = Vec::new();
    if !base.is_dir() {
        return Ok(found);
    }
    // The results root as it really is, so every candidate can be proven to be
    // inside it. `is_dir`/`read_dir` follow symlinks, so an ancestor that is a
    // symlink out of the root yields a path that still *looks* contained while
    // `remove_dir_all` deletes the external target.
    let root = resolve_lenient(base);
    let namespaces = read_sorted_entry_paths(base)?;
    for namespace_dir in namespaces {
        let sweeps_dir = namespace_dir.join("sweeps");
        if !is_real_dir(&namespace_dir) || !is_real_dir(&sweeps_dir) {
            continue;
        }
        let sweeps = read_sorted_entry_paths(&sweeps_dir)?;
        for sweep_dir in sweeps {
            if !is_real_dir(&sweep_dir) {
                continue;
            }
            let epochs = read_sorted_entry_paths(&sweep_dir)?;
            for epoch_dir in epochs {
                let name = epoch_dir
                    .file_name()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_default();
                // A real directory, and one that still resolves inside the
                // root. The leaf check alone is not enough — the escape is at
                // an ANCESTOR — but it is the last place a symlink can be
                // introduced, so both are checked.
                if is_real_dir(&epoch_dir)
                    && is_epoch_key(&name)
                    && resolve_lenient(&epoch_dir).starts_with(&root)
                {
                    found.push((
                        namespace_dir
                            .file_name()
                            .map(|name| name.to_string_lossy().into_owned())
                            .unwrap_or_default(),
                        sweep_dir
                            .file_name()
                            .map(|name| name.to_string_lossy().into_owned())
                            .unwrap_or_default(),
                        epoch_dir,
                    ));
                }
            }
        }
    }
    Ok(found)
}

/// An epoch's durable TTL, falling back to the operator default:
/// `specSnapshot.resultsTtlDays` (or the snake_case
/// key) must be a non-negative integer — a bool or anything else
/// falls back, matching Python's `isinstance(value, bool) or not
/// isinstance(value, int)` refusal. An oversized archive is not a legacy
/// snapshot: its TTL is zero, so retention permanently skips it.
fn sweep_results_ttl_days(epoch_dir: &Path, fallback: i64) -> i64 {
    let raw = match aiperf_results::results_layout::read_bounded_archive(
        &epoch_dir.join("aggregate.json"),
    ) {
        Ok(raw) => raw,
        // An oversized snapshot has no trustworthy TTL. Preserve the epoch
        // permanently rather than deleting it under the operator default.
        Err(error @ aiperf_results::results_layout::LayoutError::ArchiveTooLarge(_)) => {
            warn!(
                epoch_dir = %epoch_dir.display(),
                %error,
                "sweep aggregate exceeds the archive bound; retention preserves this epoch permanently"
            );
            return 0;
        }
        Err(_) => return fallback,
    };
    let Ok(doc) = serde_json::from_slice::<Value>(&raw) else {
        return fallback;
    };
    let Some(snapshot) = doc.get("specSnapshot").and_then(Value::as_object) else {
        return fallback;
    };
    let value = snapshot
        .get("resultsTtlDays")
        .or_else(|| snapshot.get("results_ttl_days"));
    match value {
        // JSON booleans are Python bools, which fail the isinstance check.
        Some(Value::Bool(_)) => fallback,
        Some(value) => value.as_i64().filter(|ttl| *ttl >= 0).unwrap_or(fallback),
        None => fallback,
    }
}

/// Whether the archive directory is older than its TTL.
/// A stat failure reads as not-expired, as in Python.
fn sweep_epoch_expired(epoch_dir: &Path, ttl_days: i64, now: f64) -> bool {
    let Ok(mtime) = epoch_dir
        .metadata()
        .and_then(|metadata| metadata.modified())
    else {
        return false;
    };
    let mtime = mtime
        .duration_since(std::time::SystemTime::UNIX_EPOCH)
        .map(|duration| duration.as_secs_f64())
        .unwrap_or(0.0);
    now - mtime > ttl_days as f64 * SECONDS_PER_DAY
}

/// Drop every index row for a deleted AIPerfJob.
///
/// Wired from `lifecycle::on_delete`. The delete handler does not touch disk
/// (results retention is independent of CR lifecycle), but the index entries
/// become orphaned when the CR is gone. Walks every epoch dir on disk plus
/// every index row and drops matching rows; missing-on-both is a no-op.
///
/// Best-effort: any failure logs and swallows so `on_delete` remains fast.
pub async fn on_aiperfjob_delete_index_cleanup(
    ctx: &HandlerContext,
    namespace: &str,
    name: &str,
    status: Option<&Value>,
) {
    let job_id = status
        .and_then(|status| status.get("jobId"))
        .and_then(Value::as_str)
        .unwrap_or(name)
        .to_owned();
    let base = ctx.results_dir().to_path_buf();
    let mut epochs: BTreeSet<String> = BTreeSet::new();
    {
        let (base, namespace, job_id) = (base.clone(), namespace.to_owned(), job_id.clone());
        let (logged_namespace, logged_job_id) = (namespace.clone(), job_id.clone());
        let listed =
            tokio::task::spawn_blocking(move || list_run_epochs(&base, &namespace, &job_id)).await;
        match listed {
            Ok(Ok(list)) => epochs.extend(list),
            Ok(Err(error)) => {
                warn!(namespace = logged_namespace, job_id = logged_job_id, %error, "list_run_epochs failed during on_delete")
            }
            Err(join) => warn!(%join, "list_run_epochs task did not complete"),
        }
    }
    {
        let index = ctx.index_handle();
        let (namespace, job_id) = (namespace.to_owned(), job_id.clone());
        let rows =
            tokio::task::spawn_blocking(move || index.list_runs_for_job(&namespace, &job_id)).await;
        match rows {
            Ok(Ok(rows)) => epochs.extend(rows.into_iter().map(|row| row.epoch)),
            Ok(Err(error)) => warn!(%error, "runs_index.list_runs_for_job failed"),
            Err(join) => warn!(%join, "runs_index.list_runs_for_job task did not complete"),
        }
    }
    for epoch in epochs {
        let index = ctx.index_handle();
        let (namespace, job_id) = (namespace.to_owned(), job_id.clone());
        let outcome =
            tokio::task::spawn_blocking(move || index.delete_run(&namespace, &job_id, &epoch))
                .await;
        match outcome {
            Ok(Ok(())) => {}
            Ok(Err(error)) => warn!(%error, "runs_index.delete_run failed during on_delete"),
            Err(join) => warn!(%join, "runs_index.delete_run task did not complete"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terminal_phase_matching_is_case_insensitive_like_the_python_owner() {
        // The oracle's `in (Phase.COMPLETED, ...)` compares through
        // `CaseInsensitiveStrEnum.__eq__`, which lowercases both sides even
        // for a plain status string — every casing of
        // a terminal phase is terminal.
        for terminal in [
            "Completed",
            "completed",
            "COMPLETED",
            "cOmPlEtEd",
            "Failed",
            "failed",
            "FAILED",
            "Cancelled",
            "cancelled",
            "CANCELLED",
        ] {
            assert!(is_terminal_phase(terminal), "{terminal}");
        }
        // Case folding is the whole rule: a dash or extra whitespace never
        // normalizes onto a terminal value, and live phases stay live.
        for non_terminal in [
            "Running",
            "running",
            "Pending",
            "",
            "com-pleted",
            "com_pleted",
            " completed",
            "completed ",
        ] {
            assert!(!is_terminal_phase(non_terminal), "{non_terminal}");
        }
    }

    #[test]
    fn an_oversized_sweep_archive_is_permanently_preserved_not_defaulted() {
        let dir = tempfile::tempdir().expect("tempdir");
        let epoch = dir.path().join("1714000000");
        std::fs::create_dir_all(&epoch).expect("mkdir");
        let aggregate = epoch.join("aggregate.json");
        let file = std::fs::File::create(&aggregate).expect("create aggregate");
        file.set_len(aiperf_results::results_layout::MAX_SWEEP_ARCHIVE_BYTES + 1)
            .expect("grow aggregate");
        assert_eq!(sweep_results_ttl_days(&epoch, 30), 0);
    }

    #[test]
    fn legacy_cleanup_refuses_root_and_shared_ancestor_paths() {
        let base = tempfile::tempdir().expect("tempdir");
        let namespace = "bench";
        let job = "job";
        let epoch = "1714000000";
        std::fs::create_dir_all(base.path().join(namespace).join(job).join(epoch))
            .expect("epoch directory");
        for shared in [
            base.path().to_path_buf(),
            base.path().join(namespace),
            base.path().join(namespace).join("sweeps"),
            base.path().join(namespace).join(job),
        ] {
            assert!(matches!(
                classify_result_path(base.path(), &shared, Some(namespace), job),
                PathVerdict::SharedAncestor
            ));
        }
        assert!(matches!(
            classify_result_path(
                base.path(),
                &base.path().join(namespace).join(job).join(epoch),
                Some(namespace),
                job
            ),
            PathVerdict::Epoch
        ));
        for legacy in ["legacy", "legacy-job"] {
            assert!(matches!(
                classify_result_path(base.path(), &base.path().join(legacy), Some(namespace), job),
                PathVerdict::Legacy
            ));
        }
        assert!(
            matches!(
                classify_result_path(
                    base.path(),
                    &base.path().join(namespace).join("legacy-job"),
                    Some(namespace),
                    "legacy-job"
                ),
                PathVerdict::Legacy
            ),
            "a stale runEpoch does not create a real epoch child"
        );
        assert!(matches!(
            classify_result_path(base.path(), Path::new("/outside"), Some(namespace), job),
            PathVerdict::OutsideRoot
        ));
    }

    #[test]
    fn sweep_ttl_reads_the_canonical_and_legacy_keys() {
        let dir = tempfile::tempdir().expect("tempdir");
        let epoch = dir.path().join("1714000000");
        std::fs::create_dir_all(&epoch).expect("mkdir");
        std::fs::write(
            epoch.join("aggregate.json"),
            br#"{"specSnapshot": {"results_ttl_days": 7}}"#,
        )
        .expect("write");
        assert_eq!(sweep_results_ttl_days(&epoch, 30), 7);

        std::fs::write(
            epoch.join("aggregate.json"),
            br#"{"specSnapshot": {"resultsTtlDays": 9}}"#,
        )
        .expect("write");
        assert_eq!(sweep_results_ttl_days(&epoch, 30), 9);
    }

    #[test]
    fn sweep_ttl_falls_back_on_every_non_canonical_shape() {
        let dir = tempfile::tempdir().expect("tempdir");
        let epoch = dir.path().join("1714000000");
        std::fs::create_dir_all(&epoch).expect("mkdir");
        // Missing file.
        assert_eq!(sweep_results_ttl_days(&epoch, 30), 30);
        for (label, bytes) in [
            ("corrupt", &b"not json"[..]),
            ("no snapshot", br#"{"phase": "Succeeded"}"#),
            ("snapshot not a dict", br#"{"specSnapshot": 4}"#),
            (
                "bool masquerading as int",
                br#"{"specSnapshot": {"resultsTtlDays": true}}"#,
            ),
            ("negative", br#"{"specSnapshot": {"resultsTtlDays": -1}}"#),
            ("float", br#"{"specSnapshot": {"resultsTtlDays": 1.5}}"#),
            ("string", br#"{"specSnapshot": {"resultsTtlDays": "7"}}"#),
        ] {
            std::fs::write(epoch.join("aggregate.json"), bytes).expect("write");
            assert_eq!(sweep_results_ttl_days(&epoch, 30), 30, "{label}");
        }
        // Zero is a real TTL: the caller treats it as "never clean".
        std::fs::write(
            epoch.join("aggregate.json"),
            br#"{"specSnapshot": {"resultsTtlDays": 0}}"#,
        )
        .expect("write");
        assert_eq!(sweep_results_ttl_days(&epoch, 30), 0);
    }

    #[test]
    fn resolve_lenient_handles_absent_tails_and_dotdot() {
        let dir = tempfile::tempdir().expect("tempdir");
        let base = dir.path().canonicalize().expect("canonical");
        let inside = base.join("ns").join("job").join("1714000000");
        assert_eq!(resolve_lenient(&inside), inside.clone());
        // `..` in the missing tail folds lexically.
        let escaping = base.join("ns").join("..").join("other");
        assert_eq!(resolve_lenient(&escaping), base.join("other"));
    }

    #[test]
    fn epoch_result_path_requires_the_epoch_name_and_the_canonical_parent() {
        let dir = tempfile::tempdir().expect("tempdir");
        let base = dir.path();
        let good = run_dir(base, "ns", "job", "1714000000");
        std::fs::create_dir_all(&good).expect("mkdir");
        assert!(is_epoch_result_path(base, &good, "ns", "job"));
        // A non-epoch leaf is the legacy layout.
        let legacy = base.join("ns").join("job").join("results");
        assert!(!is_epoch_result_path(base, &legacy, "ns", "job"));
        // An epoch-shaped leaf under a different job is not this job's path.
        let other = run_dir(base, "ns", "other-job", "1714000000");
        std::fs::create_dir_all(&other).expect("mkdir");
        assert!(!is_epoch_result_path(base, &other, "ns", "job"));
        // An epoch-shaped leaf one level higher is not the epoch layout.
        let shallow = base.join("ns").join("1714000000");
        assert!(!is_epoch_result_path(base, &shallow, "ns", "job"));
    }

    #[test]
    fn sweep_epoch_dirs_walks_sorted_and_epoch_shaped_only() {
        let dir = tempfile::tempdir().expect("tempdir");
        let base = dir.path();
        let good = base
            .join("b-ns")
            .join("sweeps")
            .join("sweep-b")
            .join("1714000000");
        std::fs::create_dir_all(&good).expect("mkdir");
        let not_epoch = base
            .join("a-ns")
            .join("sweeps")
            .join("sweep-a")
            .join("latest");
        std::fs::create_dir_all(&not_epoch).expect("mkdir");
        let other = base
            .join("a-ns")
            .join("sweeps")
            .join("sweep-a")
            .join("1724000000");
        std::fs::create_dir_all(&other).expect("mkdir");
        let found = sweep_epoch_dirs(base).expect("walk");
        let names: Vec<(String, String)> = found
            .iter()
            .map(|(ns, sweep, _)| (ns.clone(), sweep.clone()))
            .collect();
        assert_eq!(
            names,
            [
                ("a-ns".to_owned(), "sweep-a".to_owned()),
                ("b-ns".to_owned(), "sweep-b".to_owned()),
            ]
        );
    }

    #[test]
    fn sweep_entry_errors_are_reported_with_the_parent_directory() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("epoch"), b"data").expect("entry");
        let mut entries = std::fs::read_dir(dir.path())
            .expect("read_dir")
            .collect::<Vec<_>>();
        entries.push(Err(std::io::Error::other("injected entry failure")));

        let (paths, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            sorted_entry_paths(dir.path(), entries)
        });
        assert_eq!(paths, [dir.path().join("epoch")]);
        assert!(logs.contains("injected entry failure"), "{logs}");
        assert!(logs.contains(&dir.path().display().to_string()), "{logs}");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn sweep_sampling_join_errors_are_reported() {
        let join = tokio::task::spawn_blocking(|| panic!("injected sampling failure"))
            .await
            .expect_err("panic becomes a JoinError");
        let (expired, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            expired_sample_or_report(Err(join))
        });
        assert!(expired.is_empty());
        assert!(logs.contains("injected sampling failure"), "{logs}");
        assert!(logs.contains("retrying next cycle"), "{logs}");
    }
}
