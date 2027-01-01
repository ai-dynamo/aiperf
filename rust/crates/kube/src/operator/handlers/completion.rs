// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The AIPerfJob completion pipeline: fetch, classify, publish, index.
//!
//! Port of the Python AIPerf operator's completion handler plus the client-bound
//! half of its `client_cache` completion claim. `handle_completion` is not a
//! registered handler: four call sites run it — `on_benchmark_complete`
//! (lifecycle), orphan-claim recovery, terminated-controller salvage, and
//! sidecar recovery (monitor) — and its precondition is that the caller
//! already holds the completion claim (see [`try_claim_completion`]).
//!
//! # Load-bearing orderings
//!
//! - **Marker-then-pointer publication**:
//!   `write_ready_marker` → `set_results_path` → `write_latest` →
//!   `set_run_epoch`. Marker first means a crash between the two leaves a
//!   readable run that `latest.txt` has not advanced to; the reverse would
//!   publish a pointer at a run that still reads as not-ready.
//! - **The transient-fetch gate runs BEFORE any terminal write**:
//!   a fresh claim plus a race-shaped fetch failure requeues instead of
//!   terminalizing.
//! - **`verify_final_artifact_publication` is a rollback, not a check**: on
//!   a lost artifact it drops the index row, unlinks the ready marker,
//!   reconciles `latest.txt`, pops `results|summary|resultsPath|runEpoch`
//!   from the staged patch, and demotes the flags. Every step matters.
//! - **The staged-status discipline**: the pipeline stages into a private
//!   [`StatusBuilder`] over the live status and merges into the caller's
//!   builder only after the final identity fence, so a mid-completion
//!   cancellation leaves the caller's patch untouched. The merge is per
//!   condition `type` — foreign condition types survive verbatim
//!   (`crate::operator::handlers::reconcile::status_merge`).
//!
//! # Clock and threading
//!
//! Every timestamp and delay routes through the injected `EngineClock`.
//! Disk and SQLite work runs in `tokio::task::spawn_blocking` (the index is
//! synchronous SQLite with a 5 s writer busy timeout and must not run on the
//! engine's single thread); the `Rc`/`RefCell` state never leaves the engine
//! thread.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use crate::operator::engine::error::HandlerError;
use crate::operator::engine::events::EventType;
use crate::operator::engine::handler::{HandlerArgs, HandlerOutcome};
use crate::operator::handlers::reconcile::completion_retry::{
    self, TransientFetchRetrySettings, claim_age_seconds,
};
use crate::operator::handlers::reconcile::results_flags::{
    self, KeyArtifactFingerprint, KeyExportNames, ResultFlags,
};
use crate::operator::handlers::reconcile::status_builder::StatusBuilder;
use crate::operator::handlers::reconcile::timestamp;
use aiperf_core::cpython_compat::repr::value_is_truthy;
use aiperf_core::cpython_compat::round::round_digits;
use aiperf_core::kubernetes_contracts::status::{ConditionType, Phase};
use aiperf_core::kubernetes_contracts::vocabulary::annotations;
use aiperf_results::results_layout::{
    ReadyMarkerOptions, epoch_key_from_body, has_cancel_intent, ready_marker_path,
    reconcile_latest, resolve_latest, run_dir, write_latest, write_ready_marker,
};
use chrono::{DateTime, Utc};
use serde_json::{Map, Value};

use crate::operator::engine::cancellation::CancellationRegistry;
use crate::operator::engine::fetch_client::{FetchError, ResultsFetchClient, fetch_clients};
use crate::operator::handlers::completion_fetch::{
    self, ControllerFetchResult, FetchFailure, fetch_results_with_retry,
};
use crate::operator::handlers::context::HandlerContext;
use crate::operator::handlers::identity::{self, IdentityError};

/// The current tick timestamp in the operator's RFC 3339 format.
fn now_timestamp(ctx: &HandlerContext) -> String {
    let utc_ns = ctx.clock().now_utc_ns();
    let seconds = utc_ns.div_euclid(1_000_000_000);
    let subsec = utc_ns.rem_euclid(1_000_000_000);
    chrono::DateTime::from_timestamp(seconds, u32::try_from(subsec).unwrap_or(0))
        .map(timestamp::format_timestamp)
        .unwrap_or_default()
}

/// The current UTC instant from the injected clock.
fn now_utc(ctx: &HandlerContext) -> DateTime<Utc> {
    let utc_ns = ctx.clock().now_utc_ns();
    chrono::DateTime::from_timestamp(
        utc_ns.div_euclid(1_000_000_000),
        u32::try_from(utc_ns.rem_euclid(1_000_000_000)).unwrap_or(0),
    )
    .unwrap_or(DateTime::UNIX_EPOCH)
}

// ============================================================================
// The completion claim (client-bound half)
// ============================================================================

/// The process-local claim latches, mirroring `client_cache._shutdown_sent`
/// (claim winners and losers; subsequent ticks skip the API call) and
/// `client_cache._claim_timestamps` (the same-tick claim-age read).
///
/// Module-global in Python; a thread-local here because the engine runs every
/// handler on one `LocalSet` thread. `_shutdown_sent` is evicted only by
/// [`clear_claim_state`] on the client-close paths — an armed claim marker is
/// a live correctness signal while the job is active, and the durable CR
/// annotation remains the authority that makes a cleared latch safe.
/// `_claim_timestamps` is a loss-tolerant FIFO bounded by the client-cache
/// size — the authoritative copy is the CR annotation, so dropping an entry
/// only degrades one tick's transient-fetch retry to the fail-fast path.
#[derive(Default)]
struct ClaimRegistry {
    /// Job keys whose completion claim resolved (won or lost-race).
    shutdown_sent: HashSet<String>,
    /// FIFO claim-timestamp latch, oldest first.
    claim_timestamps: HashMap<String, String>,
    claim_order: std::collections::VecDeque<String>,
}

thread_local! {
    static CLAIM_REGISTRY: RefCell<ClaimRegistry> = RefCell::new(ClaimRegistry::default());
    static ACTIVE_HARVESTS: RefCell<HashSet<String>> = RefCell::new(HashSet::new());
}

/// Process-local exclusion for event/timer/Pod harvesters of one run.
/// This is not a distributed lock; deployment still assumes one operator replica.
/// Drop also releases the key on cancellation and any early error return.
pub(crate) struct HarvestGuard(String);

impl Drop for HarvestGuard {
    fn drop(&mut self) {
        ACTIVE_HARVESTS.with(|active| {
            active.borrow_mut().remove(&self.0);
        });
    }
}

/// Acquire a run's in-flight harvest slot without waiting or taking ownership
/// from an active callback. A durable claim alone is not permission to overlap.
pub(crate) fn try_acquire_harvest(key: &str) -> Option<HarvestGuard> {
    ACTIVE_HARVESTS
        .with(|active| active.borrow_mut().insert(key.to_owned()))
        .then(|| HarvestGuard(key.to_owned()))
}

/// The claim timestamp this process latched when it won the claim for `key`.
///
/// Ports `client_cache.get_claim_timestamp`: the fallback source for the
/// same-tick claim-age read when the handler's body snapshot predates the
/// claim patch.
pub(crate) fn claim_timestamp(key: &str) -> Option<String> {
    CLAIM_REGISTRY.with(|registry| registry.borrow().claim_timestamps.get(key).cloned())
}

/// Record a freshly won claim timestamp (`client_cache._latch_claim_timestamp`).
///
/// The Python also writes the annotation back into a *mutable* body mapping;
/// kopf hands production handlers a read-only body, and the Rust engine's
/// snapshot is an `Rc<Value>`, so the registry is the only channel here —
/// which is the primary channel in production too.
fn latch_claim_timestamp(key: &str, timestamp: &str, max_entries: usize) {
    CLAIM_REGISTRY.with(|registry| {
        let mut registry = registry.borrow_mut();
        // FIFO eviction is loss-tolerant: see the type docs.
        while registry.claim_timestamps.len() >= max_entries
            && let Some(oldest) = registry.claim_order.pop_front()
        {
            registry.claim_timestamps.remove(&oldest);
        }
        registry
            .claim_timestamps
            .insert(key.to_owned(), timestamp.to_owned());
        registry.claim_order.push_back(key.to_owned());
    });
}

/// Whether the completion claim for `key` already resolved in this process
/// (`client_cache._shutdown_sent` membership — winners AND lost races).
pub(crate) fn shutdown_sent_contains(key: &str) -> bool {
    CLAIM_REGISTRY.with(|registry| registry.borrow().shutdown_sent.contains(key))
}

/// Mark `key`'s claim resolved (`_shutdown_sent.add`).
pub(crate) fn mark_shutdown_sent(key: &str) {
    CLAIM_REGISTRY.with(|registry| {
        registry.borrow_mut().shutdown_sent.insert(key.to_owned());
    });
}

/// Clear the claim latches for `key`.
///
/// Ports the `_shutdown_sent.discard(key)` in the Python
/// `client_cache.close_progress_client`. The
/// dependency direction is handlers → operator::http, so the cache-close
/// implementation cannot call back into this registry; the lifecycle close
/// sites call this alongside `close` instead, so a re-created same-name CR
/// starts unclaimed and the registry cannot accumulate one resolved-claim
/// key per job for the process lifetime. Test teardown also resets through
/// it.
pub(crate) fn clear_claim_state(key: &str) {
    CLAIM_REGISTRY.with(|registry| {
        let mut registry = registry.borrow_mut();
        registry.shutdown_sent.remove(key);
        registry.claim_timestamps.remove(key);
        // The FIFO order queue's eviction only triggers while the timestamps
        // map sits at capacity, so a cleared key that stayed queued would
        // accumulate one entry per completed job — the leak this clear exists
        // to prevent.
        if let Some(position) = registry.claim_order.iter().position(|entry| entry == key) {
            registry.claim_order.remove(position);
        }
    });
}

/// Try to claim the completion branch durably via a CR annotation.
///
/// Ports `client_cache.try_claim_completion`. The JSON-patch `test` ops make
/// the claim atomic across operator replicas: only the first patch wins; a
/// 409 re-reads the live CR to distinguish a genuine lost race (cached, so
/// later ticks skip the API call) from a retryable conflict; a 422 or any
/// error returns "not claimed" uncached so a later tick can retry.
///
/// # Errors
///
/// Never: every failure logs and returns `Ok(false)` — fail-safe, since a
/// double completion is worse than a skipped one. The `Result` exists so the
/// call sites compose with the handler contract.
pub async fn try_claim_completion(
    ctx: &HandlerContext,
    namespace: &str,
    name: &str,
    body: &Value,
) -> Result<bool, HandlerError> {
    let expected_uid = identity::body_uid(body);
    let key = CancellationRegistry::job_key(namespace, name, expected_uid.as_deref());

    // In-process fast path: this process already resolved this key's claim.
    if shutdown_sent_contains(&key) {
        return Ok(false);
    }

    let snapshot_annotations = body
        .get("metadata")
        .and_then(|m| m.get("annotations"))
        .and_then(Value::as_object);
    if snapshot_annotations
        .and_then(|a| a.get(annotations::STARTUP_FAILURE_CLAIMED))
        .is_some_and(value_is_truthy)
        && read_live_claim(ctx, namespace, name, expected_uid.as_deref(), true).await != Some(false)
    {
        return Ok(false);
    }

    // The snapshot annotation is user-writable and never trusted by itself:
    // verify against the live CR. A genuine live claim is a decisive lost
    // race; a stale or forged snapshot falls through to the atomic claim,
    // whose test-ops still guard the concurrent first-claim race.
    if crate::operator::handlers::reconcile::claims::is_completion_claimed(body) {
        let live_claimed =
            read_live_claim(ctx, namespace, name, expected_uid.as_deref(), false).await;
        if live_claimed != Some(false) {
            mark_shutdown_sent(&key);
            // `COMPLETION_CLAIM_RACES.inc()`: a genuine live claim is a
            // decisive lost race.
            crate::operator::http::metrics::operator_metrics().inc_completion_claim_races();
            return Ok(false);
        }
    }

    let timestamp = now_timestamp(ctx);
    let patch_ops =
        crate::operator::handlers::reconcile::claims::build_completion_claim_ops(body, &timestamp);
    let claimed =
        submit_claim_patch(ctx, namespace, name, patch_ops, expected_uid.as_deref()).await;
    if claimed == Some(true) {
        mark_shutdown_sent(&key);
        // Latch the claim so a same-tick `handle_completion`'s
        // transient-fetch gate can read the claim age (the apiserver patch is
        // not reflected back into the caller's body snapshot).
        let max_entries = usize::try_from(ctx.config().client_cache_max_entries)
            .unwrap_or(0)
            .max(1);
        latch_claim_timestamp(&key, &timestamp, max_entries);
        // `_post_dashboard_refresh`: fire-and-forget dashboard trigger after
        // a won claim — awaited under a 2 s clock timeout with every failure
        // logged at debug and swallowed, so it can never fail or delay the
        // completion outcome beyond the oracle's own bound.
        crate::operator::http::client_cache::post_dashboard_refresh(ctx.config(), ctx.clock())
            .await;
        return Ok(true);
    }
    if claimed == Some(false) {
        // A 409 confirmed a competing claim: remember so subsequent ticks
        // skip the API call. `None` means retry later — don't cache.
        mark_shutdown_sent(&key);
        crate::operator::http::metrics::operator_metrics().inc_completion_claim_races();
    }
    Ok(false)
}

/// Apply the claim JSON-patch; `Some(true)` on a win, `Some(false)` on a
/// confirmed lost race, `None` on a retryable error.
///
/// Ports `client_cache._submit_claim_patch`, including the rule that no
/// error escapes: a failed claim is "not claimed", never a handler failure.
async fn submit_claim_patch(
    ctx: &HandlerContext,
    namespace: &str,
    name: &str,
    patch_ops: Vec<Value>,
    expected_uid: Option<&str>,
) -> Option<bool> {
    let api = aiperfjob_api(ctx, namespace);
    let Ok(patch) = serde_json::from_value::<json_patch::Patch>(Value::Array(patch_ops)) else {
        // The op list is built locally and always well-formed; a decode
        // failure is a bug, but the claim contract is fail-safe.
        return None;
    };
    match api
        .patch(
            name,
            &kube::api::PatchParams::default(),
            &kube::api::Patch::Json::<()>(patch),
        )
        .await
    {
        Ok(_) => Some(true),
        Err(kube::Error::Api(response)) if response.code == 409 => {
            match read_live_claim(ctx, namespace, name, expected_uid, false).await {
                Some(true) => {
                    tracing::debug!(
                        namespace,
                        name,
                        "completion claim lost race (status 409), skipping"
                    );
                    Some(false)
                }
                _ => {
                    tracing::warn!(
                        namespace,
                        name,
                        "completion claim patch conflicted without a live claim; \
                         not caching as a lost race so a later tick can retry"
                    );
                    None
                }
            }
        }
        Err(kube::Error::Api(response)) if response.code == 422 => {
            tracing::warn!(
                namespace,
                name,
                "completion claim patch was rejected with status 422; \
                 not caching as a lost race so a later tick can retry"
            );
            None
        }
        Err(error) => {
            tracing::warn!(
                namespace,
                name,
                error = %aiperf_core::model::exchange::redact::redact_diagnostic(error.to_string()),
                "completion claim patch failed (not claiming)"
            );
            None
        }
    }
}

/// Re-read the CR after a claim conflict and report whether it is claimed.
///
/// Ports `client_cache._read_live_completion_claimed` and
/// `_read_live_startup_failure_claimed`: `None` on any read failure or a
/// stale UID (fail-safe: do not cache a race on unreadable live state).
async fn read_live_claim(
    ctx: &HandlerContext,
    namespace: &str,
    name: &str,
    expected_uid: Option<&str>,
    startup_failure: bool,
) -> Option<bool> {
    let live_body = match aiperfjob_api(ctx, namespace).get(name).await {
        Ok(object) => object,
        Err(error) => {
            tracing::warn!(
                namespace,
                name,
                error = %aiperf_core::model::exchange::redact::redact_diagnostic(error.to_string()),
                "failed to re-read completion claim after conflict"
            );
            return None;
        }
    };
    let live_uid = live_body.metadata.uid.as_deref();
    if expected_uid.is_some() && live_uid != expected_uid {
        tracing::info!(
            namespace,
            name,
            expected_uid,
            live_uid,
            "completion claim callback is stale"
        );
        return None;
    }
    let value = serde_json::to_value(&live_body).ok()?;
    let claimed = value
        .get("metadata")
        .and_then(|m| m.get("annotations"))
        .and_then(Value::as_object)
        .and_then(|a| {
            a.get(if startup_failure {
                annotations::STARTUP_FAILURE_CLAIMED
            } else {
                annotations::COMPLETION_CLAIMED
            })
        })
        .is_some_and(value_is_truthy);
    Some(claimed)
}

/// An `Api<DynamicObject>` over the AIPerfJob CRs of one namespace.
fn aiperfjob_api(ctx: &HandlerContext, namespace: &str) -> kube::Api<kube::core::DynamicObject> {
    let resource = kube::api::ApiResource::from_gvk_with_plural(
        &kube::core::GroupVersionKind::gvk("aiperf.nvidia.com", "v1alpha1", "AIPerfJob"),
        "aiperfjobs",
    );
    kube::Api::namespaced_with(ctx.client().clone(), namespace, &resource)
}

// ============================================================================
// The completion pipeline
// ============================================================================

/// Finalize a completed AIPerfJob: fetch results, patch status, update index.
///
/// Precondition: the caller MUST hold the completion claim via
/// [`try_claim_completion`]; without it this double-fetches and
/// double-patches.
///
/// Side effects: fetches results, writes phase/results/summary/resultsPath +
/// conditions into `sb` (merged only after the final identity fence), updates
/// the runs index (degrading to a condition + event on failure), emits
/// ResultsStored/ResultsFailed/Completed events, and deletes the backing
/// JobSet on success. Short-circuits if `on_delete` has already requested
/// cancellation. This is the fetch-performing entry; the salvage paths call
/// [`handle_completion_with_result`].
pub async fn handle_completion(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    namespace: &str,
    jobset_name: &str,
    job_id: &str,
    sb: &mut StatusBuilder,
    expected_parent_uid: Option<&str>,
) -> HandlerOutcome {
    handle_completion_inner(
        ctx,
        args,
        namespace,
        jobset_name,
        job_id,
        sb,
        None,
        expected_parent_uid,
        None,
    )
    .await
}

/// [`handle_completion`] with a pre-fetched result: the terminated-controller
/// and sidecar salvage paths already hold the artifacts and skip the HTTP
/// round-trip. `terminal_failure` preserves a controller/Pod failure verdict
/// even when complete export files can be recovered from disk.
#[allow(clippy::too_many_arguments)]
pub async fn handle_completion_with_result(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    namespace: &str,
    jobset_name: &str,
    job_id: &str,
    sb: &mut StatusBuilder,
    result: ControllerFetchResult,
    expected_parent_uid: Option<&str>,
    terminal_failure: Option<&str>,
) -> HandlerOutcome {
    handle_completion_inner(
        ctx,
        args,
        namespace,
        jobset_name,
        job_id,
        sb,
        Some(result),
        expected_parent_uid,
        terminal_failure,
    )
    .await
}

/// The derived per-run identity the pipeline threads through every step.
struct CompletionRun {
    namespace: String,
    jobset_name: String,
    job_id: String,
    parent_name: String,
    parent_uid: Option<String>,
    epoch: String,
    duration_sec: Option<f64>,
    key_names: KeyExportNames,
    terminal_failure: Option<String>,
}

impl CompletionRun {
    /// The cancellation-registry key for this run (`client_cache.job_key`).
    fn key(&self) -> String {
        CancellationRegistry::job_key(&self.namespace, &self.job_id, self.parent_uid.as_deref())
    }

    /// The epoch-keyed run directory under the results root.
    fn dest_dir(&self, ctx: &HandlerContext) -> PathBuf {
        run_dir(
            ctx.results_dir(),
            &self.namespace,
            &self.job_id,
            &self.epoch,
        )
    }
}

/// Return True (and log) when a completion path should stop mutating status.
///
/// Ports `completion._completion_cancelled`.
fn completion_cancelled(ctx: &HandlerContext, run: &CompletionRun) -> bool {
    if !ctx.cancellation().is_requested(&run.key()) {
        return false;
    }
    tracing::info!(
        namespace = run.namespace,
        job_id = run.job_id,
        "cancellation requested, skipping completion handling"
    );
    true
}

/// Fail a completion whose run ConfigMap cannot be verified.
///
/// The immutable, digest-verified execution ConfigMap is the run's
/// artifact-identity anchor: without it the fetched results can never be
/// attributed to a verified configuration, so the CR is terminalized as
/// `Failed` instead of returning an error. An error here would end the monitor
/// tick before the timeout gate, and orphan-claim recovery would re-fail on
/// every tick, stranding the CR in a non-terminal phase. No result artifacts
/// are published, so artifact identity is not bypassed.
///
/// The caller owns the finalize (the lifecycle path finalizes its builder, the
/// monitor finalizes its staged status), so this only writes the terminal
/// phase, error, condition, and event.
pub(crate) fn fail_unverifiable_completion(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    jobset_name: &str,
    job_id: &str,
    sb: &mut StatusBuilder,
    message: &str,
) {
    let now = now_timestamp(ctx);
    sb.set_phase(Phase::Failed)
        .set_error(Some(message))
        .set_completion_time(&now);
    sb.conditions_mut().set_false(
        ConditionType::ResultsAvailable,
        "ResultsFetchFailed",
        message,
        &now,
    );
    tracing::error!(
        jobset_name,
        job_id,
        message,
        "completion run ConfigMap could not be verified; failing the job"
    );
    args.events.post(
        &args.body,
        EventType::Warning,
        "ResultsFailed",
        &format!("Failed to store results: {message}"),
    );
}

/// The pipeline, mirroring `completion.handle_completion`'s ordering.
#[allow(clippy::too_many_arguments)]
async fn handle_completion_inner(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    namespace: &str,
    jobset_name: &str,
    job_id: &str,
    target_sb: &mut StatusBuilder,
    result: Option<ControllerFetchResult>,
    expected_parent_uid: Option<&str>,
    terminal_failure: Option<&str>,
) -> HandlerOutcome {
    let parent_uid = expected_parent_uid
        .map(str::to_owned)
        .or_else(|| identity::body_uid(&args.body));
    let parent_name = identity::body_name(&args.body, job_id);
    let harvest_key = CancellationRegistry::job_key(namespace, job_id, parent_uid.as_deref());
    let Some(_harvest_guard) = try_acquire_harvest(&harvest_key) else {
        return Err(HandlerError::temporary(
            "Completion harvest is already active for this run; retrying without writing artifacts",
            Duration::from_secs(5),
        ));
    };

    // The completion path is fenced on the immutable parent identity: re-read
    // the live CR and abandon the callback when the name now belongs to a
    // replacement (or is gone). A transient read failure retries the handler.
    match identity::current_aiperfjob_resource_version(
        ctx,
        namespace,
        &parent_name,
        parent_uid.as_deref(),
    )
    .await
    {
        Ok(_) => {}
        Err(IdentityError::Stale(reason)) => {
            tracing::info!(reason, "skipping stale completion callback");
            return Ok(None);
        }
        Err(IdentityError::Retry(error)) => return Err(error),
    }

    // on_delete cancellation: skip fetch/JobSet-delete/status patches so the
    // CR delete doesn't block on retry backoff. This check precedes even the
    // epoch derivation, matching the Python ordering.
    if ctx
        .cancellation()
        .is_requested(&CancellationRegistry::job_key(
            namespace,
            job_id,
            parent_uid.as_deref(),
        ))
    {
        tracing::info!(
            namespace,
            job_id,
            "cancellation requested, skipping completion handling"
        );
        return Ok(None);
    }
    let epoch = epoch_key_from_body(&args.body).map_err(HandlerError::unexpected)?;
    // Resolve the run's artifact identity from the immutable, digest-verified
    // execution ConfigMap. A permanent failure (a missing or replaced
    // ConfigMap, or a failed identity/digest check) can never converge, so it
    // is terminalized here rather than propagated: an error would end the
    // monitor tick before the timeout gate and let orphan-claim recovery
    // re-fail on every tick, stranding the CR. A transient read failure still
    // retries.
    let key_names = match crate::operator::handlers::create::completion_key_export_names(
        ctx, namespace, &args.body,
    )
    .await
    {
        Ok(key_names) => key_names,
        Err(HandlerError::Permanent { message }) => {
            fail_unverifiable_completion(ctx, args, jobset_name, job_id, target_sb, &message);
            return Ok(None);
        }
        Err(error) => return Err(error),
    };
    let run = CompletionRun {
        namespace: namespace.to_owned(),
        jobset_name: jobset_name.to_owned(),
        job_id: job_id.to_owned(),
        parent_name,
        parent_uid,
        epoch,
        duration_sec: compute_duration_seconds(args.status(), now_utc(ctx)),
        key_names,
        terminal_failure: terminal_failure.map(str::to_owned),
    };

    let result = match result {
        Some(result) => result,
        None => {
            let host = crate::operator::objects::names::controller_dns_name(
                &run.jobset_name,
                &run.namespace,
            )
            .map_err(HandlerError::unexpected)?;
            fetch_results_with_retry(
                ctx,
                &host,
                &run.namespace,
                &run.job_id,
                Some(&args.body),
                None,
                &run.key_names,
            )
            .await?
        }
    };

    if completion_cancelled(ctx, &run) {
        return Ok(None);
    }

    // Promote on-disk exports when the transport race left `downloaded` empty.
    let mut result = {
        let base = ctx.results_dir().to_path_buf();
        let run_epoch = run.epoch.clone();
        let run_namespace = run.namespace.clone();
        let run_job_id = run.job_id.clone();
        let key_names = run.key_names.clone();
        blocking(move || {
            recover_result_from_disk(
                &base,
                &run_namespace,
                &run_job_id,
                &run_epoch,
                result,
                &key_names,
            )
        })
        .await?
    };
    // A durable Pod failure is stronger evidence than the presence of files.
    // Apply it after disk recovery (which may clear transport failures).
    if let Some(failure) = terminal_failure {
        result.error = failure.to_owned();
    }
    let mut flags = results_flags::compute_result_flags(
        result.metrics.as_ref(),
        &result.downloaded,
        &result.error,
        &run.job_id,
        &run.key_names,
        ctx.config().diagnosis.fail_above_error_rate,
    );
    flags = {
        let dest_dir = run.dest_dir(ctx);
        let key_names = run.key_names.clone();
        blocking(move || {
            results_flags::demote_unmaterialized_result_files(&dest_dir, &key_names, &flags)
        })
        .await?
    };
    // Race retry BEFORE any terminal write: a fresh claim plus a race-shaped
    // fetch failure requeues via orphan-claim recovery on the next monitor
    // tick instead of terminalizing the CR.
    let has_partial_progress =
        result.metrics.as_ref().is_some_and(value_is_truthy) || !result.downloaded.is_empty();
    let claim_age = claim_age_seconds(
        &args.body,
        claim_timestamp(&run.key()).as_deref(),
        now_utc(ctx),
    );
    if let Some(retry) = completion_retry::transient_fetch_retry(
        &run.namespace,
        &run.job_id,
        &result.error,
        &flags,
        has_partial_progress,
        TransientFetchRetrySettings {
            budget_seconds: ctx.config().results.transient_fetch_retry_budget_sec,
            delay_seconds: ctx.config().results.transient_fetch_retry_delay_sec,
        },
        claim_age,
    ) {
        return Err(HandlerError::temporary(
            retry.message,
            Duration::from_secs_f64(retry.delay_seconds),
        ));
    }
    if completion_cancelled(ctx, &run) {
        return Ok(None);
    }

    let mut staged = StagedCompletion::new(args.status());
    refresh_final_phase_progress(ctx, &run, &mut staged).await;
    backfill_pre_completion_conditions(&mut staged, &now_timestamp(ctx));
    staged.sb.set_completion_time(&now_timestamp(ctx));

    if completion_cancelled(ctx, &run) {
        return Ok(None);
    }

    // The fetched artifacts are already durable on disk, but terminal status,
    // ready/latest publication, index updates, and success events are not
    // committed until this final cluster await is cancellation-safe. If the
    // operator crashes after deletion, the durable claim + on-disk artifacts
    // are recovered by the orphan-claim path.
    if !maybe_delete_jobset_after_success(ctx, &run, &flags).await? {
        return Ok(None);
    }

    if completion_cancelled(ctx, &run) {
        return Ok(None);
    }

    if flags.has_files {
        let materialized = {
            let dest_dir = run.dest_dir(ctx);
            let key_names = run.key_names.clone();
            blocking(move || results_flags::key_files_materialized(&dest_dir, &key_names)).await?
        };
        if !materialized {
            tracing::error!(
                namespace = run.namespace,
                job_id = run.job_id,
                jobset_name = run.jobset_name,
                "key exports disappeared while deleting the JobSet; \
                 publishing a failed result state"
            );
            flags = ResultFlags {
                has_files: false,
                success: false,
                benchmark_failure: None,
                ..flags
            };
        }
    }

    publish_completion_after_jobset_delete(ctx, args, &run, result, &mut staged, target_sb, flags)
        .await
}

/// The staged completion status: a private [`StatusBuilder`] over the live
/// status, plus the two field groups the builder has no setters for.
///
/// `phases` and the results-publication fields stay OUTSIDE the builder so
/// that [`verify_final_artifact_publication`] can pop
/// `results|summary|resultsPath|runEpoch` on a lost-artifact rollback before
/// the finalize, and `_refresh_final_phase_progress` can stage `status.phases`
/// ahead of it.
struct StagedCompletion {
    /// The staged overlay builder (phase, error, completionTime, conditions).
    sb: StatusBuilder,
    /// The staged `status.phases` overlay, when refreshed.
    phases: Option<Map<String, Value>>,
    /// The staged results/summary/resultsPath/runEpoch fields.
    results_fields: Map<String, Value>,
}

impl StagedCompletion {
    /// Start the staged status from the live status (conditions carry over).
    fn new(existing_status: Option<&Value>) -> Self {
        Self {
            sb: StatusBuilder::new(existing_status),
            phases: None,
            results_fields: Map::new(),
        }
    }

    /// Derive the terminal conditions and return the full staged overlay.
    fn finalize(mut self, now: &str) -> Map<String, Value> {
        let mut overlay = self.sb.finalize(now);
        let Value::Object(overlay_map) = &mut overlay else {
            return Map::new();
        };
        for (key, value) in self.results_fields {
            overlay_map.insert(key, value);
        }
        if let Some(phases) = self.phases {
            overlay_map.insert("phases".to_owned(), Value::Object(phases));
        }
        // An older controller may have left `status.serverMetrics` on the
        // CR. Completion owns the terminal status, so remove it (a merge patch
        // deletes a null) rather than let a stale snapshot keep rendering as
        // live once the final artifact is gone.
        overlay_map.insert("serverMetrics".to_owned(), Value::Null);
        std::mem::take(overlay_map)
    }
}

/// Run a blocking disk/SQLite step off the engine thread.
///
/// The index is synchronous SQLite and the key-export validation decompresses
/// files; neither may run on the engine's single loop. A join failure (a
/// panic in the closure) is a handler failure, not a silent skip.
async fn blocking<T, F>(work: F) -> Result<T, HandlerError>
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    tokio::task::spawn_blocking(work).await.map_err(|error| {
        HandlerError::unexpected(format!("completion blocking task failed: {error}"))
    })
}

// ============================================================================
// Publication (`_publish_completion_after_jobset_delete` et al.)
// ============================================================================

/// Seconds from `status.startTime` to now, for the Completed event's
/// `in {duration:.1f}s` suffix. Ports `completion._compute_duration_seconds`.
fn compute_duration_seconds(status: Option<&Value>, now: DateTime<Utc>) -> Option<f64> {
    let start_time = status
        .and_then(|status| status.get("startTime"))
        .and_then(Value::as_str)
        .filter(|start| !start.is_empty())?;
    let started = timestamp::parse_timestamp(start_time)?;
    Some(timestamp::elapsed_seconds(now, started))
}

/// Backfill only `BenchmarkRunning` history for fast-completing jobs. This
/// function never writes `WorkersReady`; its observation or absence is
/// preserved by omission, not inferred from completion.
fn backfill_pre_completion_conditions(staged: &mut StagedCompletion, now: &str) {
    if !staged
        .sb
        .conditions()
        .is_true(ConditionType::BenchmarkRunning)
    {
        staged.sb.conditions_mut().set_true(
            ConditionType::BenchmarkRunning,
            "CompletedBeforeMonitor",
            "Job completed before running state was observed",
            now,
        );
    }
}

/// Take one last progress sample while the controller is still reachable.
///
/// Ports `completion._refresh_final_phase_progress`. `status.phases` mirrors
/// the controller's live progress, sampled once per monitor tick; a benchmark
/// shorter than the tick interval would otherwise freeze the CR at whatever
/// the last tick saw. Best-effort: the counters are a mirror, and failing to
/// refresh them must never fail an otherwise-successful completion.
///
/// The sampling itself goes through the installed progress-client cache (the
/// `operator::http` seam); with no provider installed the refresh is a
/// no-op debug log, matching the Python's "must never fail completion".
async fn refresh_final_phase_progress(
    ctx: &HandlerContext,
    run: &CompletionRun,
    staged: &mut StagedCompletion,
) {
    let key = run.key();
    let cancellation = ctx.cancellation().subscribe(&key);
    match collect_final_phases(ctx, run, &key, cancellation).await {
        Ok(phases_data) => {
            if !phases_data.is_empty() {
                staged.phases = Some(phases_data);
            }
        }
        Err(FetchFailure::Cancelled) => {
            tracing::info!(
                namespace = run.namespace,
                job_id = run.job_id,
                "cancellation interrupted final phase-progress refresh"
            );
        }
        Err(error) => {
            tracing::debug!(
                namespace = run.namespace,
                job_id = run.job_id,
                %error,
                "final phase-progress refresh unavailable"
            );
        }
    }
}

/// The refresh body: acquire the cached client, sample until the phases
/// settle, release. Every step is best-effort; a missing provider, a
/// cancellation, or a client error all abandon the refresh without failing
/// the completion.
async fn collect_final_phases(
    ctx: &HandlerContext,
    run: &CompletionRun,
    key: &str,
    mut cancellation: tokio::sync::watch::Receiver<bool>,
) -> Result<Map<String, Value>, FetchFailure> {
    let Some(clients) = fetch_clients() else {
        return Err(FetchFailure::Other(FetchError::other(
            "progress client cache is not installed",
        )));
    };
    // `_get_phase_refresh_client`: never block cancellation on the acquire.
    if *cancellation.borrow_and_update() {
        return Err(FetchFailure::Cancelled);
    }
    let progress_client =
        completion_fetch::await_or_cancel(clients.acquire(key), Some(&mut cancellation)).await?;
    if *cancellation.borrow_and_update() {
        clients.release(key).await;
        return Err(FetchFailure::Cancelled);
    }
    let result = async {
        let host =
            crate::operator::objects::names::controller_dns_name(&run.jobset_name, &run.namespace)
                .map_err(|error| FetchFailure::Other(FetchError::other(error.to_string())))?;
        collect_final_phase_progress(ctx, &progress_client, &host, &mut cancellation).await
    }
    .await;
    clients.release(key).await;
    result
}

/// Collect the latest complete phase snapshot within the settle budget.
///
/// Ports `completion._collect_final_phase_progress`: up to
/// `PHASE_SETTLE_ATTEMPTS` re-samples with `PHASE_SETTLE_DELAY_SEC` between
/// them while any phase still reports unfinished work.
async fn collect_final_phase_progress(
    ctx: &HandlerContext,
    progress_client: &Rc<dyn ResultsFetchClient>,
    host: &str,
    cancellation: &mut tokio::sync::watch::Receiver<bool>,
) -> Result<Map<String, Value>, FetchFailure> {
    let attempts = u64::try_from(ctx.config().results.phase_settle_attempts).unwrap_or(0);
    let mut phases_data = Map::new();
    for attempt in 0..=attempts {
        let progress = completion_fetch::await_or_cancel(
            progress_client.get_progress(host),
            Some(cancellation),
        )
        .await?
        .map_err(FetchFailure::Other)?;
        if *cancellation.borrow_and_update() {
            return Err(FetchFailure::Cancelled);
        }
        if progress
            .get("connection_error")
            .is_some_and(value_is_truthy)
        {
            break;
        }
        // The controller's `start_ns` is Unix-epoch (`time.time_ns()`), so the
        // elapsed term must use the clock's UTC projection, never the bare
        // monotonic reading.
        let sample = build_final_phase_sample(&progress, ctx.clock().now_utc_ns())
            .map_err(|error| FetchFailure::Other(FetchError::other(error)))?;
        let settling = !sample.is_empty() && final_phases_still_settling(&sample);
        if !sample.is_empty() {
            phases_data = sample;
        }
        // `not sample or not settling or attempt == attempts` — the CURRENT
        // sample gates the settle loop, not the last good one.
        if !settling || attempt == attempts {
            break;
        }
        completion_fetch::await_or_cancel(
            ctx.clock().sleep(Duration::from_secs_f64(
                ctx.config().results.phase_settle_delay_sec,
            )),
            Some(cancellation),
        )
        .await?;
        if *cancellation.borrow_and_update() {
            return Err(FetchFailure::Cancelled);
        }
    }
    Ok(phases_data)
}

/// Convert one controller progress response to the CR status shape.
///
/// Ports `completion._build_final_phase_sample` with the Python pipeline's
/// skip/abort split: a phase whose WIRE fields fail the
/// `CombinedPhaseStats` parse (`progress_client._parse_progress_response`) is
/// skipped with the Python warning and the rest of the sample stands, while a
/// phase whose PROJECTED counters fail the `PhaseProgress` re-validation
/// ([`PhaseRejection::InvalidProjection`]) aborts the whole sample, discarding
/// the phases already projected — exactly as the pydantic `ValidationError`
/// propagates out of `_build_final_phase_sample`.
pub(crate) fn build_final_phase_sample(
    progress: &Value,
    now_ns: i64,
) -> Result<Map<String, Value>, String> {
    project_phase_sample(progress, now_ns, None)
}

/// The live variant of [`build_final_phase_sample`]: the most recently started
/// phase is projected even when it has sent nothing yet (a time-based or
/// agentic phase with no request budget), so `status.currentPhase` always names
/// a key of `status.phases`. Returns the sample and that phase's name.
/// Ports `build_phase_progress(allow_empty=True)` for the live push.
pub(crate) fn build_live_phase_sample(
    progress: &Value,
    now_ns: i64,
) -> Result<(Map<String, Value>, Option<String>), String> {
    let current = most_recent_started_phase(progress);
    let sample = project_phase_sample(progress, now_ns, current.as_deref())?;
    Ok((sample, current))
}

/// The most recently started phase name (`start_ns > 0`, first on ties).
fn most_recent_started_phase(progress: &Value) -> Option<String> {
    progress
        .get("phases")
        .and_then(Value::as_object)?
        .iter()
        .filter_map(|(name, stats)| {
            let start = stats.get("start_ns").and_then(Value::as_i64)?;
            (start > 0).then_some((name, start))
        })
        .reduce(|best, candidate| {
            if candidate.1 > best.1 {
                candidate
            } else {
                best
            }
        })
        .map(|(name, _)| name.clone())
}

fn project_phase_sample(
    progress: &Value,
    now_ns: i64,
    allow_empty_phase: Option<&str>,
) -> Result<Map<String, Value>, String> {
    let mut sample = Map::new();
    let Some(phases) = progress.get("phases").and_then(Value::as_object) else {
        return Ok(sample);
    };
    for (phase, stats) in phases {
        match build_phase_progress_with(stats, now_ns, allow_empty_phase == Some(phase.as_str())) {
            Ok(Some(projected)) => {
                sample.insert(phase.clone(), projected);
            }
            // An unstarted phase with no counts projects to nothing.
            Ok(None) => {}
            Err(PhaseRejection::InvalidWire(reason)) => {
                tracing::warn!(phase = %phase, reason = %reason, "Skipping malformed phase");
            }
            Err(PhaseRejection::InvalidProjection(reason)) => return Err(reason),
        }
    }
    Ok(sample)
}

/// Whether any final phase snapshot still reports unfinished work.
///
/// Ports `completion._final_phases_still_settling`: the benchmark has already
/// ended, so every phase should read complete; check both completion flags so
/// a phase stuck at 284/300 is sampled again.
fn final_phases_still_settling(phases: &Map<String, Value>) -> bool {
    phases.values().any(|phase| {
        !(phase.get("isRequestsComplete").is_some_and(value_is_truthy)
            && phase.get("isRecordsComplete").is_some_and(value_is_truthy))
    })
}

/// Why one phase's stats did not make the final sample.
///
/// Ports the two validation layers a phase passes through in the Python
/// pipeline: the wire parse (`CombinedPhaseStats(**filtered)` in
/// `progress_client._parse_progress_response`), which SKIPS a malformed phase
/// with a warning and keeps the rest of the sample; and the status projection
/// (`PhaseProgress(...)` in `runtime_models.build_phase_progress`), whose
/// `ValidationError` propagates out of `_build_final_phase_sample` and aborts
/// the whole sample.
#[derive(Clone, Debug, PartialEq, Eq)]
enum PhaseRejection {
    /// A wire field failed `CombinedPhaseStats` validation — skip this phase.
    InvalidWire(String),
    /// A projected counter failed `PhaseProgress` re-validation (a negative
    /// computed in-flight count) — abort the whole sample.
    InvalidProjection(String),
}

/// Pydantic lax-mode `int` coercion of a wire value: a JSON integer, or an
/// integral float (`300.0` -> 300). A fractional float, a non-number, or a
/// magnitude beyond `i64` fails validation — pydantic's lax mode also coerces
/// integer strings and holds arbitrary-precision ints, but a serialized
/// `CombinedPhaseStats` never carries either (its counters are real JSON
/// numbers that fit `i64` by construction).
fn lax_int(value: &Value) -> Option<i64> {
    let Value::Number(number) = value else {
        return None;
    };
    if let Some(int) = number.as_i64() {
        return Some(int);
    }
    if let Some(unsigned) = number.as_u64() {
        return i64::try_from(unsigned).ok();
    }
    // The bounds are -2^63 and 2^63, both exactly representable, so the `as`
    // cast is lossless for the integral values that pass them.
    const I64_MIN_F64: f64 = -9_223_372_036_854_775_808.0;
    const I64_MAX_EXCLUSIVE_F64: f64 = 9_223_372_036_854_775_808.0;
    number.as_f64().and_then(|float| {
        (float.is_finite()
            && float.fract() == 0.0
            && (I64_MIN_F64..I64_MAX_EXCLUSIVE_F64).contains(&float))
        .then_some(float as i64)
    })
}

/// Project one phase's raw `/api/progress` stats into the K8s status shape.
///
/// Ports `runtime_models.build_phase_progress` over the wire payload
/// (`progress_models.CombinedPhaseStats`, snake_case fields) into the
/// `PhaseProgress.to_k8s_dict()` shape (camelCase, `None` fields excluded).
/// Wire fields are validated the way the pydantic parse validates them —
/// lax-int coercion, `ge=0` on the counters, `gt=0` on the expectation fields
/// — and a failure skips the phase ([`PhaseRejection::InvalidWire`]). The
/// computed in-flight counts are then re-validated the way `PhaseProgress`'s
/// `ge=0` fields are: a negative count fails the WHOLE sample
/// ([`PhaseRejection::InvalidProjection`]), because the `/api/progress`
/// snapshot can be momentarily inconsistent (a completion counted before its
/// send) and the Python refresh swallows the `ValidationError` without
/// staging `status.phases` at all. It is never clamped to zero.
#[cfg(test)]
#[allow(clippy::too_many_lines)]
fn build_phase_progress(stats: &Value, now_ns: i64) -> Result<Option<Value>, PhaseRejection> {
    build_phase_progress_with(stats, now_ns, false)
}

/// [`build_phase_progress`] with `allow_empty` keeping a phase that has
/// started but sent no request yet.
#[allow(clippy::too_many_lines)]
fn build_phase_progress_with(
    stats: &Value,
    now_ns: i64,
    allow_empty: bool,
) -> Result<Option<Value>, PhaseRejection> {
    let Some(stats) = stats.as_object() else {
        // `phase_data.items()` on a non-mapping raises in the Python parse,
        // which skips the phase with a warning.
        return Err(PhaseRejection::InvalidWire(
            "phase stats are not a mapping".to_owned(),
        ));
    };
    // A required `int = Field(default=0, ge=0)`: a missing key takes the model
    // default; an explicit `null`, a failed lax coercion, or a negative value
    // fails the phase.
    let int_field = |key: &str| -> Result<i64, PhaseRejection> {
        match stats.get(key) {
            None => Ok(0),
            Some(value) => lax_int(value).filter(|parsed| *parsed >= 0).ok_or_else(|| {
                PhaseRejection::InvalidWire(format!("{key} is not a valid non-negative integer"))
            }),
        }
    };
    // An optional `int | None = Field(default=None, ge=0)`.
    let opt_int = |key: &str| -> Result<Option<i64>, PhaseRejection> {
        match stats.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => lax_int(value)
                .filter(|parsed| *parsed >= 0)
                .map(Some)
                .ok_or_else(|| {
                    PhaseRejection::InvalidWire(format!(
                        "{key} is not a valid non-negative integer"
                    ))
                }),
        }
    };
    // The expectation fields are `int | None = Field(default=None, gt=0)`.
    let opt_positive_int = |key: &str| -> Result<Option<i64>, PhaseRejection> {
        match stats.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => lax_int(value)
                .filter(|parsed| *parsed > 0)
                .map(Some)
                .ok_or_else(|| {
                    PhaseRejection::InvalidWire(format!("{key} is not a valid positive integer"))
                }),
        }
    };
    // A `float | None` rate field (`ge=0`), or the `gt=0` expected duration.
    // NaN fails the bound comparison, as pydantic's does; a parsed JSON number
    // is always finite.
    let opt_float = |key: &str, positive: bool| -> Result<Option<f64>, PhaseRejection> {
        match stats.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => match value.as_f64().filter(|parsed| parsed.is_finite()) {
                Some(parsed) if (!positive && parsed >= 0.0) || (positive && parsed > 0.0) => {
                    Ok(Some(parsed))
                }
                _ => Err(PhaseRejection::InvalidWire(format!(
                    "{key} is not a valid {} number",
                    if positive { "positive" } else { "non-negative" }
                ))),
            },
        }
    };

    let total = opt_positive_int("total_expected_requests")?.unwrap_or(0);
    let requests_sent = int_field("requests_sent")?;
    if total == 0 && requests_sent == 0 && !allow_empty {
        return Ok(None);
    }
    let requests_completed = int_field("requests_completed")?;
    let requests_cancelled = int_field("requests_cancelled")?;
    let request_errors = int_field("request_errors")?;
    let sent_sessions = int_field("sent_sessions")?;
    let completed_sessions = int_field("completed_sessions")?;
    let cancelled_sessions = int_field("cancelled_sessions")?;
    let success_records = int_field("success_records")?;
    let error_records = int_field("error_records")?;

    let start_ns = opt_int("start_ns")?;
    let last_update_ns = opt_int("last_update_ns")?;
    let is_sending_complete = opt_int("sent_end_ns")?.is_some();
    let is_requests_complete = opt_int("requests_end_ns")?.is_some();
    let is_records_complete = opt_int("records_end_ns")?.is_some();
    let timeout_triggered = stats.get("timeout_triggered").is_some_and(value_is_truthy);
    let was_cancelled = stats.get("was_cancelled").is_some_and(value_is_truthy);
    let expected_duration_sec = opt_float("expected_duration_sec", true)?;
    let expected_num_sessions = opt_positive_int("expected_num_sessions")?;
    let final_requests_completed = opt_int("final_requests_completed")?;

    let elapsed = match (start_ns, last_update_ns) {
        (Some(start), Some(last)) => Some(round_digits((last - start) as f64 / 1_000_000_000.0, 1)),
        _ => None,
    };
    let phase_value = stats.get("phase").and_then(Value::as_str).unwrap_or("");
    let phase_name = stats
        .get("phase_name")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .unwrap_or(phase_value);
    let phase_kind = match stats.get("phase_kind").and_then(Value::as_str) {
        Some(kind) => kind.to_owned(),
        None => {
            if phase_value == "warmup" {
                "warmup".to_owned()
            } else {
                "profiling".to_owned()
            }
        }
    };

    // `CombinedPhaseStats.requests_progress_percent` — the max of the
    // count/time/session percentages, capped at 100; None without a start.
    let requests_progress_percent: Option<f64> = if start_ns.is_none() {
        None
    } else if is_requests_complete {
        Some(100.0)
    } else {
        let mut percentages: Vec<f64> = Vec::new();
        if total > 0 {
            percentages.push(requests_completed as f64 / total as f64 * 100.0);
        }
        // The expectation fields are validated `gt=0` above, so the Python
        // truthiness guards (`if self.expected_duration_sec:`) are plain
        // presence checks here.
        if let Some(expected) = expected_duration_sec
            && let Some(start) = start_ns
        {
            let elapsed_ns = now_ns - start;
            percentages.push(elapsed_ns as f64 / (expected * 1_000_000_000.0) * 100.0);
        }
        if let Some(expected) = expected_num_sessions {
            percentages.push(completed_sessions as f64 / expected as f64 * 100.0);
        }
        percentages
            .into_iter()
            .reduce(f64::max)
            .map(|percent| percent.min(100.0))
    };
    // `CombinedPhaseStats.records_progress_percent`. The sum runs in `i128`
    // for the same reason as the in-flight counts below: every counter is
    // `ge=0` with no ADDITIONAL validation maximum beyond the `i64` wire
    // representation, so two contract-valid counts near `i64::MAX` overflow
    // an `i64` addition. Both addends are non-negative, so the mathematical
    // sum is at most 2^64 - 2 and can only overflow into a NEGATIVE signed
    // result: a debug-build panic, or a release-build wrap to a negative
    // total (`i64::MAX + i64::MAX` wraps to `-2`) that publishes a negative
    // percentage.
    let total_records = i128::from(success_records) + i128::from(error_records);
    let records_progress_percent: Option<f64> = if let Some(final_completed) =
        final_requests_completed.filter(|completed| *completed > 0)
    {
        Some(total_records as f64 / final_completed as f64 * 100.0)
    } else if total > 0 {
        Some(total_records as f64 / total as f64 * 100.0)
    } else {
        None
    };

    let mut out = Map::new();
    // Field order follows `PhaseProgress`'s definition order; the dict is
    // byte-visible on the CR through the status patch.
    out.insert("phaseName".to_owned(), Value::String(phase_name.to_owned()));
    out.insert("phaseKind".to_owned(), Value::String(phase_kind));
    if let Some(value) = opt_int("phase_index")? {
        out.insert("phaseIndex".to_owned(), Value::from(value));
    }
    if let Some(value) = opt_int("profiling_index")? {
        out.insert("profilingIndex".to_owned(), Value::from(value));
    }
    out.insert(
        "requestsCompleted".to_owned(),
        Value::from(requests_completed),
    );
    out.insert("requestsSent".to_owned(), Value::from(requests_sent));
    out.insert("requestsTotal".to_owned(), Value::from(total));
    out.insert(
        "requestsCancelled".to_owned(),
        Value::from(requests_cancelled),
    );
    out.insert("requestsErrors".to_owned(), Value::from(request_errors));
    // `PhaseProgress.requests_in_flight`/`sessions_in_flight` are `ge=0`: a
    // momentarily inconsistent `/api/progress` snapshot (a completion counted
    // before its send) fails the pydantic re-validation, which propagates out
    // of `_build_final_phase_sample` and aborts the WHOLE sample — the
    // refresh stages nothing rather than publishing a negative count.
    //
    // The subtraction runs in `i128`. Every counter is `ge=0` with no
    // ADDITIONAL validation maximum beyond the `i64` wire representation, so
    // a contract-valid payload can carry counts near `i64::MAX`; Python's
    // arbitrary-precision ints then yield a hugely negative value that fails
    // the same `ge=0` re-validation. An `i64` subtraction would instead panic
    // in a debug build and, in release, wrap to a small POSITIVE count
    // (`0 - i64::MAX - i64::MAX` wraps to `2`) — publishing an in-flight
    // figure that overstates progress.
    let requests_in_flight =
        i128::from(requests_sent) - i128::from(requests_completed) - i128::from(requests_cancelled);
    if requests_in_flight < 0 {
        return Err(PhaseRejection::InvalidProjection(format!(
            "requests_in_flight is negative ({requests_in_flight})"
        )));
    }
    let requests_in_flight = i64::try_from(requests_in_flight).map_err(|_| {
        PhaseRejection::InvalidProjection(format!(
            "requests_in_flight exceeds the i64 range ({requests_in_flight})"
        ))
    })?;
    let sessions_in_flight =
        i128::from(sent_sessions) - i128::from(completed_sessions) - i128::from(cancelled_sessions);
    if sessions_in_flight < 0 {
        return Err(PhaseRejection::InvalidProjection(format!(
            "sessions_in_flight is negative ({sessions_in_flight})"
        )));
    }
    let sessions_in_flight = i64::try_from(sessions_in_flight).map_err(|_| {
        PhaseRejection::InvalidProjection(format!(
            "sessions_in_flight exceeds the i64 range ({sessions_in_flight})"
        ))
    })?;
    out.insert(
        "requestsInFlight".to_owned(),
        Value::from(requests_in_flight),
    );
    out.insert(
        "requestsPerSecond".to_owned(),
        Value::from(round_digits(
            opt_float("requests_per_second", false)?.unwrap_or(0.0),
            2,
        )),
    );
    out.insert(
        "requestsProgressPercent".to_owned(),
        Value::from(round_digits(requests_progress_percent.unwrap_or(0.0), 1)),
    );
    out.insert("sessionsSent".to_owned(), Value::from(sent_sessions));
    out.insert(
        "sessionsCompleted".to_owned(),
        Value::from(completed_sessions),
    );
    out.insert(
        "sessionsCancelled".to_owned(),
        Value::from(cancelled_sessions),
    );
    out.insert(
        "sessionsInFlight".to_owned(),
        Value::from(sessions_in_flight),
    );
    out.insert("recordsSuccess".to_owned(), Value::from(success_records));
    out.insert("recordsError".to_owned(), Value::from(error_records));
    out.insert(
        "recordsPerSecond".to_owned(),
        Value::from(round_digits(
            opt_float("records_per_second", false)?.unwrap_or(0.0),
            2,
        )),
    );
    out.insert(
        "recordsProgressPercent".to_owned(),
        Value::from(round_digits(records_progress_percent.unwrap_or(0.0), 1)),
    );
    out.insert(
        "sendingComplete".to_owned(),
        Value::from(is_sending_complete),
    );
    out.insert(
        "isRequestsComplete".to_owned(),
        Value::from(is_requests_complete),
    );
    out.insert(
        "isRecordsComplete".to_owned(),
        Value::from(is_records_complete),
    );
    out.insert(
        "timeoutTriggered".to_owned(),
        Value::from(timeout_triggered),
    );
    out.insert("wasCancelled".to_owned(), Value::from(was_cancelled));
    if let Some(value) = opt_float("requests_eta_sec", false)? {
        out.insert(
            "requestsEtaSeconds".to_owned(),
            Value::from(value.round_ties_even() as i64),
        );
    }
    if let Some(value) = opt_float("records_eta_sec", false)? {
        out.insert(
            "recordsEtaSeconds".to_owned(),
            Value::from(value.round_ties_even() as i64),
        );
    }
    if let Some(value) = expected_duration_sec {
        out.insert(
            "expectedDurationSeconds".to_owned(),
            Value::from(round_digits(value, 1)),
        );
    }
    if let Some(value) = elapsed {
        out.insert("elapsedTimeSeconds".to_owned(), Value::from(value));
    }
    Ok(Some(Value::Object(out)))
}

/// Read run cancellation from the canonical exports, with the native
/// fallback. Ports `completion._exported_run_was_cancelled`.
///
/// The JSON export's top-level `was_cancelled` is canonical; the native report
/// carries the same verdict under `summary.was_cancelled`. A disagreement
/// between the two is a hard error (`ValueError` in the Python — the caller
/// treats it as an unexpected handler failure, retried at the default
/// backoff), because publishing either verdict silently would be wrong.
///
/// Both names come from the run's verified export stem, so a run authored with
/// `artifacts.prefix` resolves its stem-derived report
/// (`<stem>_aiperf-v2.json`) rather than silently losing the native verdict.
///
/// # Errors
///
/// `Err` with the exact Python message when the two exports disagree.
fn exported_run_was_cancelled(
    dest_dir: &Path,
    downloaded: &[String],
    key_names: &KeyExportNames,
) -> Result<bool, String> {
    let json_name = key_names.json_name.as_ref();
    let mut canonical: Option<bool> = None;
    for name in [format!("{json_name}.zst"), json_name.to_owned()] {
        if !downloaded.contains(&name) {
            continue;
        }
        let Some(payload) = results_flags::load_metrics_payload(&dest_dir.join(&name)) else {
            continue;
        };
        if let Some(Value::Bool(verdict)) = payload.get("was_cancelled") {
            canonical = Some(*verdict);
            break;
        }
    }

    let mut native: Option<bool> = None;
    let report_name = key_names.report_name.as_ref();
    if downloaded.iter().any(|name| name == report_name) {
        let payload = results_flags::load_metrics_payload(&dest_dir.join(report_name));
        if let Some(payload) = payload
            && let Some(Value::Bool(verdict)) = payload
                .get("summary")
                .and_then(Value::as_object)
                .and_then(|summary| summary.get("was_cancelled"))
        {
            native = Some(*verdict);
        }
    }
    if let (Some(canonical), Some(native)) = (canonical, native)
        && canonical != native
    {
        return Err("Conflicting cancellation verdicts in native and JSON exports".to_owned());
    }
    Ok(canonical == Some(true) || native == Some(true))
}

/// Populate metrics/summary/resultsPath on the staged status.
///
/// Ports `completion._record_results_on_status`. The disk work (file-metrics
/// parse, ready-marker and latest-pointer writes) runs in one blocking task;
/// the returned values are staged into `staged` back on the engine thread.
/// The on-disk publication order is load-bearing and stays
/// marker-then-pointer inside the blocking task.
#[allow(clippy::too_many_arguments)]
async fn record_results_on_status(
    ctx: &HandlerContext,
    run: &CompletionRun,
    result: &ControllerFetchResult,
    staged: &mut StagedCompletion,
    has_metrics: bool,
    has_files: bool,
    terminal_phase: Option<&str>,
    terminal_error: Option<&str>,
) -> Result<(), HandlerError> {
    struct Recorded {
        results: Option<Value>,
        summary: Option<Map<String, Value>>,
        published: Option<(PathBuf, i64)>,
        logged_file_metrics: bool,
    }

    let epoch = run.epoch.clone();
    let base = ctx.results_dir().to_path_buf();
    let dest_dir = run.dest_dir(ctx);
    let namespace = run.namespace.clone();
    let job_id = run.job_id.clone();
    let key_names = run.key_names.clone();
    let metrics = result.metrics.clone();
    let downloaded = result.downloaded.clone();
    let terminal_phase = terminal_phase.map(str::to_owned);
    let terminal_error = terminal_error.map(str::to_owned);

    let recorded = blocking(move || -> Result<Recorded, String> {
        let mut recorded = Recorded {
            results: None,
            summary: None,
            published: None,
            logged_file_metrics: false,
        };
        if has_metrics {
            // /api/metrics filters out ERROR_ONLY metrics (e.g.
            // error_request_count). Merge missing keys from the JSON export
            // before scrubbing so error counters appear in status.results
            // even when the live API path is used. API metrics take
            // precedence for any key present in both.
            let mut raw = metrics.unwrap_or(Value::Object(Map::new()));
            if has_files
                && raw.get("metrics").is_some_and(Value::is_object)
                && let Some(file_metrics) =
                    parse_metrics_from_files(&dest_dir, &downloaded, key_names.json_name.as_ref())
                && let Some(file_inner) = file_metrics.get("metrics").and_then(Value::as_object)
            {
                let mut merged = file_inner.clone();
                if let Some(raw_inner) = raw.get("metrics").and_then(Value::as_object) {
                    for (key, value) in raw_inner {
                        merged.insert(key.clone(), value.clone());
                    }
                }
                if let Value::Object(raw_map) = &mut raw {
                    raw_map.insert("metrics".to_owned(), Value::Object(merged));
                }
            }
            let metrics_for_status = scrub_non_finite(&metrics_payload_for_status(&raw));
            let summary = metrics_summary_status_dict(&metrics_for_status);
            recorded.results = Some(metrics_for_status);
            if !summary.is_empty() {
                recorded.summary = Some(summary);
            }
        } else if has_files {
            // API metrics empty/unavailable but files downloaded: parse the
            // metrics from the JSON export so status.results AND
            // status.summary both populate (kube-list reads the summary).
            if let Some(file_metrics) =
                parse_metrics_from_files(&dest_dir, &downloaded, key_names.json_name.as_ref())
            {
                let file_metrics_for_status =
                    scrub_non_finite(&metrics_payload_for_status(&Value::Object(file_metrics)));
                let summary = metrics_summary_status_dict(&file_metrics_for_status);
                recorded.results = Some(file_metrics_for_status);
                if !summary.is_empty() {
                    recorded.summary = Some(summary);
                }
                recorded.logged_file_metrics = true;
            }
        }

        if has_files && results_flags::key_files_materialized(&dest_dir, &key_names) {
            // Publication order is load-bearing and must stay
            // marker-then-pointer: the ready marker is what makes the run
            // readable at all, and latest.txt is what makes readers resolve
            // "latest" TO this epoch. Both writes are individually atomic
            // (fsync + rename), so there is no partial-file window.
            write_ready_marker(
                &dest_dir,
                &ReadyMarkerOptions {
                    was_cancelled: terminal_phase.as_deref() == Some("Cancelled"),
                    terminal_phase: terminal_phase.clone(),
                    terminal_error: terminal_error.clone(),
                    partial: false,
                    failed_exporters: Vec::new(),
                    honor_cancel_intent: true,
                },
            )
            .map_err(|error| error.to_string())?;
            write_latest(&base, &namespace, &job_id, &epoch).map_err(|error| error.to_string())?;
            let epoch_int = epoch.parse::<i64>().map_err(|error| error.to_string())?;
            recorded.published = Some((dest_dir.clone(), epoch_int));
        }
        Ok(recorded)
    })
    .await?
    .map_err(HandlerError::unexpected)?;

    if let Some(results) = recorded.results {
        staged.results_fields.insert("results".to_owned(), results);
    }
    if let Some(summary) = recorded.summary {
        staged
            .results_fields
            .insert("summary".to_owned(), Value::Object(summary));
    }
    if let Some((dest_dir, epoch_int)) = recorded.published {
        staged.results_fields.insert(
            "resultsPath".to_owned(),
            Value::String(dest_dir.display().to_string()),
        );
        staged
            .results_fields
            .insert("runEpoch".to_owned(), Value::from(epoch_int));
        tracing::info!(
            count = result.downloaded.len(),
            dest_dir = %dest_dir.display(),
            "downloaded result files"
        );
    }
    if recorded.logged_file_metrics {
        tracing::info!(job_id = run.job_id, "parsed metrics from result files");
    }
    Ok(())
}

// ============================================================================
// MetricsSummary and the non-finite scrub
// ============================================================================

/// The curated status.summary tag allowlist (`runtime_models._SUMMARY_TAGS`),
/// in definition order.
const SUMMARY_TAGS: &[&str] = &[
    "request_throughput",
    "output_token_throughput",
    "total_token_throughput",
    "output_token_throughput_per_user",
    "prefill_throughput_per_user",
    "e2e_output_token_throughput",
    "image_throughput",
    "goodput",
    "request_latency",
    "time_to_first_token",
    "time_to_first_output_token",
    "time_to_second_token",
    "inter_token_latency",
    "inter_chunk_latency",
    "image_latency",
    "input_sequence_length",
    "output_sequence_length",
    "output_token_count",
    "reasoning_token_count",
    "error_isl",
    "osl_mismatch_diff_pct",
    "osl_mismatch_count",
    "usage_prompt_tokens",
    "usage_completion_tokens",
    "usage_total_tokens",
    "usage_reasoning_tokens",
    "usage_prompt_tokens_diff_pct",
    "usage_completion_tokens_diff_pct",
    "usage_reasoning_tokens_diff_pct",
    "usage_discrepancy_count",
    "request_count",
    "good_request_count",
    "error_request_count",
    "completed_request_count",
    "total_isl",
    "total_osl",
    "total_error_isl",
    "total_output_tokens",
    "total_usage_prompt_tokens",
    "total_usage_completion_tokens",
    "total_usage_total_tokens",
    "total_reasoning_tokens",
    "benchmark_duration",
    "num_images",
    "video_inference_time",
    "video_peak_memory",
    "http_req_duration",
    "http_req_total",
    "http_req_waiting",
    "http_req_blocked",
    "http_req_connecting",
    "http_req_dns_lookup",
    "http_req_sending",
    "http_req_receiving",
    "http_req_connection_overhead",
    "http_req_connection_reused",
    "http_req_chunks_sent",
    "http_req_chunks_received",
    "http_req_data_sent",
    "http_req_data_received",
];

/// `finite.is_finite_value`: a finite real number, with Python's `float()`
/// coercion of numeric strings. Booleans, null, and containers are not metric
/// values.
fn is_finite_value(value: &Value) -> bool {
    match value {
        Value::Number(number) => number.as_f64().is_some_and(f64::is_finite),
        Value::String(text) => text.trim().parse::<f64>().ok().is_some_and(f64::is_finite),
        _ => false,
    }
}

/// `float(x)` coercion for a parsed JSON scalar, or `None`.
fn coerce_f64(value: &Value) -> Option<f64> {
    match value {
        Value::Number(number) => number.as_f64(),
        Value::String(text) => text.trim().parse::<f64>().ok(),
        _ => None,
    }
}

/// Project native report series at the CR boundary, not in retained artifacts.
/// Select the sole series or unique unlabeled aggregate, matching the canonical
/// summary exporter. Ambiguous/labeled-only populations must not be summed.
fn metric_for_status(metric: &Value) -> Option<Value> {
    let Some(series) = metric.get("series") else {
        return Some(metric.clone());
    };
    let series = series.as_array()?;
    let selected = match series.as_slice() {
        [single] => single,
        many => {
            let mut aggregates = many
                .iter()
                .filter(|entry| entry.get("labels").is_none_or(Value::is_null));
            let first = aggregates.next()?;
            if aggregates.next().is_some() {
                return None;
            }
            first
        }
    };
    let stats = selected.get("stats")?.as_object()?;
    let mut flat = Map::new();
    if let Some(unit) = metric.get("unit") {
        flat.insert("unit".to_owned(), unit.clone());
    }
    if let Some(value) = stats.get("value").or_else(|| stats.get("total")) {
        // Scalars and counters are avg-only in the canonical export.
        flat.insert("avg".to_owned(), value.clone());
    } else {
        for key in ["avg", "min", "max", "std", "sum", "count"] {
            if let Some(value) = stats.get(key) {
                flat.insert(key.to_owned(), value.clone());
            }
        }
        if let Some(percentiles) = stats.get("percentiles").and_then(Value::as_object) {
            for key in ["p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99"] {
                if let Some(value) = percentiles.get(key) {
                    flat.insert(key.to_owned(), value.clone());
                }
            }
        }
    }
    Some(Value::Object(flat))
}

/// Preserve the metrics envelope and metadata while flattening native tag values
/// for `status.results` (and live-status recovery). Already-flat exports pass
/// through unchanged; native artifacts themselves are never rewritten.
pub(crate) fn metrics_payload_for_status(metrics: &Value) -> Value {
    let mut payload = metrics.clone();
    let inner = if payload.get("metrics").is_some_and(Value::is_object) {
        payload.get_mut("metrics").and_then(Value::as_object_mut)
    } else {
        payload.as_object_mut()
    };
    if let Some(inner) = inner {
        *inner = inner
            .iter()
            .filter_map(|(tag, metric)| {
                metric_for_status(metric).map(|metric| (tag.clone(), metric))
            })
            .collect();
    }
    payload
}

/// `runtime_models._normalize_to_by_tag`: read the tag-keyed metric mapping
/// from either the `{"metrics": {...}}` envelope, a bare tag map, or a list
/// of `{"tag": ...}` entries.
fn normalize_to_by_tag(metrics: &Value) -> Map<String, Value> {
    let raw = metrics.get("metrics").unwrap_or(metrics);
    let mut by_tag = Map::new();
    if let Some(map) = raw.as_object() {
        for (key, value) in map {
            if value.is_object()
                && let Some(metric) = metric_for_status(value)
            {
                by_tag.insert(key.clone(), metric);
            }
        }
    } else if let Some(list) = raw.as_array() {
        for entry in list {
            if let Some(object) = entry.as_object()
                && let Some(tag) = object.get("tag").and_then(Value::as_str)
            {
                by_tag.insert(tag.to_owned(), entry.clone());
            }
        }
    }
    by_tag
}

/// `runtime_models._metric_dict_is_finite`: every value in the metric dict
/// must be finite (non-numeric values don't count against it).
fn metric_dict_is_finite(metric: &Value) -> bool {
    match metric.as_object() {
        Some(map) => map
            .values()
            .all(|value| !matches!(value, Value::Number(_)) || is_finite_value(value)),
        None => false,
    }
}

/// `runtime_models._derived_scalars`: `total_requests` and `error_rate`
/// derived from the count/gauge tags, with the top-level fallbacks.
fn derived_scalars(metrics: &Value, by_tag: &Map<String, Value>) -> Map<String, Value> {
    let mut out = Map::new();
    let avg = |tag: &str| {
        by_tag
            .get(tag)
            .and_then(|entry| entry.get("avg"))
            .filter(|value| !value.is_null())
    };
    let request_count = avg("request_count");
    let error_count = avg("error_request_count");
    let completed_count = avg("completed_request_count");
    let error_rate = avg("request_error_rate");
    let request_count_bad = request_count.is_some_and(|value| !is_finite_value(value));
    let error_count_bad = error_count.is_some_and(|value| !is_finite_value(value));
    let successes = request_count
        .filter(|&v| is_finite_value(v))
        .and_then(coerce_f64)
        .unwrap_or(0.0);
    let errors = error_count
        .filter(|&v| is_finite_value(v))
        .and_then(coerce_f64)
        .unwrap_or(0.0);
    let completed = completed_count
        .filter(|&v| is_finite_value(v))
        .and_then(coerce_f64)
        .unwrap_or(0.0);
    let total = if completed > 0.0 {
        completed
    } else {
        successes + errors
    };
    if total > 0.0 {
        out.insert("total_requests".to_owned(), Value::from(total as i64));
    }
    if let Some(rate) = error_rate
        .filter(|v| is_finite_value(v))
        .and_then(coerce_f64)
    {
        out.insert(
            "error_rate".to_owned(),
            Value::from((rate / 100.0).clamp(0.0, 1.0)),
        );
    } else if total > 0.0 && !request_count_bad && !error_count_bad {
        out.insert("error_rate".to_owned(), Value::from(errors / total));
    }
    if !out.contains_key("error_rate")
        && let Some(rate) = metrics
            .get("error_rate")
            .filter(|&v| is_finite_value(v))
            .and_then(coerce_f64)
    {
        out.insert("error_rate".to_owned(), Value::from(rate));
    }
    if !out.contains_key("total_requests")
        && let Some(count) = metrics
            .get("request_count")
            .filter(|v| is_finite_value(v))
            .and_then(coerce_f64)
    {
        out.insert("total_requests".to_owned(), Value::from(count as i64));
    }
    out
}

/// `runtime_models.MetricsSummary.from_metrics(...).data`: the allowlisted,
/// finite-only tag projection plus the derived scalars.
///
/// An absent or empty payload projects to an empty map (Python returns the
/// empty `data` dict, which callers treat as "no summary").
fn metrics_summary_from_metrics(metrics: &Value) -> Map<String, Value> {
    if !value_is_truthy(metrics) {
        return Map::new();
    }
    let by_tag = normalize_to_by_tag(metrics);
    let mut data = Map::new();
    for tag in SUMMARY_TAGS {
        if let Some(metric) = by_tag.get(*tag)
            && metric_dict_is_finite(metric)
        {
            data.insert((*tag).to_owned(), metric.clone());
        }
    }
    data.extend(derived_scalars(metrics, &by_tag));
    data
}

/// `runtime_models._round_summary`: recursively round status floats to two
/// decimals, retaining nine for the `error_rate` fraction keys.
fn round_summary(value: &Value, ndigits: u32) -> Value {
    match value {
        Value::Number(number) => match number.as_f64() {
            // Python rounds only `float`; ints pass through unchanged.
            Some(value) if number.is_f64() => {
                serde_json::Number::from_f64(round_digits(value, ndigits))
                    .map_or(Value::Null, Value::Number)
            }
            _ => value.clone(),
        },
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(key, value)| {
                    (
                        key.clone(),
                        round_summary(value, if key == "error_rate" { 9 } else { ndigits }),
                    )
                })
                .collect(),
        ),
        Value::Array(list) => Value::Array(
            list.iter()
                .map(|value| round_summary(value, ndigits))
                .collect(),
        ),
        _ => value.clone(),
    }
}

/// `runtime_models.MetricsSummary.from_metrics(...).to_status_dict()`.
///
/// Public so the results-server's archived-job projection can curate a
/// persisted `profile_export_aiperf.json` into the same `status.summary`
/// shape a live CR carries, instead of reimplementing the allowlist.
pub fn metrics_summary_status_dict(metrics: &Value) -> Map<String, Value> {
    let Value::Object(rounded) =
        round_summary(&Value::Object(metrics_summary_from_metrics(metrics)), 2)
    else {
        return Map::new();
    };
    rounded
}

/// `finite.scrub_non_finite` over a parsed JSON value: non-finite numbers
/// become `null`, containers recurse, everything else passes through.
///
/// A `serde_json::Value` cannot hold a non-finite number, so on parsed input
/// this is the identity; the walk remains as the explicit contract guard for
/// computed values inserted by the pipeline.
fn scrub_non_finite(value: &Value) -> Value {
    match value {
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(key, value)| (key.clone(), scrub_non_finite(value)))
                .collect(),
        ),
        Value::Array(list) => Value::Array(list.iter().map(scrub_non_finite).collect()),
        _ => value.clone(),
    }
}

// ============================================================================
// Phase-count reconciliation (completion._reconcile_phase_counts_from_results)
// ============================================================================

/// Trust the final exports over a dying controller's sampled phase counters.
///
/// Ports `completion._reconcile_phase_counts_from_results`: the
/// `phase_manifest.json` owns exact per-phase counts; without it, the
/// aggregate `request_count` metric repairs exactly one identifiable
/// profiling-kind phase. The staged `status.phases` from the final refresh
/// wins over the live CR's copy; the corrected map is staged only when a
/// repair actually changed it. Scoped to successful runs: a failed or partial
/// run keeps the counters that show how far it actually got.
fn reconcile_phase_counts_from_results(
    staged: &mut StagedCompletion,
    status: Option<&Value>,
    result: &ControllerFetchResult,
    flags: &ResultFlags,
    phase_manifest: Option<&Value>,
) {
    if !flags.success {
        return;
    }

    // Read the STAGED phases first: the final progress re-sample only writes
    // into the patch when the controller was still answering, and by
    // completion it frequently is not — so on exactly the runs that need
    // reconciling, the stale block lives only in the existing status.
    let mut phases = match staged.phases.clone().or_else(|| {
        status
            .and_then(|status| status.get("phases"))
            .and_then(Value::as_object)
            .cloned()
    }) {
        Some(phases) => phases,
        None => return,
    };

    if let Some(manifest) = phase_manifest
        && let Some(changed) = results_flags::reconcile_phases_from_manifest(&mut phases, manifest)
    {
        if changed {
            staged.phases = Some(phases);
        }
        return;
    }

    // The aggregate fallback is gated on `has_metrics` rather than
    // `has_files`: a parsed `request_count` only exists because an
    // authoritative export was read, and the download list is NOT a reliable
    // proxy for that (sweep children routinely finish with the exports
    // promoted from the operator's own disk and an empty download list).
    if !flags.has_metrics {
        return;
    }
    let Some(metrics) = result.metrics.as_ref() else {
        return;
    };
    let summary = metrics_summary_from_metrics(metrics);
    let Some(request_count) = summary
        .get("request_count")
        .and_then(|entry| entry.get("avg"))
        .and_then(coerce_f64)
    else {
        return;
    };
    let Some(phase_name) = results_flags::select_single_results_phase(&phases) else {
        return;
    };
    let Some(results_phase) = phases.get_mut(&phase_name).and_then(Value::as_object_mut) else {
        return;
    };
    let authoritative = request_count as i64;
    if results_flags::repair_results_phase_counts(results_phase, authoritative, 0) {
        staged.phases = Some(phases);
    }
}

// ============================================================================
// Retention (completion._run_retention_pass + results_layout.schedule_index_drops)
// ============================================================================

/// Trim old run dirs after a successful write; never fatal on failure.
///
/// Ports `completion._run_retention_pass`: the rmtree walk runs in a blocking
/// task so a slow PVC prune cannot stall the engine loop, and the index drops
/// are scheduled back on the loop as fire-and-forget blocking tasks.
async fn run_retention_pass(ctx: &HandlerContext, namespace: &str, job_id: &str, epoch: &str) {
    let base = ctx.results_dir().to_path_buf();
    let keep = usize::try_from(ctx.config().results.retain_runs).unwrap_or(0);
    let retain_days = u64::try_from(ctx.config().results.retain_days).unwrap_or(0);
    let (namespace_owned, job_id_owned, epoch_owned) =
        (namespace.to_owned(), job_id.to_owned(), epoch.to_owned());
    // The age policy's reference instant routes through the injected clock
    // (the wall-clock projection of the engine anchor), never SystemTime.
    let now = std::time::UNIX_EPOCH
        + Duration::from_nanos(u64::try_from(ctx.clock().now_utc_ns()).unwrap_or(0));
    let deleted = match blocking(move || {
        aiperf_results::results_layout::enforce_retention_at(
            &base,
            &namespace_owned,
            &job_id_owned,
            &aiperf_results::results_layout::RetentionPolicy {
                keep,
                protect_epoch: Some(epoch_owned),
                retain_days,
                dry_run: false,
            },
            now,
        )
    })
    .await
    {
        Ok(Ok(deleted)) => deleted,
        Ok(Err(error)) => {
            tracing::warn!(
                namespace,
                job_id,
                %error,
                "retention pass failed; continuing"
            );
            return;
        }
        Err(error) => {
            tracing::warn!(namespace, job_id, %error, "retention pass failed; continuing");
            return;
        }
    };
    schedule_index_drops(&ctx.index_handle(), namespace, job_id, &deleted);
    if !deleted.is_empty() {
        tracing::info!(
            namespace,
            job_id,
            trimmed = deleted.len(),
            "retention: trimmed old runs"
        );
    }
}

/// Fire-and-forget `runs_index.delete_run` for retention-deleted epochs.
///
/// Ports `results_layout.schedule_index_drops`: the prune itself is pure
/// filesystem work offloaded via blocking task, so the index-drop scheduling
/// must happen back on the engine loop. A skipped or crash-lost drop
/// re-converges at the next operator startup bootstrap, which prunes rows
/// whose run dir no longer exists.
fn schedule_index_drops(
    index: &Arc<crate::runs_index::RunsIndex>,
    namespace: &str,
    job_id: &str,
    epochs: &[String],
) {
    if index.is_readonly() {
        return;
    }
    for epoch in epochs {
        let index = Arc::clone(index);
        let (namespace, job_id, epoch) = (namespace.to_owned(), job_id.to_owned(), epoch.clone());
        // The handle is deliberately not joined: the drop is fire-and-forget
        // and the blocking pool drives it to completion regardless.
        drop(tokio::task::spawn_blocking(move || {
            if let Err(error) = index.delete_run(&namespace, &job_id, &epoch) {
                tracing::warn!(
                    namespace,
                    job_id,
                    epoch,
                    %error,
                    "runs_index delete_run task failed during retention"
                );
            }
        }));
    }
}

// ============================================================================
// Index publication (completion._gather_index_inputs, _update_job_index_safe,
// the compensation helpers, _drop_index_row, _upsert_cancelled_phase)
// ============================================================================

/// Read the on-disk summary file and compute the index-upsert inputs.
///
/// Ports `completion._gather_index_inputs`: `(summary_blob, mtime_epoch,
/// end_time, total_size_bytes)`, all zero/None when nothing is on disk. The
/// summary blob is always the zstd bytes of the JSON export — the on-disk
/// `.zst` when present, else a fresh compression of the raw `.json`.
fn gather_index_inputs(
    dest_dir: &Path,
    json_name: &str,
) -> (Option<Vec<u8>>, i64, Option<String>, i64) {
    if !dest_dir.exists() {
        return (None, 0, None, 0);
    }

    let mut summary_blob = None;
    let mut end_time = None;
    let summary_zst = dest_dir.join(format!("{json_name}.zst"));
    let summary_raw = dest_dir.join(json_name);
    let read_result: Result<(), String> = (|| {
        if summary_zst.exists() {
            let blob = std::fs::read(&summary_zst).map_err(|error| error.to_string())?;
            let decoded =
                crate::runs_index::zstd_decompress(&blob).map_err(|error| error.to_string())?;
            let metrics: Value =
                serde_json::from_slice(&decoded).map_err(|error| error.to_string())?;
            end_time = index_end_time(&metrics);
            summary_blob = Some(blob);
        } else if summary_raw.exists() {
            let raw = std::fs::read(&summary_raw).map_err(|error| error.to_string())?;
            let metrics: Value = serde_json::from_slice(&raw).map_err(|error| error.to_string())?;
            end_time = index_end_time(&metrics);
            // The one-shot bulk compressor pledges the content size in the
            // frame header, byte-matching Python's `ZstdCompressor().compress`.
            summary_blob = Some(zstd::bulk::compress(&raw, 3).map_err(|error| error.to_string())?);
        }
        Ok(())
    })();
    if let Err(error) = read_result {
        tracing::warn!(
            dest_dir = %dest_dir.display(),
            %error,
            "completion: cannot read summary for index update"
        );
    }

    // Walk recursively: nested dirs (``checkpoints/``) hold real bytes, and a
    // flat listing would under-report the run against its siblings. A stat
    // failure anywhere zeroes the total, as the Python `sum(...)` aborts.
    let measured: Result<(i64, i64), ()> = (|| {
        let mut total_size = 0_i64;
        let mut stack = vec![dest_dir.to_path_buf()];
        while let Some(dir) = stack.pop() {
            let entries = std::fs::read_dir(&dir).map_err(|_| ())?;
            for entry in entries {
                let entry = entry.map_err(|_| ())?;
                let path = entry.path();
                if entry.file_type().map_err(|_| ())?.is_dir() {
                    stack.push(path);
                } else if path.is_file() {
                    let metadata = path.metadata().map_err(|_| ())?;
                    total_size =
                        total_size.saturating_add(i64::try_from(metadata.len()).unwrap_or(0));
                }
            }
        }
        let mtime = dest_dir
            .metadata()
            .and_then(|metadata| metadata.modified())
            .map_err(|_| ())?;
        let mtime_epoch = time_epoch_seconds(mtime);
        Ok((mtime_epoch, total_size))
    })();
    let (mtime_epoch, total_size) = measured.unwrap_or((0, 0));

    (summary_blob, mtime_epoch, end_time, total_size)
}

/// `metrics.get("end_time")` passed through to the index upsert the way the
/// Python sqlite3 binding renders it into the TEXT-affinity column: strings
/// verbatim, numbers and booleans in their SQLite text form, anything else
/// (nulls, arrays, objects) absent.
fn index_end_time(metrics: &Value) -> Option<String> {
    match metrics.get("end_time") {
        Some(Value::String(text)) => Some(text.clone()),
        Some(Value::Number(number)) => Some(number.to_string()),
        // sqlite3 binds a Python bool as INTEGER 0/1, which the TEXT-affinity
        // column then stores as '0'/'1'.
        Some(Value::Bool(flag)) => Some(if *flag { "1" } else { "0" }.to_owned()),
        _ => None,
    }
}

/// `int(st_mtime)`: whole epoch seconds, truncating toward zero.
fn time_epoch_seconds(time: std::time::SystemTime) -> i64 {
    match time.duration_since(std::time::UNIX_EPOCH) {
        Ok(duration) => i64::try_from(duration.as_secs()).unwrap_or(i64::MAX),
        Err(error) => -i64::try_from(error.duration().as_secs()).unwrap_or(i64::MAX),
    }
}

/// Update the runs index; on failure, degrade gracefully.
///
/// Ports `completion._update_job_index_safe`. Results are already persisted
/// to disk, so a failure here only affects discoverability: don't retry the
/// whole completion handler — set the IndexUpdated condition and emit the
/// event instead. The in-DB latest pointer advances only when the key files
/// are materialized AND `latest.txt` accepted this exact epoch. A transient
/// apiserver failure from the identity re-reads re-raises as a retryable
/// handler error rather than permanently degrading a healthy run to
/// `IndexUpdated=False`.
///
/// Returns whether the index was updated.
#[allow(clippy::too_many_arguments)]
async fn update_job_index_safe(
    ctx: &HandlerContext,
    run: &CompletionRun,
    staged: &mut StagedCompletion,
    phase: &str,
    summary_blob: Option<&[u8]>,
    metrics: Option<&Value>,
    downloaded_files: &[String],
    error: Option<&str>,
    mtime_epoch: i64,
    end_time: Option<&str>,
    total_size_bytes: i64,
) -> Result<bool, HandlerError> {
    if completion_cancelled(ctx, run) {
        return Ok(false);
    }
    if !parent_identity_is_current(ctx, run, "runs_index publication").await? {
        return Ok(false);
    }

    let index = ctx.index_handle();
    let base = ctx.results_dir().to_path_buf();
    let result: Result<bool, IndexFailure> = async {
        let metrics_value = metrics.cloned().unwrap_or(Value::Object(Map::new()));
        // `metrics or {}` in the Python; a truthy non-dict fails the upsert's
        // `.get` and lands in the generic error path there, so refuse it the
        // same way here rather than silently indexing an empty payload.
        if !metrics_value.is_object() {
            return Err(IndexFailure::Other(
                "metrics payload is not a mapping".to_owned(),
            ));
        }
        {
            let index = Arc::clone(&index);
            let (namespace, job_id, epoch) =
                (run.namespace.clone(), run.job_id.clone(), run.epoch.clone());
            let blob = summary_blob.unwrap_or(&[]).to_vec();
            let files = downloaded_files.to_vec();
            let phase = phase.to_owned();
            let error = error.map(str::to_owned);
            let end_time = end_time.map(str::to_owned);
            blocking(move || -> Result<(), crate::runs_index::IndexError> {
                // Publish the verdict, its cause and retained results together.
                // A Failed/NULL seed is observable and can latch before a
                // second error update; the index API already accepts the cause.
                let cause = if matches!(
                    phase.as_str(),
                    "Succeeded" | "PartiallyFailed" | "Cancelled"
                ) {
                    None
                } else {
                    error.as_deref()
                };
                index.upsert_run_completed(
                    &namespace,
                    &job_id,
                    &epoch,
                    &blob,
                    &metrics_value,
                    &files,
                    mtime_epoch,
                    None,
                    end_time.as_deref(),
                    total_size_bytes,
                    &phase,
                    cause,
                )?;
                Ok(())
            })
            .await
            .map_err(IndexFailure::Fatal)?
            .map_err(|error| IndexFailure::Other(error.to_string()))?;
        }
        if delete_index_row_if_inactive(ctx, run)
            .await
            .map_err(IndexFailure::Fatal)?
        {
            return Ok(false);
        }
        // Only advance the in-DB latest pointer once the authoritative export
        // is materialized on disk AND latest.txt accepted this exact epoch.
        let latest_matches = {
            let dest_dir = run.dest_dir(ctx);
            let key_names = run.key_names.clone();
            let base = base.clone();
            let namespace = run.namespace.clone();
            let job_id = run.job_id.clone();
            let epoch = run.epoch.clone();
            blocking(move || {
                // resolve_latest's read failure lands in the generic index
                // failure path, as the Python `except Exception` does.
                let latest = resolve_latest(&base, &namespace, &job_id)
                    .map_err(|error| IndexFailure::Other(error.to_string()))?;
                Ok(results_flags::key_files_materialized(&dest_dir, &key_names)
                    && latest.as_deref() == Some(epoch.as_str()))
            })
            .await
            .map_err(IndexFailure::Fatal)??
        };
        if latest_matches {
            let index = Arc::clone(&index);
            let (namespace, job_id, epoch) =
                (run.namespace.clone(), run.job_id.clone(), run.epoch.clone());
            blocking(move || index.set_latest(&namespace, &job_id, &epoch))
                .await
                .map_err(IndexFailure::Fatal)?
                .map_err(|error| IndexFailure::Other(error.to_string()))?;
            if delete_index_row_if_inactive(ctx, run)
                .await
                .map_err(IndexFailure::Fatal)?
            {
                return Ok(false);
            }
        }
        Ok(true)
    }
    .await;

    match result {
        Err(IndexFailure::Fatal(error)) => Err(error),
        Err(IndexFailure::Other(message)) => {
            if compensate_index_row_if_inactive(ctx, run).await {
                return Ok(false);
            }
            tracing::error!(
                job_id = run.job_id,
                message = %message,
                "failed to update runs_index"
            );
            staged.sb.conditions_mut().set_false(
                ConditionType::IndexUpdated,
                "IndexUpdateFailed",
                &format!("Index write failed: {message}"),
                &now_timestamp(ctx),
            );
            Ok(false)
        }
        Ok(updated) => Ok(updated),
    }
}

/// An index-publication failure, split the way the Python splits it: the
/// identity re-reads raise `kopf.TemporaryError` and re-raise (retry the
/// handler); everything else degrades to the IndexUpdated=False condition.
enum IndexFailure {
    /// Retryable: propagate as the handler error.
    Fatal(HandlerError),
    /// Degrade to the condition + event, no handler retry.
    Other(String),
}

/// Return False for a stale parent while preserving transient retry errors.
///
/// Ports `completion._parent_identity_is_current`: an unfenced caller (no
/// parent name/uid) is always "current"; a stale parent abandons quietly; a
/// transient identity-read failure propagates as the retryable handler error.
async fn parent_identity_is_current(
    ctx: &HandlerContext,
    run: &CompletionRun,
    context: &str,
) -> Result<bool, HandlerError> {
    let Some(parent_uid) = run.parent_uid.as_deref() else {
        return Ok(true);
    };
    match identity::current_aiperfjob_resource_version(
        ctx,
        &run.namespace,
        &run.parent_name,
        Some(parent_uid),
    )
    .await
    {
        Ok(_) => Ok(true),
        Err(IdentityError::Stale(reason)) => {
            tracing::info!(reason, context, "skipping stale parent");
            Ok(false)
        }
        Err(IdentityError::Retry(error)) => Err(error),
    }
}

/// Remove a row written after cancellation or same-name replacement.
///
/// Ports `completion._delete_index_row_if_inactive`.
async fn delete_index_row_if_inactive(
    ctx: &HandlerContext,
    run: &CompletionRun,
) -> Result<bool, HandlerError> {
    // Compensate an index write that raced AIPerfJob deletion: the delete
    // handler can finish its index sweep while a completion upsert is still
    // awaiting SQLite; rechecking after every index await makes the later
    // completion writer responsible for removing a row it may have recreated.
    if completion_cancelled(ctx, run) {
        drop_index_row(ctx, run).await;
        return Ok(true);
    }
    let Some(parent_uid) = run.parent_uid.as_deref() else {
        return Ok(false);
    };
    match identity::current_aiperfjob_resource_version(
        ctx,
        &run.namespace,
        &run.parent_name,
        Some(parent_uid),
    )
    .await
    {
        Ok(_) => Ok(false),
        Err(IdentityError::Stale(reason)) => {
            tracing::info!(reason, "removing stale runs_index publication");
            drop_index_row(ctx, run).await;
            Ok(true)
        }
        Err(IdentityError::Retry(error)) => Err(error),
    }
}

/// Best-effort `_delete_index_row_if_inactive` for an error path.
///
/// Ports `completion._compensate_index_row_if_inactive`: it runs while
/// another failure is being handled, so its own failure (the identity re-read
/// retrying on a transient apiserver error) must not escape and replace the
/// error being reported.
async fn compensate_index_row_if_inactive(ctx: &HandlerContext, run: &CompletionRun) -> bool {
    match delete_index_row_if_inactive(ctx, run).await {
        Ok(compensated) => compensated,
        Err(error) => {
            tracing::warn!(
                namespace = run.namespace,
                job_id = run.job_id,
                %error,
                "runs_index compensation check failed"
            );
            false
        }
    }
}

/// Best-effort compensation for a completion row that lost its CR identity.
///
/// Ports `completion._drop_index_row`: delete the row, then re-point the
/// in-DB latest at the epoch `latest.txt` actually accepts (when that row
/// survives). Every failure is logged and swallowed — deletion stays
/// best-effort when the index itself is unavailable.
async fn drop_index_row(ctx: &HandlerContext, run: &CompletionRun) {
    let index = ctx.index_handle();
    let base = ctx.results_dir().to_path_buf();
    let (namespace, job_id, epoch) = (run.namespace.clone(), run.job_id.clone(), run.epoch.clone());
    let result = blocking(move || -> Result<(), String> {
        index
            .delete_run(&namespace, &job_id, &epoch)
            .map_err(|error| error.to_string())?;
        if let Some(accepted_latest) =
            resolve_latest(&base, &namespace, &job_id).map_err(|error| error.to_string())?
            && accepted_latest != epoch
            && index
                .get_run(&namespace, &job_id, &accepted_latest)
                .map_err(|error| error.to_string())?
                .is_some()
        {
            index
                .set_latest(&namespace, &job_id, &accepted_latest)
                .map_err(|error| error.to_string())?;
        }
        Ok(())
    })
    .await;
    match result {
        Ok(Ok(())) => {}
        Ok(Err(error)) => {
            tracing::warn!(
                namespace = run.namespace,
                job_id = run.job_id,
                epoch = run.epoch,
                %error,
                "runs_index.delete_run failed for cancelled completion"
            );
        }
        Err(error) => {
            tracing::warn!(
                namespace = run.namespace,
                job_id = run.job_id,
                epoch = run.epoch,
                %error,
                "runs_index.delete_run failed for cancelled completion"
            );
        }
    }
}

/// Index the accepted cancellation (phase only).
///
/// Ports `completion._upsert_cancelled_phase`: best-effort — the cancelled
/// ready marker stays authoritative when the write fails.
async fn upsert_cancelled_phase(ctx: &HandlerContext, run: &CompletionRun) {
    let index = ctx.index_handle();
    let (namespace, job_id, epoch) = (run.namespace.clone(), run.job_id.clone(), run.epoch.clone());
    let result =
        blocking(move || index.upsert_run_phase(&namespace, &job_id, &epoch, "Cancelled")).await;
    match result {
        Ok(Ok(())) => {}
        Ok(Err(error)) => {
            tracing::warn!(
                job_id = run.job_id,
                %error,
                "failed to index accepted cancellation"
            );
        }
        Err(error) => {
            tracing::warn!(
                job_id = run.job_id,
                %error,
                "failed to index accepted cancellation"
            );
        }
    }
}

/// Whether a CR cancellation was durably accepted for this run.
///
/// Mirrors the Python AIPerf operator's completion-handler helper
/// `_cancel_intent_accepted`. Read failures propagate
/// as unexpected handler errors: an unreadable verdict must never count as
/// "not cancelled" and let a cancelled run merge as Completed.
async fn cancel_intent_accepted(
    ctx: &HandlerContext,
    run: &CompletionRun,
) -> Result<bool, HandlerError> {
    let dest_dir = run.dest_dir(ctx);
    blocking(move || has_cancel_intent(&dest_dir))
        .await?
        .map_err(|error| HandlerError::unexpected(error.to_string()))
}

// ============================================================================
// JobSet delete and the final-publication rollback
// ============================================================================

/// Delete the backing JobSet to free cluster resources once results are
/// stored. Ports `completion._maybe_delete_jobset_after_success`.
///
/// A failed benchmark can still have a successful harvest. Keep pods alive
/// for retry if the fetch failed or no key export was stored. Skip
/// the delete on cancellation (the K8s GC reaps the JobSet via
/// ownerReferences). `false` means the delete was abandoned on an identity
/// fence and the caller must abandon the publication with it.
async fn maybe_delete_jobset_after_success(
    ctx: &HandlerContext,
    run: &CompletionRun,
    flags: &ResultFlags,
) -> Result<bool, HandlerError> {
    if !flags.has_files || flags.has_error || ctx.cancellation().is_requested(&run.key()) {
        return Ok(true);
    }
    let Some(parent_uid) = run.parent_uid.as_deref() else {
        tracing::warn!(
            namespace = run.namespace,
            jobset_name = run.jobset_name,
            "skipping unfenced completion JobSet delete"
        );
        return Ok(true);
    };
    let deleted = identity::delete_owned_aiperfjob_jobset(
        ctx,
        &run.namespace,
        &run.jobset_name,
        &run.parent_name,
        Some(parent_uid),
        "results stored",
    )
    .await?;
    if deleted {
        tracing::info!(
            jobset_name = run.jobset_name,
            "deleted JobSet after results stored"
        );
    }
    Ok(deleted)
}

/// True when the captured key exports are still byte-identical on disk.
///
/// Ports `completion._final_artifacts_intact`; runs entirely on a blocking
/// thread — every branch reads (and for `.zst` decompresses) the key export.
fn final_artifacts_intact(
    dest_dir: &Path,
    expected_fingerprint: &[KeyArtifactFingerprint],
    key_names: &KeyExportNames,
) -> bool {
    results_flags::key_files_materialized(dest_dir, key_names)
        && results_flags::key_artifact_fingerprint(dest_dir, key_names) == expected_fingerprint
        && ready_marker_path(dest_dir).is_file()
}

/// Fail closed when final artifacts vanish during index publication.
///
/// Ports `completion._verify_final_artifact_publication` — a rollback, not a
/// check: on a lost artifact it drops the index row, unlinks the ready
/// marker, reconciles `latest.txt`, pops `results|summary|resultsPath|
/// runEpoch` from the staged patch, and demotes the flags.
///
/// Returns the (possibly demoted) flags and whether the captured artifacts
/// are still fully materialized.
async fn verify_final_artifact_publication(
    ctx: &HandlerContext,
    run: &CompletionRun,
    mut flags: ResultFlags,
    expected_fingerprint: &[KeyArtifactFingerprint],
    staged: &mut StagedCompletion,
) -> Result<(ResultFlags, bool), HandlerError> {
    let dest_dir = run.dest_dir(ctx);
    let final_artifacts_materialized = if flags.has_files && !expected_fingerprint.is_empty() {
        let dest = dest_dir.clone();
        let expected = expected_fingerprint.to_vec();
        let key_names = run.key_names.clone();
        blocking(move || final_artifacts_intact(&dest, &expected, &key_names)).await?
    } else {
        false
    };
    if !flags.has_files || final_artifacts_materialized {
        return Ok((flags, final_artifacts_materialized));
    }

    tracing::error!(
        namespace = run.namespace,
        job_id = run.job_id,
        "final result artifacts disappeared during publication; \
         discarding terminal success state"
    );
    drop_index_row(ctx, run).await;
    {
        let base = ctx.results_dir().to_path_buf();
        let namespace = run.namespace.clone();
        let job_id = run.job_id.clone();
        let epoch = run.epoch.clone();
        let dest = dest_dir.clone();
        blocking(move || -> Result<(), HandlerError> {
            match std::fs::remove_file(ready_marker_path(&dest)) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(HandlerError::unexpected(error)),
            }
            if resolve_latest(&base, &namespace, &job_id)
                .map_err(HandlerError::unexpected)?
                .as_deref()
                == Some(epoch.as_str())
            {
                reconcile_latest(&base, &namespace, &job_id).map_err(HandlerError::unexpected)?;
            }
            Ok(())
        })
        .await??;
    }
    for field in ["results", "summary", "resultsPath", "runEpoch"] {
        staged.results_fields.remove(field);
    }
    flags.has_files = false;
    flags.success = false;
    flags.benchmark_failure = None;
    Ok((flags, false))
}

// ============================================================================
// The terminal phase + condition write and the accepted-completion events
// ============================================================================

/// Set the terminal phase + ResultsAvailable condition; optionally emit the
/// failure event. Ports `completion._set_results_phase_and_condition`.
///
/// `set_error` beside `set_phase(Failed)` is required, not decorative:
/// without it the terminal-condition derivation falls back to
/// `status.error or "Job failed"`, which can still hold an unrelated
/// controller-side error staged earlier in the same tick.
#[allow(clippy::too_many_arguments)]
fn set_results_phase_and_condition(
    ctx: &HandlerContext,
    jobset_name: &str,
    result: &ControllerFetchResult,
    staged: &mut StagedCompletion,
    flags: &ResultFlags,
    was_cancelled: bool,
    terminal_failure: Option<&str>,
) {
    let now = now_timestamp(ctx);
    if was_cancelled {
        staged.sb.set_phase(Phase::Cancelled).set_error(None);
        if flags.has_files {
            staged.sb.conditions_mut().set_true(
                ConditionType::ResultsAvailable,
                "ResultsStored",
                &format!("{} result files stored", result.downloaded.len()),
                &now,
            );
        } else {
            staged.sb.conditions_mut().set_false(
                ConditionType::ResultsAvailable,
                "ResultsFetchFailed",
                if result.error.is_empty() {
                    "Cancelled run has no complete result files"
                } else {
                    &result.error
                },
                &now,
            );
        }
        return;
    }

    if let Some(failure) = terminal_failure {
        staged.sb.set_phase(Phase::Failed).set_error(Some(failure));
        if flags.has_files {
            staged.sb.conditions_mut().set_true(
                ConditionType::ResultsAvailable,
                "TerminalFailureResultsStored",
                &format!(
                    "{} result files stored; controller outcome: failed; {failure}",
                    result.downloaded.len()
                ),
                &now,
            );
        } else {
            staged.sb.conditions_mut().set_false(
                ConditionType::ResultsAvailable,
                "ResultsUnrecoverable",
                &format!("Controller outcome: failed; complete results unavailable; {failure}"),
                &now,
            );
        }
        return;
    }

    if flags.success {
        let message = if flags.has_metrics {
            format!(
                "Metrics and {} result files stored",
                result.downloaded.len()
            )
        } else {
            tracing::info!(
                jobset_name,
                "metrics fetch skipped/failed - result files are sufficient"
            );
            format!("{} result files stored", result.downloaded.len())
        };
        staged.sb.set_phase(Phase::Completed);
        staged.sb.conditions_mut().set_true(
            ConditionType::ResultsAvailable,
            "ResultsStored",
            &message,
            &now,
        );
        return;
    }

    if let Some(benchmark_failure) = &flags.benchmark_failure {
        // The fetch worked and the artifacts are on disk — the benchmark
        // itself failed. Keep ResultsAvailable true so the run stays
        // downloadable and debuggable, but fail the job with a reason that
        // names the real cause.
        staged
            .sb
            .set_phase(Phase::Failed)
            .set_error(Some(benchmark_failure));
        staged.sb.conditions_mut().set_true(
            ConditionType::ResultsAvailable,
            "ResultsStored",
            &format!(
                "{} result files stored; {benchmark_failure}",
                result.downloaded.len()
            ),
            &now,
        );
        tracing::error!(jobset_name, benchmark_failure = %benchmark_failure, "benchmark failed");
        return;
    }

    let failure_message = if flags.has_error {
        result.error.clone()
    } else {
        "Failed to fetch complete result files from controller".to_owned()
    };
    staged
        .sb
        .set_phase(Phase::Failed)
        .set_error(Some(&failure_message));
    staged.sb.conditions_mut().set_false(
        ConditionType::ResultsAvailable,
        "ResultsFetchFailed",
        &failure_message,
        &now,
    );
    if flags.has_files && flags.has_error {
        tracing::warn!(
            jobset_name,
            error = result.error,
            "partial results: key files present but fetch reported error"
        );
    } else if flags.has_metrics {
        tracing::warn!(
            jobset_name,
            "metrics were fetched, but complete result files were not available"
        );
    } else {
        tracing::warn!(jobset_name, "no result files downloaded");
    }
}

/// Emit completion events only after the final UID/resourceVersion fence.
///
/// Ports `completion._emit_accepted_completion_events`: `results_stored` when
/// the artifacts are materialized, then exactly one of cancelled / completed
/// / failed (benchmark) / results_failed, then the `index_update_failed`
/// replay from the staged condition.
#[allow(clippy::too_many_arguments)]
fn emit_accepted_completion_events(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    run: &CompletionRun,
    result: &ControllerFetchResult,
    status_patch: &Map<String, Value>,
    flags: &ResultFlags,
    files_materialized: bool,
) {
    if files_materialized {
        let dest_dir = run.dest_dir(ctx);
        args.events.post(
            &args.body,
            EventType::Normal,
            "ResultsStored",
            &format!(
                "Stored {} result files to {}",
                result.downloaded.len(),
                dest_dir.display()
            ),
        );
    }
    let phase = status_patch.get("phase").and_then(Value::as_str);
    if phase == Some(Phase::Cancelled.as_str()) {
        args.events.post(
            &args.body,
            EventType::Warning,
            "Cancelled",
            &format!("Benchmark {} was cancelled", run.job_id),
        );
    } else if let Some(failure) = &run.terminal_failure {
        args.events.post(
            &args.body,
            EventType::Warning,
            "Failed",
            &format!("Benchmark {} failed: {failure}", run.jobset_name),
        );
    } else if flags.success {
        let mut message = format!("Benchmark {} completed successfully", run.job_id);
        if let Some(duration_sec) = run.duration_sec {
            message += &format!(" in {duration_sec:.1}s");
        }
        args.events
            .post(&args.body, EventType::Normal, "Completed", &message);
    } else if let Some(benchmark_failure) = &flags.benchmark_failure {
        args.events.post(
            &args.body,
            EventType::Warning,
            "Failed",
            &format!("Benchmark {} failed: {benchmark_failure}", run.jobset_name),
        );
    } else {
        let failure_message = if result.error.is_empty() {
            "Failed to fetch complete result files from controller"
        } else {
            &result.error
        };
        args.events.post(
            &args.body,
            EventType::Warning,
            "ResultsFailed",
            &format!("Failed to store results: {failure_message}"),
        );
    }

    let conditions = status_patch.get("conditions").and_then(Value::as_array);
    for condition in conditions.into_iter().flatten() {
        let is_index_failure = condition
            .get("type")
            .and_then(Value::as_str)
            .and_then(ConditionType::parse)
            == Some(ConditionType::IndexUpdated)
            && condition.get("status").and_then(Value::as_str) == Some("False")
            && condition.get("reason").and_then(Value::as_str) == Some("IndexUpdateFailed");
        if is_index_failure {
            let message = condition
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("");
            args.events.post(
                &args.body,
                EventType::Warning,
                "IndexUpdateFailed",
                &format!("Job index update failed (results still on disk): {message}"),
            );
            break;
        }
    }
}

// ============================================================================
// The two orchestrators
// ============================================================================

/// Stamp results/phase/condition + update the index.
///
/// Ports `completion._apply_completion_results`. The index is updated BEFORE
/// the staged builder finalizes so its failure path can queue the
/// `IndexUpdated=False` condition without racing the single finalize pass.
///
/// Returns the (possibly demoted) flags and the captured artifact
/// fingerprint; an empty fingerprint is the abandoned mid-flight return.
#[allow(clippy::too_many_lines)]
async fn apply_completion_results(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    run: &CompletionRun,
    result: &ControllerFetchResult,
    staged: &mut StagedCompletion,
    mut flags: ResultFlags,
) -> Result<(ResultFlags, Vec<KeyArtifactFingerprint>), HandlerError> {
    let dest_dir = run.dest_dir(ctx);
    flags = {
        let dest = dest_dir.clone();
        let key_names = run.key_names.clone();
        blocking(move || {
            results_flags::demote_missing_publication_artifacts(&dest, &key_names, &flags)
        })
        .await?
    };
    // Valid surviving exports do not overturn the controller's terminal
    // failure. Normalize before any success-only repair or durable publication.
    flags.success &= run.terminal_failure.is_none();
    let mut phase_manifest: Option<Value> = None;
    if flags.success {
        phase_manifest = {
            let dest = dest_dir.clone();
            blocking(move || results_flags::load_phase_manifest_payload(&dest).map(Value::Object))
                .await?
        };
        if completion_cancelled(ctx, run) {
            return Ok((flags, Vec::new()));
        }
    }

    if !parent_identity_is_current(ctx, run, "results publication").await? {
        return Ok((flags, Vec::new()));
    }

    let (captured_flags, artifacts_materialized, artifact_fingerprint) = {
        let dest = dest_dir.clone();
        let key_names = run.key_names.clone();
        blocking(move || results_flags::capture_publication_artifacts(&dest, &key_names, &flags))
            .await?
    };
    flags = captured_flags;
    let catalog_marker = if artifacts_materialized {
        let base = ctx.results_dir().to_path_buf();
        let (namespace, job_id, epoch) =
            (run.namespace.clone(), run.job_id.clone(), run.epoch.clone());
        blocking(move || {
            crate::runs_index::begin_catalog_update(&base, &namespace, &job_id, &epoch)
        })
        .await?
    } else {
        None
    };
    let mut was_cancelled = if flags.has_files {
        let dest = dest_dir.clone();
        let downloaded = result.downloaded.clone();
        let key_names = run.key_names.clone();
        blocking(move || exported_run_was_cancelled(&dest, &downloaded, &key_names))
            .await?
            .map_err(HandlerError::unexpected)?
    } else {
        false
    };
    let mut phase = if was_cancelled {
        "Cancelled"
    } else if flags.success {
        "Succeeded"
    } else {
        "Failed"
    };
    let mut terminal_error = if was_cancelled || flags.success {
        None
    } else {
        Some(
            run.terminal_failure
                .clone()
                .or_else(|| {
                    flags
                        .benchmark_failure
                        .clone()
                        .filter(|failure| !failure.is_empty())
                })
                .or_else(|| (!result.error.is_empty()).then(|| result.error.clone()))
                .unwrap_or_else(|| {
                    "Failed to fetch complete result files from controller".to_owned()
                }),
        )
    };
    record_results_on_status(
        ctx,
        run,
        result,
        staged,
        flags.has_metrics,
        flags.has_files,
        Some(phase),
        terminal_error.as_deref(),
    )
    .await?;
    if !was_cancelled {
        reconcile_phase_counts_from_results(
            staged,
            args.status(),
            result,
            &flags,
            phase_manifest.as_ref(),
        );
    }
    // Retention lives here (not in the sync record path) so the rmtree walk
    // runs off-loop; the materialized gate mirrors the latest.txt/runEpoch
    // gate inside the record path.
    if artifacts_materialized {
        if !parent_identity_is_current(ctx, run, "retention pass").await? {
            return Ok((flags, artifact_fingerprint));
        }
        run_retention_pass(ctx, &run.namespace, &run.job_id, &run.epoch).await;
        if completion_cancelled(ctx, run) {
            return Ok((flags, artifact_fingerprint));
        }
    }
    flags = verify_final_artifact_publication(ctx, run, flags, &artifact_fingerprint, staged)
        .await?
        .0;
    let (summary_blob, mtime_epoch, end_time, total_size_bytes) = {
        let dest = dest_dir.clone();
        let json_name = run.key_names.json_name.clone();
        blocking(move || gather_index_inputs(&dest, json_name.as_ref())).await?
    };
    // On the file-metrics path (API metrics empty but key exports present),
    // feed the index the same metrics the record path stamped on the CR so
    // the narrow compare columns match status.summary and the on-disk JSON.
    // Without this, sub-second / CompletedBeforeMonitor jobs write all-NULL
    // narrow columns because result.metrics is None.
    let index_metrics = if !flags.has_metrics && flags.has_files {
        let dest = dest_dir.clone();
        let downloaded = result.downloaded.clone();
        let json_name = run.key_names.json_name.clone();
        blocking(move || {
            parse_metrics_from_files(&dest, &downloaded, json_name.as_ref()).map(Value::Object)
        })
        .await?
    } else {
        result.metrics.clone()
    };
    // The same series→flat projection the record path applies before stamping
    // status.results / status.summary: the index's narrow compare columns read
    // per-tag avg/p50/p99, which a native series-shaped payload does not
    // carry. Without this the two paths this block exists for (the
    // CompletedBeforeMonitor file path and the disk-recovery live path) write
    // all-NULL narrow columns while status.summary holds real values. The
    // projection stays at this boundary; the retained artifact is never
    // rewritten.
    let scrubbed_metrics = index_metrics
        .as_ref()
        .map(|metrics| scrub_non_finite(&metrics_payload_for_status(metrics)));
    was_cancelled = was_cancelled || cancel_intent_accepted(ctx, run).await?;
    phase = if was_cancelled {
        "Cancelled"
    } else if flags.success {
        "Succeeded"
    } else {
        "Failed"
    };
    // Re-derive alongside the recomputed phase: the verification pass above
    // can flip flags.success after the first computation, so reusing the
    // older value would index a failed run with error=None -> "unknown".
    terminal_error = if was_cancelled || flags.success {
        None
    } else {
        Some(
            run.terminal_failure
                .clone()
                .or_else(|| {
                    flags
                        .benchmark_failure
                        .clone()
                        .filter(|failure| !failure.is_empty())
                })
                .or_else(|| (!result.error.is_empty()).then(|| result.error.clone()))
                .unwrap_or_else(|| {
                    "Failed to fetch complete result files from controller".to_owned()
                }),
        )
    };
    let index_updated = update_job_index_safe(
        ctx,
        run,
        staged,
        phase,
        summary_blob.as_deref(),
        scrubbed_metrics.as_ref(),
        &result.downloaded,
        terminal_error.as_deref(),
        mtime_epoch,
        end_time.as_deref(),
        total_size_bytes,
    )
    .await?;
    let (verified_flags, final_artifacts_materialized) =
        verify_final_artifact_publication(ctx, run, flags, &artifact_fingerprint, staged).await?;
    flags = verified_flags;
    if catalog_marker.is_some() && (!final_artifacts_materialized || index_updated) {
        blocking(move || {
            crate::runs_index::finish_catalog_update(catalog_marker.as_deref());
        })
        .await?;
    }
    if !was_cancelled && cancel_intent_accepted(ctx, run).await? {
        was_cancelled = true;
        upsert_cancelled_phase(ctx, run).await;
    }
    set_results_phase_and_condition(
        ctx,
        &run.jobset_name,
        result,
        staged,
        &flags,
        was_cancelled,
        run.terminal_failure.as_deref(),
    );
    if completion_cancelled(ctx, run) {
        return Ok((flags, artifact_fingerprint));
    }
    Ok((flags, artifact_fingerprint))
}

/// Publish completion only while the immutable parent identity remains live.
///
/// Ports `completion._publish_completion_after_jobset_delete`.
async fn publish_completion_after_jobset_delete(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    run: &CompletionRun,
    result: ControllerFetchResult,
    staged: &mut StagedCompletion,
    target_sb: &mut StatusBuilder,
    mut flags: ResultFlags,
) -> HandlerOutcome {
    match identity::current_aiperfjob_resource_version(
        ctx,
        &run.namespace,
        &run.parent_name,
        run.parent_uid.as_deref(),
    )
    .await
    {
        Ok(_) => {}
        Err(IdentityError::Stale(reason)) => {
            tracing::info!(reason, "skipping stale completion publication");
            return Ok(None);
        }
        Err(IdentityError::Retry(error)) => return Err(error),
    }

    let (new_flags, artifact_fingerprint) =
        apply_completion_results(ctx, args, run, &result, staged, flags).await?;
    flags = new_flags;
    if completion_cancelled(ctx, run) {
        return Ok(None);
    }

    match identity::current_aiperfjob_resource_version(
        ctx,
        &run.namespace,
        &run.parent_name,
        run.parent_uid.as_deref(),
    )
    .await
    {
        Ok(_) => {}
        Err(IdentityError::Stale(reason)) => {
            tracing::info!(reason, "discarding stale completion publication");
            drop_index_row(ctx, run).await;
            return Ok(None);
        }
        Err(IdentityError::Retry(error)) => return Err(error),
    }

    let had_files = flags.has_files;
    let (verified_flags, final_artifacts_materialized) =
        verify_final_artifact_publication(ctx, run, flags, &artifact_fingerprint, staged).await?;
    flags = verified_flags;
    let files_materialized = if flags.has_files {
        let dest_dir = run.dest_dir(ctx);
        let key_names = run.key_names.clone();
        blocking(move || results_flags::key_files_materialized(&dest_dir, &key_names)).await?
    } else {
        false
    };
    // The intent check is the last await: the status merge and the events
    // follow it synchronously, and the phase watcher repairs a patch that
    // still races.
    let staged_cancelled = staged.sb.phase() == Some(Phase::Cancelled.as_str());
    let was_cancelled = staged_cancelled || cancel_intent_accepted(ctx, run).await?;
    if (had_files && !final_artifacts_materialized) || (was_cancelled && !staged_cancelled) {
        set_results_phase_and_condition(
            ctx,
            &run.jobset_name,
            &result,
            staged,
            &flags,
            was_cancelled,
            run.terminal_failure.as_deref(),
        );
    }

    let now = now_timestamp(ctx);
    let staged_overlay = std::mem::replace(staged, StagedCompletion::new(None)).finalize(&now);
    // Do NOT write metadata.resourceVersion into the patch here. The claim
    // already bumped the RV; a stale fence would 409 the merge patch and the
    // terminal status would be silently dropped — and because the durable
    // claim annotation blocks re-entry, the phase would never transition.
    // Stale-write protection in the completion path comes from the claim +
    // the UID fences.
    target_sb.merge_staged_overlay(staged_overlay.clone());
    identity::clear_patch_fence(&mut args.patch.borrow_mut());
    emit_accepted_completion_events(
        ctx,
        args,
        run,
        &result,
        &staged_overlay,
        &flags,
        files_materialized,
    );
    Ok(None)
}

// ============================================================================
// On-disk recovery and metrics parsing
// ============================================================================

/// Promote already-downloaded final exports from disk into the fetch result.
///
/// Ports `completion._recover_result_from_disk`: a controller-side transport
/// race can leave `result.downloaded` empty even though the operator's
/// results dir already contains the final compressed exports. In that case
/// the on-disk files are authoritative and completion recovers from them
/// instead of stamping `ResultsFetchFailed`.
pub(crate) fn recover_result_from_disk(
    base: &Path,
    namespace: &str,
    job_id: &str,
    epoch: &str,
    result: ControllerFetchResult,
    key_names: &KeyExportNames,
) -> ControllerFetchResult {
    let dest_dir = run_dir(base, namespace, job_id, epoch);
    if !dest_dir.exists() {
        return result;
    }

    // The on-disk listing, sorted, excluding the latest pointer.
    let mut on_disk: Vec<String> = Vec::new();
    let mut stack = vec![dest_dir.clone()];
    while let Some(dir) = stack.pop() {
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(error) => {
                if error.kind() != std::io::ErrorKind::NotFound {
                    tracing::warn!(directory = %dir.display(), %error, "failed to list recovered results directory");
                }
                continue;
            }
        };
        for entry in entries {
            let entry = match entry {
                Ok(entry) => entry,
                Err(error) => {
                    tracing::warn!(directory = %dir.display(), %error, "failed to read recovered results directory entry");
                    continue;
                }
            };
            let path = entry.path();
            if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                stack.push(path);
                continue;
            }
            if !path.is_file() || path.file_name().and_then(|n| n.to_str()) == Some("latest.txt") {
                continue;
            }
            if let Ok(relative) = path.strip_prefix(&dest_dir)
                && let Some(relative) = relative.to_str()
            {
                on_disk.push(relative.to_owned());
            }
        }
    }
    on_disk.sort();
    if !results_flags::has_key_result_files(&on_disk, key_names) {
        return result;
    }
    if !results_flags::key_files_materialized(&dest_dir, key_names) {
        return result;
    }

    let mut disk_metrics =
        read_export_from_files(&dest_dir, &on_disk, key_names.json_name.as_ref());
    // Live counters take precedence, but the controller only publishes the
    // final run outcome and collection errors in the export.
    let mut metrics = result.metrics.filter(value_is_truthy);
    if let (Some(Value::Object(live)), Some(summary)) = (&mut metrics, &mut disk_metrics) {
        for field in [
            "was_cancelled",
            "is_complete",
            "incomplete_reason",
            "server_metrics_error_summary",
        ] {
            if let Some(value) = summary.shift_remove(field) {
                live.insert(field.to_owned(), value);
            }
        }
    }
    let metrics = metrics.or_else(|| disk_metrics.map(Value::Object));
    ControllerFetchResult {
        metrics,
        downloaded: on_disk,
        checkpoints: result.checkpoints,
        error: String::new(),
    }
}

/// Parse metrics from downloaded result files.
///
/// Ports `completion._parse_metrics_from_files`: the resolved JSON export
/// (`json_name` or `json_name` + `.zst`) carries the full benchmark
/// results. Per-candidate failures (non-JSON `.zst` siblings such as
/// `profile_export.jsonl.zst`) are caught and skipped — the candidate sort
/// puts `.zst` first, so a bail-out on the first unparsable file would
/// silently swallow the valid export that follows it. Newer exports wrap
/// metrics under `"metrics"`; older ones put them at the top level — accept
/// either shape. An incomplete run can stop before its first metric.
pub(crate) fn parse_metrics_from_files(
    dest_dir: &Path,
    downloaded: &[String],
    json_name: &str,
) -> Option<Map<String, Value>> {
    read_export_from_files(dest_dir, downloaded, json_name).filter(has_counters)
}

fn has_counters(data: &Map<String, Value>) -> bool {
    data.get("metrics")
        .and_then(Value::as_object)
        .is_some_and(|m| !m.is_empty())
}

/// Keep an incomplete run's verdict even when its counters come from a checkpoint.
fn read_export_from_files(
    dest_dir: &Path,
    downloaded: &[String],
    json_name: &str,
) -> Option<Map<String, Value>> {
    let mut incomplete = None;
    for path in metric_file_candidates(dest_dir, downloaded, json_name) {
        let Some(mut data) = results_flags::load_metrics_payload(&path) else {
            tracing::debug!(
                path = %path.display(),
                "completion: skipping unparsable candidate"
            );
            continue;
        };
        if path.parent() == Some(dest_dir) {
            // The AgentX projection keeps these fields in native metadata.
            for field in ["is_complete", "incomplete_reason"] {
                if let Some(value) = data
                    .get("metadata")
                    .and_then(|meta| meta.get("aiperf_native"))
                    .and_then(|native| native.get(field))
                {
                    data.insert(field.to_owned(), value.clone());
                }
            }
        } else {
            // A checkpoint describes partial work, not the outcome of the run.
            for field in ["is_complete", "incomplete_reason", "was_cancelled"] {
                data.shift_remove(field);
            }
        }
        if !has_counters(&data) {
            if data.get("request_throughput").is_some_and(value_is_truthy) {
                data.insert("metrics".to_owned(), Value::Object(data.clone()));
            } else {
                if data.get("is_complete").and_then(Value::as_bool) == Some(false) {
                    incomplete.get_or_insert(data);
                }
                continue;
            }
        }
        if let Some(mut summary) = incomplete {
            summary.insert("metrics".to_owned(), data.shift_remove("metrics")?);
            return Some(summary);
        }
        return Some(data);
    }
    incomplete
}

/// The de-duplicated, existence-checked, `.zst`-first candidate list.
///
/// Ports `completion._metric_file_candidates`: only the resolved summary's
/// `.json` / `.json.zst` pair and JSON partial checkpoints are admitted;
/// unrelated authored JSON cannot supply this run's metrics. Large binary or JSONL
/// archives (`.jsonl.zst`, `.parquet.zst`, ...) are excluded before any I/O
/// to prevent operator OOMKill when decompressing.
fn metric_file_candidates(dest_dir: &Path, downloaded: &[String], json_name: &str) -> Vec<PathBuf> {
    let mut candidates: Vec<PathBuf> = downloaded
        .iter()
        .filter(|name| name.ends_with(".json") || name.ends_with(".json.zst"))
        // Authored user JSON (including an old default summary name) is not
        // this run's summary. Checkpoints are the separate partial-salvage input.
        .filter(|name| {
            name.as_str() == json_name
                || name.as_str() == format!("{json_name}.zst")
                || name.starts_with("checkpoints/")
        })
        .map(|name| dest_dir.join(name))
        .collect();
    candidates.push(dest_dir.join(format!("{json_name}.zst")));
    candidates.push(dest_dir.join(json_name));
    // Checkpoints can supply missing counters but must never hide the run summary.
    candidates.sort_by_key(|path| {
        (
            path.parent() != Some(dest_dir),
            path.extension().and_then(|ext| ext.to_str()) != Some("zst"),
        )
    });
    let mut seen = HashSet::new();
    let mut unique = Vec::new();
    for path in candidates {
        if seen.contains(&path) || !path.exists() {
            continue;
        }
        seen.insert(path.clone());
        unique.push(path);
    }
    unique
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::operator::config::OperatorConfig;
    use crate::operator::engine::clock::EngineClock;
    use crate::operator::engine::events::EventSink;
    use crate::operator::engine::handler::{HandlerArgs, HandlerKind, Reason};
    use crate::operator::engine::patch::Patch;
    use crate::operator::handlers::completion_fetch::ControllerFetchResult;
    use crate::operator::handlers::reconcile::claims::json_pointer_token;
    use crate::operator::handlers::reconcile::results_flags::DEFAULT_KEY_EXPORT_NAMES;
    use crate::operator::objects::environment::ManifestEnvironment;
    use aiperf_results::results_layout::has_cancel_intent;
    use serde_json::json;
    use std::collections::BTreeMap;
    use std::rc::Rc;

    #[test]
    fn in_flight_harvest_guard_excludes_overlap_and_releases_on_drop() {
        let guard = try_acquire_harvest("ns/job@uid").unwrap();
        assert!(try_acquire_harvest("ns/job@uid").is_none());
        assert!(try_acquire_harvest("ns/other@uid").is_some());
        drop(guard);
        assert!(try_acquire_harvest("ns/job@uid").is_some());
    }

    const FIXTURE_EPOCH: &str = "1714064523";
    const FIXTURE_CREATION_TS: &str = "2024-04-25T17:02:03Z";

    fn body() -> Value {
        json!({"metadata": {"name": "test-job", "namespace": "ns", "creationTimestamp": FIXTURE_CREATION_TS}})
    }

    /// An older controller's `status.serverMetrics` must not survive the
    /// terminal completion overlay. The overlay is applied as a merge patch,
    /// where a null deletes the key, so the stale snapshot is removed rather
    /// than left to render as live once the final artifact is gone.
    #[test]
    fn completion_overlay_deletes_a_stale_server_metrics_key() {
        let status = json!({
            "workers": {"total": 1},
            "serverMetrics": {"request_throughput": {"avg": 9.0}},
        });
        let mut staged = StagedCompletion::new(Some(&status));
        staged.sb.set_phase(Phase::Completed);
        let overlay = staged.finalize("2026-10-26T00:00:00Z");

        assert_eq!(overlay["serverMetrics"], Value::Null);
        let mut live = json!({"status": status});
        json_patch::merge(&mut live, &json!({"status": overlay}));
        assert!(live["status"].get("serverMetrics").is_none());
    }

    /// A context over a tempdir results root, a real runs index, and an inert
    /// client (no apiserver calls — the identity re-reads are unfenced here).
    fn test_ctx() -> (HandlerContext, tempfile::TempDir) {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let root = tempfile::tempdir().expect("tempdir");
        let index = crate::runs_index::RunsIndex::open(&root.path().join("index.sqlite"))
            .expect("open index");
        let clock = EngineClock::simulated(
            Rc::new(aiperf_core::clock::SimClock::new()),
            1_700_000_000_000_000_000,
        )
        .expect("sim clock");
        let client =
            kube::Client::try_from(kube::Config::new("http://127.0.0.1:1".parse().unwrap()))
                .expect("inert client");
        (
            HandlerContext::new(
                client,
                clock,
                Arc::new(OperatorConfig::from_map(&BTreeMap::new()).unwrap()),
                Arc::new(ManifestEnvironment::default()),
                root.path().to_owned(),
                Arc::new(index),
                Rc::new(crate::operator::engine::cancellation::CancellationRegistry::new(200)),
                Some(PathBuf::from("/unused/native-aiperf")),
            ),
            root,
        )
    }

    fn run(_ctx: &HandlerContext, namespace: &str, job_id: &str, epoch: &str) -> CompletionRun {
        CompletionRun {
            namespace: namespace.to_owned(),
            jobset_name: format!("{job_id}-js"),
            job_id: job_id.to_owned(),
            parent_name: job_id.to_owned(),
            parent_uid: None,
            epoch: epoch.to_owned(),
            duration_sec: None,
            key_names: DEFAULT_KEY_EXPORT_NAMES,
            terminal_failure: None,
        }
    }

    /// A minimal update-cause invocation over `body` with a detached event sink.
    fn args(ctx: &HandlerContext, body: Value) -> HandlerArgs {
        HandlerArgs {
            kind: HandlerKind::Cause(Reason::Update),
            body: Rc::new(body),
            patch: Rc::new(RefCell::new(Patch::new())),
            old: Rc::new(None),
            new: Rc::new(None),
            diff: Rc::new(Vec::new()),
            initial: false,
            deleted: false,
            event_type: None,
            retry: 0,
            started_utc_ns: ctx.clock().now_utc_ns(),
            runtime: Duration::ZERO,
            events: EventSink::detached(),
            clock: ctx.clock().clone(),
        }
    }

    fn result(metrics: Option<Value>, downloaded: &[&str], error: &str) -> ControllerFetchResult {
        ControllerFetchResult {
            metrics,
            downloaded: downloaded.iter().map(|s| (*s).to_owned()).collect(),
            checkpoints: Vec::new(),
            error: error.to_owned(),
        }
    }

    fn write_export(root: &Path, ns: &str, job: &str, epoch: &str, name: &str, payload: &[u8]) {
        let dir = run_dir(root, ns, job, epoch);
        std::fs::create_dir_all(&dir).expect("mkdir");
        std::fs::write(dir.join(name), payload).expect("write");
    }

    fn metrics_payload() -> Value {
        json!({
            "metrics": {
                "request_throughput": {"avg": 4772.5, "unit": "req/s"},
                "request_latency": {"avg": 96.5, "p50": 71.2, "p99": 900.2, "unit": "ms"},
                "time_to_first_token": {"avg": 71.1, "p99": 240.0, "unit": "ms"},
                "request_count": {"avg": 8192.0, "unit": "requests"},
                "error_request_count": {"avg": 0.0, "unit": "requests"},
            },
            "end_time": "2026-05-17T00:03:21Z",
        })
    }

    // -- parse candidates and metrics parsing -------------------------------

    #[test]
    fn metric_file_candidates_exclude_large_archives_and_sort_zst_first() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        std::fs::write(root.join("profile_export.jsonl.zst"), b"fake").expect("write");
        std::fs::write(root.join("server_metrics_export.parquet.zst"), b"PAR1").expect("write");
        std::fs::write(root.join("profile_export_aiperf.json"), b"{}").expect("write");
        std::fs::write(root.join("profile_export_aiperf.json.zst"), b"fake-zst").expect("write");

        let candidates = metric_file_candidates(
            root,
            &[
                "profile_export.jsonl.zst".to_owned(),
                "server_metrics_export.parquet.zst".to_owned(),
                "profile_export_aiperf.json".to_owned(),
                "profile_export_aiperf.json.zst".to_owned(),
            ],
            "profile_export_aiperf.json",
        );
        let names: Vec<&str> = candidates
            .iter()
            .map(|p| p.file_name().and_then(|n| n.to_str()).unwrap_or(""))
            .collect();
        assert!(!names.contains(&"profile_export.jsonl.zst"));
        assert!(!names.contains(&"server_metrics_export.parquet.zst"));
        assert!(names.contains(&"profile_export_aiperf.json"));
        assert!(names.contains(&"profile_export_aiperf.json.zst"));
        // .zst candidates sort first, and the appended default-name
        // candidates de-duplicate against the downloaded list.
        assert_eq!(names[0], "profile_export_aiperf.json.zst");
        assert_eq!(
            names
                .iter()
                .filter(|name| **name == "profile_export_aiperf.json.zst")
                .count(),
            1
        );
    }

    #[test]
    fn parse_metrics_reads_json_and_prefers_zst() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        let valid = json!({"request_throughput": {"avg": 100.0}});
        write_export(
            root,
            "ns",
            "job",
            FIXTURE_EPOCH,
            "profile_export_aiperf.json",
            &serde_json::to_vec(&valid).unwrap(),
        );
        let dest = run_dir(root, "ns", "job", FIXTURE_EPOCH);
        let parsed = parse_metrics_from_files(
            &dest,
            &["profile_export_aiperf.json".to_owned()],
            "profile_export_aiperf.json",
        )
        .expect("parsed");
        // The bare shape wraps the whole payload under "metrics".
        assert_eq!(parsed["metrics"]["request_throughput"]["avg"], json!(100.0));

        // A .zst twin with different data wins the sort.
        let zst_valid = json!({"request_throughput": {"avg": 999.0}});
        std::fs::write(
            dest.join("profile_export_aiperf.json.zst"),
            zstd::stream::encode_all(
                std::io::Cursor::new(serde_json::to_vec(&zst_valid).unwrap()),
                0,
            )
            .expect("zst"),
        )
        .expect("write zst");
        let parsed = parse_metrics_from_files(
            &dest,
            &[
                "profile_export_aiperf.json".to_owned(),
                "profile_export_aiperf.json.zst".to_owned(),
            ],
            "profile_export_aiperf.json",
        )
        .expect("parsed");
        assert_eq!(parsed["metrics"]["request_throughput"]["avg"], json!(999.0));
    }

    #[test]
    fn parse_metrics_skips_corrupt_candidates_and_missing_files() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        let dest = run_dir(root, "ns", "job", FIXTURE_EPOCH);
        std::fs::create_dir_all(&dest).expect("mkdir");
        assert!(
            parse_metrics_from_files(
                &dest,
                &["profile_export_aiperf.json".to_owned()],
                "profile_export_aiperf.json"
            )
            .is_none()
        );
        assert!(parse_metrics_from_files(&dest, &[], "profile_export_aiperf.json").is_none());
        assert!(
            parse_metrics_from_files(
                &dest.join("missing"),
                &["profile_export_aiperf.json".to_owned()],
                "profile_export_aiperf.json"
            )
            .is_none()
        );

        write_export(
            root,
            "ns",
            "job",
            FIXTURE_EPOCH,
            "profile_export_aiperf.json",
            b"not valid json",
        );
        assert!(
            parse_metrics_from_files(
                &dest,
                &["profile_export_aiperf.json".to_owned()],
                "profile_export_aiperf.json"
            )
            .is_none()
        );

        // A non-JSON .zst sibling must not block the valid JSON export.
        std::fs::write(
            dest.join("profile_export.jsonl.zst"),
            zstd::stream::encode_all(
                std::io::Cursor::new(b"{\"a\": 1}\n{\"b\": 2}\n".as_slice()),
                0,
            )
            .expect("zst"),
        )
        .expect("write");
        std::fs::write(
            dest.join("profile_export_aiperf.json"),
            serde_json::to_vec(&json!({"request_throughput": {"avg": 100.0}})).unwrap(),
        )
        .expect("write");
        let parsed = parse_metrics_from_files(
            &dest,
            &[
                "profile_export.jsonl.zst".to_owned(),
                "profile_export_aiperf.json".to_owned(),
            ],
            "profile_export_aiperf.json",
        )
        .expect("the valid candidate resolves");
        assert_eq!(parsed["metrics"]["request_throughput"]["avg"], json!(100.0));
    }

    // -- on-disk recovery -----------------------------------------------------

    #[tokio::test]
    async fn recover_from_disk_promotes_materialized_key_exports() {
        let (ctx, root) = test_ctx();
        let payload =
            serde_json::to_vec(&json!({"metrics": {"request_throughput": {"avg": 123.4}}}));
        std::fs::write(
            {
                let dir = run_dir(root.path(), "ns", "j1", FIXTURE_EPOCH);
                std::fs::create_dir_all(&dir).expect("mkdir");
                dir.join("profile_export_aiperf.json.zst")
            },
            zstd::stream::encode_all(std::io::Cursor::new(payload.unwrap()), 0).expect("zst"),
        )
        .expect("write");
        let original = result(None, &[], "Failed to fetch results: connection refused");
        let recovered = recover_result_from_disk(
            ctx.results_dir(),
            "ns",
            "j1",
            FIXTURE_EPOCH,
            original,
            &DEFAULT_KEY_EXPORT_NAMES,
        );
        assert_eq!(recovered.error, "");
        assert_eq!(recovered.downloaded, ["profile_export_aiperf.json.zst"]);
        assert_eq!(
            recovered.metrics.expect("metrics")["metrics"]["request_throughput"]["avg"],
            json!(123.4)
        );
    }

    #[test]
    fn incomplete_checkpoint_cannot_decide_the_run_outcome() {
        let root = tempfile::tempdir().unwrap();
        let dest = run_dir(root.path(), "ns", "j1", FIXTURE_EPOCH);
        std::fs::create_dir_all(dest.join("checkpoints")).unwrap();
        let checkpoint = "checkpoints/partial.json.zst";
        let partial = br#"{"metrics":{"request_count":{"avg":1}},"is_complete":false}"#;
        std::fs::write(
            dest.join(checkpoint),
            zstd::stream::encode_all(partial.as_slice(), 0).unwrap(),
        )
        .unwrap();
        let name = "profile_export_aiperf.json";
        let files = [checkpoint.to_owned(), name.to_owned()];
        let counters = parse_metrics_from_files(&dest, &files, name).unwrap();
        assert_eq!(counters["metrics"]["request_count"]["avg"], 1);
        assert!(!counters.contains_key("is_complete"));

        std::fs::write(
            dest.join(name),
            br#"{"is_complete":false,"incomplete_reason":"Worker lost","metrics":{}}"#,
        )
        .unwrap();
        let recovered = recover_result_from_disk(
            root.path(),
            "ns",
            "j1",
            FIXTURE_EPOCH,
            result(None, &[], ""),
            &DEFAULT_KEY_EXPORT_NAMES,
        );
        let payload = recovered.metrics.unwrap();
        assert_eq!(payload["metrics"]["request_count"]["avg"], 1);
        assert_eq!(payload["is_complete"], false);
        assert_eq!(payload["incomplete_reason"], "Worker lost");

        std::fs::write(
            dest.join(name),
            br#"{"metrics":{"request_count":{"avg":2}},"is_complete":true}"#,
        )
        .unwrap();
        let summary = parse_metrics_from_files(&dest, &files, name).unwrap();
        assert_eq!(summary["metrics"]["request_count"]["avg"], 2);
        assert_eq!(summary["is_complete"], true);
    }

    #[test]
    fn recover_reads_incomplete_summary_without_throughput_or_live_metrics() {
        let root = tempfile::tempdir().unwrap();
        let names = KeyExportNames::from_export_stem(Some("trial")).unwrap();
        let summary = json!({"metadata": {"aiperf_native": {
            "is_complete": false, "incomplete_reason": "No records arrived"
        }}});
        let bytes = serde_json::to_vec(&summary).unwrap();
        write_export(
            root.path(),
            "ns",
            "j1",
            FIXTURE_EPOCH,
            "trial.json.zst",
            &zstd::stream::encode_all(bytes.as_slice(), 0).unwrap(),
        );
        let recovered = recover_result_from_disk(
            root.path(),
            "ns",
            "j1",
            FIXTURE_EPOCH,
            result(None, &[], ""),
            &names,
        );
        let flags = results_flags::compute_result_flags(
            recovered.metrics.as_ref(),
            &recovered.downloaded,
            &recovered.error,
            "j1",
            &names,
            1.0,
        );
        assert!(flags.has_files && !flags.has_error && !flags.success);
        assert_eq!(
            flags.benchmark_failure.as_deref(),
            Some("No records arrived")
        );
    }

    #[test]
    fn recover_merges_server_metrics_failure_into_live_api_metrics() {
        let root = tempfile::tempdir().unwrap();
        write_export(
            root.path(),
            "ns",
            "j1",
            FIXTURE_EPOCH,
            "profile_export_aiperf.json",
            br#"{"metrics":{"request_error_rate":{"avg":0.0}},"server_metrics_error_summary":[{"error_details":{"type":"server_metrics_collection_stopped","message":"history reached its 1048576-byte budget"}}]}"#,
        );
        let original = result(
            Some(json!({
                "schema_version": "1.7",
                "benchmark_id": "test",
                "metrics": {"request_error_rate": {"avg": 0.0}},
            })),
            &[],
            "",
        );
        let recovered = recover_result_from_disk(
            root.path(),
            "ns",
            "j1",
            FIXTURE_EPOCH,
            original,
            &DEFAULT_KEY_EXPORT_NAMES,
        );
        let flags = results_flags::compute_result_flags(
            recovered.metrics.as_ref(),
            &recovered.downloaded,
            &recovered.error,
            "j1",
            &DEFAULT_KEY_EXPORT_NAMES,
            1.0,
        );
        assert!(!flags.success);
        assert_eq!(
            flags.benchmark_failure.as_deref(),
            Some("server_metrics_collection_stopped: history reached its 1048576-byte budget")
        );
    }

    #[test]
    fn recover_prefixed_exports_from_disk_without_accepting_default_summaries() {
        let root = tempfile::tempdir().unwrap();
        let names = KeyExportNames::from_export_stem(Some("sweep-e2e")).unwrap();
        write_export(
            root.path(),
            "ns",
            "j1",
            FIXTURE_EPOCH,
            "profile_export_aiperf.json",
            br#"{"metrics":{"request_throughput":{"avg":1}}}"#,
        );
        let original = result(None, &[], "controller unavailable");
        let recovered = recover_result_from_disk(
            root.path(),
            "ns",
            "j1",
            FIXTURE_EPOCH,
            original.clone(),
            &names,
        );
        assert_eq!(recovered, original);
        write_export(
            root.path(),
            "ns",
            "j1",
            FIXTURE_EPOCH,
            "sweep-e2e.json",
            br#"{"metrics":{"request_throughput":{"avg":123.4}}}"#,
        );
        let recovered =
            recover_result_from_disk(root.path(), "ns", "j1", FIXTURE_EPOCH, original, &names);
        assert!(recovered.error.is_empty());
        assert_eq!(
            recovered.metrics.unwrap()["metrics"]["request_throughput"]["avg"],
            json!(123.4)
        );
        let flags =
            results_flags::compute_result_flags(None, &recovered.downloaded, "", "j1", &names, 1.0);
        assert!(flags.success && flags.has_files);
        let dest = run_dir(root.path(), "ns", "j1", FIXTURE_EPOCH);
        let fingerprints = results_flags::key_artifact_fingerprint(&dest, &names);
        assert_eq!(fingerprints.len(), 1);
        assert_eq!(fingerprints[0].name, "sweep-e2e.json");
    }

    #[tokio::test]
    async fn recover_from_disk_rejects_a_corrupt_key_export() {
        let (ctx, root) = test_ctx();
        write_export(
            root.path(),
            "ns",
            "j1",
            FIXTURE_EPOCH,
            "profile_export_aiperf.csv.zst",
            b"partial-zstd-frame",
        );
        let original = result(None, &[], "controller unavailable");
        let recovered = recover_result_from_disk(
            ctx.results_dir(),
            "ns",
            "j1",
            FIXTURE_EPOCH,
            original.clone(),
            &DEFAULT_KEY_EXPORT_NAMES,
        );
        // Nothing materialized: the original result passes through unchanged.
        assert_eq!(recovered, original);
    }

    // -- cancellation verdict from exports -------------------------------------

    #[test]
    fn exported_run_was_cancelled_reads_the_canonical_and_native_exports() {
        let dir = tempfile::tempdir().expect("tempdir");
        let dest = dir.path();
        let report_name = DEFAULT_KEY_EXPORT_NAMES.report_name.as_ref();
        assert_eq!(report_name, "aiperf-v2.json");
        std::fs::write(
            dest.join("profile_export_aiperf.json"),
            serde_json::to_vec(
                &json!({"was_cancelled": false, "metrics": {"request_count": {"avg": 1}}}),
            )
            .unwrap(),
        )
        .expect("write");
        std::fs::write(
            dest.join(report_name),
            serde_json::to_vec(&json!({"summary": {"was_cancelled": true}})).unwrap(),
        )
        .expect("write");
        let conflict = exported_run_was_cancelled(
            dest,
            &[
                "profile_export_aiperf.json".to_owned(),
                report_name.to_owned(),
            ],
            &DEFAULT_KEY_EXPORT_NAMES,
        );
        assert_eq!(
            conflict.expect_err("conflicting verdicts are a hard error"),
            "Conflicting cancellation verdicts in native and JSON exports"
        );

        // A non-authoritative sibling is never read.
        std::fs::write(
            dest.join("other.json"),
            serde_json::to_vec(&json!({"was_cancelled": true})).unwrap(),
        )
        .expect("write");
        assert!(
            !exported_run_was_cancelled(
                dest,
                &["other.json".to_owned()],
                &DEFAULT_KEY_EXPORT_NAMES
            )
            .expect("no verdicts")
        );
        // The canonical .zst is preferred and wins alone.
        std::fs::remove_file(dest.join(report_name)).expect("remove");
        std::fs::remove_file(dest.join("profile_export_aiperf.json")).expect("remove");
        std::fs::write(
            dest.join("profile_export_aiperf.json.zst"),
            zstd::stream::encode_all(
                std::io::Cursor::new(serde_json::to_vec(&json!({"was_cancelled": true})).unwrap()),
                0,
            )
            .expect("zst"),
        )
        .expect("write");
        assert!(
            exported_run_was_cancelled(
                dest,
                &["profile_export_aiperf.json.zst".to_owned()],
                &DEFAULT_KEY_EXPORT_NAMES
            )
            .expect("cancelled")
        );
    }

    /// A run authored with `artifacts.prefix` names its report from the stem,
    /// so the verdict cross-check must resolve that name rather than the
    /// default one — otherwise the native verdict is silently dropped and only
    /// the canonical JSON export is consulted.
    #[test]
    fn exported_run_was_cancelled_resolves_a_stem_derived_report_name() {
        let dir = tempfile::tempdir().expect("tempdir");
        let dest = dir.path();
        let key_names = KeyExportNames::from_export_stem(Some("sweep-e2e")).expect("stem");
        assert_eq!(key_names.report_name.as_ref(), "sweep-e2e_aiperf-v2.json");
        std::fs::write(
            dest.join(key_names.report_name.as_ref()),
            serde_json::to_vec(&json!({"summary": {"was_cancelled": true}})).unwrap(),
        )
        .expect("write");
        assert!(
            exported_run_was_cancelled(dest, &[key_names.report_name.to_string()], &key_names)
                .expect("cancelled")
        );
    }

    // -- metrics summary ------------------------------------------------------

    #[test]
    fn native_series_project_to_flat_cr_metrics_without_changing_artifacts() {
        let native = json!({"metrics": {
            "request_count": {"unit": "requests", "series": [
                {"stats": {"total": 10, "rate": 99.0}},
                {"labels": {"model": "mock"}, "stats": {"total": 10}}
            ]},
            "error_request_count": {"unit": "requests", "series": [{"stats": {"total": 2}}]},
            "completed_request_count": {"unit": "requests", "series": [{"stats": {"total": 12}}]},
            "request_throughput": {"unit": "requests/sec", "series": [{"stats": {"value": 12.3456}}]},
            "request_latency": {"unit": "ms", "series": [{"stats": {
                "avg": 1.23456, "count": 10, "percentiles": {"p50": 1.12, "p99": 9.87654}
            }}]},
            "not_in_summary": {"series": [{"stats": {"value": 7}}]}
        }, "metadata": {"retained": true}});
        let original = native.clone();
        let payload = metrics_payload_for_status(&native);
        assert_eq!(
            payload["metrics"]["request_count"],
            json!({"unit": "requests", "avg": 10})
        );
        assert_eq!(payload["metrics"]["request_throughput"]["avg"], 12.3456);
        assert_eq!(payload["metrics"]["request_latency"]["p99"], 9.87654);
        assert_eq!(payload["metadata"], native["metadata"]);
        assert!(payload["metrics"].get("not_in_summary").is_some());
        let summary = metrics_summary_status_dict(&native);
        assert_eq!(summary["request_count"]["avg"], 10);
        assert_eq!(summary["request_latency"]["p99"], 9.88);
        assert_eq!(summary["request_latency"]["avg"], 1.23);
        assert_eq!(summary["total_requests"], 12);
        assert_eq!(summary["error_rate"], json!(0.166666667));
        assert!(!summary.contains_key("not_in_summary"));
        assert_eq!(metrics_summary_status_dict(&payload), summary);
        assert_eq!(metrics_payload_for_status(&payload), payload);
        assert_eq!(native, original);
    }

    #[test]
    fn native_metric_projection_never_guesses_an_aggregate() {
        for series in [
            json!([]),
            json!([
                {"labels": {"model": "a"}, "stats": {"total": 3}},
                {"labels": {"model": "b"}, "stats": {"total": 4}}
            ]),
            json!([{"stats": {"total": 3}}, {"stats": {"total": 4}}]),
        ] {
            let payload = json!({"metrics": {"request_count": {"series": series}}});
            assert!(metrics_summary_status_dict(&payload).is_empty());
            assert!(
                metrics_payload_for_status(&payload)["metrics"]
                    .as_object()
                    .unwrap()
                    .is_empty()
            );
        }
        let flat = metrics_payload();
        assert_eq!(metrics_payload_for_status(&flat), flat);
    }

    #[test]
    fn summary_projects_allowlisted_tags_and_derives_scalars() {
        let summary = metrics_summary_status_dict(&metrics_payload());
        assert_eq!(summary["request_throughput"]["avg"], json!(4772.5));
        assert_eq!(summary["request_latency"]["p99"], json!(900.2));
        assert_eq!(summary["total_requests"], json!(8192));
        assert_eq!(summary["error_rate"], json!(0.0));
    }

    #[test]
    fn summary_derives_error_rate_from_the_gauge_then_the_counters() {
        // The gauge is a percent.
        let metrics = json!({"metrics": {"request_error_rate": {"avg": 0.1}}});
        let summary = metrics_summary_status_dict(&metrics);
        assert_eq!(summary["error_rate"], json!(0.001));

        // Counter fallback.
        let metrics = json!({"metrics": {
            "error_request_count": {"avg": 60},
            "completed_request_count": {"avg": 300},
        }});
        let summary = metrics_summary_status_dict(&metrics);
        assert_eq!(summary["error_rate"], json!(0.2));
        assert_eq!(summary["total_requests"], json!(300));

        // A numeric STRING is not a metric value under Python's isinstance
        // gate, so the tag stays; a genuine NaN/inf cannot exist in a
        // serde_json::Value at all, which is the structural form of the
        // Python `_metric_dict_is_finite` exclusion.
        let metrics = json!({"metrics": {
            "request_throughput": {"avg": "nan"},
            "request_count": {"avg": 8192.0},
        }});
        let summary = metrics_summary_status_dict(&metrics);
        assert!(summary.contains_key("request_throughput"));
        assert_eq!(summary["total_requests"], json!(8192));

        // Empty metrics project to an empty summary.
        assert!(metrics_summary_status_dict(&json!({})).is_empty());
    }

    /// An error-heavy run at the CR projection: 3.33M valid requests
    /// beside 17.8M errors. `QPS`/`TPS` projections read the report's
    /// success-denominated `request_throughput`, and `ErrRate` reads the
    /// derived `error_rate`, so a broken run cannot present its completion
    /// rate as throughput while looking healthy.
    #[test]
    fn summary_keeps_valid_throughput_beside_an_error_heavy_population() {
        let metrics = json!({"metrics": {
            "request_count": {"avg": 3329872.0, "unit": "requests"},
            "error_request_count": {"avg": 17827164.0, "unit": "requests"},
            "completed_request_count": {"avg": 21157036.0, "unit": "requests"},
            "benchmark_duration": {"avg": 600.0, "unit": "s"},
            "request_throughput": {"avg": 5549.79, "unit": "requests/sec"},
        }});
        let summary = metrics_summary_status_dict(&metrics);
        assert_eq!(summary["request_throughput"]["avg"], json!(5549.79));
        // `error_rate` is a fraction rounded to nine decimals (the status
        // summary's `error_rate` rule), unlike the 2-dp statistic floats.
        let error_rate = summary["error_rate"].as_f64().expect("error_rate");
        let expected = 17827164.0 / 21157036.0;
        assert!(
            (error_rate - expected).abs() < 1e-9,
            "error_rate {error_rate} != {expected}"
        );
        assert_eq!(summary["total_requests"], json!(21157036));
        // The QPS column projects `summary.request_throughput.avg`, never the
        // phase-progress completion rate (`requestsPerSecond`), which is
        // `completed / elapsed` and includes the errored returns.
        let completion_rate = 21157036.0 / 600.0;
        let valid_rate = summary["request_throughput"]["avg"].as_f64().unwrap();
        assert!(
            (valid_rate - completion_rate).abs() / completion_rate > 0.5,
            "the projected throughput must differ from the completion rate"
        );
    }

    // -- duration and backfill -------------------------------------------------

    #[test]
    fn duration_seconds_reads_start_time() {
        let now = DateTime::from_timestamp(1_700_000_100, 0).expect("ts");
        let status = json!({"startTime": "2023-11-14T22:13:20Z"});
        let duration = compute_duration_seconds(Some(&status), now).expect("duration");
        assert!((duration - 100.0).abs() < 1e-9);
        assert_eq!(compute_duration_seconds(Some(&json!({})), now), None);
        assert_eq!(
            compute_duration_seconds(Some(&json!({"startTime": "not-a-time"})), now),
            None
        );
    }

    #[test]
    fn backfill_sets_running_history_without_inventing_readiness() {
        // A bootstrap estimate, even ready == total, is not a readiness census.
        let status = json!({"workers": {"ready": 4, "total": 4}});
        let mut staged = StagedCompletion::new(Some(&status));
        backfill_pre_completion_conditions(&mut staged, "2026-10-26T00:00:00Z");
        let conditions = staged.sb.conditions();
        assert!(!conditions.is_true(ConditionType::WorkersReady));
        assert!(conditions.is_true(ConditionType::BenchmarkRunning));
        let list = conditions.to_list();
        assert!(
            list.iter()
                .all(|condition| condition.condition_type != "WorkersReady")
        );
        let running = list
            .iter()
            .find(|c| c.condition_type == "BenchmarkRunning")
            .expect("condition");
        assert_eq!(
            running.message.as_deref(),
            Some("Job completed before running state was observed")
        );

        // An already-true condition is not re-stamped.
        let mut staged = StagedCompletion::new(Some(&json!({
            "conditions": [{
                "type": "WorkersReady", "status": "True", "reason": "WorkersReady",
                "message": "4 of 4 worker(s) dispatch-ready",
                "lastTransitionTime": "2026-05-17T00:00:00Z",
            }],
        })));
        backfill_pre_completion_conditions(&mut staged, "2026-10-26T00:00:00Z");
        let list = staged.sb.conditions().to_list();
        let workers = list
            .iter()
            .find(|c| c.condition_type == "WorkersReady")
            .expect("condition");
        assert_eq!(workers.reason.as_deref(), Some("WorkersReady"));
        assert_eq!(
            workers.last_transition_time.as_deref(),
            Some("2026-05-17T00:00:00Z"),
            "an unchanged condition keeps its transition time"
        );
    }

    #[test]
    fn parity_lowercase_true_conditions_are_not_overwritten_by_backfill() {
        let status = json!({
            "workers": {"total": 32},
            "conditions": [
                {"type": "workersready", "status": "True", "reason": "WorkersReady",
                 "message": "32 of 32 worker(s) dispatch-ready",
                 "lastTransitionTime": "2026-05-17T00:00:00Z"},
                {"type": "benchmarkrunning", "status": "True", "reason": "Running",
                 "message": "Benchmark is running",
                 "lastTransitionTime": "2026-05-17T00:01:00Z"},
            ],
        });
        let mut staged = StagedCompletion::new(Some(&status));
        assert!(staged.sb.conditions().is_true(ConditionType::WorkersReady));
        assert!(
            staged
                .sb
                .conditions()
                .is_true(ConditionType::BenchmarkRunning)
        );
        backfill_pre_completion_conditions(&mut staged, "2026-10-26T00:00:00Z");
        assert_eq!(
            serde_json::to_value(staged.sb.conditions().to_list()).expect("serialize"),
            status["conditions"],
            "backfill must preserve truthful external conditions verbatim"
        );
        assert!(!staged.sb.conditions().is_dirty());
    }

    #[test]
    fn backfill_preserves_partial_zero_and_unknown_readiness_observations() {
        for (condition_status, reason, message) in [
            ("False", "WorkersStarting", "5 of 10 worker group(s) ready"),
            ("False", "WorkersStarting", "0 of 10 worker group(s) ready"),
            (
                "False",
                "WorkersStarting",
                "6 of 8 worker(s) dispatch-ready",
            ),
            (
                "Unknown",
                "NotObserved",
                "No readiness observation available",
            ),
        ] {
            let condition = json!({
                "type": "WorkersReady", "status": condition_status,
                "reason": reason, "message": message,
                "lastTransitionTime": "2026-05-17T00:00:00Z",
            });
            let status = json!({"conditions": [condition.clone()]});
            let mut staged = StagedCompletion::new(Some(&status));
            backfill_pre_completion_conditions(&mut staged, "2026-10-26T00:00:00Z");
            let list = serde_json::to_value(staged.sb.conditions().to_list()).unwrap();
            let workers = list
                .as_array()
                .unwrap()
                .iter()
                .find(|entry| entry["type"] == "WorkersReady")
                .unwrap();
            assert_eq!(
                workers, &condition,
                "completion cannot replace an observation"
            );
            assert!(!staged.sb.conditions().is_true(ConditionType::WorkersReady));
        }
    }

    // -- record_results_on_status ----------------------------------------------

    #[tokio::test]
    async fn record_results_writes_marker_then_pointer_and_stages_status() {
        let (ctx, root) = test_ctx();
        let payload = metrics_payload();
        write_export(
            root.path(),
            "ns",
            "test-job",
            FIXTURE_EPOCH,
            "profile_export_aiperf.json",
            &serde_json::to_vec(&payload).unwrap(),
        );
        let mut staged = StagedCompletion::new(Some(&json!({"workers": {"total": 1}})));
        let run = run(&ctx, "ns", "test-job", FIXTURE_EPOCH);
        record_results_on_status(
            &ctx,
            &run,
            &result(None, &["profile_export_aiperf.json"], ""),
            &mut staged,
            false,
            true,
            Some("Succeeded"),
            None,
        )
        .await
        .expect("record");

        let dest = run_dir(root.path(), "ns", "test-job", FIXTURE_EPOCH);
        // Marker bytes are the parity artifact: the exact payload the results
        // sidecar reads.
        let marker = std::fs::read(ready_marker_path(&dest)).expect("ready marker");
        let marker: Value = serde_json::from_slice(&marker).expect("marker json");
        assert_eq!(
            marker,
            json!({
                "ready": true,
                "was_cancelled": false,
                "partial": false,
                "terminal_phase": "Succeeded",
            })
        );
        // The latest pointer resolved to this epoch, and the staged status
        // carries the publication fields.
        assert_eq!(
            resolve_latest(root.path(), "ns", "test-job").expect("latest"),
            Some(FIXTURE_EPOCH.to_owned())
        );
        assert_eq!(
            staged.results_fields["resultsPath"],
            Value::String(dest.display().to_string())
        );
        assert_eq!(
            staged.results_fields["runEpoch"],
            Value::from(FIXTURE_EPOCH.parse::<i64>().unwrap())
        );
        let results = staged.results_fields["results"].clone();
        assert_eq!(results["metrics"]["request_latency"]["p99"], json!(900.2));
        let summary = staged.results_fields["summary"].clone();
        assert_eq!(summary["request_throughput"]["avg"], json!(4772.5));
        assert_eq!(summary["total_requests"], json!(8192));
    }

    #[tokio::test]
    async fn record_results_cancel_intent_overrides_the_marker_verdict() {
        let (ctx, root) = test_ctx();
        write_export(
            root.path(),
            "ns",
            "test-job",
            FIXTURE_EPOCH,
            "profile_export_aiperf.json",
            &serde_json::to_vec(&metrics_payload()).unwrap(),
        );
        // An accepted cancellation exists BEFORE the marker is written: the
        // marker must record the cancellation, not the passed Succeeded phase.
        let dest = run_dir(root.path(), "ns", "test-job", FIXTURE_EPOCH);
        assert!(
            !aiperf_results::results_layout::mark_ready_marker_cancelled(&dest).expect("intent")
        );
        assert!(has_cancel_intent(&dest).expect("intent present"));

        let mut staged = StagedCompletion::new(Some(&json!({})));
        let run = run(&ctx, "ns", "test-job", FIXTURE_EPOCH);
        record_results_on_status(
            &ctx,
            &run,
            &result(None, &["profile_export_aiperf.json"], ""),
            &mut staged,
            false,
            true,
            Some("Succeeded"),
            None,
        )
        .await
        .expect("record");
        let marker = std::fs::read(ready_marker_path(&dest)).expect("ready marker");
        let marker: Value = serde_json::from_slice(&marker).expect("marker json");
        assert_eq!(
            marker,
            json!({
                "ready": true,
                "was_cancelled": true,
                "partial": false,
                "terminal_phase": "Cancelled",
            })
        );
    }

    #[tokio::test]
    async fn record_results_csv_only_keeps_summary_absent_but_publishes() {
        let (ctx, root) = test_ctx();
        write_export(
            root.path(),
            "ns",
            "test-job",
            FIXTURE_EPOCH,
            "profile_export_aiperf.csv",
            b"metric,value\n",
        );
        let mut staged = StagedCompletion::new(Some(&json!({})));
        let run = run(&ctx, "ns", "test-job", FIXTURE_EPOCH);
        record_results_on_status(
            &ctx,
            &run,
            &result(None, &["profile_export_aiperf.csv"], ""),
            &mut staged,
            false,
            true,
            None,
            None,
        )
        .await
        .expect("record");
        assert!(!staged.results_fields.contains_key("results"));
        assert!(!staged.results_fields.contains_key("summary"));
        assert!(staged.results_fields.contains_key("resultsPath"));
        assert_eq!(
            staged.results_fields["runEpoch"],
            Value::from(FIXTURE_EPOCH.parse::<i64>().unwrap())
        );
    }

    #[tokio::test]
    async fn record_results_no_metrics_no_files_stages_nothing() {
        let (ctx, _root) = test_ctx();
        let mut staged = StagedCompletion::new(Some(&json!({})));
        let run = run(&ctx, "ns", "test-job", FIXTURE_EPOCH);
        record_results_on_status(
            &ctx,
            &run,
            &result(None, &[], ""),
            &mut staged,
            false,
            false,
            None,
            None,
        )
        .await
        .expect("record");
        assert!(staged.results_fields.is_empty());
    }

    /// Material worker-group loss is a failed run, not cooperative cancellation.
    /// Valid surviving exports do not weaken the controller's terminal failure.
    #[tokio::test]
    async fn material_worker_group_loss_stamps_failed_cr_even_when_exports_are_valid() {
        let (ctx, _root) = test_ctx();
        let run = run(&ctx, "ns", "test-job", FIXTURE_EPOCH);
        let fetched = result(None, &["profile_export_aiperf.json"], "");
        let flags = ResultFlags {
            has_metrics: true,
            has_files: true,
            has_error: false,
            success: true,
            benchmark_failure: None,
        };
        let loss =
            "distributed run lost 1 of 2 worker group(s) to the credit issuer's liveness eviction";
        let mut staged = StagedCompletion::new(Some(&json!({})));
        set_results_phase_and_condition(
            &ctx,
            &run.jobset_name,
            &fetched,
            &mut staged,
            &flags,
            false,
            Some(loss),
        );

        let overlay = staged.sb.finalize("2026-10-26T00:00:00Z");
        assert_eq!(overlay["phase"], json!("Failed"));
        assert_eq!(overlay["error"], json!(loss));
        let results_available = overlay["conditions"]
            .as_array()
            .expect("conditions")
            .iter()
            .find(|condition| condition["type"] == json!("ResultsAvailable"))
            .expect("ResultsAvailable");
        assert_eq!(results_available["status"], json!("True"));
        assert_eq!(
            results_available["reason"],
            json!("TerminalFailureResultsStored")
        );
    }

    /// Regression control for the other half of completion: the CR above is
    /// Failed, but the readiness marker is written earlier from `flags.success`
    /// alone. A material-loss controller exits nonzero while its surviving
    /// exports pass the result-flag gate, so the marker must not claim success.
    #[tokio::test]
    async fn material_worker_group_loss_never_marks_ready_results_succeeded() {
        for (cancelled, complete) in [(false, false), (true, false), (false, true), (true, true)] {
            let (ctx, root) = test_ctx();
            let loss = "distributed run lost 1 of 2 worker group(s) to the credit issuer's liveness eviction";
            let payload = json!({
                "metrics": {"request_error_rate": {"avg": 0.0}},
                "was_cancelled": false,
                "is_complete": complete,
                "incomplete_reason": (!complete).then_some(loss),
            });
            write_export(
                root.path(),
                "ns",
                "test-job",
                FIXTURE_EPOCH,
                "profile_export_aiperf.json",
                &serde_json::to_vec(&payload).unwrap(),
            );
            let fetched = result(Some(payload), &["profile_export_aiperf.json"], "");
            let args = args(&ctx, body());
            let mut run = run(&ctx, "ns", "test-job", FIXTURE_EPOCH);
            run.terminal_failure = Some(loss.to_owned());
            if cancelled {
                aiperf_results::results_layout::mark_ready_marker_cancelled(&run.dest_dir(&ctx))
                    .unwrap();
            }
            let flags = results_flags::compute_result_flags(
                fetched.metrics.as_ref(),
                &fetched.downloaded,
                &fetched.error,
                &run.job_id,
                &run.key_names,
                1.0,
            );
            assert_eq!(flags.success, complete);
            assert_eq!(
                flags.benchmark_failure.as_deref(),
                (!complete).then_some(loss)
            );
            let mut staged = StagedCompletion::new(Some(&json!({})));
            let (flags, _) =
                apply_completion_results(&ctx, &args, &run, &fetched, &mut staged, flags)
                    .await
                    .expect("applied");
            assert!(!flags.success);
            let phase = if cancelled { "Cancelled" } else { "Failed" };
            assert_eq!(staged.sb.phase(), Some(phase));

            let marker: Value = serde_json::from_slice(
                &std::fs::read(ready_marker_path(&run.dest_dir(&ctx))).expect("ready marker"),
            )
            .expect("marker json");
            assert_eq!(marker["was_cancelled"], json!(cancelled));
            assert_eq!(
                marker["terminal_phase"],
                json!(phase),
                "a failed controller must not publish a Succeeded readiness verdict: {marker}"
            );
            let row = ctx
                .index()
                .get_run("ns", "test-job", FIXTURE_EPOCH)
                .unwrap()
                .unwrap();
            assert_eq!(row.phase, phase);
            assert_eq!(row.error.as_deref(), (!cancelled).then_some(loss));
            assert_eq!(row.file_count, 1);
            if cancelled {
                assert!(marker.get("terminal_error").is_none());
            } else {
                assert_eq!(marker["terminal_error"], json!(loss));
            }
        }
    }

    #[tokio::test]
    async fn record_results_merges_file_error_counters_under_api_metrics() {
        let (ctx, root) = test_ctx();
        let mut payload = metrics_payload();
        payload["metrics"].as_object_mut().unwrap().insert(
            "error_request_count".to_owned(),
            json!({"avg": 7.0, "unit": "requests"}),
        );
        write_export(
            root.path(),
            "ns",
            "test-job",
            FIXTURE_EPOCH,
            "profile_export_aiperf.json",
            &serde_json::to_vec(&payload).unwrap(),
        );
        // The API payload lacks the error counter (filtered) and overrides
        // throughput; the file's error counter must survive the merge.
        let api_metrics = json!({"metrics": {
            "request_throughput": {"avg": 1.0, "unit": "req/s"},
            "request_latency": {"avg": 2.0, "unit": "ms"},
        }});
        let mut staged = StagedCompletion::new(Some(&json!({})));
        let run = run(&ctx, "ns", "test-job", FIXTURE_EPOCH);
        record_results_on_status(
            &ctx,
            &run,
            &result(Some(api_metrics), &["profile_export_aiperf.json"], ""),
            &mut staged,
            true,
            true,
            Some("Succeeded"),
            None,
        )
        .await
        .expect("record");
        let results = staged.results_fields["results"].clone();
        assert_eq!(results["metrics"]["request_throughput"]["avg"], json!(1.0));
        assert_eq!(results["metrics"]["error_request_count"]["avg"], json!(7.0));
        // The merge is per top-level metric tag: the API's request_latency
        // replaces the file's wholesale, so its p99 is gone.
        assert_eq!(
            results["metrics"]["request_latency"],
            json!({"avg": 2.0, "unit": "ms"})
        );
    }

    #[tokio::test]
    async fn unpublished_empty_projection_does_not_clear_the_previous_summary() {
        let (ctx, _root) = test_ctx();
        let run = run(&ctx, "ns", "test-job", FIXTURE_EPOCH);
        let mut staged =
            StagedCompletion::new(Some(&json!({"summary":{"request_count":{"avg":7}}})));
        record_results_on_status(
            &ctx,
            &run,
            &result(
                Some(json!({"metrics":{"unsupported_metric":{"avg":1}}})),
                &[],
                "",
            ),
            &mut staged,
            true,
            false,
            None,
            None,
        )
        .await
        .unwrap();
        assert!(!staged.results_fields.contains_key("summary"));
        assert!(!staged.results_fields.contains_key("runEpoch"));
    }

    // -- verify_final_artifact_publication rollback -----------------------------

    #[tokio::test]
    async fn verify_final_publication_rolls_back_when_artifacts_vanish() {
        let (ctx, root) = test_ctx();
        write_export(
            root.path(),
            "ns",
            "test-job",
            FIXTURE_EPOCH,
            "profile_export_aiperf.json",
            &serde_json::to_vec(&metrics_payload()).unwrap(),
        );
        let dest = run_dir(root.path(), "ns", "test-job", FIXTURE_EPOCH);
        write_ready_marker(&dest, &ReadyMarkerOptions::default()).expect("marker");
        write_latest(root.path(), "ns", "test-job", FIXTURE_EPOCH).expect("latest");
        let fingerprint = results_flags::key_artifact_fingerprint(&dest, &DEFAULT_KEY_EXPORT_NAMES);
        assert!(!fingerprint.is_empty());

        let mut staged = StagedCompletion::new(Some(&json!({})));
        staged
            .results_fields
            .insert("results".to_owned(), json!({"metrics": {}}));
        staged
            .results_fields
            .insert("summary".to_owned(), Value::Null);
        staged.results_fields.insert(
            "resultsPath".to_owned(),
            Value::String(dest.display().to_string()),
        );
        staged.results_fields.insert(
            "runEpoch".to_owned(),
            Value::from(FIXTURE_EPOCH.parse::<i64>().unwrap()),
        );
        let flags = ResultFlags {
            has_metrics: true,
            has_files: true,
            has_error: false,
            success: true,
            benchmark_failure: None,
        };

        // The captured artifacts vanish mid-publication: the rollback drops
        // the staged publication fields, unlinks the marker, reconciles the
        // pointer, and demotes the flags.
        std::fs::remove_file(dest.join("profile_export_aiperf.json")).expect("remove");
        let run = run(&ctx, "ns", "test-job", FIXTURE_EPOCH);
        let (flags, intact) =
            verify_final_artifact_publication(&ctx, &run, flags, &fingerprint, &mut staged)
                .await
                .expect("verify");
        assert!(!intact);
        assert!(!flags.has_files);
        assert!(!flags.success);
        assert!(!staged.results_fields.contains_key("results"));
        assert!(
            !staged.results_fields.contains_key("summary"),
            "rollback removes the staged clear too"
        );
        assert!(!staged.results_fields.contains_key("resultsPath"));
        assert!(!staged.results_fields.contains_key("runEpoch"));
        assert!(!ready_marker_path(&dest).is_file());
        // The epoch directory survives (only the key export was unlinked), so
        // reconciliation leaves the pointer on it — the Python
        // reconcile_latest points at the newest surviving epoch dir.
        assert_eq!(
            resolve_latest(root.path(), "ns", "test-job").expect("latest"),
            Some(FIXTURE_EPOCH.to_owned())
        );
    }

    // -- gather_index_inputs -----------------------------------------------------

    #[test]
    fn gather_index_inputs_reads_summary_blob_and_sizes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        let dest = run_dir(root, "ns", "job", FIXTURE_EPOCH);

        // Nothing on disk.
        assert_eq!(
            gather_index_inputs(&dest, "profile_export_aiperf.json"),
            (None, 0, None, 0)
        );

        // Raw JSON: the blob is a fresh zstd compression and end_time is read.
        let payload = metrics_payload();
        write_export(
            root,
            "ns",
            "job",
            FIXTURE_EPOCH,
            "profile_export_aiperf.json",
            &serde_json::to_vec(&payload).unwrap(),
        );
        let (blob, mtime, end_time, size) =
            gather_index_inputs(&dest, "profile_export_aiperf.json");
        let blob = blob.expect("blob");
        let decoded: Value =
            serde_json::from_slice(&crate::runs_index::zstd_decompress(&blob).expect("decompress"))
                .expect("json");
        assert_eq!(
            decoded["metrics"]["request_throughput"]["avg"],
            json!(4772.5)
        );
        assert_eq!(end_time.as_deref(), Some("2026-05-17T00:03:21Z"));
        assert!(mtime > 0);
        assert!(size >= payload.to_string().len() as i64);

        // The on-disk .zst is the blob verbatim.
        let zst_bytes = zstd::stream::encode_all(
            std::io::Cursor::new(serde_json::to_vec(&payload).unwrap()),
            0,
        )
        .expect("zst");
        std::fs::write(dest.join("profile_export_aiperf.json.zst"), &zst_bytes).expect("write");
        let (blob, _, _, _) = gather_index_inputs(&dest, "profile_export_aiperf.json");
        assert_eq!(blob.expect("blob"), zst_bytes);

        // A csv-only run keeps the size but no summary blob.
        let dir2 = tempfile::tempdir().expect("tempdir");
        let dest2 = run_dir(dir2.path(), "ns", "job", FIXTURE_EPOCH);
        std::fs::create_dir_all(&dest2).expect("mkdir");
        std::fs::write(dest2.join("profile_export_aiperf.csv"), b"metric,value\n").expect("write");
        let (blob, mtime, end_time, size) =
            gather_index_inputs(&dest2, "profile_export_aiperf.json");
        assert_eq!(blob, None);
        assert_eq!(end_time, None);
        assert!(mtime > 0);
        assert_eq!(size, b"metric,value\n".len() as i64);
    }

    #[test]
    fn gather_index_inputs_passes_a_non_string_end_time_through() {
        // `metrics.get("end_time")` goes to the upsert raw in the Python; a
        // numeric value lands in the TEXT-affinity column as its decimal
        // rendering, not as NULL.
        let dir = tempfile::tempdir().expect("tempdir");
        let dest = run_dir(dir.path(), "ns", "job", FIXTURE_EPOCH);
        std::fs::create_dir_all(&dest).expect("mkdir");
        std::fs::write(
            dest.join("profile_export_aiperf.json"),
            br#"{"end_time": 1714064523}"#,
        )
        .expect("write");
        let (_, _, end_time, _) = gather_index_inputs(&dest, "profile_export_aiperf.json");
        assert_eq!(end_time.as_deref(), Some("1714064523"));
    }

    // -- reconcile_phase_counts_from_results --------------------------------------

    #[test]
    fn reconcile_repairs_from_the_manifest_when_valid() {
        let manifest = json!({
            "schema_version": 1,
            "phases": [{
                "phase_kind": "profiling", "phase_name": "main",
                "successful_request_count": 185, "error_request_count": 15,
                "total_request_count": 200,
            }],
        });
        let status = json!({
            "phases": {
                "main": {"phaseKind": "profiling", "requestsCompleted": 190},
            },
        });
        let flags = ResultFlags {
            has_metrics: false,
            has_files: true,
            has_error: false,
            success: true,
            benchmark_failure: None,
        };
        let mut staged = StagedCompletion::new(Some(&status));
        reconcile_phase_counts_from_results(
            &mut staged,
            Some(&status),
            &result(None, &["profile_export_aiperf.json"], ""),
            &flags,
            Some(&manifest),
        );
        let phases = staged.phases.expect("phases staged");
        assert_eq!(phases["main"]["requestsCompleted"], json!(200));
        assert_eq!(phases["main"]["requestsErrors"], json!(15));
    }

    #[test]
    fn reconcile_falls_back_to_the_aggregate_only_for_a_single_profiling_phase() {
        let status = json!({
            "phases": {
                "profiling": {"requestsCompleted": 100, "requestsTotal": 300},
            },
        });
        let flags = ResultFlags {
            has_metrics: true,
            has_files: true,
            has_error: false,
            success: true,
            benchmark_failure: None,
        };
        let metrics = json!({"metrics": {"request_count": {"avg": 300.0}}});
        let mut staged = StagedCompletion::new(Some(&status));
        reconcile_phase_counts_from_results(
            &mut staged,
            Some(&status),
            &result(Some(metrics.clone()), &["profile_export_aiperf.json"], ""),
            &flags,
            None,
        );
        let phases = staged.phases.expect("phases staged");
        assert_eq!(phases["profiling"]["requestsCompleted"], json!(300));

        // Two explicit profiling phases cannot be disambiguated: untouched.
        let status = json!({
            "phases": {
                "a": {"phaseKind": "profiling", "requestsCompleted": 1},
                "b": {"phaseKind": "profiling", "requestsCompleted": 2},
            },
        });
        let mut staged = StagedCompletion::new(Some(&status));
        reconcile_phase_counts_from_results(
            &mut staged,
            Some(&status),
            &result(Some(metrics), &["profile_export_aiperf.json"], ""),
            &flags,
            None,
        );
        assert!(staged.phases.is_none());

        // A failed run keeps the counters that show how far it actually got.
        let flags = ResultFlags {
            success: false,
            has_files: true,
            has_metrics: true,
            has_error: true,
            benchmark_failure: None,
        };
        let status = json!({"phases": {"profiling": {"requestsCompleted": 100}}});
        let mut staged = StagedCompletion::new(Some(&status));
        reconcile_phase_counts_from_results(
            &mut staged,
            Some(&status),
            &result(None, &[], "boom"),
            &flags,
            None,
        );
        assert!(staged.phases.is_none());
    }

    // -- update_job_index_safe -----------------------------------------------------

    #[tokio::test]
    async fn failed_phase_indexes_cause_and_metrics_atomically() {
        for existing_phase in [None, Some("Running")] {
            let (ctx, root) = test_ctx();
            if let Some(phase) = existing_phase {
                ctx.index()
                    .upsert_run_phase("ns", "test-job", FIXTURE_EPOCH, phase)
                    .unwrap();
            }
            let connection = rusqlite::Connection::open(root.path().join("index.sqlite")).unwrap();
            connection
                .execute_batch(
                    "CREATE TRIGGER require_atomic_failure_insert BEFORE INSERT ON runs
                 WHEN NEW.phase = 'Failed' AND NEW.error IS NULL
                 BEGIN SELECT RAISE(ABORT, 'Failed must publish its cause atomically'); END;
                 CREATE TRIGGER require_atomic_failure_update BEFORE UPDATE ON runs
                 WHEN NEW.phase = 'Failed' AND NEW.error IS NULL
                 BEGIN SELECT RAISE(ABORT, 'Failed must publish its cause atomically'); END;",
                )
                .unwrap();
            let metrics = json!({"metrics": {"request_throughput": {"avg": 12.5}}});
            // The index stores zstd summaries, as gather_index_inputs produces.
            // Raw JSON is rejected before SQLite can exercise these triggers.
            let summary = crate::runs_index::zstd_compress_json(&metrics).unwrap();
            write_export(
                root.path(),
                "ns",
                "test-job",
                FIXTURE_EPOCH,
                "profile_export_aiperf.json",
                &serde_json::to_vec(&metrics).unwrap(),
            );
            write_latest(root.path(), "ns", "test-job", FIXTURE_EPOCH).unwrap();
            let run = run(&ctx, "ns", "test-job", FIXTURE_EPOCH);
            let mut staged = StagedCompletion::new(Some(&json!({})));
            let updated = update_job_index_safe(
                &ctx,
                &run,
                &mut staged,
                "Failed",
                Some(&summary),
                Some(&metrics),
                &["profile_export_aiperf.json".to_owned()],
                Some("benchmark reported 42 request errors"),
                0,
                None,
                1,
            )
            .await
            .unwrap();
            assert!(
                updated,
                "cause-less intermediate writes are rejected by SQLite"
            );
            let row = ctx
                .index()
                .get_run("ns", "test-job", FIXTURE_EPOCH)
                .unwrap()
                .unwrap();
            assert_eq!(row.phase, "Failed");
            assert_eq!(
                row.error.as_deref(),
                Some("benchmark reported 42 request errors")
            );
            assert_eq!(row.file_count, 1);
            let narrow = ctx
                .index()
                .get_run_narrow_metrics("ns", "test-job", Some(FIXTURE_EPOCH))
                .unwrap()
                .unwrap();
            assert_eq!(narrow["request_throughput_avg"], json!(12.5));
            assert!(
                row.is_latest,
                "the materialized run advanced the latest pointer"
            );
        }
    }

    /// A native series-shaped export must populate the narrow compare columns:
    /// the runs-index path applies the same `metrics_payload_for_status`
    /// projection the record path stamps on `status.results`. Before that
    /// projection reached the index path, this file-metrics route (the
    /// CompletedBeforeMonitor case: `result.metrics` empty, key exports on
    /// disk) wrote all-NULL narrow columns while `status.summary` held real
    /// values.
    #[tokio::test]
    async fn series_shaped_file_metrics_populate_narrow_index_columns() {
        let (ctx, root) = test_ctx();
        let native = json!({"metrics": {
            "request_throughput": {"unit": "requests/sec", "series": [{"stats": {"value": 12.5}}]},
            "request_latency": {"unit": "ms", "series": [{"stats": {
                "avg": 1.5, "count": 10, "percentiles": {"p50": 1.12, "p99": 9.87}
            }}]},
            "time_to_first_token": {"unit": "ms", "series": [{"stats": {
                "avg": 71.1, "percentiles": {"p50": 60.0, "p99": 240.0}
            }}]}
        }, "end_time": "2026-05-17T00:03:21Z"});
        write_export(
            root.path(),
            "ns",
            "test-job",
            FIXTURE_EPOCH,
            "profile_export_aiperf.json",
            &serde_json::to_vec(&native).unwrap(),
        );
        let run = run(&ctx, "ns", "test-job", FIXTURE_EPOCH);
        let args = args(&ctx, body());
        let mut staged = StagedCompletion::new(Some(&json!({})));
        // The CompletedBeforeMonitor shape: no live API metrics, key exports
        // present on disk.
        let flags = ResultFlags {
            success: true,
            has_files: true,
            has_metrics: false,
            has_error: false,
            benchmark_failure: None,
        };
        let fetched = result(None, &["profile_export_aiperf.json"], "");
        let (flags, _) = apply_completion_results(&ctx, &args, &run, &fetched, &mut staged, flags)
            .await
            .expect("applied");
        assert!(flags.success);
        let narrow = ctx
            .index()
            .get_run_narrow_metrics("ns", "test-job", Some(FIXTURE_EPOCH))
            .expect("narrow")
            .expect("present");
        // Flat per-tag stats the series projection produced, not all-NULL.
        assert_eq!(narrow["request_throughput_avg"], json!(12.5));
        assert_eq!(narrow["request_latency_avg"], json!(1.5));
        assert_eq!(narrow["request_latency_p50"], json!(1.12));
        assert_eq!(narrow["request_latency_p99"], json!(9.87));
        assert_eq!(narrow["time_to_first_token_avg"], json!(71.1));
        // status.summary carries the same flat values the narrow columns read.
        let summary = staged
            .results_fields
            .get("summary")
            .expect("summary staged");
        assert_eq!(summary["request_latency"]["p99"], json!(9.87));
        assert_eq!(summary["request_throughput"]["avg"], json!(12.5));
    }

    #[tokio::test]
    async fn index_failure_sets_the_condition_without_failing_the_run() {
        let root = tempfile::tempdir().expect("tempdir");
        // A read-only index refuses every write.
        let index =
            crate::runs_index::RunsIndex::open(&root.path().join("index.sqlite")).expect("open");
        drop(index);
        let index = crate::runs_index::RunsIndex::open_readonly(&root.path().join("index.sqlite"))
            .expect("readonly");
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let clock = EngineClock::simulated(
            Rc::new(aiperf_core::clock::SimClock::new()),
            1_700_000_000_000_000_000,
        )
        .expect("sim clock");
        let client =
            kube::Client::try_from(kube::Config::new("http://127.0.0.1:1".parse().unwrap()))
                .expect("inert client");
        let ctx = HandlerContext::new(
            client,
            clock,
            Arc::new(OperatorConfig::from_map(&BTreeMap::new()).unwrap()),
            Arc::new(ManifestEnvironment::default()),
            root.path().to_owned(),
            Arc::new(index),
            Rc::new(crate::operator::engine::cancellation::CancellationRegistry::new(200)),
            Some(PathBuf::from("/unused/native-aiperf")),
        );
        let run = run(&ctx, "ns", "test-job", FIXTURE_EPOCH);
        let mut staged = StagedCompletion::new(Some(&json!({})));
        let updated = update_job_index_safe(
            &ctx,
            &run,
            &mut staged,
            "Succeeded",
            Some(b"{}"),
            Some(&json!({})),
            &[],
            None,
            0,
            None,
            0,
        )
        .await
        .expect("degrades, never raises");
        assert!(!updated);
        let overlay = staged.sb.finalize("2026-10-26T00:00:00Z");
        let conditions = overlay["conditions"].as_array().expect("conditions");
        let index_condition = conditions
            .iter()
            .find(|c| c["type"] == json!("IndexUpdated"))
            .expect("IndexUpdated condition");
        assert_eq!(index_condition["status"], json!("False"));
        assert_eq!(index_condition["reason"], json!("IndexUpdateFailed"));
        assert!(
            index_condition["message"]
                .as_str()
                .expect("message")
                .contains("Index write failed: ")
        );
    }

    // -- claim ops are covered by crate::reconcile::claims' golden tests; the
    // submission/re-read flow is covered by the integration suite.

    #[test]
    fn phase_progress_projects_the_wire_stats_into_the_k8s_shape() {
        let stats = json!({
            "phase": "profiling",
            "phase_name": "main",
            "phase_kind": "profiling",
            "phase_index": 1,
            "requests_sent": 300,
            "requests_completed": 300,
            "requests_cancelled": 0,
            "request_errors": 15,
            "total_expected_requests": 300,
            "sent_sessions": 10,
            "completed_sessions": 10,
            "cancelled_sessions": 0,
            "success_records": 185,
            "error_records": 15,
            "start_ns": 1_000_000_000_i64,
            "last_update_ns": 3_000_000_000_i64,
            "sent_end_ns": 2_000_000_000_i64,
            "requests_end_ns": 2_500_000_000_i64,
            "records_end_ns": 2_800_000_000_i64,
            "requests_per_second": 123.456,
            "records_per_second": 98.765,
            "requests_eta_sec": 0.4,
            "records_eta_sec": 0.6,
            "expected_duration_sec": 2.345,
            "timeout_triggered": false,
            "was_cancelled": false,
        });
        let projected = build_phase_progress(&stats, 5_000_000_000)
            .expect("projection")
            .expect("non-empty");
        // The camelCase PhaseProgress shape, with rounding applied.
        assert_eq!(projected["phaseName"], json!("main"));
        assert_eq!(projected["phaseKind"], json!("profiling"));
        assert_eq!(projected["phaseIndex"], json!(1));
        assert_eq!(projected["requestsCompleted"], json!(300));
        assert_eq!(projected["requestsTotal"], json!(300));
        assert_eq!(projected["requestsInFlight"], json!(0));
        assert_eq!(projected["requestsPerSecond"], json!(123.46));
        // A complete phase reads 100.
        assert_eq!(projected["requestsProgressPercent"], json!(100.0));
        assert_eq!(projected["sendingComplete"], json!(true));
        assert_eq!(projected["isRequestsComplete"], json!(true));
        assert_eq!(projected["isRecordsComplete"], json!(true));
        assert_eq!(projected["requestsEtaSeconds"], json!(0));
        assert_eq!(projected["recordsEtaSeconds"], json!(1));
        assert_eq!(projected["expectedDurationSeconds"], json!(2.3));
        assert_eq!(projected["elapsedTimeSeconds"], json!(2.0));
        // Records: 200 total of 300 expected -> 66.666... -> 66.7.
        assert_eq!(projected["recordsProgressPercent"], json!(66.7));

        // An unstarted phase with no counts projects to None.
        assert_eq!(
            build_phase_progress(&json!({"phase": "profiling"}), 0).expect("ok"),
            None
        );
        // The computed in-flight counts subtract completions and cancels.
        let projected = build_phase_progress(
            &json!({
                "phase": "profiling",
                "requests_sent": 10,
                "requests_completed": 4,
                "requests_cancelled": 1,
                "start_ns": 1_000_000_000_i64,
            }),
            5_000_000_000,
        )
        .expect("projection")
        .expect("non-empty");
        assert_eq!(projected["requestsInFlight"], json!(5));
        assert_eq!(projected["sendingComplete"], json!(false));
        assert_eq!(projected["isRequestsComplete"], json!(false));
    }

    #[test]
    fn phase_progress_aborts_the_sample_on_a_negative_in_flight_count() {
        // A momentarily inconsistent `/api/progress` snapshot (a completion
        // counted before its send) makes the computed in-flight count
        // negative; `PhaseProgress`'s ge=0 re-validation fails the sample —
        // the refresh stages nothing rather than publishing -1.
        let failure = build_phase_progress(
            &json!({
                "phase": "profiling",
                "requests_sent": 5,
                "requests_completed": 10,
                "start_ns": 1_000_000_000_i64,
            }),
            2_000_000_000,
        );
        assert!(
            matches!(failure, Err(PhaseRejection::InvalidProjection(_))),
            "{failure:?}"
        );
        let failure = build_phase_progress(
            &json!({
                "phase": "profiling",
                "requests_sent": 1,
                "sent_sessions": 1,
                "completed_sessions": 2,
                "start_ns": 1_000_000_000_i64,
            }),
            2_000_000_000,
        );
        assert!(
            matches!(failure, Err(PhaseRejection::InvalidProjection(_))),
            "{failure:?}"
        );

        // The abort discards the WHOLE sample, valid phases included — the
        // pydantic ValidationError propagates out of `_build_final_phase_sample`.
        let sample = build_final_phase_sample(
            &json!({"phases": {
                "good": {"phase": "warmup", "requests_sent": 3, "requests_completed": 3},
                "bad": {"phase": "profiling", "requests_sent": 5, "requests_completed": 10},
            }}),
            2_000_000_000,
        );
        assert!(
            sample.is_err(),
            "a negative in-flight count aborts the whole sample"
        );
    }

    /// Every `CombinedPhaseStats` counter is `ge=0` with no ADDITIONAL
    /// validation maximum beyond the `i64` wire representation, so a
    /// contract-valid payload can carry counts near `i64::MAX`. The oracle's
    /// arbitrary-precision ints then compute a hugely negative in-flight
    /// count and fail `PhaseProgress`'s `ge=0` re-validation, aborting the
    /// sample. An `i64` subtraction would instead panic in a debug build and,
    /// in release, wrap to a small POSITIVE count (`0 - i64::MAX - i64::MAX`
    /// wraps to `2`) — publishing an in-flight figure that overstates
    /// progress, so the result must be
    /// `InvalidProjection`, not `Ok`.
    #[test]
    fn phase_progress_rejects_negative_requests_in_flight_on_extreme_counts() {
        let failure = build_phase_progress(
            &json!({
                "phase": "profiling",
                "total_expected_requests": 1,
                "requests_sent": 0,
                "requests_completed": i64::MAX,
                "requests_cancelled": i64::MAX,
                "start_ns": 1_000_000_000_i64,
            }),
            2_000_000_000,
        );
        assert!(
            matches!(failure, Err(PhaseRejection::InvalidProjection(_))),
            "a hugely negative in-flight count aborts the sample: {failure:?}"
        );
    }

    /// The sessions subtraction is the same class as the requests one: an
    /// `i64` form wraps to a positive in-session count in release instead of
    /// aborting.
    #[test]
    fn phase_progress_rejects_negative_sessions_in_flight_on_extreme_counts() {
        let failure = build_phase_progress(
            &json!({
                "phase": "profiling",
                "total_expected_requests": 1,
                "requests_sent": 1,
                "sent_sessions": 0,
                "completed_sessions": i64::MAX,
                "cancelled_sessions": i64::MAX,
                "start_ns": 1_000_000_000_i64,
            }),
            2_000_000_000,
        );
        assert!(
            matches!(failure, Err(PhaseRejection::InvalidProjection(_))),
            "a hugely negative in-session count aborts the sample: {failure:?}"
        );
    }

    /// The records sum only feeds a percentage, so it must project rather than
    /// abort. Both addends are non-negative, so the mathematical sum is at
    /// most 2^64 - 2 and an `i64` addition can only wrap into a NEGATIVE
    /// total (`i64::MAX + i64::MAX` wraps to `-2`). The assertion therefore
    /// pins the POSITIVE percentage the `i128` sum publishes: a bare
    /// `is_finite()` check passes the wrapped `-200.0` too, which is the
    /// exact defect this case exists to exclude.
    #[test]
    fn phase_progress_sums_extreme_record_counts_without_wrapping() {
        let projected = build_phase_progress(
            &json!({
                "phase": "profiling",
                "total_expected_requests": 1,
                "requests_sent": 1,
                "success_records": i64::MAX,
                "error_records": i64::MAX,
                "start_ns": 1_000_000_000_i64,
            }),
            2_000_000_000,
        )
        .expect("an extreme records sum still projects")
        .expect("the phase projects");
        assert_eq!(projected["requestsInFlight"], json!(1));
        // 2 * i64::MAX = 2^64 - 2, which as an `f64` rounds to 2^64; the
        // percentage is over `total_expected_requests` = 1, so 2^64 * 100.
        // The wrapped `i64` total instead publishes `-2 / 1 * 100 = -200.0`.
        let expected_percent = 18_446_744_073_709_551_616.0_f64 * 100.0;
        let percent = projected["recordsProgressPercent"]
            .as_f64()
            .expect("recordsProgressPercent is a number");
        assert!(
            percent > 0.0,
            "an extreme records sum must project a positive percentage: {projected:?}"
        );
        assert_eq!(percent, expected_percent, "{projected:?}");
    }

    #[test]
    fn phase_progress_skips_a_wire_invalid_phase_and_keeps_the_rest() {
        // A phase whose wire fields fail the CombinedPhaseStats parse is
        // skipped with a warning (`progress_client._parse_progress_response`);
        // the rest of the sample still stages.
        let sample = build_final_phase_sample(
            &json!({"phases": {
                "neg": {"phase": "profiling", "requests_sent": -1, "total_expected_requests": 10},
                "good": {"phase": "profiling", "requests_sent": 4, "requests_completed": 1},
            }}),
            2_000_000_000,
        )
        .expect("the sample survives a malformed phase");
        assert!(sample.get("neg").is_none(), "the invalid phase is skipped");
        assert_eq!(sample["good"]["requestsInFlight"], json!(3));

        // A non-mapping phase entry is skipped the same way.
        let sample = build_final_phase_sample(
            &json!({"phases": {
                "junk": "not-a-mapping",
                "good": {"phase": "profiling", "requests_sent": 2},
            }}),
            2_000_000_000,
        )
        .expect("the sample survives a non-mapping phase");
        assert!(sample.get("junk").is_none());
        assert_eq!(sample["good"]["requestsSent"], json!(2));
    }

    #[test]
    fn phase_progress_matches_the_pydantic_wire_validation() {
        // Lax mode coerces an integral float (`requests_sent: 300.0`).
        let projected = build_phase_progress(
            &json!({
                "phase": "profiling",
                "requests_sent": 300.0,
                "requests_completed": 300.0,
                "start_ns": 1_000_000_000_i64,
            }),
            2_000_000_000,
        )
        .expect("projection")
        .expect("non-empty");
        assert_eq!(projected["requestsSent"], json!(300));
        assert_eq!(projected["requestsInFlight"], json!(0));

        for (case, stats) in [
            (
                "a fractional float fails the int coercion",
                json!({"phase": "profiling", "requests_sent": 300.5, "total_expected_requests": 400}),
            ),
            (
                "an explicit null fails a non-Optional int field",
                json!({"phase": "profiling", "requests_sent": null, "total_expected_requests": 10}),
            ),
            (
                "a negative optional index fails ge=0",
                json!({"phase": "profiling", "requests_sent": 1, "phase_index": -1}),
            ),
            (
                "a negative optional timestamp fails ge=0",
                json!({"phase": "profiling", "requests_sent": 1, "start_ns": -5}),
            ),
            (
                "a zero expectation fails gt=0",
                json!({"phase": "profiling", "requests_sent": 1, "total_expected_requests": 0}),
            ),
            (
                "a negative session expectation fails gt=0",
                json!({"phase": "profiling", "requests_sent": 1, "expected_num_sessions": -2}),
            ),
            (
                "a negative rate fails ge=0",
                json!({"phase": "profiling", "requests_sent": 1, "requests_per_second": -2.5}),
            ),
            (
                "a zero expected duration fails gt=0",
                json!({"phase": "profiling", "requests_sent": 1, "expected_duration_sec": 0.0}),
            ),
        ] {
            assert!(
                matches!(
                    build_phase_progress(&stats, 2_000_000_000),
                    Err(PhaseRejection::InvalidWire(_))
                ),
                "{case}: {stats}"
            );
        }

        // A null optional field is a valid `None`, not a failure.
        let projected = build_phase_progress(
            &json!({
                "phase": "profiling",
                "requests_sent": 7,
                "requests_completed": 7,
                "phase_index": null,
            }),
            2_000_000_000,
        )
        .expect("projection")
        .expect("non-empty");
        assert!(projected.get("phaseIndex").is_none());
        assert_eq!(projected["requestsSent"], json!(7));
    }

    // -- refresh_final_phase_progress ------------------------------------------

    /// A scripted progress client for the final phase-refresh tests.
    struct ProgressStub {
        progress: Value,
    }

    impl ResultsFetchClient for ProgressStub {
        fn send_shutdown<'a>(
            &'a self,
            _host: &'a str,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<bool, FetchError>> + 'a>>
        {
            Box::pin(async move { Ok(true) })
        }

        fn get_results_list<'a>(
            &'a self,
            _host: &'a str,
        ) -> std::pin::Pin<
            Box<dyn std::future::Future<Output = Result<Option<Vec<Value>>, FetchError>> + 'a>,
        > {
            Box::pin(async move { Ok(None) })
        }

        fn get_metrics<'a>(
            &'a self,
            _host: &'a str,
        ) -> std::pin::Pin<
            Box<dyn std::future::Future<Output = Result<Option<Value>, FetchError>> + 'a>,
        > {
            Box::pin(async move { Ok(None) })
        }

        fn download_all_results<'a>(
            &'a self,
            _host: &'a str,
            _dest_dir: &Path,
        ) -> std::pin::Pin<
            Box<dyn std::future::Future<Output = Result<Vec<String>, FetchError>> + 'a>,
        > {
            Box::pin(async move { Ok(Vec::new()) })
        }

        fn get_progress<'a>(
            &'a self,
            _host: &'a str,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<Value, FetchError>> + 'a>>
        {
            let progress = self.progress.clone();
            Box::pin(async move { Ok(progress) })
        }
    }

    struct ProgressStubClients {
        client: Rc<ProgressStub>,
    }

    impl crate::operator::engine::fetch_client::ResultsFetchClients for ProgressStubClients {
        fn acquire<'a>(
            &'a self,
            _key: &'a str,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Rc<dyn ResultsFetchClient>> + 'a>>
        {
            let client: Rc<dyn ResultsFetchClient> = self.client.clone();
            Box::pin(async move { client })
        }

        fn release<'a>(
            &'a self,
            _key: &'a str,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + 'a>> {
            Box::pin(async {})
        }

        fn sidecar_client(&self) -> Rc<dyn ResultsFetchClient> {
            self.client.clone()
        }

        fn close<'a>(
            &'a self,
            _key: &'a str,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + 'a>> {
            Box::pin(async {})
        }
    }

    #[tokio::test]
    async fn the_final_refresh_stages_a_consistent_snapshot() {
        let (ctx, _root) = test_ctx();
        let stub = Rc::new(ProgressStub {
            progress: json!({"phases": {"main": {
                "phase": "profiling",
                "requests_sent": 300,
                "requests_completed": 300,
                "sent_end_ns": 2_000_000_000_i64,
                "requests_end_ns": 2_500_000_000_i64,
                "records_end_ns": 2_800_000_000_i64,
                "start_ns": 1_000_000_000_i64,
            }}}),
        });
        crate::operator::engine::fetch_client::install_fetch_clients(Rc::new(
            ProgressStubClients { client: stub },
        ));
        let mut staged = StagedCompletion::new(Some(&json!({})));
        let run = run(&ctx, "ns", "test-job", FIXTURE_EPOCH);
        refresh_final_phase_progress(&ctx, &run, &mut staged).await;
        crate::operator::engine::fetch_client::uninstall_fetch_clients();
        let phases = staged.phases.expect("phases staged");
        assert_eq!(phases["main"]["requestsInFlight"], json!(0));
        assert_eq!(phases["main"]["isRequestsComplete"], json!(true));
    }

    #[tokio::test]
    async fn the_final_refresh_stages_nothing_on_a_negative_in_flight_snapshot() {
        // The dying-controller race: a completion counted before its send
        // makes the computed in-flight count negative, the sample aborts, and
        // `status.phases` is not staged at all (the Python refresh swallows
        // the ValidationError).
        let (ctx, _root) = test_ctx();
        let stub = Rc::new(ProgressStub {
            progress: json!({"phases": {"main": {
                "phase": "profiling",
                "requests_sent": 284,
                "requests_completed": 300,
                "start_ns": 1_000_000_000_i64,
            }}}),
        });
        crate::operator::engine::fetch_client::install_fetch_clients(Rc::new(
            ProgressStubClients { client: stub },
        ));
        let mut staged = StagedCompletion::new(Some(&json!({})));
        let run = run(&ctx, "ns", "test-job", FIXTURE_EPOCH);
        refresh_final_phase_progress(&ctx, &run, &mut staged).await;
        crate::operator::engine::fetch_client::uninstall_fetch_clients();
        assert!(
            staged.phases.is_none(),
            "the aborted sample stages nothing: {:?}",
            staged.phases
        );
    }

    #[test]
    fn final_phases_settle_only_when_requests_and_records_complete() {
        let mut phases = Map::new();
        phases.insert(
            "main".to_owned(),
            json!({"isRequestsComplete": true, "isRecordsComplete": true}),
        );
        assert!(!final_phases_still_settling(&phases));
        phases.insert(
            "main".to_owned(),
            json!({"isRequestsComplete": true, "isRecordsComplete": false}),
        );
        assert!(final_phases_still_settling(&phases));
    }

    #[test]
    fn claim_pointer_escaping_matches_rfc6901() {
        // The byte-exact claim annotation pointer (sanity anchor for the
        // module: the claim patch is the completion gate's precondition).
        assert_eq!(
            json_pointer_token(annotations::COMPLETION_CLAIMED),
            "aiperf.nvidia.com~1completion-claimed"
        );
    }

    fn _unused(_: &HandlerArgs) {
        let _ = Patch::new();
    }
}
