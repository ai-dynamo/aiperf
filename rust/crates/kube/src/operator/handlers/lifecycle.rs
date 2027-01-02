// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! AIPerfJob lifecycle: deletion, cancellation, completion hand-off and the
//! phase-transition indexer.
//!
//! The port of the Python AIPerf operator's lifecycle handler. Decorator-free by
//! design — the registrations live in `registration.rs`.
//!
//! # The cancellation flag is the load-bearing part
//!
//! `on_delete` and `on_cancel` arm a sticky in-process cancellation flag so any
//! in-flight monitor or completion work short-circuits at its next await
//! boundary, rather than blocking the delete on tens of seconds of fetch
//! backoff. The flag is armed **before** the JobSet delete, so an in-flight
//! completion cannot overwrite `Cancelled` while the delete is in progress.
//!
//! That ordering creates the one path that is easy to get backwards:
//! `on_cancel`'s **abandoned** branch. When the delete is abandoned on an
//! identity fence — a foreign same-name JobSet, or a 409 on the UID
//! precondition — the handler cancels nothing and must `revoke` the flag and
//! return with **nothing staged**. Leaving it armed strands the CR for the
//! process lifetime: the `spec.cancel` field watcher does not re-fire for an
//! unchanged value, so every later monitor tick would short-circuit and the CR
//! would sit in its pre-cancel phase forever. A *transient* delete failure is
//! the opposite case — it re-raises for a retry and must keep the flag armed.
//!
//! # The controller HTTP surface
//!
//! `on_delete` and `on_cancel` close the cached progress client for the job
//! key on the paths that did cancellation work — never on the no-op gates
//! (a falsy `spec.cancel`, an already-terminal phase, a stale first read),
//! matching the oracle's early returns — and each
//! close also drops the job's completion-claim latch via
//! `crate::operator::handlers::completion::clear_claim_state`, the cleanup the Python's
//! `close_progress_client` performs on `_shutdown_sent`. A completed
//! benchmark's controller is told to shut down (`_shutdown_after_completion`):
//! a completion that records a failure while the
//! JobSet survives would otherwise leave the controller running, and a
//! shutdown failure is a `ShutdownSignalFailed` warning event, never a
//! handler failure. The client cache is the engine's installed
//! [`crate::operator::engine::fetch_client`] surface, bound to
//! `operator::http` at startup.

use std::time::Duration;

use crate::operator::engine::cancellation::CancellationRegistry;
use crate::operator::engine::{
    error::HandlerError,
    events::EventType,
    fetch_client::fetch_clients,
    handler::{HandlerArgs, HandlerOutcome},
};
use crate::operator::handlers::reconcile::{
    status_builder::StatusBuilder, timestamp::format_timestamp,
};
use crate::operator::objects::names::controller_dns_name;
use aiperf_core::cpython_compat::repr::value_is_truthy;
use aiperf_core::kubernetes_contracts::status::Phase;
use serde_json::{Value, json};

use crate::operator::handlers::{context::HandlerContext, identity};

/// The delay for a cancel-intent persistence failure.
const CANCEL_INTENT_RETRY_DELAY: Duration = Duration::from_secs(5);

/// Acknowledge a timeout update the monitor timer consumes.
///
/// Stamps `status.observedGeneration` so `kubectl wait` and GitOps tooling can
/// see that the operator consumed the edit. Success-path only, like every other
/// `observedGeneration` write.
pub async fn acknowledge_timeout_update(
    _ctx: &HandlerContext,
    args: HandlerArgs,
) -> HandlerOutcome {
    acknowledge_generation(&args);
    Ok(None)
}

/// Handle AIPerfJob CR deletion.
///
/// Requests cancellation first, then closes the progress client, then deletes
/// the owned JobSet best-effort, then drops the job's index rows. The
/// ConfigMap, Role and RoleBinding are left to owner-reference garbage
/// collection.
pub async fn on_delete(ctx: &HandlerContext, args: HandlerArgs) -> HandlerOutcome {
    let namespace = args.namespace().unwrap_or("").to_owned();
    let name = args.name().to_owned();
    let uid = args.uid().map(str::to_owned);
    let status = args.body.get("status").cloned().unwrap_or(Value::Null);
    let job_id = status
        .get("jobId")
        .and_then(Value::as_str)
        .unwrap_or(&name)
        .to_owned();
    let key = CancellationRegistry::job_key(&namespace, &job_id, uid.as_deref());

    // Cancellation FIRST: a concurrent monitor or completion must see the flag
    // before the client-cache entry disappears. The close only prunes an
    // UNARMED flag, so the order is what keeps this one armed.
    ctx.cancellation().request(&key);
    if let Some(clients) = fetch_clients() {
        clients.close(&key).await;
    }
    // `close_progress_client` also discards the claim latch: the deleted CR's
    // resolved-claim entry must not
    // outlive it, or the registry grows by one key per job for the process
    // lifetime.
    crate::operator::handlers::completion::clear_claim_state(&key);

    // Python is `if jobset_name:` — an empty string is falsy, so it is not a
    // name to look up. Without the filter an empty name reaches the collection
    // GET, finds no exact ownership, and reports a successful delete.
    if let Some(jobset_name) = non_empty(status.get("jobSetName"))
        && uid.is_some()
    {
        // Best-effort: if this fails, owner-reference GC eventually cleans
        // up. It exists to cut pod-disappearance latency, not to be correct.
        if let Err(error) = identity::delete_owned_aiperfjob_jobset(
            ctx,
            &namespace,
            jobset_name,
            &name,
            uid.as_deref(),
            "on_delete",
        )
        .await
        {
            tracing::warn!(
                namespace,
                jobset_name,
                %error,
                "explicit JobSet delete failed; falling back to ownerRef GC cascade"
            );
        }
    }

    crate::operator::handlers::cleanup::on_aiperfjob_delete_index_cleanup(
        ctx,
        &namespace,
        &name,
        Some(&status),
    )
    .await;
    tracing::info!(namespace, name, "deleting AIPerfJob");
    Ok(None)
}

/// Handle a `spec.cancel` update.
///
/// No-ops unless `spec.cancel` is truthy and the CR is not already terminal.
/// Those no-op gates (and the stale first read) return before any
/// cancellation work, so — like the oracle — they
/// do not close the cached progress client; the paths that attempted or
/// committed the cancellation close it and drop the completion-claim latch
/// with it.
pub async fn on_cancel(ctx: &HandlerContext, args: HandlerArgs) -> HandlerOutcome {
    let namespace = args.namespace().unwrap_or("").to_owned();
    let name = args.name().to_owned();
    let parent_uid = args.uid().map(str::to_owned);
    let spec = args.spec().cloned().unwrap_or(Value::Null);
    let status = args.body.get("status").cloned().unwrap_or(Value::Null);

    // Read for its identity assertion only: it raises on a replaced UID.
    match identity::current_aiperfjob_resource_version(
        ctx,
        &namespace,
        &name,
        parent_uid.as_deref(),
    )
    .await
    {
        Ok(_) => {}
        Err(identity::IdentityError::Stale(reason)) => {
            tracing::info!(reason, "skipping stale cancel callback");
            return Ok(None);
        }
        Err(identity::IdentityError::Retry(error)) => return Err(error),
    }

    if !spec.get("cancel").is_some_and(value_is_truthy) {
        acknowledge_generation(&args);
        return Ok(None);
    }

    let phase = status.get("phase").and_then(Value::as_str);
    if phase.is_some_and(is_terminal_phase) {
        acknowledge_generation(&args);
        return Ok(None);
    }

    let job_id = status
        .get("jobId")
        .and_then(Value::as_str)
        .unwrap_or(&name)
        .to_owned();
    let key = CancellationRegistry::job_key(&namespace, &job_id, parent_uid.as_deref());
    tracing::info!(namespace, name, "cancelling AIPerfJob");
    ctx.cancellation().request(&key);

    // `if jobset_name:` in Python. An empty name would otherwise reach the
    // collection GET, find no exact ownership, return `Ok(false)`, and abandon
    // the cancel — revoking the flag and publishing nothing — where Python
    // publishes `Cancelled`.
    if let Some(jobset_name) = non_empty(status.get("jobSetName")) {
        match identity::delete_owned_aiperfjob_jobset(
            ctx,
            &namespace,
            jobset_name,
            &name,
            parent_uid.as_deref(),
            "cancel",
        )
        .await
        {
            Ok(true) => tracing::info!(jobset_name, "deleted JobSet"),
            Ok(false) => {
                // Identity-fenced abandon. Unlike a transient delete failure —
                // which returns `Err` below and is retried with the flag
                // usefully armed — this path is permanent and returns with no
                // status patch, so the flag must be revoked or it lives for the
                // process lifetime while the `spec.cancel` watcher never
                // re-fires for an unchanged value.
                ctx.cancellation().revoke(&key);
                // The oracle abandons WITHOUT closing (the replaced CR's own
                // delete handler owns that cleanup).
                // The close is retained as deliberate dead-key cleanup —
                // `on_cancel_abandoned_delete_revokes_the_flag_and_stages_nothing`
                // pins it.
                if let Some(clients) = fetch_clients() {
                    clients.close(&key).await;
                }
                crate::operator::handlers::completion::clear_claim_state(&key);
                return Ok(None);
            }
            // A transient identity failure leaves this callback's flag armed —
            // there is no status patch to publish yet — so the engine's retry
            // re-fires the cancel for the unchanged `spec.cancel` value.
            Err(error) => {
                // The oracle's TemporaryError propagates without a close; the
                // close is retained, pinned by
                // `on_cancel_transient_delete_failure_retries_with_the_flag_armed`.
                if let Some(clients) = fetch_clients() {
                    clients.close(&key).await;
                }
                crate::operator::handlers::completion::clear_claim_state(&key);
                return Err(error);
            }
        }
    }

    // Re-read after the delete: the CR may have been replaced while we worked.
    match identity::current_aiperfjob_resource_version(
        ctx,
        &namespace,
        &name,
        parent_uid.as_deref(),
    )
    .await
    {
        Ok(_) => {}
        Err(identity::IdentityError::Stale(reason)) => {
            tracing::info!(reason, "discarding stale cancel publication");
            ctx.cancellation().revoke(&key);
            // The stale re-read discard is one of the two
            // cancel paths that close the client.
            if let Some(clients) = fetch_clients() {
                clients.close(&key).await;
            }
            crate::operator::handlers::completion::clear_claim_state(&key);
            return Ok(None);
        }
        Err(identity::IdentityError::Retry(error)) => return Err(error),
    }

    // Persist intent when safe, but results-tree refusal or failure cannot
    // strand a CR whose workload has already been deleted. The UID-fenced
    // status patch below is independent of this best-effort disk write.
    match run_epoch_string(status.get("runEpoch"), &args.body) {
        Ok(epoch) => {
            if let Some(run_path) = run_path_for(ctx, &namespace, &name, &job_id, &epoch)
                && let Err(error) = fenced_run_io(
                    ctx,
                    &namespace,
                    &name,
                    &epoch,
                    &run_path,
                    "persist cancelled results at",
                    aiperf_results::results_layout::fenced_mark_ready_marker_cancelled,
                )
                .await
            {
                tracing::warn!(namespace, job_id, %error, "could not persist cancellation intent");
            }
        }
        Err(error) => tracing::warn!(namespace, job_id, %error, "cannot derive cancel run epoch"),
    }

    // The close follows the intent persistence and
    // precedes the Cancelled publication.
    if let Some(clients) = fetch_clients() {
        clients.close(&key).await;
    }
    crate::operator::handlers::completion::clear_claim_state(&key);

    let now = timestamp(ctx);
    let mut builder = StatusBuilder::new(args.body.get("status"));
    builder
        .set_phase(Phase::Cancelled)
        .set_completion_time(&now);
    if let Some(generation) = args
        .body
        .pointer("/metadata/generation")
        .and_then(Value::as_i64)
    {
        builder.set_observed_generation(generation);
    }
    // The engine retains this publication independently of the already-reaped
    // workload. UID tests reject replacements; RV conflicts rebuild the merge
    // from the next live body without rerunning this destructive handler.
    let overlay = builder.finalize(&now);
    stage(&args, overlay);
    if let Some(uid) = parent_uid.as_deref() {
        args.patch.borrow_mut().fence_on_uid(uid);
    }
    args.events.post(
        &args.body,
        EventType::Warning,
        "Cancelled",
        &format!("Benchmark {job_id} was cancelled"),
    );
    Ok(None)
}

/// Handle the controller's `benchmark-complete` annotation.
///
/// The controller patches the annotation after exporting results, which lets
/// completion fire immediately rather than waiting for a monitor tick.
pub async fn on_benchmark_complete(ctx: &HandlerContext, args: HandlerArgs) -> HandlerOutcome {
    let namespace = args.namespace().unwrap_or("").to_owned();
    let name = args.name().to_owned();
    let status = args.body.get("status").cloned().unwrap_or(Value::Null);
    let phase = status.get("phase").and_then(Value::as_str);
    if phase.is_some_and(is_terminal_phase) {
        return Ok(None);
    }
    // `if not jobset_name: return` — falsy, so an
    // empty string short-circuits too, before any claim or identity work.
    let Some(jobset_name) = non_empty(status.get("jobSetName")).map(str::to_owned) else {
        return Ok(None);
    };

    let parent_uid = args.uid().map(str::to_owned);
    match identity::current_aiperfjob_resource_version(
        ctx,
        &namespace,
        &name,
        parent_uid.as_deref(),
    )
    .await
    {
        Ok(_) => {}
        Err(identity::IdentityError::Stale(reason)) => {
            tracing::info!(reason, "skipping stale benchmark-complete callback");
            return Ok(None);
        }
        Err(identity::IdentityError::Retry(error)) => return Err(error),
    }

    let job_id = status
        .get("jobId")
        .and_then(Value::as_str)
        .unwrap_or(&name)
        .to_owned();
    let key = CancellationRegistry::job_key(&namespace, &job_id, parent_uid.as_deref());
    // Check cancellation BEFORE claiming. `try_claim_completion` stamps a
    // durable annotation; if the CR is deleted before the claim is consumed it
    // is GC'd through the finalizer and the claim is silently lost.
    if ctx.cancellation().is_requested(&key) {
        tracing::info!(
            namespace,
            name,
            "cancellation requested; skipping completion"
        );
        return Ok(None);
    }

    if !crate::operator::handlers::completion::try_claim_completion(
        ctx, &namespace, &name, &args.body,
    )
    .await?
    {
        return Ok(None);
    }

    tracing::info!(
        namespace,
        name,
        "benchmark completion signal; fetching results"
    );
    let mut builder = StatusBuilder::new(args.body.get("status"));
    crate::operator::handlers::completion::handle_completion(
        ctx,
        &args,
        &namespace,
        &jobset_name,
        &job_id,
        &mut builder,
        parent_uid.as_deref(),
    )
    .await?;

    // Success-path only: a phase of Failed or Cancelled, or no phase at all
    // because completion short-circuited on a mid-flight cancellation, must not
    // signal that the spec was accepted.
    if builder.phase() == Some(Phase::Completed.as_str())
        && let Some(generation) = args
            .body
            .pointer("/metadata/generation")
            .and_then(Value::as_i64)
    {
        builder.set_observed_generation(generation);
    }
    let now = timestamp(ctx);
    let overlay = builder.finalize(&now);
    stage(&args, overlay);
    shutdown_after_completion(
        ctx,
        &args,
        &namespace,
        &name,
        &jobset_name,
        &key,
        parent_uid.as_deref(),
    )
    .await?;
    Ok(None)
}

/// Shut down only the controller belonging to the completed CR identity.
///
/// Runs after the completion is staged: the shutdown is best-effort and its
/// failure is a `ShutdownSignalFailed` warning event, never a handler error
/// — results are already stored. The identity re-read's transient failure
/// still propagates as a bounded retry, as in Python.
async fn shutdown_after_completion(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    namespace: &str,
    name: &str,
    jobset_name: &str,
    key: &str,
    parent_uid: Option<&str>,
) -> HandlerOutcome {
    let Some(clients) = fetch_clients() else {
        // The surface is installed at operator startup; its absence is a
        // partially assembled process. Python has no such state (the cache is
        // a module global), and the completion has already landed, so this is
        // a loud skip rather than a failure.
        tracing::warn!(
            namespace,
            name,
            "no fetch client cache installed; skipping controller shutdown"
        );
        return Ok(None);
    };
    if ctx.cancellation().is_requested(key) {
        tracing::info!(
            namespace,
            name,
            "cancellation requested after completion; skipping controller shutdown"
        );
        clients.close(key).await;
        crate::operator::handlers::completion::clear_claim_state(key);
        return Ok(None);
    }
    match identity::current_aiperfjob_resource_version(ctx, namespace, name, parent_uid).await {
        Ok(_) => {}
        Err(identity::IdentityError::Stale(reason)) => {
            tracing::info!(reason, "skipping stale controller shutdown");
            clients.close(key).await;
            crate::operator::handlers::completion::clear_claim_state(key);
            return Ok(None);
        }
        Err(identity::IdentityError::Retry(error)) => return Err(error),
    }

    let host = controller_dns_name(jobset_name, namespace).map_err(HandlerError::unexpected)?;
    let client = clients.acquire(key).await;
    let result = client.send_shutdown(&host).await;
    clients.release(key).await;
    // Python catches every transport-class failure (TimeoutError,
    // aiohttp.ClientError, OSError, RuntimeError) and posts the warning; the
    // engine surface's `Ok(false)` is the non-timeout half of that set, whose
    // transport detail the client already logged. Nothing here re-raises:
    // the results are already stored.
    let failure = match result {
        Ok(true) => None,
        Ok(false) => Some("the shutdown request failed".to_owned()),
        Err(error) => Some(error.to_string()),
    };
    if let Some(error) = failure {
        tracing::warn!(host, %error, "failed to send shutdown to the controller");
        // The oracle calls the raw `kopf.event`, not `kopf.warn`:
        // the gate is `posting.enabled` only, never the posting level.
        args.events.event(
            &args.body,
            EventType::Warning,
            "ShutdownSignalFailed",
            &format!("Failed to send shutdown to controller at {host}: {error}"),
        );
    }
    clients.close(key).await;
    crate::operator::handlers::completion::clear_claim_state(key);
    Ok(None)
}

/// Mirror an AIPerfJob phase transition into the runs index.
///
/// Also repairs a `Completed`/`Failed` patch that lost a race with an accepted
/// cancellation back to `Cancelled`, but only while the live CR still carries
/// this callback's UID — the patch is name-addressed, so an old run's intent
/// must never cancel a same-name replacement.
pub async fn record_phase_transition(ctx: &HandlerContext, args: HandlerArgs) -> HandlerOutcome {
    let namespace = args.namespace().unwrap_or("").to_owned();
    let name = args.name().to_owned();
    let status = args.body.get("status").cloned().unwrap_or(Value::Null);
    // `if not phase: return` is a falsiness check: an
    // empty string returns too.
    let phase_value = status.get("phase").cloned().unwrap_or(Value::Null);
    if !value_is_truthy(&phase_value) {
        return Ok(None);
    }
    let Some(phase) = phase_value.as_str().map(str::to_owned) else {
        // A truthy non-string phase cannot come from the CRD-validated enum;
        // Python would index the raw value, which the typed index refuses.
        tracing::warn!(
            namespace,
            name,
            "status.phase is not a string; skipping the phase mirror"
        );
        return Ok(None);
    };
    let job_id = status
        .get("jobId")
        .and_then(Value::as_str)
        .unwrap_or(&name)
        .to_owned();
    // A phase callback is an observation, not authority to name another run.
    // Mirror only a current, nonempty epoch belonging to this CR incarnation.
    let Some(uid) = args.uid().filter(|uid| !uid.is_empty()) else {
        return Ok(None);
    };
    let run_epoch = status.get("runEpoch").filter(|value| !value.is_null());
    if run_epoch.is_none() && !phase_is(&phase, "Cancelled") {
        return Ok(None);
    }
    // Cancellation can precede creation's runEpoch publication. Its existing
    // epoch anchor is the CR birth timestamp, revalidated against the live CR.
    let epoch = match run_epoch_string(run_epoch, &args.body) {
        Ok(epoch) => epoch,
        Err(error) => {
            tracing::warn!(namespace, job_id, %error, "cannot derive run epoch");
            return Ok(None);
        }
    };
    if job_id != name
        || !aiperf_core::kubernetes_contracts::vocabulary::is_dns_label(&namespace)
        || !aiperf_core::kubernetes_contracts::vocabulary::is_dns_subdomain(&name)
        || !aiperf_results::results_layout::is_epoch_key(&epoch)
    {
        tracing::warn!(
            namespace,
            name,
            "skipping phase index write with invalid run identity"
        );
        return Ok(None);
    }
    let live = match identity::current_aiperfjob_body(ctx, &namespace, &name, Some(uid)).await {
        Ok(Some(live)) => live,
        Ok(None) | Err(identity::IdentityError::Stale(_)) => return Ok(None),
        Err(identity::IdentityError::Retry(error)) => return Err(error),
    };
    let live_status = live.get("status").unwrap_or(&Value::Null);
    let live_epoch = match live_status.get("runEpoch").filter(|value| !value.is_null()) {
        Some(epoch) => run_epoch_string(Some(epoch), &live).ok(),
        None if phase_is(&phase, "Cancelled") => run_epoch_string(None, &live).ok(),
        None => None,
    };
    let live_job = live_status
        .get("jobId")
        .and_then(Value::as_str)
        .unwrap_or(&name);
    if live.pointer("/metadata/name").and_then(Value::as_str) != Some(name.as_str())
        || live.pointer("/metadata/namespace").and_then(Value::as_str) != Some(namespace.as_str())
        || live_job != name
        || live_epoch.as_deref() != Some(epoch.as_str())
    {
        tracing::debug!(
            namespace,
            name,
            "skipping phase index write for a superseded run identity"
        );
        return Ok(None);
    }
    let run_path = run_path_for(ctx, &namespace, &name, &job_id, &epoch);

    if is_terminal_phase(&phase)
        && !phase_is(&phase, "Cancelled")
        && let Some(run_path) = &run_path
    {
        let cancel_accepted = fenced_run_io(
            ctx,
            &namespace,
            &name,
            &epoch,
            run_path,
            "read cancellation intent for",
            aiperf_results::results_layout::fenced_has_cancel_intent,
        )
        .await?;
        if cancel_accepted == Some(true) {
            match identity::current_aiperfjob_body(ctx, &namespace, &name, args.uid()).await {
                Ok(Some(live)) => {
                    // A precondition, not a value: the repair is only staged
                    // from an observation that carries a resourceVersion.
                    live.pointer("/metadata/resourceVersion")
                        .and_then(Value::as_str)
                        .filter(|version| !version.is_empty())
                        .ok_or_else(|| {
                            HandlerError::temporary(
                                "cancellation repair observation has no resourceVersion",
                                Duration::from_secs_f64(
                                    ctx.config().reconcile.state_retry_delay_seconds,
                                ),
                            )
                        })?;
                    tracing::info!(namespace, job_id, phase, "repairing phase to Cancelled");
                    let now = timestamp(ctx);
                    let mut builder = StatusBuilder::new(live.get("status"));
                    builder.set_phase(Phase::Cancelled).set_error(None);
                    let overlay = builder.finalize(&now);
                    let entries = overlay.as_object().cloned().unwrap_or_default();
                    let overlay = crate::operator::handlers::reconcile::status_merge::rebase_event_status_patch(
                        live.get("status").unwrap_or(&Value::Null), &entries, &live,
                    );
                    stage(&args, Value::Object(overlay));
                    if let Some(uid) = args.uid() {
                        args.patch.borrow_mut().fence_on_uid(uid);
                    }
                    // The engine adds the RV guard from the snapshot it actually
                    // publishes. Do not pin the retained logical overlay to an
                    // RV that may already have advanced before application.
                    return Ok(None);
                }
                Ok(None) => return Ok(None),
                Err(identity::IdentityError::Stale(reason)) => {
                    tracing::info!(reason, "skipping stale cancellation repair");
                    return Ok(None);
                }
                Err(identity::IdentityError::Retry(error)) => return Err(error),
            }
        }
    }

    // The index path must never break the handler.
    let index = ctx.index_handle();
    let (ns, job, epoch_for_index, phase_for_index) = (
        namespace.clone(),
        job_id.clone(),
        epoch.clone(),
        phase.clone(),
    );
    let result = tokio::task::spawn_blocking(move || {
        index.upsert_run_phase(&ns, &job, &epoch_for_index, &phase_for_index)
    })
    .await;
    match result {
        Ok(Ok(())) => {}
        Ok(Err(error)) => tracing::warn!(%error, "runs_index.upsert_run_phase failed"),
        Err(error) => tracing::warn!(%error, "runs_index.upsert_run_phase task failed"),
    }

    if phase_is(&phase, "Cancelled")
        && let Some(run_path) = &run_path
    {
        let _ = fenced_run_io(
            ctx,
            &namespace,
            &name,
            &epoch,
            run_path,
            "mark cancelled ready results at",
            aiperf_results::results_layout::fenced_mark_ready_marker_cancelled,
        )
        .await?;
    }
    Ok(None)
}

/// Rebuild a terminal job's cached row from its durable results on resume.
///
/// A resume has no phase edge to mirror. Do not replay completion (or synthesize
/// a phase-only row): the index's disk reader owns terminal evidence and child
/// lineage, including a cancelled marker that supersedes an older CR verdict.
/// Revalidate the incarnation and epoch before offloading any filesystem work.
pub async fn recover_terminal_results(ctx: &HandlerContext, args: HandlerArgs) -> HandlerOutcome {
    let namespace = args.namespace().unwrap_or("");
    let name = args.name();
    let status = args.body.get("status").unwrap_or(&Value::Null);
    if !status
        .get("phase")
        .and_then(Value::as_str)
        .is_some_and(is_terminal_phase)
        || args
            .body
            .pointer("/metadata/deletionTimestamp")
            .is_some_and(|value| !value.is_null())
        || status.get("jobId").and_then(Value::as_str).unwrap_or(name) != name
        || !aiperf_core::kubernetes_contracts::vocabulary::is_dns_label(namespace)
        || !aiperf_core::kubernetes_contracts::vocabulary::is_dns_subdomain(name)
    {
        return Ok(None);
    }
    let Some(uid) = args.uid().filter(|uid| !uid.is_empty()) else {
        return Ok(None);
    };
    let Some(epoch) = status.get("runEpoch").filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    let Ok(epoch) = run_epoch_string(Some(epoch), &args.body) else {
        return Ok(None);
    };
    if !aiperf_results::results_layout::is_epoch_key(&epoch) {
        return Ok(None);
    }
    let live = match identity::current_aiperfjob_body(ctx, namespace, name, Some(uid)).await {
        Ok(Some(live)) => live,
        Ok(None) | Err(identity::IdentityError::Stale(_)) => return Ok(None),
        Err(identity::IdentityError::Retry(error)) => return Err(error),
    };
    let live_status = live.get("status").unwrap_or(&Value::Null);
    if live.pointer("/metadata/name").and_then(Value::as_str) != Some(name)
        || live.pointer("/metadata/namespace").and_then(Value::as_str) != Some(namespace)
        || live
            .pointer("/metadata/deletionTimestamp")
            .is_some_and(|value| !value.is_null())
        || live_status
            .get("jobId")
            .and_then(Value::as_str)
            .unwrap_or(name)
            != name
        || !live_status
            .get("phase")
            .and_then(Value::as_str)
            .is_some_and(is_terminal_phase)
        || live_status
            .get("runEpoch")
            .filter(|value| !value.is_null())
            .and_then(|value| run_epoch_string(Some(value), &live).ok())
            .as_deref()
            != Some(epoch.as_str())
    {
        return Ok(None);
    }

    let index = ctx.index_handle();
    let base = ctx.results_dir().to_path_buf();
    let (namespace, name) = (namespace.to_owned(), name.to_owned());
    let result = tokio::task::spawn_blocking(move || {
        index.index_run_from_disk(&base, &namespace, &name, &epoch)
    })
    .await;
    match result {
        Ok(Ok(_)) => {}
        Ok(Err(error)) => {
            tracing::warn!(%error, "terminal job runs-index recovery failed; durable files remain authoritative")
        }
        Err(error) => {
            tracing::warn!(%error, "terminal job runs-index recovery task failed; durable files remain authoritative")
        }
    }
    Ok(None)
}

/// A non-empty string value, matching Python truthiness for a name field.
fn non_empty(value: Option<&Value>) -> Option<&str> {
    value
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
}

/// The run directory for this CR, with the pure half of the identity fence
/// applied.
///
/// `status.jobId` and `status.runEpoch` are cluster data, not proof of where
/// the operator's own files live: a `jobId` of `../other-ns/victim`, or an
/// absolute path, would otherwise direct the cancellation-intent and
/// ready-marker writes outside this CR's job scope — even outside the results
/// root — using the operator's authority. UID-fencing the CR does not validate
/// the disk target, so the target is validated here.
///
/// The job component must be the CR's own name. Python uses `status.jobId`
/// with a fallback to the name, and the two are equal on every path the
/// operator writes; a mismatch means the status was authored by something else,
/// which is exactly the case to refuse.
///
/// `None` means the caller must not touch the disk. The descriptor-relative
/// half of the fence lives in the marker layer behind [`fenced_run_io`],
/// because that traversal reads the filesystem and this function is called
/// from the engine's single thread.
fn run_path_for(
    ctx: &HandlerContext,
    namespace: &str,
    name: &str,
    job_id: &str,
    epoch: &str,
) -> Option<std::path::PathBuf> {
    if job_id != name {
        tracing::error!(
            namespace,
            name,
            job_id,
            "status.jobId does not match the CR name; refusing to touch the results tree"
        );
        return None;
    }
    if !aiperf_results::results_layout::is_epoch_key(epoch) {
        tracing::error!(namespace, name, epoch, "run epoch is not a valid key");
        return None;
    }
    Some(aiperf_results::results_layout::run_dir(
        ctx.results_dir(),
        namespace,
        name,
        epoch,
    ))
}

/// Run a run-directory marker operation behind the containment fence, on the
/// blocking pool.
///
/// The fence itself lives in the marker layer
/// (`fenced_has_cancel_intent` and
/// [`aiperf_results::results_layout::fenced_mark_ready_marker_cancelled`]): the
/// results root is pinned by one canonicalized no-follow open and every
/// component of `<base>/<namespace>/<name>/<epoch>` is opened relative to its
/// parent's descriptor with `O_NOFOLLOW`, so a namespace, job, or run
/// ancestor swapped for a symlink after the identity checks fails the walk
/// (`ELOOP`/`ENOTDIR`) instead of redirecting the marker I/O outside the
/// results root.
/// The path string is never re-walked, so there is no resolve-then-use window
/// left to close here. The filesystem walk shares the operation's blocking
/// task: a stalled results PVC must not block the engine's single LocalSet
/// thread, which unrelated handlers and the injected-clock timers share.
///
/// `Ok(None)` is the fence refusal (logged here). `what` is the operation's
/// share of the Python retry message, e.g. `persist cancelled results at`.
/// `run_path` is the diagnostic spelling for messages only.
async fn fenced_run_io<T>(
    ctx: &HandlerContext,
    namespace: &str,
    name: &str,
    epoch: &str,
    run_path: &std::path::Path,
    what: &'static str,
    operation: impl FnOnce(
        &std::path::Path,
        &str,
        &str,
        &str,
    ) -> Result<Option<T>, aiperf_results::results_layout::LayoutError>
    + Send
    + 'static,
) -> Result<Option<T>, HandlerError>
where
    T: Send + 'static,
{
    let base = ctx.results_dir().to_path_buf();
    let (ns, object, epoch) = (namespace.to_owned(), name.to_owned(), epoch.to_owned());
    let outcome = tokio::task::spawn_blocking(move || operation(&base, &ns, &object, &epoch)).await;
    match outcome {
        Ok(Ok(None)) => {
            tracing::error!(
                namespace,
                name,
                path = %run_path.display(),
                root = %ctx.results_dir().display(),
                "run path escapes the results root through a symlinked ancestor; refusing the marker operation"
            );
            Ok(None)
        }
        Ok(Ok(Some(value))) => Ok(Some(value)),
        Ok(Err(error)) => Err(HandlerError::temporary(
            format!("Could not {what} {}: {error}", run_path.display()),
            CANCEL_INTENT_RETRY_DELAY,
        )),
        Err(join) => Err(HandlerError::temporary(
            format!("Could not {what} {}: {join}", run_path.display()),
            CANCEL_INTENT_RETRY_DELAY,
        )),
    }
}

/// `str(run_epoch) if run_epoch is not None else epoch_key_from_body(body)`:
/// any present value stringifies — a string
/// epoch names its run directory verbatim — and a JSON `null` is Python's
/// `None`, which derives the key from the body's creation timestamp.
fn run_epoch_string(
    run_epoch: Option<&Value>,
    body: &Value,
) -> Result<String, aiperf_results::results_layout::LayoutError> {
    match run_epoch {
        None | Some(Value::Null) => aiperf_results::results_layout::epoch_key_from_body(body),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Number(number)) => Ok(number.to_string()),
        Some(Value::Bool(value)) => Ok(if *value { "True" } else { "False" }.to_owned()),
        // Python's str() of a compound value; the CRD schema makes the shape
        // unreachable, so the JSON rendering stands in for the repr.
        Some(other) => Ok(other.to_string()),
    }
}

/// `phase == Phase.X` with Python's `CaseInsensitiveStrEnum` equality
/// (case is normalized; no phase spelling carries a dash).
fn phase_is(phase: &str, canonical: &str) -> bool {
    phase.eq_ignore_ascii_case(canonical)
}

/// `phase in (Phase.COMPLETED, Phase.FAILED, Phase.CANCELLED)` — a
/// case-insensitive membership test in Python.
fn is_terminal_phase(phase: &str) -> bool {
    ["Completed", "Failed", "Cancelled"]
        .iter()
        .any(|terminal| phase_is(phase, terminal))
}

/// The cycle's timestamp, in the operator's RFC 3339 format.
///
/// `EngineClock` exposes the injected clock's UTC reading in nanoseconds; this
/// is the one place that turns it into the wire spelling, so every timestamp a
/// lifecycle handler writes comes from the same clock.
fn timestamp(ctx: &HandlerContext) -> String {
    let nanos = ctx.clock().now_utc_ns();
    let seconds = nanos.div_euclid(1_000_000_000);
    let subsec = nanos.rem_euclid(1_000_000_000);
    chrono::DateTime::from_timestamp(seconds, u32::try_from(subsec).unwrap_or(0))
        .map(format_timestamp)
        .unwrap_or_default()
}

/// Stamp `status.observedGeneration` from the callback's snapshot.
fn acknowledge_generation(args: &HandlerArgs) {
    let Some(generation) = args
        .body
        .pointer("/metadata/generation")
        .and_then(Value::as_i64)
    else {
        return;
    };
    let mut patch = args.patch.borrow_mut();
    patch.set_status("observedGeneration", json!(generation));
}

/// Merge a finalized status overlay into the cycle's staged patch.
///
/// The builder returns a merge overlay; a `null` in it deletes the key, which
/// is how a terminal phase clears `currentPhase` and `subPhase`.
fn stage(args: &HandlerArgs, overlay: Value) {
    let Value::Object(entries) = overlay else {
        return;
    };
    let mut patch = args.patch.borrow_mut();
    for (key, value) in entries {
        patch.set_status(&key, value);
    }
}
