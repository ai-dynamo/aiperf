// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Watch-driven pod-restart event emitter.
//!
//! The port of the Python AIPerf operator's pod-restart handler plus its kopf
//! wrapper. One Pod watch event feeds two concerns,
//! behind the single [`handle_pod_event`] entry point: the deduped restart
//! warning first, then the monitor lane's recovery path. The DELETED-event
//! skip lives here too — the Python wrapper returns before either half.
//!
//! An event (not field) watch is deliberate: the operator has no
//! `pods: patch` RBAC, so kopf could not write a per-Pod diff-base; the
//! dedup state below is what keeps a noisy watch from repeating warnings.
//!
//! # Dedup state
//!
//! `_warned_pod_restarts` is module-global in Python; here it is a
//! thread-local, which is the same thing on the engine's single-threaded
//! `LocalSet`. Lookup-first ordering resolves the
//! parent AIPerfJob BEFORE pre-claiming dedup state, so a sweep-owned or
//! deleted parent leaks nothing; the claim itself is one synchronous
//! check-and-insert, atomic on the engine's single thread exactly as under
//! asyncio. Both caps are preserved: a per-job set is cleared past 5000
//! entries, and the outer map is trimmed oldest-first past 2000 jobs.

use std::{cell::RefCell, collections::HashSet};

use crate::operator::engine::{
    error::HandlerError,
    events::EventType,
    handler::{HandlerArgs, HandlerOutcome},
};
use aiperf_core::cpython_compat::repr::value_is_truthy;
use aiperf_core::kubernetes_contracts::vocabulary::{cr, jobset, jobset_labels};
use indexmap::IndexMap;
use kube::{
    Api,
    api::{ApiResource, DynamicObject},
    core::GroupVersionKind,
};
use serde_json::Value;
use tracing::debug;

use crate::operator::handlers::context::HandlerContext;
use crate::operator::handlers::identity::api_exception_reason;

/// The per-job dedup-set cap. Past it the set is
/// cleared — at worst a one-time duplicate warning per (pod, count) pair.
const MAX_WARNED_PER_JOB: usize = 5000;

/// The outer-map cap: stale job keys are evicted
/// oldest-first back down to the cap, bounding the map when per-job cleanup
/// was skipped (sweep-owned JobSets, operator restarts mid-run).
const MAX_WARNED_JOBS: usize = 2000;

thread_local! {
    /// The `(pod_name, restart_count)` pairs already warned, keyed by the
    /// parent job's cancellation key (`ns/job-id@uid`).
    static WARNED_RESTARTS: RefCell<IndexMap<String, HashSet<(String, i64)>>> =
        RefCell::new(IndexMap::new());
}

/// Clear every dedup entry. Test support: Python's suites reset the module
/// global in a fixture between cases; integration tests on a shared thread
/// need the same reset point.
pub fn clear_pod_restart_warnings() {
    WARNED_RESTARTS.with(|warned| warned.borrow_mut().clear());
}

/// Run `f` against this thread's dedup map. Test support for the cap tests:
/// the Python suites seed `_warned_pod_restarts` directly, and the map is
/// thread-local here, so seeding needs a hook on the test's own thread.
#[doc(hidden)]
pub fn with_warned_restarts<T>(
    f: impl FnOnce(&mut IndexMap<String, HashSet<(String, i64)>>) -> T,
) -> T {
    WARNED_RESTARTS.with(|warned| f(&mut warned.borrow_mut()))
}

/// Forget one job's restart warnings.
///
/// The port of the Python AIPerf operator's client-cache eviction: it pops
/// only that job's entry when its progress client is closed or evicted.
/// Clearing the whole map instead would drop every other job's dedup state, so
/// a still-running job would re-warn on
/// a restart count it had already reported — and the entry is keyed by
/// `job_key`, so a same-name replacement CR does not inherit the old job's
/// warnings either.
///
/// Call this wherever the progress client for `key` is closed.
pub fn clear_pod_restart_warnings_for(key: &str) {
    WARNED_RESTARTS.with(|warned| {
        warned.borrow_mut().shift_remove(key);
    });
}

/// An `Api<DynamicObject>` over one group/version/kind in one namespace.
fn dynamic_api(
    ctx: &HandlerContext,
    namespace: &str,
    group: &str,
    version: &str,
    kind: &str,
    plural: &str,
) -> Api<DynamicObject> {
    let resource =
        ApiResource::from_gvk_with_plural(&GroupVersionKind::gvk(group, version, kind), plural);
    Api::namespaced_with(ctx.client().clone(), namespace, &resource)
}

/// Absence is `None`; every other lookup failure is a bounded retry. A
/// one-shot watch event must not be dropped on a transient owner read.
fn owner_lookup_failure(
    ctx: &HandlerContext,
    error: &kube::Error,
    namespace: &str,
    jobset_name: &str,
) -> Result<Option<Value>, HandlerError> {
    if let kube::Error::Api(response) = error
        && response.code == 404
    {
        return Ok(None);
    }
    let detail = match error {
        kube::Error::Api(response) => format!(
            "({}): {}",
            response.code,
            api_exception_reason(response.code, &response.reason)
        ),
        other => aiperf_core::model::exchange::redact::redact_diagnostic(other.to_string()),
    };
    Err(HandlerError::temporary(
        format!("Pod owner lookup for {namespace}/{jobset_name} failed: {detail}; retrying"),
        std::time::Duration::from_secs_f64(ctx.config().reconcile.event_retry_delay_seconds),
    ))
}

/// The exact controller-owner name and UID of `resource` for one
/// apiVersion/kind.
fn controller_owner(resource: &Value, api_version: &str, kind: &str) -> Option<(String, String)> {
    let refs = resource
        .get("metadata")
        .and_then(|metadata| metadata.get("ownerReferences"))
        .and_then(Value::as_array)?;
    for reference in refs {
        let Some(reference) = reference.as_object() else {
            continue;
        };
        if reference.get("apiVersion").and_then(Value::as_str) != Some(api_version)
            || reference.get("kind").and_then(Value::as_str) != Some(kind)
            || reference.get("controller") != Some(&Value::Bool(true))
        {
            continue;
        }
        let (Some(name), Some(uid)) = (
            reference.get("name").and_then(Value::as_str),
            reference.get("uid").and_then(Value::as_str),
        ) else {
            continue;
        };
        return Some((name.to_owned(), uid.to_owned()));
    }
    None
}

/// Whether a live object has the expected immutable identity.
fn has_resource_identity(resource: &Value, name: &str, uid: &str) -> bool {
    let metadata = resource.get("metadata");
    metadata.and_then(|m| m.get("name")).and_then(Value::as_str) == Some(name)
        && metadata.and_then(|m| m.get("uid")).and_then(Value::as_str) == Some(uid)
}

/// Resolve Pod → Job(batch/v1) → JobSet → exact AIPerfJob ownership.
///
/// Labels only select a candidate JobSet. Immutable controller-owner UIDs
/// prove every hop, so a delayed Pod event cannot target a same-named
/// replacement. `pub(crate)`: the monitor's pod-recovery entry point resolves
/// the parent through the same chain.
pub(crate) async fn lookup_aiperfjob_body(
    ctx: &HandlerContext,
    namespace: &str,
    jobset_name: &str,
    pod_body: &Value,
) -> Result<Option<Value>, HandlerError> {
    if !jobset_name.starts_with("aiperf-") {
        return Ok(None);
    }
    let Some((job_name, job_uid)) = controller_owner(pod_body, "batch/v1", "Job") else {
        return Ok(None);
    };
    let job_api = dynamic_api(ctx, namespace, "batch", "v1", "Job", "jobs");
    let job = match job_api.get(&job_name).await {
        Ok(job) => serde_json::to_value(job).map_err(HandlerError::unexpected)?,
        Err(error) => return owner_lookup_failure(ctx, &error, namespace, jobset_name),
    };
    if !has_resource_identity(&job, &job_name, &job_uid) {
        return Ok(None);
    }
    let Some((owner_name, jobset_uid)) = controller_owner(
        &job,
        &format!("{}/{}", jobset::GROUP, jobset::VERSION),
        "JobSet",
    ) else {
        return Ok(None);
    };
    if owner_name != jobset_name {
        return Ok(None);
    }
    let jobset_api = dynamic_api(
        ctx,
        namespace,
        jobset::GROUP,
        jobset::VERSION,
        "JobSet",
        jobset::PLURAL,
    );
    let jobset = match jobset_api.get(jobset_name).await {
        Ok(jobset) => serde_json::to_value(jobset).map_err(HandlerError::unexpected)?,
        Err(error) => return owner_lookup_failure(ctx, &error, namespace, jobset_name),
    };
    if !has_resource_identity(&jobset, jobset_name, &jobset_uid) {
        return Ok(None);
    }
    let Some((parent_name, parent_uid)) = controller_owner(
        &jobset,
        &format!("{}/{}", cr::GROUP, cr::VERSION),
        cr::JOB_KIND,
    ) else {
        return Ok(None);
    };
    let parent_api = dynamic_api(
        ctx,
        namespace,
        cr::GROUP,
        cr::VERSION,
        cr::JOB_KIND,
        cr::JOB_PLURAL,
    );
    let parent = match parent_api.get(&parent_name).await {
        Ok(parent) => serde_json::to_value(parent).map_err(HandlerError::unexpected)?,
        Err(error) => return owner_lookup_failure(ctx, &error, namespace, jobset_name),
    };
    if !has_resource_identity(&parent, &parent_name, &parent_uid) {
        return Ok(None);
    }
    Ok(Some(parent))
}

/// The human-readable restart reason from a containerStatus:
/// `state.waiting.reason` (current state) preferred
/// over `lastState.terminated.reason` (previous cycle); empty or absent
/// reasons keep the prior value, which starts at `"Unknown"`.
fn extract_reason(container_status: &Value) -> String {
    let mut reason = "Unknown".to_owned();
    let mut overlay = |state: Option<&Value>| {
        // `if last_state.get("terminated"):` — a present-but-empty object is
        // falsy in Python and skips the overlay.
        let Some(state) = state.filter(|state| value_is_truthy(state)) else {
            return;
        };
        if let Some(candidate) = state
            .get("reason")
            .and_then(Value::as_str)
            .filter(|candidate| !candidate.is_empty())
        {
            reason = candidate.to_owned();
        }
    };
    overlay(
        container_status
            .get("lastState")
            .filter(|state| !state.is_null())
            .and_then(|state| state.get("terminated")),
    );
    overlay(
        container_status
            .get("state")
            .filter(|state| !state.is_null())
            .and_then(|state| state.get("waiting")),
    );
    reason
}

/// Python's `int(cs.get("restartCount") or 0)`: a missing/falsy value is 0,
/// numbers truncate, strings parse. The field is an apiserver int32; a
/// non-numeric string cannot arrive, and reads as 0 rather than crashing the
/// event handler the way Python's `int()` would.
fn restart_count(container_status: &Value) -> i64 {
    match container_status.get("restartCount") {
        Some(value) if value_is_truthy(value) => match value {
            Value::Number(number) => number.as_i64().unwrap_or_else(|| {
                number
                    .as_f64()
                    .unwrap_or_default()
                    .trunc()
                    .to_string()
                    .parse()
                    .unwrap_or(0)
            }),
            Value::String(text) => text.parse().unwrap_or(0),
            Value::Bool(flag) => i64::from(*flag),
            _ => 0,
        },
        _ => 0,
    }
}

/// Whether any containerStatus restartCount is at-or-above `threshold`.
fn has_above_threshold(statuses: Option<&[Value]>, threshold: i64) -> bool {
    statuses
        .into_iter()
        .flatten()
        .any(|cs| restart_count(cs) >= threshold)
}

/// The Pod event handler: the deduped restart warning first,
/// then the monitor's recovery path. DELETED events skip both halves.
pub async fn handle_pod_event(ctx: &HandlerContext, args: HandlerArgs) -> HandlerOutcome {
    if args.event_type.as_deref() == Some("DELETED") {
        return Ok(None);
    }
    handle_pod_restart(ctx, &args).await?;
    crate::operator::handlers::monitor::handle_pod_recovery_event(ctx, args).await?;
    Ok(None)
}

/// Inspect a Pod containerStatuses transition and emit a single event per
/// (pod, restart-count) pair.
///
/// Lookup-first ordering: the parent AIPerfJob resolves BEFORE the dedup
/// state is pre-claimed, so sweep-owned JobSets (no AIPerfJob) and deleted
/// parents leave no dedup entry behind. The claim itself is a single
/// synchronous check-and-insert, atomic on the engine's thread.
pub async fn handle_pod_restart(ctx: &HandlerContext, args: &HandlerArgs) -> HandlerOutcome {
    let namespace = args.namespace().unwrap_or_default().to_owned();
    let name = args.name().to_owned();
    let jobset_name = args
        .labels()
        .and_then(|labels| labels.get(jobset_labels::JOBSET_NAME))
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty());
    let Some(jobset_name) = jobset_name else {
        return Ok(None);
    };

    let statuses = args
        .body
        .pointer("/status/containerStatuses")
        .and_then(Value::as_array);
    // Quick early-out: nothing at-or-above threshold, so don't pay the
    // apiserver round-trip for the AIPerfJob lookup.
    if !has_above_threshold(
        statuses.map(Vec::as_slice),
        ctx.config().pod_restart_threshold,
    ) {
        return Ok(None);
    }

    let Some(aiperfjob_body) =
        lookup_aiperfjob_body(ctx, &namespace, jobset_name, &args.body).await?
    else {
        // Sweep-owned or already deleted; no pre-claim leaked.
        return Ok(None);
    };

    let job_id = aiperfjob_body
        .pointer("/status/jobId")
        .and_then(Value::as_str)
        .filter(|job_id| !job_id.is_empty())
        .unwrap_or(jobset_name)
        .to_owned();
    let parent_uid = aiperfjob_body
        .pointer("/metadata/uid")
        .and_then(Value::as_str)
        .filter(|uid| !uid.is_empty());
    let real_key = crate::operator::engine::cancellation::CancellationRegistry::job_key(
        &namespace, &job_id, parent_uid,
    );

    // Pre-claim the not-yet-warned (pod, count) pairs at-or-above threshold.
    // One synchronous block: no await between the membership check and the
    // insert, which is what makes the round-1 dedup race impossible.
    let candidates: Vec<(Value, i64)> = WARNED_RESTARTS.with(|warned| {
        let mut warned = warned.borrow_mut();
        // `setdefault` first, as in Python; then the per-job cap; then the
        // outer cap. Each is a separate borrow because the trims need the
        // whole map — no await can interleave inside this synchronous block.
        warned.entry(real_key.clone()).or_default();
        // Cap the per-job set; clearing resets dedup state for very old
        // entries, at worst causing a one-time duplicate warning per pair.
        if warned
            .get(&real_key)
            .is_some_and(|set| set.len() > MAX_WARNED_PER_JOB)
            && let Some(set) = warned.get_mut(&real_key)
        {
            set.clear();
        }
        // Cap the outer map oldest-first in case per-job cleanup was skipped.
        // Python holds the per-job set by reference across this trim, so a
        // trim that evicts the live key itself would strand that event's
        // claims in a detached set; re-entering recreates the entry instead,
        // which only differs in that pathological corner and keeps the dedup.
        if warned.len() > MAX_WARNED_JOBS {
            let excess = warned.len() - MAX_WARNED_JOBS;
            for _ in 0..excess {
                warned.shift_remove_index(0);
            }
        }
        let pre_warned = warned.entry(real_key).or_default();
        let mut candidates = Vec::new();
        for cs in statuses.into_iter().flatten() {
            let count = restart_count(cs);
            if count < ctx.config().pod_restart_threshold {
                continue;
            }
            let dedup_key = (name.clone(), count);
            if pre_warned.contains(&dedup_key) {
                continue;
            }
            pre_warned.insert(dedup_key);
            candidates.push((cs.clone(), count));
        }
        candidates
    });

    for (cs, count) in candidates {
        let reason = extract_reason(&cs);
        debug!(
            namespace,
            pod = name.as_str(),
            count,
            "pod restart threshold crossed"
        );
        args.events.post(
            &aiperfjob_body,
            EventType::Warning,
            "PodRestarts",
            &format!("Pod {name} has restarted {count} times: {reason}"),
        );
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clearing_one_job_leaves_every_other_jobs_warnings_alone() {
        // Closing one job's client pops only that job's entry. Clearing the
        // whole map would make every other running job re-warn on a restart
        // count it had already reported.
        clear_pod_restart_warnings();
        WARNED_RESTARTS.with(|warned| {
            let mut warned = warned.borrow_mut();
            warned.insert("ns/a".to_owned(), HashSet::from([("pod-1".to_owned(), 3)]));
            warned.insert("ns/b".to_owned(), HashSet::from([("pod-2".to_owned(), 3)]));
        });

        clear_pod_restart_warnings_for("ns/a");

        WARNED_RESTARTS.with(|warned| {
            let warned = warned.borrow();
            assert!(
                !warned.contains_key("ns/a"),
                "the closed job's entry is gone"
            );
            assert!(
                warned.contains_key("ns/b"),
                "another job's dedup state must survive"
            );
        });
        clear_pod_restart_warnings();
    }

    #[test]
    fn clearing_an_unknown_job_is_a_no_op() {
        clear_pod_restart_warnings();
        clear_pod_restart_warnings_for("ns/never-seen");
        WARNED_RESTARTS.with(|warned| assert!(warned.borrow().is_empty()));
    }
    use serde_json::json;

    #[test]
    fn the_reason_prefers_waiting_over_terminated_and_falls_back_to_unknown() {
        // Waiting wins over terminated (`test_handle_pod_restart_event_targets...`).
        let cs = json!({"state": {"waiting": {"reason": "CrashLoopBackOff"}},
                        "lastState": {"terminated": {"reason": "OOMKilled"}}});
        assert_eq!(extract_reason(&cs), "CrashLoopBackOff");
        // Terminated is the fallback when waiting is absent.
        let cs = json!({"lastState": {"terminated": {"reason": "OOMKilled"}}});
        assert_eq!(extract_reason(&cs), "OOMKilled");
        // An empty terminated reason keeps the fallback
        // (`test_terminated_reason_empty_string_falls_back_to_unknown`).
        let cs = json!({"lastState": {"terminated": {"reason": ""}}});
        assert_eq!(extract_reason(&cs), "Unknown");
        // A null waiting reason keeps the prior value
        // (`test_state_waiting_reason_none_falls_back_to_unknown`).
        let cs = json!({"state": {"waiting": {"reason": null}},
                        "lastState": {"terminated": {"reason": "OOMKilled"}}});
        assert_eq!(extract_reason(&cs), "OOMKilled");
        // Neither set: Unknown.
        assert_eq!(extract_reason(&json!({})), "Unknown");
        // A present-but-empty state object is falsy in Python and skips.
        let cs = json!({"state": {"waiting": {}}});
        assert_eq!(extract_reason(&cs), "Unknown");
    }

    #[test]
    fn restart_count_coerces_like_python_int_or_zero() {
        assert_eq!(restart_count(&json!({"restartCount": 5})), 5);
        assert_eq!(restart_count(&json!({"restartCount": 100_000})), 100_000);
        assert_eq!(restart_count(&json!({"restartCount": 0})), 0);
        assert_eq!(restart_count(&json!({})), 0);
        assert_eq!(restart_count(&json!({"restartCount": null})), 0);
        assert_eq!(restart_count(&json!({"restartCount": 5.9})), 5);
        assert_eq!(restart_count(&json!({"restartCount": "7"})), 7);
    }

    #[test]
    fn controller_owner_requires_the_exact_tuple() {
        let pod = json!({"metadata": {"ownerReferences": [{
            "apiVersion": "batch/v1", "kind": "Job", "name": "j", "uid": "u",
            "controller": true,
        }]}});
        assert_eq!(
            controller_owner(&pod, "batch/v1", "Job"),
            Some(("j".to_owned(), "u".to_owned()))
        );
        // Wrong apiVersion, wrong kind, or not the controller: no owner.
        assert_eq!(controller_owner(&pod, "apps/v1", "Job"), None);
        assert_eq!(controller_owner(&pod, "batch/v1", "JobSet"), None);
        let not_controller = json!({"metadata": {"ownerReferences": [{
            "apiVersion": "batch/v1", "kind": "Job", "name": "j", "uid": "u",
            "controller": false,
        }]}});
        assert_eq!(controller_owner(&not_controller, "batch/v1", "Job"), None);
        // A missing uid refuses (never guess from a name).
        let no_uid = json!({"metadata": {"ownerReferences": [{
            "apiVersion": "batch/v1", "kind": "Job", "name": "j",
            "controller": true,
        }]}});
        assert_eq!(controller_owner(&no_uid, "batch/v1", "Job"), None);
        assert_eq!(controller_owner(&json!({}), "batch/v1", "Job"), None);
    }

    #[test]
    fn identity_requires_both_name_and_uid() {
        let resource = json!({"metadata": {"name": "j", "uid": "u"}});
        assert!(has_resource_identity(&resource, "j", "u"));
        assert!(!has_resource_identity(&resource, "j", "other"));
        assert!(!has_resource_identity(&resource, "other", "u"));
        assert!(!has_resource_identity(&json!({"metadata": {}}), "j", "u"));
    }

    #[test]
    fn threshold_comparison_is_at_or_above() {
        let statuses = vec![json!({"restartCount": 2}), json!({"restartCount": 3})];
        assert!(has_above_threshold(Some(&statuses), 3));
        assert!(!has_above_threshold(Some(&statuses), 4));
        assert!(!has_above_threshold(Some(&[]), 3));
        assert!(!has_above_threshold(None, 3));
        // A zero threshold matches even a zero restart count, as in Python.
        assert!(has_above_threshold(Some(&[json!({"restartCount": 0})]), 0));
    }
}
