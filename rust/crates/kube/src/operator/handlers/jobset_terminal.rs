// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Watch-driven JobSet terminal-condition handling.
//!
//! The port of the Python AIPerf operator's JobSet terminal handler. JobSet
//! terminal conditions cannot prove the controller has fully exported
//! artifacts, so AIPerfJob success remains controller-driven through its
//! durable results-ready handshake. A JobSet `Failed`-condition edge
//! (False/absent → True) dispatches to the AIPerfJob failure classifier or
//! terminalizes the owning AIPerfSweep.
//!
//! Wired from the JobSet `status.conditions` and `status.replicatedJobsStatus`
//! field watchers; the False→True edge is reconstructed
//! from [`HandlerArgs::old`]/[`HandlerArgs::new`], which the engine reduces to
//! the watched field's value.
//!
//! # The monitor seam
//!
//! The AIPerfJob half of both handlers calls the monitor's
//! `handle_jobset_failure_event` / `handle_jobset_progress_event` directly, and
//! `pod_restarts` calls `handle_pod_recovery_event`, exactly as
//! the Python `jobset_terminal` and `pod_restarts` handlers call `monitor.*`. The event sink
//! comes from the handler's own `args.events`, so the monitor posts under the
//! same cause the watch fired on.

use crate::operator::engine::{
    error::HandlerError,
    events::EventSink,
    handler::{HandlerArgs, HandlerOutcome},
};
use aiperf_core::cpython_compat::repr::{value_is_truthy, value_str};
use aiperf_core::kubernetes_contracts::vocabulary::{cr, labels};
use kube::{
    Api,
    api::{ApiResource, DynamicObject, Patch, PatchParams},
    core::GroupVersionKind,
};
use serde_json::{Value, json};

use crate::operator::handlers::context::HandlerContext;
use crate::operator::handlers::identity::api_exception_reason;

/// Parent terminal phases the sweep failure writer never overwrites.
/// Exact string membership, as in Python.
const PARENT_TERMINAL_PHASES: [&str; 4] = ["Succeeded", "PartiallyFailed", "Failed", "Cancelled"];

/// The field manager on the sweep terminal status patch.
pub const JOBSET_TERMINAL_FIELD_MANAGER: &str = "aiperf-operator-jobset-terminal";

/// The failure message truncation bound in chars.
const FAILURE_MESSAGE_MAX_CHARS: usize = 32768;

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

/// The event retry delay (`RECONCILE.EVENT_RETRY_DELAY_SECONDS`, default 5).
fn event_retry(ctx: &HandlerContext, message: String) -> HandlerError {
    HandlerError::temporary(
        message,
        std::time::Duration::from_secs_f64(ctx.config().reconcile.event_retry_delay_seconds),
    )
}

/// Render a kube failure the way the Python messages embed the exception.
fn api_detail(error: &kube::Error) -> String {
    match error {
        // The owner-lookup retry formats the ApiException as
        // `({status}: {reason})`. The sweep
        // read/terminalize retries instead embed the whole exception
        // (a multi-line `str(ApiException)`
        // carrying response headers and body the kube crate does not
        // expose); this bounded summary stands in for it there.
        kube::Error::Api(response) => format!(
            "({}: {})",
            response.code,
            api_exception_reason(response.code, &response.reason)
        ),
        other => aiperf_core::model::exchange::redact::redact_diagnostic(other.to_string()),
    }
}

/// Whether a well-formed condition of `condition_type` is currently true.
fn has_true_condition(conditions: Option<&[Value]>, condition_type: &str) -> bool {
    conditions.into_iter().flatten().any(|condition| {
        condition.is_object()
            && condition.get("type").and_then(Value::as_str) == Some(condition_type)
            && condition.get("status").and_then(Value::as_str) == Some("True")
    })
}

/// Whether any condition is `type=Failed status=True`.
fn has_failed_condition(conditions: Option<&[Value]>) -> bool {
    has_true_condition(conditions, "Failed")
}

/// The supported controller-owner kind declared by the event:
/// exactly one distinct kind among the controller
/// owner references in {AIPerfJob, AIPerfSweep}, else `None`.
fn declared_parent_kind(jobset_body: Option<&Value>) -> Option<&'static str> {
    let kinds: std::collections::HashSet<&'static str> = jobset_body
        .and_then(|body| body.pointer("/metadata/ownerReferences"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|reference| reference.get("controller") == Some(&Value::Bool(true)))
        .filter_map(|reference| reference.get("kind").and_then(Value::as_str))
        .filter_map(|kind| {
            if kind == cr::JOB_KIND {
                Some(cr::JOB_KIND)
            } else if kind == cr::SWEEP_KIND {
                Some(cr::SWEEP_KIND)
            } else {
                None
            }
        })
        .collect();
    if kinds.len() == 1 {
        kinds.into_iter().next()
    } else {
        None
    }
}

/// Fetch the parent AIPerfJob CR body.
///
/// The JobSet name pattern is `aiperf-<aiperfjob-name>`. Sweep-owned JobSets
/// resolve to a non-existent AIPerfJob CR and return `None`, as does a 404.
/// Every other failure is a bounded retry, never a silent drop.
async fn lookup_aiperfjob_body(
    ctx: &HandlerContext,
    namespace: &str,
    jobset_name: &str,
) -> Result<Option<Value>, HandlerError> {
    let Some(parent_name) = jobset_name.strip_prefix("aiperf-") else {
        return Ok(None);
    };
    let api = dynamic_api(
        ctx,
        namespace,
        cr::GROUP,
        cr::VERSION,
        cr::JOB_KIND,
        cr::JOB_PLURAL,
    );
    match api.get(parent_name).await {
        Ok(parent) => serde_json::to_value(parent)
            .map(Some)
            .map_err(HandlerError::unexpected),
        Err(kube::Error::Api(response)) if response.code == 404 => Ok(None),
        // The ApiException renders as
        // `failed ({status}: {reason})` — the colon inside the parenthesis.
        Err(error @ kube::Error::Api(_)) => Err(event_retry(
            ctx,
            format!(
                "AIPerfJob owner lookup for {namespace}/{jobset_name} failed {}; retrying",
                api_detail(&error)
            ),
        )),
        // The transport failure renders with a
        // bare colon — `failed: {exc}`.
        Err(error) => Err(event_retry(
            ctx,
            format!(
                "AIPerfJob owner lookup for {namespace}/{jobset_name} failed: {}; retrying",
                aiperf_core::model::exchange::redact::redact_diagnostic(error.to_string())
            ),
        )),
    }
}

/// Whether the JobSet body proves AIPerfJob ownership:
/// the trusted-ownership labels plus the exact
/// controller-owner tuple.
fn is_trusted_aiperf_jobset(
    jobset_body: Option<&Value>,
    parent_body: &Value,
    jobset_name: &str,
) -> bool {
    let metadata = jobset_body
        .and_then(|body| body.get("metadata"))
        .and_then(Value::as_object);
    let parent_metadata = parent_body.get("metadata").and_then(Value::as_object);
    let (Some(metadata), Some(parent_metadata)) = (metadata, parent_metadata) else {
        return false;
    };
    let (Some(parent_name), Some(parent_uid)) = (
        parent_metadata.get("name").and_then(Value::as_str),
        parent_metadata.get("uid").and_then(Value::as_str),
    ) else {
        return false;
    };
    let jobset_labels = metadata.get("labels").and_then(Value::as_object);
    if metadata.get("name").and_then(Value::as_str) != Some(jobset_name) {
        return false;
    }
    if jobset_labels
        .and_then(|l| l.get(labels::APP_KEY))
        .and_then(Value::as_str)
        != Some(labels::APP_VALUE)
    {
        return false;
    }
    if jobset_labels
        .and_then(|l| l.get(labels::JOB_ID))
        .and_then(Value::as_str)
        != Some(parent_name)
    {
        return false;
    }
    metadata
        .get("ownerReferences")
        .and_then(Value::as_array)
        .is_some_and(|refs| {
            refs.iter().any(|reference| {
                reference.get("apiVersion").and_then(Value::as_str)
                    == Some(aiperf_job_api_version().as_str())
                    && reference.get("kind").and_then(Value::as_str) == Some(cr::JOB_KIND)
                    && reference.get("name").and_then(Value::as_str) == Some(parent_name)
                    && reference.get("uid").and_then(Value::as_str) == Some(parent_uid)
                    && reference.get("controller") == Some(&Value::Bool(true))
            })
        })
}

/// `aiperf.nvidia.com/v1alpha1` — the AIPerf CR apiVersion string.
fn aiperf_job_api_version() -> String {
    format!("{}/{}", cr::GROUP, cr::VERSION)
}

/// The exact owning AIPerfSweep name and UID for a trusted JobSet.
fn trusted_sweep_owner(jobset_body: Option<&Value>, jobset_name: &str) -> Option<(String, String)> {
    let metadata = jobset_body
        .and_then(|body| body.get("metadata"))
        .and_then(Value::as_object)?;
    if metadata.get("name").and_then(Value::as_str) != Some(jobset_name) {
        return None;
    }
    for reference in metadata
        .get("ownerReferences")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        if !reference.is_object() {
            continue;
        }
        let (Some(name), Some(uid)) = (
            reference.get("name").and_then(Value::as_str),
            reference.get("uid").and_then(Value::as_str),
        ) else {
            continue;
        };
        let api_version = aiperf_job_api_version();
        if reference.get("apiVersion").and_then(Value::as_str) == Some(api_version.as_str())
            && reference.get("kind").and_then(Value::as_str) == Some(cr::SWEEP_KIND)
            && reference.get("controller") == Some(&Value::Bool(true))
            && jobset_name == format!("aiperf-{name}")
        {
            return Some((name.to_owned(), uid.to_owned()));
        }
    }
    None
}

/// Fetch the exact parent sweep, returning `None` only when it is gone.
async fn lookup_aiperfsweep_body(
    ctx: &HandlerContext,
    namespace: &str,
    sweep_name: &str,
) -> Result<Option<Value>, HandlerError> {
    let api = dynamic_api(
        ctx,
        namespace,
        cr::GROUP,
        cr::VERSION,
        cr::SWEEP_KIND,
        cr::SWEEP_PLURAL,
    );
    match api.get(sweep_name).await {
        Ok(sweep) => serde_json::to_value(sweep)
            .map(Some)
            .map_err(HandlerError::unexpected),
        Err(kube::Error::Api(response)) if response.code == 404 => Ok(None),
        Err(error) => Err(event_retry(
            ctx,
            format!(
                "Failed to read AIPerfSweep {namespace}/{sweep_name}: {}",
                api_detail(&error)
            ),
        )),
    }
}

/// A bounded, redacted failure message from the JobSet condition.
fn jobset_failure_message(jobset_name: &str, conditions: Option<&[Value]>) -> String {
    let failed = conditions.into_iter().flatten().find(|condition| {
        condition.is_object()
            && condition.get("type").and_then(Value::as_str) == Some("Failed")
            && condition.get("status").and_then(Value::as_str) == Some("True")
    });
    let detail = failed
        .map(|condition| {
            [condition.get("reason"), condition.get("message")]
                .into_iter()
                .flatten()
                .filter(|value| value_is_truthy(value))
                .map(value_str)
                .collect::<Vec<_>>()
                .join(": ")
        })
        .unwrap_or_default();
    let mut message = format!("Sweep controller JobSet {jobset_name} failed");
    if !detail.is_empty() {
        message = format!("{message}: {detail}");
    }
    // `redact_sweep_public_data` on a flat string is `redact_url` over
    // `redact_string` — NOT the
    // `redact_diagnostic` span union: the two disagree on exactly the
    // credential shapes a JobSet condition message can carry (under
    // `redact_diagnostic`, `secret=abc,def` keeps `,def` past the marker;
    // the oracle's `redact_string` consumes the whole comma value).
    let redacted = aiperf_core::model::exchange::redact::redact_url(
        &aiperf_core::model::exchange::redact::redact_string(&message),
    );
    // Python `str(...)[:32768]`: a codepoint bound, not a byte bound.
    redacted.chars().take(FAILURE_MESSAGE_MAX_CHARS).collect()
}

/// The terminal status shape owned by `aggregation_failed`.
/// Key order is the wire contract.
fn sweep_failure_status(error: &str, completed_at: &str) -> Value {
    json!({
        "aggregation": {
            "phase": "Failed",
            "error": error,
            "completedAt": completed_at,
        },
        "phase": "Failed",
        "completionTime": completed_at,
        "completedAt": completed_at,
        "resultsAvailable": false,
    })
}

/// The current UTC instant in the operator's timestamp format, from the
/// injected clock.
fn now_timestamp(ctx: &HandlerContext) -> String {
    crate::operator::handlers::reconcile::timestamp::format_timestamp(
        chrono::DateTime::from_timestamp_nanos(ctx.clock().now_utc_ns()),
    )
}

/// UID/resourceVersion-fenced terminal failure patch for one parent sweep.
///
/// Public because the Python suite tests this exact unit (the golden op list,
/// the terminal-phase and UID fences, the missing-resourceVersion retry), and
/// the missing-resourceVersion branch is unreachable through a real apiserver,
/// which always assigns one.
pub async fn patch_sweep_controller_failure(
    ctx: &HandlerContext,
    namespace: &str,
    sweep_name: &str,
    sweep_uid: &str,
    parent_body: &Value,
    error: &str,
) -> Result<(), HandlerError> {
    let metadata = parent_body.get("metadata").and_then(Value::as_object);
    let matches = metadata.is_some_and(|metadata| {
        metadata.get("name").and_then(Value::as_str) == Some(sweep_name)
            && metadata.get("uid").and_then(Value::as_str) == Some(sweep_uid)
    });
    if !matches {
        return Ok(());
    }
    let Some(resource_version) = metadata
        .and_then(|metadata| metadata.get("resourceVersion"))
        .and_then(Value::as_str)
    else {
        return Err(event_retry(
            ctx,
            format!("AIPerfSweep {namespace}/{sweep_name} has no resourceVersion"),
        ));
    };
    let status = parent_body.get("status");
    let current_phase = status
        .filter(|status| status.is_object())
        .and_then(|status| status.get("phase"));
    if current_phase
        .and_then(Value::as_str)
        .is_some_and(|phase| PARENT_TERMINAL_PHASES.contains(&phase))
    {
        return Ok(());
    }

    let terminal_status = sweep_failure_status(error, &now_timestamp(ctx));
    let mut ops = vec![
        json!({"op": "test", "path": "/metadata/uid", "value": sweep_uid}),
        json!({"op": "test", "path": "/metadata/resourceVersion", "value": resource_version}),
    ];
    if let Some(status) = status.filter(|status| status.is_object()) {
        if let Some(current_phase) = status.get("phase").filter(|phase| !phase.is_null()) {
            ops.push(json!({"op": "test", "path": "/status/phase", "value": current_phase}));
        }
        if let Value::Object(terminal) = &terminal_status {
            for (key, value) in terminal {
                ops.push(json!({"op": "add", "path": format!("/status/{key}"), "value": value}));
            }
        }
    } else {
        ops.push(json!({"op": "add", "path": "/status", "value": terminal_status}));
    }

    let api = dynamic_api(
        ctx,
        namespace,
        cr::GROUP,
        cr::VERSION,
        cr::SWEEP_KIND,
        cr::SWEEP_PLURAL,
    );
    let params = PatchParams {
        field_manager: Some(JOBSET_TERMINAL_FIELD_MANAGER.to_owned()),
        ..PatchParams::default()
    };
    let patch = serde_json::from_value::<json_patch::Patch>(Value::Array(ops))
        .map_err(HandlerError::unexpected)?;
    match api
        .patch_status(sweep_name, &params, &Patch::Json::<()>(patch))
        .await
    {
        Ok(_) => Ok(()),
        Err(kube::Error::Api(response)) if response.code == 404 => Ok(()),
        Err(error) => Err(event_retry(
            ctx,
            format!(
                "Failed to terminalize AIPerfSweep {namespace}/{sweep_name}: {}",
                api_detail(&error)
            ),
        )),
    }
}

/// Terminalize the exact owning sweep after its controller JobSet fails.
async fn handle_sweep_controller_failure(
    ctx: &HandlerContext,
    namespace: &str,
    jobset_name: &str,
    jobset_body: Option<&Value>,
    conditions: Option<&[Value]>,
) -> Result<(), HandlerError> {
    let Some((sweep_name, sweep_uid)) = trusted_sweep_owner(jobset_body, jobset_name) else {
        return Ok(());
    };
    let Some(parent_body) = lookup_aiperfsweep_body(ctx, namespace, &sweep_name).await? else {
        return Ok(());
    };
    patch_sweep_controller_failure(
        ctx,
        namespace,
        &sweep_name,
        &sweep_uid,
        &parent_body,
        &jobset_failure_message(jobset_name, conditions),
    )
    .await
}

/// Dispatch an exact AIPerfJob-owned JobSet failure to monitor recovery.
/// Returns whether the dispatch happened.
async fn handle_aiperfjob_failure(
    ctx: &HandlerContext,
    events: &EventSink,
    namespace: &str,
    jobset_name: &str,
    jobset_body: Option<&Value>,
    conditions: Option<&[Value]>,
) -> Result<bool, HandlerError> {
    let Some(parent) = lookup_aiperfjob_body(ctx, namespace, jobset_name).await? else {
        return Ok(false);
    };
    if !is_trusted_aiperf_jobset(jobset_body, &parent, jobset_name) {
        return Ok(false);
    }
    let metadata = parent.get("metadata").and_then(Value::as_object);
    let parent_name = metadata.and_then(|metadata| metadata.get("name"));
    let namespace_matches = metadata
        .and_then(|metadata| metadata.get("namespace"))
        .and_then(Value::as_str)
        == Some(namespace);
    let Some(parent_name) = parent_name.and_then(Value::as_str) else {
        return Ok(false);
    };
    if !namespace_matches {
        return Ok(false);
    }

    // The dispatch payload is the event's JobSet body, with the watch's `new`
    // conditions injected when the body snapshot predates them.
    let mut event_body = jobset_body
        .cloned()
        .unwrap_or(Value::Object(serde_json::Map::new()));
    let body_has_failed = has_failed_condition(
        event_body
            .get("status")
            .and_then(|status| status.get("conditions"))
            .and_then(Value::as_array)
            .map(Vec::as_slice),
    );
    if !body_has_failed {
        // Python is `dict(event_body.get("status") or {})`: a falsy status —
        // `null` most importantly — becomes an empty object. `or_insert_with`
        // alone would keep an explicit `null`, `as_object_mut` would then fail,
        // and the Failed conditions would never be injected, so the dispatch
        // would consume the only failed edge without classifying it.
        let status = event_body.as_object_mut().map(|body| {
            let entry = body
                .entry("status".to_owned())
                .or_insert_with(|| Value::Object(serde_json::Map::new()));
            if !entry.is_object() {
                *entry = Value::Object(serde_json::Map::new());
            }
            entry
        });
        let status = status.and_then(Value::as_object_mut);
        if let Some(status) = status {
            status.insert(
                "conditions".to_owned(),
                Value::Array(conditions.unwrap_or(&[]).to_vec()),
            );
        }
    }

    crate::operator::handlers::monitor::handle_jobset_failure_event(
        ctx,
        events,
        &parent,
        &event_body,
        namespace,
        parent_name,
    )
    .await?;
    Ok(true)
}

/// The JobSet `status.conditions` field watcher.
///
/// Fires only on the False→True transition of a `type=Failed` condition,
/// reconstructed from the field-reduced `old`/`new` essences. A JobSet
/// `Completed` condition proves its Jobs exited, not that the controller
/// finished writing result artifacts, so completion stays controller-driven.
pub async fn handle_jobset_conditions(ctx: &HandlerContext, args: HandlerArgs) -> HandlerOutcome {
    let old = (*args.old)
        .as_ref()
        .and_then(Value::as_array)
        .map(Vec::as_slice);
    let new = (*args.new)
        .as_ref()
        .and_then(Value::as_array)
        .map(Vec::as_slice);
    if has_failed_condition(old) || !has_failed_condition(new) {
        return Ok(None);
    }
    let namespace = args.namespace().unwrap_or_default().to_owned();
    let jobset_name = args.name().to_owned();
    match declared_parent_kind(Some(&args.body)) {
        Some(cr::SWEEP_KIND) => {
            handle_sweep_controller_failure(ctx, &namespace, &jobset_name, Some(&args.body), new)
                .await?;
        }
        Some(cr::JOB_KIND) => {
            handle_aiperfjob_failure(
                ctx,
                &args.events,
                &namespace,
                &jobset_name,
                Some(&args.body),
                new,
            )
            .await?;
        }
        _ => {}
    }
    Ok(None)
}

/// The JobSet `status.replicatedJobsStatus` field watcher: dispatch
/// readiness from an exact AIPerfJob-owned JobSet.
pub async fn handle_jobset_progress(ctx: &HandlerContext, args: HandlerArgs) -> HandlerOutcome {
    if declared_parent_kind(Some(&args.body)) != Some(cr::JOB_KIND) {
        return Ok(None);
    }
    let namespace = args.namespace().unwrap_or_default().to_owned();
    let jobset_name = args.name().to_owned();
    let Some(parent) = lookup_aiperfjob_body(ctx, &namespace, &jobset_name).await? else {
        return Ok(None);
    };
    if !is_trusted_aiperf_jobset(Some(&args.body), &parent, &jobset_name) {
        return Ok(None);
    }
    let metadata = parent.get("metadata").and_then(Value::as_object);
    let parent_name = metadata.and_then(|metadata| metadata.get("name"));
    let namespace_matches = metadata
        .and_then(|metadata| metadata.get("namespace"))
        .and_then(Value::as_str)
        == Some(namespace.as_str());
    let Some(parent_name) = parent_name.and_then(Value::as_str) else {
        return Ok(None);
    };
    if !namespace_matches {
        return Ok(None);
    }
    crate::operator::handlers::monitor::handle_jobset_progress_event(
        ctx,
        &args.events,
        &parent,
        &args.body,
        &namespace,
        parent_name,
    )
    .await?;
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn failed_condition() -> Value {
        json!({"type": "Failed", "status": "True", "reason": "ReplicatedJobFailed",
               "message": "controller exited before artifacts were harvested"})
    }

    #[test]
    fn the_failed_edge_is_false_to_true_only() {
        let failed = vec![failed_condition()];
        let completed = vec![json!({"type": "Completed", "status": "True"})];
        assert!(has_failed_condition(Some(&failed)));
        assert!(!has_failed_condition(Some(&completed)));
        assert!(!has_failed_condition(None));
        assert!(!has_failed_condition(Some(&[])));
        // Malformed entries never count (`test_only_non_dict_entries...`).
        let junk = vec![Value::Null, json!("junk"), json!(7)];
        assert!(!has_failed_condition(Some(&junk)));
        // Lowercase status is not True.
        let lower = vec![json!({"type": "Failed", "status": "true"})];
        assert!(!has_failed_condition(Some(&lower)));
    }

    #[test]
    fn declared_parent_kind_requires_exactly_one_supported_controller_kind() {
        let jobset = |owners: Value| json!({"metadata": {"ownerReferences": owners}});
        let job_owner = json!([{"apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
                                "name": "j", "uid": "u", "controller": true}]);
        assert_eq!(
            declared_parent_kind(Some(&jobset(job_owner))),
            Some("AIPerfJob")
        );
        let sweep_owner = json!([{"apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfSweep",
                                  "name": "s", "uid": "u", "controller": true}]);
        assert_eq!(
            declared_parent_kind(Some(&jobset(sweep_owner))),
            Some("AIPerfSweep")
        );
        // Both kinds controlling at once is ambiguous: no dispatch.
        let both = json!([
            {"apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob", "name": "j", "uid": "u", "controller": true},
            {"apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfSweep", "name": "s", "uid": "u2", "controller": true},
        ]);
        assert_eq!(declared_parent_kind(Some(&jobset(both))), None);
        // A non-controller reference declares nothing.
        let not_controller = json!([{"apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
                                     "name": "j", "uid": "u", "controller": false}]);
        assert_eq!(declared_parent_kind(Some(&jobset(not_controller))), None);
        assert_eq!(declared_parent_kind(None), None);
        assert_eq!(declared_parent_kind(Some(&json!({}))), None);
    }

    #[test]
    fn trusted_sweep_owner_requires_the_exact_tuple_and_name_pattern() {
        let owner = |overrides: Vec<(&str, Value)>| {
            let mut reference = json!({
                "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfSweep",
                "name": "sweep", "uid": "uid-sweep", "controller": true,
            });
            for (key, value) in overrides {
                reference[key] = value;
            }
            json!({"metadata": {"name": "aiperf-sweep", "ownerReferences": [reference]}})
        };
        assert_eq!(
            trusted_sweep_owner(Some(&owner(vec![])), "aiperf-sweep"),
            Some(("sweep".to_owned(), "uid-sweep".to_owned()))
        );
        for (key, value) in [
            ("uid", Value::Null),
            ("name", json!("other-sweep")),
            ("controller", json!(false)),
            ("apiVersion", json!("example.com/v1")),
        ] {
            assert_eq!(
                trusted_sweep_owner(Some(&owner(vec![(key, value)])), "aiperf-sweep"),
                None,
                "forged {key} must not reach the parent lookup"
            );
        }
        // A JobSet whose name does not match the claimed owner is refused.
        let body = owner(vec![]);
        assert_eq!(trusted_sweep_owner(Some(&body), "aiperf-other"), None);
        // A missing-uid reference (not just null) is refused.
        let missing_uid = json!({"metadata": {"name": "aiperf-sweep", "ownerReferences": [
            {"apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfSweep",
             "name": "sweep", "controller": true}
        ]}});
        assert_eq!(
            trusted_sweep_owner(Some(&missing_uid), "aiperf-sweep"),
            None
        );
    }

    #[test]
    fn the_failure_message_is_bounded_redacted_and_sweep_shaped() {
        let conditions = vec![json!({
            "type": "Failed", "status": "True", "reason": "ReplicatedJobFailed",
            "message": "controller exceeded its backoff limit; api_key=planted-secret",
        })];
        let message = jobset_failure_message("aiperf-sweep", Some(&conditions));
        assert!(message.starts_with("Sweep controller JobSet aiperf-sweep failed: ReplicatedJobFailed: controller exceeded its backoff limit"));
        assert!(
            !message.contains("planted-secret"),
            "the secret is redacted: {message}"
        );
        assert!(
            message.contains("<redacted>"),
            "the redaction marker: {message}"
        );

        // No reason/message: the bare prefix, no trailing colon.
        let bare = jobset_failure_message(
            "aiperf-sweep",
            Some(&[json!({"type": "Failed", "status": "True"})]),
        );
        assert_eq!(bare, "Sweep controller JobSet aiperf-sweep failed");

        // Reason only: no dangling separator.
        let reason_only = jobset_failure_message(
            "aiperf-sweep",
            Some(&[json!({"type": "Failed", "status": "True", "reason": "Deadline"})]),
        );
        assert_eq!(
            reason_only,
            "Sweep controller JobSet aiperf-sweep failed: Deadline"
        );

        // The 32768-char bound is a codepoint bound.
        let long = "x".repeat(40_000);
        let conditions = vec![json!({"type": "Failed", "status": "True", "message": long})];
        let message = jobset_failure_message("aiperf-sweep", Some(&conditions));
        assert_eq!(message.chars().count(), FAILURE_MESSAGE_MAX_CHARS);
    }

    /// `redact_sweep_public_data` on a flat string composes `redact_url` over
    /// `redact_string` — not the
    /// `redact_diagnostic` span union. Each pinned row is one the two
    /// redactors resolve differently (verified against the oracle); the
    /// `api_key=...` row in the test above is handled identically by both,
    /// which is why it cannot catch a wrong-redactor regression.
    #[test]
    fn the_failure_message_uses_the_sweep_string_redactor() {
        let message = |detail: &str| {
            jobset_failure_message(
                "aiperf-sweep",
                Some(&[json!({"type": "Failed", "status": "True",
                              "reason": "ReplicatedJobFailed", "message": detail})]),
            )
        };
        // `redact_diagnostic` stops at the comma and leaks `,def` into
        // `status.aggregation.error`; the oracle consumes the whole comma
        // value as one credential.
        assert_eq!(
            message("secret=abc,def"),
            "Sweep controller JobSet aiperf-sweep failed: ReplicatedJobFailed: secret=<redacted>"
        );
        // The scheme survives an Authorization header (the span union
        // consumes it fail-closed).
        assert_eq!(
            message("Authorization: Bearer abc123"),
            "Sweep controller JobSet aiperf-sweep failed: ReplicatedJobFailed: Authorization: Bearer <redacted>"
        );
        // A benign `; Path=/` cookie suffix survives (the span union
        // consumes it too).
        assert_eq!(
            message("Set-Cookie: sid=abc; Path=/"),
            "Sweep controller JobSet aiperf-sweep failed: ReplicatedJobFailed: Set-Cookie: <redacted>; Path=/"
        );
    }

    #[test]
    fn sweep_failure_status_has_the_contract_shape_and_key_order() {
        let status = sweep_failure_status("boom", "2026-10-26T00:00:00Z");
        let keys: Vec<&str> = status
            .as_object()
            .expect("object")
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            keys,
            [
                "aggregation",
                "phase",
                "completionTime",
                "completedAt",
                "resultsAvailable"
            ]
        );
        assert_eq!(status["phase"], json!("Failed"));
        assert_eq!(status["completionTime"], json!("2026-10-26T00:00:00Z"));
        assert_eq!(status["completedAt"], json!("2026-10-26T00:00:00Z"));
        assert_eq!(status["resultsAvailable"], json!(false));
        assert_eq!(
            status["aggregation"],
            json!({"phase": "Failed", "error": "boom", "completedAt": "2026-10-26T00:00:00Z"})
        );
    }

    #[test]
    fn trusted_aiperf_jobset_requires_labels_and_the_exact_owner_tuple() {
        let parent = json!({"metadata": {"name": "ajob", "uid": "uid-ajob"}});
        let jobset = json!({
            "metadata": {
                "name": "aiperf-ajob",
                "labels": {"app": "aiperf", "aiperf.nvidia.com/job-id": "ajob"},
                "ownerReferences": [{
                    "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
                    "name": "ajob", "uid": "uid-ajob", "controller": true,
                }],
            }
        });
        assert!(is_trusted_aiperf_jobset(
            Some(&jobset),
            &parent,
            "aiperf-ajob"
        ));
        // Label spoof without the owner tuple.
        let mut spoofed = jobset.clone();
        spoofed["metadata"]["ownerReferences"] = json!([]);
        assert!(!is_trusted_aiperf_jobset(
            Some(&spoofed),
            &parent,
            "aiperf-ajob"
        ));
        // Owner uid of a replaced parent.
        let mut replaced = parent.clone();
        replaced["metadata"]["uid"] = json!("uid-replacement");
        assert!(!is_trusted_aiperf_jobset(
            Some(&jobset),
            &replaced,
            "aiperf-ajob"
        ));
        // The JobSet name must be the watched one.
        assert!(!is_trusted_aiperf_jobset(
            Some(&jobset),
            &parent,
            "aiperf-other"
        ));
        // Untrusted without the app label.
        let mut unlabeled = jobset.clone();
        unlabeled["metadata"]["labels"] = json!({"aiperf.nvidia.com/job-id": "ajob"});
        assert!(!is_trusted_aiperf_jobset(
            Some(&unlabeled),
            &parent,
            "aiperf-ajob"
        ));
        assert!(!is_trusted_aiperf_jobset(None, &parent, "aiperf-ajob"));
    }
}
