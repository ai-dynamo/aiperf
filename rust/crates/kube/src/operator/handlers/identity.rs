// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Immutable UID and resource-version fences for delayed AIPerfJob callbacks.

use std::time::Duration;

use crate::operator::engine::{error::HandlerError, patch::Patch};
use aiperf_core::cpython_compat::repr::value_is_truthy;
use kube::{
    Api,
    api::{ApiResource, DeleteParams, DynamicObject, Preconditions},
    core::GroupVersionKind,
};
use serde_json::{Value, json};

use crate::operator::handlers::context::HandlerContext;

/// A stale callback is abandoned silently; a transient failure is retried.
#[derive(Debug, thiserror::Error)]
pub enum IdentityError {
    /// The name now belongs to another immutable identity, or no longer exists.
    #[error("{0}")]
    Stale(String),
    /// Identity could not be established; never guess from a resource name.
    #[error(transparent)]
    Retry(#[from] HandlerError),
}

/// Return the immutable UID carried by a callback snapshot.
#[must_use]
pub fn body_uid(body: &Value) -> Option<String> {
    body.pointer("/metadata/uid")
        .filter(|v| !v.is_null())
        .map(string_value)
}

/// Return the snapshot's name, or the caller's fallback for an absent name.
#[must_use]
pub fn body_name(body: &Value, fallback: &str) -> String {
    body.pointer("/metadata/name")
        .filter(|v| value_is_truthy(v))
        .map_or_else(|| fallback.to_owned(), string_value)
}

/// Python `str()` of the JSON value (the oracle's `str(uid)` and f-string
/// interpolations): a string renders itself; anything else renders CPython's
/// spelling (`False`, `None`, `{'a': 1}`), not serde_json's (`false`,
/// `null`).
fn string_value(value: &Value) -> String {
    aiperf_core::cpython_compat::repr::value_str(value)
}

fn dynamic_api(ctx: &HandlerContext, namespace: &str, is_jobset: bool) -> Api<DynamicObject> {
    let (group, version, kind, plural) = if is_jobset {
        ("jobset.x-k8s.io", "v1alpha2", "JobSet", "jobsets")
    } else {
        ("aiperf.nvidia.com", "v1alpha1", "AIPerfJob", "aiperfjobs")
    };
    let resource =
        ApiResource::from_gvk_with_plural(&GroupVersionKind::gvk(group, version, kind), plural);
    Api::namespaced_with(ctx.client().clone(), namespace, &resource)
}

/// A retryable handler failure carrying the configured state-retry delay.
fn retry_handler(ctx: &HandlerContext, message: String) -> HandlerError {
    HandlerError::temporary(
        message,
        Duration::from_secs_f64(ctx.config().reconcile.state_retry_delay_seconds),
    )
}

fn retry(ctx: &HandlerContext, message: String) -> IdentityError {
    retry_handler(ctx, message).into()
}

/// The HTTP reason phrase an aiohttp `ClientResponse` reports for `code`.
///
/// `kubernetes_asyncio` builds `ApiException.reason` from the aiohttp
/// response's status line (`self.reason = http_resp.reason`), so every
/// Python diagnostic that interpolates
/// `exc.reason` embeds the HTTP reason phrase — `Internal Server Error`, not
/// the Kubernetes `Status.reason` (`InternalError`) the kube crate retains.
/// The apiserver is Go, whose `http.StatusText` supplies the canonical phrases
/// below. A code outside the table yields `None` so the caller keeps the
/// `Status.reason` it already holds rather than inventing a phrase.
#[must_use]
pub(crate) fn http_reason_phrase(code: u16) -> Option<&'static str> {
    Some(match code {
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        406 => "Not Acceptable",
        409 => "Conflict",
        410 => "Gone",
        412 => "Precondition Failed",
        415 => "Unsupported Media Type",
        422 => "Unprocessable Entity",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        _ => return None,
    })
}

/// The reason text the oracle embeds for an apiserver rejection: the HTTP
/// reason phrase for `code`, or the Kubernetes `Status.reason` when the code
/// is outside [`http_reason_phrase`]'s table.
///
/// Shared by every handler diagnostic that renders an `ApiException.reason`,
/// so the oracle's HTTP-phrase spelling cannot drift per copy.
#[must_use]
pub(crate) fn api_exception_reason(code: u16, status_reason: &str) -> &str {
    http_reason_phrase(code).unwrap_or(status_reason)
}

/// Python's two error spellings: the
/// bounded Kubernetes status code/reason in parentheses for an ApiException
/// (its arbitrary message may carry tenant-authored content), the redacted
/// exception with a bare colon for a transport failure.
fn failure_detail(error: &kube::Error) -> String {
    match error {
        kube::Error::Api(response) => format!(
            " ({}): {}",
            response.code,
            api_exception_reason(response.code, &response.reason)
        ),
        _ => format!(
            ": {}",
            aiperf_core::model::exchange::redact::redact_diagnostic(error.to_string())
        ),
    }
}

fn read_error(ctx: &HandlerContext, resource: &str, error: &kube::Error) -> IdentityError {
    // `identity read failed (code): reason` for an ApiException,
    // `identity read failed: <exc>` for a transport error.
    retry(
        ctx,
        format!(
            "{resource}: identity read failed{}; retrying",
            failure_detail(error)
        ),
    )
}

/// The retryable handler failure a JobSet delete surfaces.
///
/// A delete failure is always transient, so this returns the bare
/// [`HandlerError`] rather than an [`IdentityError`]: the caller of
/// [`delete_owned_aiperfjob_jobset`] has no stale case to handle.
fn delete_error(
    ctx: &HandlerContext,
    namespace: &str,
    jobset_name: &str,
    context: &str,
    error: &kube::Error,
) -> HandlerError {
    // `delete failed after {context} ({status}): {reason}` for an
    // ApiException, `delete failed after {context}: {exc}` for a transport
    // error.
    retry_handler(
        ctx,
        format!(
            "JobSet {namespace}/{jobset_name}: delete failed after {context}{}; retrying",
            failure_detail(error)
        ),
    )
}

/// Re-read the live parent and reject a replacement or deletion.
///
/// `None` preserves the Python helper's unfenced direct-call behavior. Actual
/// callbacks must pass their immutable UID.
pub async fn current_aiperfjob_body(
    ctx: &HandlerContext,
    namespace: &str,
    name: &str,
    expected_uid: Option<&str>,
) -> Result<Option<Value>, IdentityError> {
    let Some(uid) = expected_uid else {
        return Ok(None);
    };
    let parent = match dynamic_api(ctx, namespace, false).get(name).await {
        Ok(parent) => parent,
        Err(kube::Error::Api(response)) if response.code == 404 => {
            return Err(IdentityError::Stale(format!(
                "AIPerfJob {namespace}/{name} uid={uid} no longer exists"
            )));
        }
        Err(error) => {
            return Err(read_error(
                ctx,
                &format!("AIPerfJob {namespace}/{name}"),
                &error,
            ));
        }
    };
    if parent.metadata.uid.as_deref() != Some(uid) {
        return Err(IdentityError::Stale(format!(
            "AIPerfJob {namespace}/{name} uid={uid} was replaced by uid={}",
            parent.metadata.uid.as_deref().unwrap_or("None")
        )));
    }
    serde_json::to_value(parent).map(Some).map_err(|_| {
        retry(
            ctx,
            format!(
                "AIPerfJob {namespace}/{name}: identity response could not be decoded; retrying"
            ),
        )
    })
}

/// Return the resourceVersion only after the live parent's UID matches.
pub async fn current_aiperfjob_resource_version(
    ctx: &HandlerContext,
    namespace: &str,
    name: &str,
    expected_uid: Option<&str>,
) -> Result<Option<String>, IdentityError> {
    let Some(parent) = current_aiperfjob_body(ctx, namespace, name, expected_uid).await? else {
        return Ok(None);
    };
    parent.pointer("/metadata/resourceVersion").filter(|v| !v.is_null())
        .map(string_value).map(Some).ok_or_else(|| retry(ctx, format!(
            "AIPerfJob {namespace}/{name}: identity read returned no metadata.resourceVersion; retrying"
        )))
}

/// Validate an already-read JobSet's name and exact controller-owner tuple.
///
/// A missing UID is transient, never proof that the object is safe to delete;
/// the retry delay is the configured
/// `AIPERF_OPERATOR_RECONCILE_STATE_RETRY_DELAY_SECONDS`, as in the Python
/// oracle's direct callers.
pub fn aiperfjob_jobset_uid(
    ctx: &HandlerContext,
    jobset: &Value,
    jobset_name: &str,
    parent_name: &str,
    parent_uid: &str,
) -> Result<String, IdentityError> {
    if jobset.pointer("/metadata/name").and_then(Value::as_str) != Some(jobset_name) {
        return Err(IdentityError::Stale(format!(
            "JobSet snapshot name={} does not match {jobset_name}",
            jobset
                .pointer("/metadata/name")
                .map_or_else(|| "None".to_owned(), string_value)
        )));
    }
    let is_owned = jobset
        .pointer("/metadata/ownerReferences")
        .and_then(Value::as_array)
        .is_some_and(|owners| {
            owners.iter().any(|owner| {
                owner["apiVersion"] == "aiperf.nvidia.com/v1alpha1"
                    && owner["kind"] == "AIPerfJob"
                    && owner["name"] == parent_name
                    && owner["uid"] == parent_uid
                    && owner["controller"] == true
            })
        });
    if !is_owned {
        return Err(IdentityError::Stale(format!(
            "JobSet {jobset_name} is not controlled by AIPerfJob {parent_name} uid={parent_uid}"
        )));
    }
    jobset
        .pointer("/metadata/uid")
        .filter(|v| !v.is_null())
        .map(string_value)
        .ok_or_else(|| {
            retry(
                ctx,
                format!("JobSet {jobset_name}: identity read returned no metadata.uid; retrying"),
            )
        })
}

/// Read the exact owned JobSet UID; an absent JobSet returns `None`.
pub async fn owned_aiperfjob_jobset_uid(
    ctx: &HandlerContext,
    namespace: &str,
    jobset_name: &str,
    parent_name: &str,
    parent_uid: Option<&str>,
) -> Result<Option<String>, IdentityError> {
    let Some(parent_uid) = parent_uid else {
        return Ok(None);
    };
    let jobset = match dynamic_api(ctx, namespace, true).get(jobset_name).await {
        Ok(jobset) => jobset,
        Err(kube::Error::Api(response)) if response.code == 404 => return Ok(None),
        Err(error) => {
            return Err(read_error(
                ctx,
                &format!("JobSet {namespace}/{jobset_name}"),
                &error,
            ));
        }
    };
    let value = serde_json::to_value(jobset).map_err(|_| {
        retry(
            ctx,
            format!(
                "JobSet {namespace}/{jobset_name}: identity response could not be decoded; retrying"
            ),
        )
    })?;
    aiperfjob_jobset_uid(ctx, &value, jobset_name, parent_name, parent_uid).map(Some)
}

/// Delete only the JobSet controlled by this exact parent incarnation.
///
/// `false` means foreign/replaced/unfenced: callers must abandon status side
/// effects, not retry the replacement. A 404 means successful absence.
///
/// The error type is the bare [`HandlerError`]: a stale/fenced identity is
/// reported as `Ok(false)` (the internal catch below), so the only failure a
/// caller can see is a transient delete error to retry.
pub async fn delete_owned_aiperfjob_jobset(
    ctx: &HandlerContext,
    namespace: &str,
    jobset_name: &str,
    parent_name: &str,
    parent_uid: Option<&str>,
    context: &str,
) -> Result<bool, HandlerError> {
    if parent_uid.is_none() {
        tracing::warn!(
            namespace,
            parent_name,
            context,
            "Skipping unfenced JobSet delete"
        );
        return Ok(false);
    }
    let uid = match owned_aiperfjob_jobset_uid(ctx, namespace, jobset_name, parent_name, parent_uid)
        .await
    {
        Ok(Some(uid)) => uid,
        Ok(None) => return Ok(true),
        Err(IdentityError::Stale(message)) => {
            tracing::debug!(context, message, "Skipping stale JobSet delete");
            return Ok(false);
        }
        Err(IdentityError::Retry(error)) => return Err(error),
    };
    let params = DeleteParams {
        preconditions: Some(Preconditions {
            uid: Some(uid),
            resource_version: None,
        }),
        ..DeleteParams::default()
    };
    match dynamic_api(ctx, namespace, true)
        .delete(jobset_name, &params)
        .await
    {
        Ok(_) => Ok(true),
        Err(kube::Error::Api(response)) if response.code == 404 => Ok(true),
        Err(kube::Error::Api(response)) if response.code == 409 => Ok(false),
        Err(error) => Err(delete_error(ctx, namespace, jobset_name, context, &error)),
    }
}

/// Add the live resourceVersion precondition to the eventual merge patch.
pub fn fence_status_patch(patch: &mut Patch, resource_version: Option<&str>) {
    if let Some(version) = resource_version {
        patch.set(
            &vec!["metadata".to_owned(), "resourceVersion".to_owned()],
            json!(version),
        );
    }
}

/// Remove the fence after a completion claim has already advanced the version.
///
/// The UID fence and durable claim protect terminal publication; retaining the
/// old version would instead lose that publication to a guaranteed conflict.
pub fn clear_patch_fence(patch: &mut Patch) {
    if let Some(metadata) = patch
        .overlay
        .get_mut("metadata")
        .and_then(Value::as_object_mut)
    {
        metadata.remove("resourceVersion");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::operator::config::OperatorConfig;
    use crate::operator::engine::clock::EngineClock;
    use crate::operator::objects::environment::ManifestEnvironment;
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::rc::Rc;
    use std::sync::Arc;

    fn jobset() -> Value {
        json!({"metadata": {"name": "aiperf-bench", "uid": "js-uid", "ownerReferences": [{
            "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
            "name": "bench", "uid": "parent-uid", "controller": true
        }]}})
    }

    /// A context over a tempdir results root, a real runs index, and an inert
    /// client (no apiserver calls — these tests never reach the transport),
    /// with the given environment overrides.
    fn test_ctx(env: &BTreeMap<String, String>) -> (HandlerContext, tempfile::TempDir) {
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
                Arc::new(OperatorConfig::from_map(env).unwrap()),
                Arc::new(ManifestEnvironment::default()),
                root.path().to_owned(),
                Arc::new(index),
                Rc::new(crate::operator::engine::cancellation::CancellationRegistry::new(200)),
                Some(PathBuf::from("/unused/native-aiperf")),
            ),
            root,
        )
    }

    #[tokio::test(flavor = "current_thread")]
    async fn exact_owner_tuple_is_required() {
        let (ctx, _root) = test_ctx(&BTreeMap::new());
        let original = jobset();
        assert_eq!(
            aiperfjob_jobset_uid(&ctx, &original, "aiperf-bench", "bench", "parent-uid").unwrap(),
            "js-uid"
        );
        for (key, value) in [
            ("apiVersion", json!("foreign/v1")),
            ("kind", json!("AIPerfSweep")),
            ("name", json!("other")),
            ("uid", json!("replacement")),
            ("controller", json!(false)),
            ("controller", json!("true")),
        ] {
            let mut foreign = original.clone();
            foreign["metadata"]["ownerReferences"][0][key] = value;
            assert!(matches!(
                aiperfjob_jobset_uid(&ctx, &foreign, "aiperf-bench", "bench", "parent-uid"),
                Err(IdentityError::Stale(_))
            ));
        }
        assert!(matches!(
            aiperfjob_jobset_uid(&ctx, &original, "different", "bench", "parent-uid"),
            Err(IdentityError::Stale(_))
        ));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn missing_jobset_uid_retries_with_the_configured_delay() {
        // The Python oracle raises with
        // `delay=OperatorEnvironment.RECONCILE.STATE_RETRY_DELAY_SECONDS`; a
        // hardcoded delay would ignore the configured value, so this test
        // overrides it.
        let env = BTreeMap::from([(
            "AIPERF_OPERATOR_RECONCILE_STATE_RETRY_DELAY_SECONDS".to_owned(),
            "42.5".to_owned(),
        )]);
        let (ctx, _root) = test_ctx(&env);
        let mut body = jobset();
        body["metadata"].as_object_mut().unwrap().remove("uid");
        assert!(
            matches!(aiperfjob_jobset_uid(&ctx, &body, "aiperf-bench", "bench", "parent-uid"),
            Err(IdentityError::Retry(HandlerError::Temporary { delay: Some(delay), .. })) if delay == Duration::from_secs_f64(42.5))
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn identity_read_failure_message_matches_the_python_separators() {
        // Python: `identity read failed: {exc}` for a transport error, but
        // `identity read failed ({status}): {reason}` for an ApiException
        // — only the transport branch carries the colon.
        let (ctx, _root) = test_ctx(&BTreeMap::new());
        let transport = read_error(
            &ctx,
            "AIPerfJob ns/bench",
            &kube::Error::LinesCodecMaxLineLengthExceeded,
        );
        let message = match transport {
            IdentityError::Retry(error) => error.to_string(),
            other => panic!("a transport failure retries, got {other:?}"),
        };
        assert!(
            message.contains("AIPerfJob ns/bench: identity read failed: "),
            "the transport branch keeps Python's colon separator: {message}"
        );

        let api = kube::Error::Api(kube::core::ErrorResponse {
            status: "Failure".to_owned(),
            message: "the object has been modified".to_owned(),
            reason: "Conflict".to_owned(),
            code: 409,
        });
        let api = read_error(&ctx, "AIPerfJob ns/bench", &api);
        let message = match api {
            IdentityError::Retry(error) => error.to_string(),
            other => panic!("an apiserver failure retries, got {other:?}"),
        };
        assert!(
            message.contains("AIPerfJob ns/bench: identity read failed (409): Conflict; retrying"),
            "the Api branch keeps Python's parenthesized status: {message}"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn identity_read_failure_marks_a_transport_error_with_a_colon() {
        // Python: `identity read failed: {exc}` for a transport error vs
        // `identity read failed ({status}): {reason}` for an ApiException.
        let (ctx, _root) = test_ctx(&BTreeMap::new());
        let error = read_error(
            &ctx,
            "AIPerfJob ns/bench",
            &kube::Error::LinesCodecMaxLineLengthExceeded,
        );
        let IdentityError::Retry(error) = error else {
            panic!("a transport failure retries, got {error:?}")
        };
        assert!(
            error
                .to_string()
                .starts_with("AIPerfJob ns/bench: identity read failed: "),
            "the transport branch keeps Python's colon: {error}"
        );

        let api = kube::Error::Api(kube::core::ErrorResponse {
            status: "Failure".to_owned(),
            message: "the object has been modified".to_owned(),
            reason: "Conflict".to_owned(),
            code: 409,
        });
        let error = read_error(&ctx, "AIPerfJob ns/bench", &api);
        let IdentityError::Retry(error) = error else {
            panic!("an apiserver failure retries, got {error:?}")
        };
        assert_eq!(
            error.to_string(),
            "AIPerfJob ns/bench: identity read failed (409): Conflict; retrying"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn delete_failure_message_matches_the_python_separators() {
        // Python: `delete failed after {context} ({status}): {reason}` for an
        // ApiException vs `delete failed after {context}: {exc}` for a
        // transport error — the same split `read_error` reproduces.
        let (ctx, _root) = test_ctx(&BTreeMap::new());
        let api = kube::Error::Api(kube::core::ErrorResponse {
            status: "Failure".to_owned(),
            message: "the object has been modified".to_owned(),
            reason: "Conflict".to_owned(),
            code: 409,
        });
        let error = delete_error(&ctx, "ns", "aiperf-bench", "the finalize", &api);
        assert_eq!(
            error.to_string(),
            "JobSet ns/aiperf-bench: delete failed after the finalize (409): Conflict; retrying"
        );

        let error = delete_error(
            &ctx,
            "ns",
            "aiperf-bench",
            "the finalize",
            &kube::Error::LinesCodecMaxLineLengthExceeded,
        );
        assert!(
            error
                .to_string()
                .starts_with("JobSet ns/aiperf-bench: delete failed after the finalize: "),
            "the transport branch keeps Python's colon: {error}"
        );
    }

    #[test]
    fn string_value_renders_python_str_not_serde_json() {
        // Python `str(...)`: a JSON false renders "False", null renders
        // "None", a string renders itself.
        assert_eq!(string_value(&json!("bench")), "bench");
        assert_eq!(string_value(&json!(false)), "False");
        assert_eq!(string_value(&json!(null)), "None");
        assert_eq!(string_value(&json!(5)), "5");
        assert_eq!(string_value(&json!(["a"])), "['a']");
    }

    #[test]
    fn fence_and_clear_preserve_other_metadata_and_status() {
        let mut patch = Patch::new();
        patch.set_annotation("other", json!("keep"));
        patch.set_status("error", Value::Null);
        fence_status_patch(&mut patch, Some("17"));
        fence_status_patch(&mut patch, None);
        assert_eq!(patch.overlay["metadata"]["resourceVersion"], "17");
        clear_patch_fence(&mut patch);
        assert_eq!(
            patch.overlay,
            json!({"metadata": {"annotations": {"other": "keep"}}, "status": {"error": null}})
        );
        clear_patch_fence(&mut patch);
    }

    #[test]
    fn api_exception_reason_prefers_the_http_phrase_over_the_status_reason() {
        // The oracle interpolates `ApiException.reason`, the aiohttp status
        // line's phrase, not the Kubernetes
        // `Status.reason` the kube crate retains.
        assert_eq!(
            api_exception_reason(500, "InternalError"),
            "Internal Server Error"
        );
        assert_eq!(api_exception_reason(404, "NotFound"), "Not Found");
        assert_eq!(api_exception_reason(422, "Invalid"), "Unprocessable Entity");
        // Codes the apiserver returns where the two spellings already agree.
        assert_eq!(api_exception_reason(409, "Conflict"), "Conflict");
        assert_eq!(api_exception_reason(403, "Forbidden"), "Forbidden");
        // An unmapped code keeps the `Status.reason` rather than inventing a
        // phrase.
        assert_eq!(api_exception_reason(599, "SomeReason"), "SomeReason");
        assert_eq!(http_reason_phrase(599), None);
    }
}
