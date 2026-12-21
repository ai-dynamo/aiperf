// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Kubernetes resource creation and metadata helpers.
//!
//! The port of the Python AIPerf operator's k8s helpers. Shared by the create,
//! monitor, sweep and completion handlers, which is why it is its own module
//! rather than living in any one of them.
//!
//! # The idempotent create/adopt contract
//!
//! Every `create_idempotent_*` posts the object, and on a **409** re-reads the
//! existing one and decides whether it belongs to this CR incarnation. The
//! decision is [`require_same_controller_owner`], and its three outcomes are
//! deliberately different:
//!
//! * The existing object's controller owner is the expected identity and it is
//!   **not** terminating — adopt it, and return `Ok`.
//! * The identity matches but the object **is** terminating, or matches in
//!   `kind` and `name` but differs in `uid` — [`KubeOpError::StaleReplacement`],
//!   retryable. The object is on its way out and the next attempt will succeed.
//! * Anything else — [`KubeOpError::ForeignOwnership`], which is **permanent**.
//!   A deterministic child name is occupied by an unrelated owner, and no
//!   number of retries will change that.
//!
//! Collapsing those into one error would either retry forever against a foreign
//! owner or give up on a transient replacement, so the split is load-bearing.
//!
//! The post-409 identity **re-read** keeps its own channels too, because the
//! Python inner handler catches *any*
//! `ApiException` out of that block — the re-read's, of any status, or the
//! owner check's synthetic 409 — as the stale-replacement retry, while a
//! transport failure there escapes uncaught. [`KubeOpError::StaleReplacement`]
//! and [`KubeOpError::IdentityReadTransport`] carry the two apart so callers
//! can map each the way the Python does instead of guessing from a status code.

use crate::operator::engine::{client::api_error, error::EngineError};
use aiperf_core::cpython_compat::repr::{python_repr_str, value_is_falsy, value_str};
use kube::{
    Api,
    api::{ApiResource, DynamicObject, PostParams},
    core::GroupVersionKind,
};
use serde_json::Value;

use crate::operator::handlers::{context::HandlerContext, identity::api_exception_reason};

/// A resource-creation failure.
#[derive(Debug, thiserror::Error)]
pub enum KubeOpError {
    /// A deterministic child-resource name is occupied by another owner.
    ///
    /// Permanent: retrying cannot change who owns the name.
    #[error("{0}")]
    ForeignOwnership(String),
    /// An apiserver rejection from the post-409 identity block — the re-read
    /// (of any status) or the owner check's synthetic 409 — carrying the
    /// reason text. Python's inner `except ApiException` turns every one of these into the
    /// "waiting for stale resource replacement" retry at the STATE_RETRY
    /// delay, whatever the status code.
    #[error("{0}")]
    StaleReplacement(String),
    /// A transport or decoding failure of the post-409 identity re-read.
    /// Python's inner handler catches only `ApiException`, so this escapes
    /// uncaught — the generic-backoff channel, not a create-failure message.
    #[error("{0}")]
    IdentityReadTransport(String),
    /// An apiserver or transport failure.
    #[error(transparent)]
    Api(#[from] EngineError),
}

impl KubeOpError {
    /// Whether retrying this failure could succeed.
    #[must_use]
    pub fn is_retryable(&self) -> bool {
        matches!(
            self,
            Self::Api(_) | Self::StaleReplacement(_) | Self::IdentityReadTransport(_)
        )
    }
}

/// The immutable identity of a resource's controller owner.
///
/// `(kind, name, uid)`, or `None` when the resource has no controller owner
/// whose kind, name and uid are all strings.
#[must_use]
pub fn controller_owner_identity(resource: &Value) -> Option<(String, String, String)> {
    let refs = resource
        .get("metadata")
        .and_then(|metadata| metadata.get("ownerReferences"))
        .and_then(Value::as_array)?;
    for reference in refs {
        if reference.get("controller").and_then(Value::as_bool) != Some(true) {
            continue;
        }
        let (Some(kind), Some(name), Some(uid)) = (
            reference.get("kind").and_then(Value::as_str),
            reference.get("name").and_then(Value::as_str),
            reference.get("uid").and_then(Value::as_str),
        ) else {
            continue;
        };
        return Some((kind.to_owned(), name.to_owned(), uid.to_owned()));
    }
    None
}

/// `metadata.name` rendered with Python's `str()`, or the literal
/// `"<unknown>"` the Python helper substitutes for a falsy one:
/// a non-string name renders as Python's `str()`
/// of it (a JSON `true` is `"True"`, not serde_json's `"true"`), and only a
/// falsy value (absent, null, `""`, `0`, `false`, `[]`, `{}`) becomes
/// `"<unknown>"`.
#[must_use]
pub fn resource_name(resource: &Value) -> String {
    match resource
        .get("metadata")
        .and_then(|metadata| metadata.get("name"))
    {
        Some(value) if !value_is_falsy(value) => value_str(value),
        _ => "<unknown>".to_owned(),
    }
}

/// `metadata.deletionTimestamp`, with the Python helper's exact resolution
/// (an `or` chain): a falsy camelCase value (`""`,
/// `0`, `false`, `[]`, `{}`, null) falls through to the snake_case key, and
/// because the caller checks `is None`, a present-but-falsy snake value
/// still counts as terminating where an explicit null or absence does not.
#[must_use]
pub fn deletion_timestamp(resource: &Value) -> Option<&Value> {
    let metadata = resource.get("metadata")?;
    match metadata.get("deletionTimestamp") {
        Some(value) if !value_is_falsy(value) => Some(value),
        _ => metadata
            .get("deletion_timestamp")
            .filter(|value| !value.is_null()),
    }
}

/// Reject a same-named resource left behind by another CR incarnation.
///
/// See the module documentation for why the outcomes differ.
///
/// # Errors
///
/// [`KubeOpError::ForeignOwnership`] when the name is held by an unrelated
/// owner. The conflicting-but-retryable cases are
/// [`KubeOpError::StaleReplacement`] — the synthetic 409 the Python raises
/// out of this check, which the caller's inner
/// `except ApiException` catches like any other post-409 rejection.
pub fn require_same_controller_owner(existing: &Value, desired: &Value) -> Result<(), KubeOpError> {
    let Some(expected) = controller_owner_identity(desired) else {
        return Ok(());
    };
    let actual = controller_owner_identity(existing);
    if actual.as_ref() == Some(&expected) && deletion_timestamp(existing).is_none() {
        return Ok(());
    }
    let message = format!(
        "{} already exists with controller owner {}; expected ({}, {}, {})",
        resource_name(desired),
        python_repr_tuple(actual.as_ref()),
        python_repr_str(&expected.0),
        python_repr_str(&expected.1),
        python_repr_str(&expected.2),
    );
    if actual.as_ref() == Some(&expected) {
        return Err(KubeOpError::StaleReplacement(format!(
            "{message}; resource is terminating"
        )));
    }
    // Same kind and name but a different uid: the object is being replaced, so
    // the next attempt can succeed.
    if actual
        .as_ref()
        .is_some_and(|actual| actual.0 == expected.0 && actual.1 == expected.1)
    {
        return Err(KubeOpError::StaleReplacement(message));
    }
    Err(KubeOpError::ForeignOwnership(message))
}

/// Python's `repr` for `(kind, name, uid)`, or `None` for an absent owner.
fn python_repr_tuple(identity: Option<&(String, String, String)>) -> String {
    match identity {
        None => "None".to_owned(),
        Some((kind, name, uid)) => format!(
            "({}, {}, {})",
            python_repr_str(kind),
            python_repr_str(name),
            python_repr_str(uid)
        ),
    }
}

/// Create or adopt a custom resource owned by the same CR incarnation.
///
/// # Errors
///
/// [`KubeOpError`] as described on the module.
pub async fn create_idempotent_custom_object(
    ctx: &HandlerContext,
    api_resource: &ApiResource,
    namespace: &str,
    body: &Value,
) -> Result<(), KubeOpError> {
    let api: Api<DynamicObject> =
        Api::namespaced_with(ctx.client().clone(), namespace, api_resource);
    create_or_adopt(&api, body).await
}

/// Create or adopt a `v1/ConfigMap` owned by the same CR incarnation.
///
/// # Errors
///
/// [`KubeOpError`] as described on the module.
pub async fn create_idempotent_config_map(
    ctx: &HandlerContext,
    namespace: &str,
    body: &Value,
) -> Result<(), KubeOpError> {
    create_or_adopt(&core_api(ctx, namespace, "v1", "ConfigMap"), body).await
}

/// Create or adopt an `rbac.authorization.k8s.io/v1/Role`.
///
/// # Errors
///
/// [`KubeOpError`] as described on the module.
pub async fn create_idempotent_role(
    ctx: &HandlerContext,
    namespace: &str,
    body: &Value,
) -> Result<(), KubeOpError> {
    create_or_adopt(
        &core_api(ctx, namespace, "rbac.authorization.k8s.io/v1", "Role"),
        body,
    )
    .await
}

/// Create or adopt an `rbac.authorization.k8s.io/v1/RoleBinding`.
///
/// # Errors
///
/// [`KubeOpError`] as described on the module.
pub async fn create_idempotent_role_binding(
    ctx: &HandlerContext,
    namespace: &str,
    body: &Value,
) -> Result<(), KubeOpError> {
    create_or_adopt(
        &core_api(
            ctx,
            namespace,
            "rbac.authorization.k8s.io/v1",
            "RoleBinding",
        ),
        body,
    )
    .await
}

/// The shared create-or-adopt body.
async fn create_or_adopt(api: &Api<DynamicObject>, body: &Value) -> Result<(), KubeOpError> {
    let object: DynamicObject = serde_json::from_value(body.clone())
        .map_err(|error| KubeOpError::Api(EngineError::Transport(error.to_string())))?;
    match api.create(&PostParams::default(), &object).await {
        Ok(_) => Ok(()),
        Err(kube::Error::Api(response)) if response.code == 409 => {
            // A 409 with no controller owner on the desired object is not our
            // conflict to resolve: Python adopts it and moves on.
            if controller_owner_identity(body).is_none() {
                return Ok(());
            }
            // The identity re-read keeps Python's inner-handler channels: any
            // apiserver rejection is the stale-replacement retry, while a
            // transport failure escapes uncaught.
            let existing = match api.get(&resource_name(body)).await {
                Ok(existing) => existing,
                Err(kube::Error::Api(response)) => {
                    return Err(KubeOpError::StaleReplacement(
                        api_exception_reason(response.code, &response.reason).to_owned(),
                    ));
                }
                Err(error) => {
                    return Err(KubeOpError::IdentityReadTransport(
                        aiperf_core::model::exchange::redact::redact_error_detail(
                            &error.to_string(),
                        ),
                    ));
                }
            };
            let existing = serde_json::to_value(&existing)
                .map_err(|error| KubeOpError::Api(EngineError::Transport(error.to_string())))?;
            require_same_controller_owner(&existing, body)
        }
        Err(error) => Err(KubeOpError::Api(api_error(error))),
    }
}

/// An `Api<DynamicObject>` over one group/version/kind in one namespace.
fn core_api(
    ctx: &HandlerContext,
    namespace: &str,
    api_version: &str,
    kind: &str,
) -> Api<DynamicObject> {
    let api_resource = ApiResource::from_gvk(&GroupVersionKind::gvk(
        api_version
            .split('/')
            .next()
            .filter(|group| *group != "v1")
            .unwrap_or(""),
        api_version.rsplit('/').next().unwrap_or(api_version),
        kind,
    ));
    Api::namespaced_with(ctx.client().clone(), namespace, &api_resource)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn owned(kind: &str, name: &str, uid: &str) -> Value {
        json!({
            "metadata": {
                "name": "child",
                "ownerReferences": [
                    {"apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": kind,
                     "name": name, "uid": uid, "controller": true, "blockOwnerDeletion": true}
                ]
            }
        })
    }

    #[test]
    fn a_matching_owner_is_adopted() {
        let desired = owned("AIPerfJob", "bench", "uid-1");
        let existing = owned("AIPerfJob", "bench", "uid-1");
        assert!(require_same_controller_owner(&existing, &desired).is_ok());
    }

    #[test]
    fn a_matching_but_terminating_owner_is_retryable() {
        let desired = owned("AIPerfJob", "bench", "uid-1");
        let mut existing = owned("AIPerfJob", "bench", "uid-1");
        existing["metadata"]["deletionTimestamp"] = json!("2026-10-26T00:00:00Z");
        let error = require_same_controller_owner(&existing, &desired).expect_err("must refuse");
        assert!(
            error.is_retryable(),
            "a terminating object is on its way out"
        );
        // The synthetic 409's reason is the whole payload: the caller's inner
        // `except ApiException` reads only `identity_error.reason`.
        assert!(
            matches!(error, KubeOpError::StaleReplacement(_)),
            "the terminating case is the stale-replacement retry: {error}"
        );
        assert!(
            error.to_string().contains("; resource is terminating"),
            "the reason names the terminating state: {error}"
        );
    }

    #[test]
    fn a_same_name_different_uid_owner_is_retryable() {
        let desired = owned("AIPerfJob", "bench", "uid-2");
        let existing = owned("AIPerfJob", "bench", "uid-1");
        let error = require_same_controller_owner(&existing, &desired).expect_err("must refuse");
        assert!(error.is_retryable(), "the object is being replaced");
        assert!(
            matches!(error, KubeOpError::StaleReplacement(_)),
            "the replacement case is the stale-replacement retry: {error}"
        );
        assert!(!error.to_string().contains("terminating"));
    }

    #[test]
    fn a_foreign_owner_is_permanent() {
        let desired = owned("AIPerfJob", "bench", "uid-1");
        let existing = owned("AIPerfSweep", "other", "uid-9");
        let error = require_same_controller_owner(&existing, &desired).expect_err("must refuse");
        assert!(
            !error.is_retryable(),
            "no number of retries changes who owns the name"
        );
        assert!(
            matches!(error, KubeOpError::ForeignOwnership(_)),
            "a foreign owner is its own class, not a generic apiserver error"
        );
    }

    #[test]
    fn no_controller_owner_on_the_desired_object_skips_the_check() {
        let desired = json!({"metadata": {"name": "child"}});
        let existing = owned("AIPerfSweep", "other", "uid-9");
        assert!(require_same_controller_owner(&existing, &desired).is_ok());
    }

    #[test]
    fn a_non_controller_reference_is_not_an_owner() {
        let mut desired = owned("AIPerfJob", "bench", "uid-1");
        desired["metadata"]["ownerReferences"][0]["controller"] = json!(false);
        assert_eq!(controller_owner_identity(&desired), None);
    }

    #[test]
    fn an_incomplete_reference_is_not_an_owner() {
        // `uid` absent: Python requires kind, name AND uid to all be strings.
        let desired = json!({
            "metadata": {"ownerReferences": [
                {"controller": true, "kind": "AIPerfJob", "name": "bench"}
            ]}
        });
        assert_eq!(controller_owner_identity(&desired), None);
    }

    /// A Kubernetes `Status` body the kube client parses into
    /// `kube::Error::Api`.
    fn status(code: u16, reason: &str) -> Value {
        json!({
            "kind": "Status", "apiVersion": "v1", "status": "Failure",
            "reason": reason, "code": code,
        })
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_rejected_identity_reread_is_the_stale_replacement_channel() {
        let fake = crate::operator::handlers::fake_kube::FakeKube::start().await;
        let api: Api<DynamicObject> = Api::namespaced_with(
            fake.client(),
            "bench",
            &ApiResource::from_gvk_with_plural(
                &GroupVersionKind::gvk("", "v1", "Secret"),
                "secrets",
            ),
        );
        let desired = owned("AIPerfJob", "bench", "uid-1");
        // The create conflicts, and the identity re-read then finds the
        // object gone (it was terminating). Python's inner `except
        // ApiException` turns ANY apiserver rejection
        // out of that block — not just a 409 — into the stale-replacement
        // retry; a 404 here must not surface as "apiserver rejected create".
        fake.reply(
            Some("POST"),
            Some("/api/v1/namespaces/bench/secrets"),
            409,
            status(409, "Conflict"),
        );
        fake.reply(
            Some("GET"),
            Some("/api/v1/namespaces/bench/secrets/child"),
            404,
            status(404, "NotFound"),
        );
        let error = create_or_adopt(&api, &desired)
            .await
            .expect_err("must fail");
        assert!(
            // ApiException.reason is the HTTP phrase, not Status.reason.
            matches!(&error, KubeOpError::StaleReplacement(reason) if reason == "Not Found"),
            "the re-read's rejection carries its HTTP reason into the stale channel: {error:?}"
        );
    }

    #[test]
    fn the_refusal_message_matches_pythons_repr() {
        let desired = owned("AIPerfJob", "bench", "uid-1");
        let existing = owned("AIPerfSweep", "other", "uid-9");
        let error = require_same_controller_owner(&existing, &desired).expect_err("must refuse");
        assert_eq!(
            error.to_string(),
            "child already exists with controller owner ('AIPerfSweep', 'other', 'uid-9'); \
             expected ('AIPerfJob', 'bench', 'uid-1')"
        );
    }

    #[test]
    fn an_absent_owner_renders_as_none() {
        assert_eq!(python_repr_tuple(None), "None");
    }

    #[test]
    fn resource_name_substitutes_the_python_placeholder() {
        assert_eq!(resource_name(&json!({"metadata": {"name": "x"}})), "x");
        assert_eq!(resource_name(&json!({"metadata": {}})), "<unknown>");
        assert_eq!(resource_name(&json!({})), "<unknown>");
    }

    #[test]
    fn resource_name_renders_python_str_for_a_non_string_name() {
        // Python `str(metadata.get("name") or "<unknown>")`:
        // a truthy non-string name renders with str(),
        // not serde_json's spelling.
        assert_eq!(resource_name(&json!({"metadata": {"name": 5}})), "5");
        assert_eq!(resource_name(&json!({"metadata": {"name": true}})), "True");
        assert_eq!(
            resource_name(&json!({"metadata": {"name": ["a"]}})),
            "['a']"
        );
        // Falsy names — including non-string falsy ones — take the
        // placeholder.
        assert_eq!(
            resource_name(&json!({"metadata": {"name": false}})),
            "<unknown>"
        );
        assert_eq!(
            resource_name(&json!({"metadata": {"name": 0}})),
            "<unknown>"
        );
        assert_eq!(
            resource_name(&json!({"metadata": {"name": null}})),
            "<unknown>"
        );
    }

    #[test]
    fn deletion_timestamp_follows_the_python_or_chain() {
        // A truthy camelCase value wins.
        assert_eq!(
            deletion_timestamp(&json!({"metadata": {"deletionTimestamp": "2026-10-26T00:00:00Z"}})),
            Some(&json!("2026-10-26T00:00:00Z"))
        );
        // A falsy camelCase value falls through to the snake_case key
        // (`metadata.get("deletionTimestamp") or
        // metadata.get("deletion_timestamp")`).
        assert_eq!(
            deletion_timestamp(
                &json!({"metadata": {"deletionTimestamp": "", "deletion_timestamp": "2026-10-26T00:00:00Z"}})
            ),
            Some(&json!("2026-10-26T00:00:00Z"))
        );
        assert_eq!(
            deletion_timestamp(
                &json!({"metadata": {"deletion_timestamp": "2026-10-26T00:00:00Z"}})
            ),
            Some(&json!("2026-10-26T00:00:00Z"))
        );
        // Absent — or falsy camelCase with no snake key — is absent.
        assert_eq!(deletion_timestamp(&json!({"metadata": {}})), None);
        assert_eq!(
            deletion_timestamp(&json!({"metadata": {"deletionTimestamp": ""}})),
            None
        );
        assert_eq!(
            deletion_timestamp(&json!({"metadata": {"deletionTimestamp": null}})),
            None
        );
        // A present-but-falsy snake value is not None in Python either
        // (`"" is None` is false), so it still counts as terminating.
        assert_eq!(
            deletion_timestamp(&json!({"metadata": {"deletion_timestamp": ""}})),
            Some(&json!(""))
        );
    }
}
