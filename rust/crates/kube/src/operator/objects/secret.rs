// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The per-run bootstrap Secret and the per-sweep staging Secret.
//!
//! The bootstrap Secret carries both role projections of one run identity
//! atomically; each pod projects only its own key, so the controller's TLS
//! private key never reaches a worker pod. The sweep staging Secret is
//! deliberately created empty and mutable, because the native sweep controller
//! patches per-child records into it and prunes acknowledged ones.

use aiperf_core::kubernetes_contracts::vocabulary::bootstrap;
use serde_json::{Map, Value, json};

use crate::operator::objects::BuildError;
use crate::operator::objects::names::sweep_stage_secret_name;

/// Role label value marking the per-run bootstrap Secret.
pub const BOOTSTRAP_ROLE_VALUE: &str = "run-bootstrap";

/// Build the immutable per-run bootstrap Secret.
///
/// `controller`/`worker` are the base64-encoded role projections and
/// `controller_sha256`/`worker_sha256` their hex digests, which the reconciler
/// re-verifies on a 409 to prove the Secret belongs to this run incarnation.
///
/// The argument list is a direct projection of the Python builder's keyword
/// arguments, so it is kept flat rather than bundled into a params struct.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn bootstrap_run_secret(
    secret_name: &str,
    namespace: &str,
    run_id: &str,
    controller_b64: &str,
    worker_b64: &str,
    controller_sha256: &str,
    worker_sha256: &str,
    owner_reference: &Value,
    labels: &Map<String, Value>,
) -> Value {
    let mut merged = labels.clone();
    merged.insert(
        bootstrap::RUN_ID.to_owned(),
        Value::String(run_id.to_owned()),
    );
    merged.insert(
        bootstrap::ROLE.to_owned(),
        Value::String(BOOTSTRAP_ROLE_VALUE.to_owned()),
    );

    let mut annotations = Map::new();
    annotations.insert(
        format!("{}{}", bootstrap::SHA256_PREFIX, "controller"),
        Value::String(controller_sha256.to_owned()),
    );
    annotations.insert(
        format!("{}{}", bootstrap::SHA256_PREFIX, "worker"),
        Value::String(worker_sha256.to_owned()),
    );

    let mut metadata = Map::new();
    metadata.insert("name".to_owned(), Value::String(secret_name.to_owned()));
    metadata.insert("namespace".to_owned(), Value::String(namespace.to_owned()));
    metadata.insert("labels".to_owned(), Value::Object(merged));
    metadata.insert("ownerReferences".to_owned(), json!([owner_reference]));
    metadata.insert("annotations".to_owned(), Value::Object(annotations));

    json!({
        "apiVersion": "v1",
        "kind": "Secret",
        "type": "Opaque",
        "immutable": true,
        "metadata": Value::Object(metadata),
        "data": {
            "controller": controller_b64,
            "worker": worker_b64,
        },
    })
}

/// Build the mutable per-sweep staging Secret.
///
/// The body omits `apiVersion`/`kind`: the Python builder sends a
/// `kubernetes_asyncio` model whose unset version fields serialize away, and
/// the API server infers the type from the create endpoint.
///
/// # Errors
///
/// Returns [`BuildError::StagingSecretNameTooLong`] when the derived name
/// exceeds the Kubernetes object-name limit.
pub fn sweep_staging_secret(
    sweep_name: &str,
    namespace: &str,
    owner_reference: &Value,
) -> Result<Value, BuildError> {
    let name = sweep_stage_secret_name(sweep_name)?;
    Ok(json!({
        "metadata": {
            "name": name,
            "namespace": namespace,
            "ownerReferences": [owner_reference],
        },
        "type": "Opaque",
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn owner() -> Value {
        json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1",
            "kind": "AIPerfJob",
            "name": "bench",
            "uid": "uid-1",
            "controller": true,
            "blockOwnerDeletion": true,
        })
    }

    #[test]
    fn bootstrap_secret_shape_matches_the_python_builder() {
        let mut labels = Map::new();
        labels.insert(
            "aiperf.nvidia.com/job-id".to_owned(),
            Value::String("bench".to_owned()),
        );
        let secret = bootstrap_run_secret(
            "aiperf-bench-bootstrap",
            "bench",
            "bench",
            "Y29udHJvbGxlcg==",
            "d29ya2Vy",
            "aa",
            "bb",
            &owner(),
            &labels,
        );
        assert_eq!(secret["apiVersion"], json!("v1"));
        assert_eq!(secret["kind"], json!("Secret"));
        assert_eq!(secret["type"], json!("Opaque"));
        assert_eq!(secret["immutable"], json!(true));
        assert_eq!(
            secret["metadata"]["labels"],
            json!({
                "aiperf.nvidia.com/job-id": "bench",
                "aiperf.nvidia.com/run-id": "bench",
                "aiperf.nvidia.com/role": "run-bootstrap",
            })
        );
        assert_eq!(
            secret["metadata"]["annotations"],
            json!({
                "aiperf.nvidia.com/sha256.controller": "aa",
                "aiperf.nvidia.com/sha256.worker": "bb",
            })
        );
        assert_eq!(secret["data"]["controller"], json!("Y29udHJvbGxlcg=="));
        assert_eq!(secret["data"]["worker"], json!("d29ya2Vy"));
    }

    #[test]
    fn staging_secret_is_empty_and_mutable() {
        let secret = sweep_staging_secret("sweep1", "ns", &owner()).expect("valid");
        assert_eq!(
            secret["metadata"]["name"],
            json!("aiperf-sweep-sweep1-stage")
        );
        assert_eq!(secret["type"], json!("Opaque"));
        assert!(secret.get("immutable").is_none());
        assert!(secret.get("data").is_none());
    }
}
