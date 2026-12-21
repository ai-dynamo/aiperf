// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The operator's namespace-ownership Lease.
//!
//! Ownership follows the install: a scoped operator writes and renews one
//! `coordination.k8s.io/v1` Lease per watched namespace, and every operator
//! skips a namespace whose Lease is held by a different live identity. The
//! global operator never writes a Lease. The renewal is a conditional
//! merge-patch whose `resourceVersion` precondition is the anti-double-reconcile
//! fence: a rival acquiring in the read-then-write window makes the patch fail
//! with 409.

use aiperf_core::kubernetes_contracts::vocabulary::LEASE_NAME;
use serde_json::{Map, Value, json};

/// Build the Lease create/replace body for one namespace.
///
/// Timestamps are supplied by the caller so the body is deterministic and
/// testable; the Python writer uses `datetime.now(UTC)`.
#[must_use]
pub fn lease_body(
    namespace: &str,
    identity: &str,
    lease_seconds: i64,
    resource_version: Option<&str>,
    transitions: i64,
    acquire_time: &str,
    renew_time: &str,
) -> Value {
    let mut metadata = Map::new();
    metadata.insert("name".to_owned(), json!(LEASE_NAME));
    metadata.insert("namespace".to_owned(), json!(namespace));
    if let Some(resource_version) = resource_version {
        metadata.insert("resourceVersion".to_owned(), json!(resource_version));
    }
    json!({
        "metadata": Value::Object(metadata),
        "spec": {
            "holderIdentity": identity,
            "leaseDurationSeconds": lease_seconds,
            "acquireTime": acquire_time,
            "renewTime": renew_time,
            "leaseTransitions": transitions,
        },
    })
}

/// Build the conditional merge-patch that renews one namespace's Lease.
///
/// `resource_version` is the value read immediately before the patch; the
/// apiserver rejects the patch with 409 when a rival has written in between.
#[must_use]
pub fn lease_renew_merge_patch(
    identity: &str,
    lease_seconds: i64,
    renew_time: &str,
    resource_version: &str,
) -> Value {
    json!({
        "metadata": {"resourceVersion": resource_version},
        "spec": {
            "holderIdentity": identity,
            "leaseDurationSeconds": lease_seconds,
            "renewTime": renew_time,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lease_body_matches_the_python_shape() {
        let body = lease_body(
            "ns",
            "op-1",
            300,
            Some("rv-9"),
            2,
            "2026-01-01T00:00:00.000000Z",
            "2026-01-01T00:00:00.000000Z",
        );
        assert_eq!(body["metadata"]["name"], json!("aiperf-operator"));
        assert_eq!(body["metadata"]["namespace"], json!("ns"));
        assert_eq!(body["metadata"]["resourceVersion"], json!("rv-9"));
        assert_eq!(body["spec"]["holderIdentity"], json!("op-1"));
        assert_eq!(body["spec"]["leaseDurationSeconds"], json!(300));
        assert_eq!(body["spec"]["leaseTransitions"], json!(2));
    }

    #[test]
    fn lease_body_omits_resource_version_when_absent() {
        let body = lease_body("ns", "op-1", 300, None, 0, "t", "t");
        assert!(body["metadata"].get("resourceVersion").is_none());
    }

    #[test]
    fn renew_patch_carries_the_resource_version_precondition() {
        let patch = lease_renew_merge_patch("op-1", 300, "2026-01-01T00:00:01.000000Z", "rv-9");
        assert_eq!(patch["metadata"]["resourceVersion"], json!("rv-9"));
        assert_eq!(patch["spec"]["holderIdentity"], json!("op-1"));
        assert!(patch["spec"].get("acquireTime").is_none());
    }
}
