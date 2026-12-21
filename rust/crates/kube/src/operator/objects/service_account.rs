// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The sweep-controller ServiceAccount.
//!
//! The sweep controller runs under a dedicated, least-privilege ServiceAccount
//! rather than the namespace default, so any RBAC it holds is scoped to the
//! one sweep it drives.

use serde_json::{Map, Value, json};

/// Build a ServiceAccount owned by a custom resource.
///
/// The body omits `apiVersion`/`kind`: the Python builder sends a
/// `kubernetes_asyncio` model whose unset version fields serialize away, and
/// the API server infers the type from the create endpoint.
#[must_use]
pub fn service_account(name: &str, namespace: &str, owner_reference: &Value) -> Value {
    let mut metadata = Map::new();
    metadata.insert("name".to_owned(), Value::String(name.to_owned()));
    metadata.insert("namespace".to_owned(), Value::String(namespace.to_owned()));
    metadata.insert("ownerReferences".to_owned(), json!([owner_reference]));
    json!({"metadata": Value::Object(metadata)})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn service_account_carries_only_metadata() {
        let owner = json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1",
            "kind": "AIPerfSweep",
            "name": "sweep1",
            "uid": "suid",
            "controller": true,
            "blockOwnerDeletion": true,
        });
        let sa = service_account("aiperf-sweep-controller-sweep1", "ns", &owner);
        assert_eq!(
            sa,
            json!({
                "metadata": {
                    "name": "aiperf-sweep-controller-sweep1",
                    "namespace": "ns",
                    "ownerReferences": [owner],
                }
            })
        );
    }
}
