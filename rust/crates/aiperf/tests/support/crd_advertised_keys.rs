// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The AIPerfJob CRD's structural-schema admission rule, shared by the CLI's
//! unit tests and its integration harness.
//!
//! `apiextensions.k8s.io/v1` forbids `preserveUnknownFields: true`, so a typed
//! (`properties`-bearing) node prunes every key it does not advertise. A
//! document checked only in memory therefore looks complete while the admitted
//! object has lost fields — the exact gap these helpers exist to close.

/// The CRD structural schema of `spec`, parsed from a Helm template
/// (Go-template lines stripped).
///
/// `CARGO_MANIFEST_DIR` is the *compiling* crate's directory, so the relative
/// hop resolves only while this file is attached by the `aiperf` crate.
pub(crate) fn crd_spec_schema(template_path: &str) -> serde_json::Value {
    let template = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../")
            .join(template_path),
    )
    .unwrap_or_else(|error| panic!("read CRD template {template_path}: {error}"));
    let stripped: String = template
        .lines()
        .filter(|line| !line.contains("{{") && !line.contains("}}"))
        .collect::<Vec<_>>()
        .join("\n");
    let crd: serde_json::Value = serde_yaml::from_str(&stripped)
        .unwrap_or_else(|error| panic!("parse CRD template {template_path}: {error}"));
    crd["spec"]["versions"][0]["schema"]["openAPIV3Schema"]["properties"]["spec"].clone()
}

/// The CRD structural schema of `spec.benchmark`, parsed from a Helm template.
pub(crate) fn crd_benchmark_schema(template_path: &str) -> serde_json::Value {
    crd_spec_schema(template_path)["properties"]["benchmark"].clone()
}

/// The AIPerfJob CRD's structural schema of `spec.benchmark`.
pub(crate) fn job_crd_benchmark_schema() -> serde_json::Value {
    crd_benchmark_schema("deploy/helm/aiperf-operator/templates/crd-aiperfjob.yaml")
}

/// Every key the encoded document carries under a typed
/// (non-preserve-unknown) schema node must be one the CRD advertises —
/// otherwise the apiserver prunes it at admission and the local
/// reproduction check cannot see the loss.
pub(crate) fn assert_advertised_keys(
    schema: &serde_json::Value,
    node: &serde_json::Value,
    path: &str,
) {
    if schema.get("x-kubernetes-preserve-unknown-fields") == Some(&serde_json::json!(true)) {
        return;
    }
    let (Some(object), Some(properties)) = (
        node.as_object(),
        schema
            .get("properties")
            .and_then(serde_json::Value::as_object),
    ) else {
        return;
    };
    for (key, value) in object {
        assert!(
            properties.contains_key(key),
            "{path}.{key} is not advertised by the AIPerfJob CRD and would be pruned at admission"
        );
        assert_advertised_keys(&properties[key], value, &format!("{path}.{key}"));
    }
}

/// The admitted view of `node`: exactly what the apiserver retains after
/// pruning every key the typed schema does not advertise, recursively.
///
/// A typed node keeps only its advertised properties; a
/// `x-kubernetes-preserve-unknown-fields` node and any node the schema does not
/// describe survive unchanged.
pub(crate) fn prune_to_advertised(
    schema: &serde_json::Value,
    node: &serde_json::Value,
) -> serde_json::Value {
    if schema.get("x-kubernetes-preserve-unknown-fields") == Some(&serde_json::json!(true)) {
        return node.clone();
    }
    let (Some(object), Some(properties)) = (
        node.as_object(),
        schema
            .get("properties")
            .and_then(serde_json::Value::as_object),
    ) else {
        return node.clone();
    };
    let mut admitted = serde_json::Map::new();
    for (key, value) in object {
        if let Some(child) = properties.get(key) {
            admitted.insert(key.clone(), prune_to_advertised(child, value));
        }
    }
    serde_json::Value::Object(admitted)
}
