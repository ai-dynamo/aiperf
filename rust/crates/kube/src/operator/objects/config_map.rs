// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The immutable, metadata-fenced run-config ConfigMap.
//!
//! The ConfigMap carries the native materialized run under `run_config.json`,
//! fenced by the source AIPerfJob's UID and generation so a stale render can
//! never be adopted by a later incarnation of the same name.

use aiperf_core::kubernetes_contracts::vocabulary::private_annotations;
use serde_json::{Map, Value, json};

use crate::operator::objects::BuildError;
use crate::operator::objects::names::config_map_name;

/// Label key naming the application on the run-config ConfigMap.
///
/// Distinct from the `app=aiperf` label the other objects use: the ConfigMap
/// carries the conventional `app.kubernetes.io/name` key instead.
pub const CONFIG_MAP_APP_LABEL_KEY: &str = "app.kubernetes.io/name";

/// Data key holding the materialized run configuration.
pub const RUN_CONFIG_DATA_KEY: &str = "run_config.json";

/// Value of the materialization-version annotation.
pub const MATERIALIZATION_VERSION: &str = "v1";

/// Build the immutable run-config ConfigMap for an AIPerfJob.
///
/// # Errors
///
/// Returns [`BuildError::MissingObjectName`] when `cr_name` is empty, or
/// [`BuildError::InvalidGeneration`] when `generation` is not positive.
///
/// The argument list is a direct projection of the Python builder's keyword
/// arguments, so it is kept flat rather than bundled into a params struct.
#[allow(clippy::too_many_arguments)]
pub fn run_config_config_map(
    cr_name: &str,
    namespace: &str,
    uid: &str,
    generation: i64,
    source_digest: &str,
    run_digest: &str,
    run_config: &str,
    owner_reference: &Value,
) -> Result<Value, BuildError> {
    if cr_name.is_empty() {
        return Err(BuildError::MissingObjectName { kind: "AIPerfJob" });
    }
    if generation < 1 {
        return Err(BuildError::InvalidGeneration { kind: "AIPerfJob" });
    }

    let mut labels = Map::new();
    labels.insert(
        CONFIG_MAP_APP_LABEL_KEY.to_owned(),
        Value::String("aiperf".to_owned()),
    );
    labels.insert(
        aiperf_core::kubernetes_contracts::vocabulary::labels::JOB_ID.to_owned(),
        Value::String(cr_name.to_owned()),
    );

    let mut annotations = Map::new();
    annotations.insert(
        private_annotations::JOB_MATERIALIZATION.to_owned(),
        Value::String(MATERIALIZATION_VERSION.to_owned()),
    );
    annotations.insert(
        private_annotations::SOURCE_DIGEST.to_owned(),
        Value::String(source_digest.to_owned()),
    );
    annotations.insert(
        private_annotations::RUN_DIGEST.to_owned(),
        Value::String(run_digest.to_owned()),
    );
    annotations.insert(
        private_annotations::JOB_UID.to_owned(),
        Value::String(uid.to_owned()),
    );
    annotations.insert(
        private_annotations::JOB_GENERATION.to_owned(),
        Value::String(generation.to_string()),
    );

    let mut metadata = Map::new();
    metadata.insert("name".to_owned(), Value::String(config_map_name(cr_name)));
    metadata.insert("namespace".to_owned(), Value::String(namespace.to_owned()));
    metadata.insert("labels".to_owned(), Value::Object(labels));
    metadata.insert("annotations".to_owned(), Value::Object(annotations));
    metadata.insert("ownerReferences".to_owned(), json!([owner_reference]));

    Ok(json!({
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": Value::Object(metadata),
        "immutable": true,
        "data": {RUN_CONFIG_DATA_KEY: run_config},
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
    fn config_map_is_immutable_and_metadata_fenced() {
        let manifest = run_config_config_map(
            "bench",
            "ns",
            "uid-1",
            3,
            "sha256:aa",
            "sha256:bb",
            "{}",
            &owner(),
        )
        .expect("valid");
        assert_eq!(manifest["apiVersion"], json!("v1"));
        assert_eq!(manifest["kind"], json!("ConfigMap"));
        assert_eq!(manifest["immutable"], json!(true));
        assert_eq!(manifest["metadata"]["name"], json!("aiperf-bench-config"));
        assert_eq!(
            manifest["metadata"]["labels"],
            json!({"app.kubernetes.io/name": "aiperf", "aiperf.nvidia.com/job-id": "bench"})
        );
        assert_eq!(
            manifest["metadata"]["annotations"]["aiperf.nvidia.com/private-job-generation"],
            json!("3")
        );
        assert_eq!(manifest["metadata"]["ownerReferences"], json!([owner()]));
        assert_eq!(manifest["data"]["run_config.json"], json!("{}"));
    }

    #[test]
    fn empty_name_and_bad_generation_are_rejected() {
        assert_eq!(
            run_config_config_map("", "ns", "uid", 1, "a", "b", "{}", &owner()),
            Err(BuildError::MissingObjectName { kind: "AIPerfJob" })
        );
        assert_eq!(
            run_config_config_map("bench", "ns", "uid", 0, "a", "b", "{}", &owner()),
            Err(BuildError::InvalidGeneration { kind: "AIPerfJob" })
        );
    }
}
