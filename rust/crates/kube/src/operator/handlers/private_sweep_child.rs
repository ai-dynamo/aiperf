// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The bounded private handoff from the native sweep role to the operator.
//!
//! Port of the Python AIPerf operator's private-sweep-child module. The annotations in
//! this module are not an authoring API: they fence an already-materialized,
//! canonical-run ConfigMap to one child AIPerfJob. The operator consumes
//! the reference and Kubernetes wrapper without rematerializing the run.
//! Filename-only consumers additionally verify the bounded raw payload and its
//! binding before decoding a projection; they never restore secret slots.
//!
//! Binding refusal messages are user-visible verbatim (the create handler writes
//! them into the failed status and a Failed event), so those Python strings are
//! reproduced exactly.

use aiperf_core::kubernetes_contracts::vocabulary::{
    CONFIGMAP_MAX_SIZE_BYTES, is_dns_label, private_annotations,
};
use serde_json::Value;

/// The marker annotation selecting the private sweep child path; its value
/// must be exactly `"v1"`.
pub const PRIVATE_SWEEP_CHILD: &str = "aiperf.nvidia.com/private-sweep-child";
/// The native worker-group count annotation.
pub const PRIVATE_WORKER_REPLICAS: &str = "aiperf.nvidia.com/private-worker-replicas";

/// The native logical worker-process count annotation. Python derives the
/// process total (`calculate_workers`) from the same run it shapes into pods,
/// so the native handoff carries it explicitly rather than inferring it from
/// the pod count.
pub const PRIVATE_TOTAL_WORKERS: &str = "aiperf.nvidia.com/private-total-workers";
/// Native-derived controller sizing class: `worker` when the child run's
/// controller drives the workload (legacy WEKA agentic replay), `router`
/// otherwise. Absent on a child an older materializer wrote, which is `router`.
pub const PRIVATE_CONTROLLER_SIZING: &str = "aiperf.nvidia.com/private-controller-sizing";

/// Upper bound of the worker-replica count annotation.
const MAX_WORKER_REPLICAS: i64 = 10_000;
/// Bound of a logical worker-process total (`runtime.workers` is a `u32`).
const MAX_TOTAL_WORKERS: i64 = u32::MAX as i64;

/// The annotation fence rejected the child. The message is user-visible
/// verbatim, so it is carried unmodified.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct PrivateSweepChildError(String);

/// The K8s-only, identity-bound opaque canonical-run handoff.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrivateSweepChildBinding {
    /// ConfigMap containing the already-materialized run.
    pub run_config_name: String,
    /// Digest of the opaque run (`sha256:<64 lowercase hex>`).
    pub run_digest: String,
    /// Parent AIPerfSweep name.
    pub parent_name: String,
    /// Parent AIPerfSweep UID.
    pub parent_uid: String,
    /// Parent AIPerfSweep generation.
    pub parent_generation: i64,
    /// Native-derived worker-group (pod) count.
    pub worker_replicas: i64,
    /// Native-derived logical worker-process count across all pods.
    pub total_workers: i64,
    /// The child run's controller drives the workload itself and is sized
    /// like a worker pod (see [`PRIVATE_CONTROLLER_SIZING`]).
    pub controller_lowers_corpus: bool,
    /// Native-derived remote-dataset presence for workload rendering.
    pub remote_dataset: bool,
}

/// Return a private child binding, or `None` for an ordinary AIPerfJob.
///
/// This deliberately validates only fixed K8s identity/reference values. It
/// does not inspect `spec.benchmark` or the referenced ConfigMap payload.
///
/// # Errors
///
/// [`PrivateSweepChildError`] with the exact Python message for each refusal,
/// in the Python check order: the marker value, then each required annotation
/// in turn, then the parent owner reference.
pub fn private_sweep_child_binding(
    body: &Value,
) -> Result<Option<PrivateSweepChildBinding>, PrivateSweepChildError> {
    let Some(metadata) = body.get("metadata").filter(|metadata| metadata.is_object()) else {
        return Ok(None);
    };
    let Some(annotations) = metadata
        .get("annotations")
        .and_then(Value::as_object)
        .filter(|annotations| annotations.contains_key(PRIVATE_SWEEP_CHILD))
    else {
        return Ok(None);
    };
    if annotations.get(PRIVATE_SWEEP_CHILD) != Some(&Value::String("v1".to_owned())) {
        return Err(refusal("private sweep child marker must be exactly 'v1'"));
    }

    let run_config_name = dns_label(
        &required_annotation(annotations, private_annotations::RUN_CONFIG)?,
        "run ConfigMap name",
    )?;
    let run_digest = required_annotation(annotations, private_annotations::RUN_DIGEST)?;
    // `^sha256:[0-9a-f]{64}$`, matching Python's digest regex.
    if !aiperf_core::kubernetes_contracts::vocabulary::digest::is_run_digest(&run_digest) {
        return Err(refusal(
            "private sweep child run digest must be a sha256 digest",
        ));
    }
    let parent_name = dns_label(
        &required_annotation(annotations, private_annotations::SWEEP_NAME)?,
        "parent name",
    )?;
    let parent_uid = required_annotation(annotations, private_annotations::SWEEP_UID)?;
    let parent_generation = positive_decimal(
        &required_annotation(annotations, private_annotations::SWEEP_GENERATION)?,
        "parent generation",
        i64::MAX,
    )?;
    let worker_replicas = positive_decimal(
        &required_annotation(annotations, PRIVATE_WORKER_REPLICAS)?,
        "worker replicas",
        MAX_WORKER_REPLICAS,
    )?;
    let total_workers = positive_decimal(
        &required_annotation(annotations, PRIVATE_TOTAL_WORKERS)?,
        "total workers",
        MAX_TOTAL_WORKERS,
    )?;
    let remote_dataset =
        match required_annotation(annotations, private_annotations::REMOTE_DATASET)?.as_str() {
            "true" => true,
            "false" => false,
            _ => {
                return Err(refusal(
                    "private sweep child remote dataset must be \"true\" or \"false\"",
                ));
            }
        };

    let controller_lowers_corpus = match annotations
        .get(PRIVATE_CONTROLLER_SIZING)
        .map(|value| value.as_str())
    {
        None | Some(Some("router")) => false,
        Some(Some("worker")) => true,
        Some(_) => {
            return Err(refusal(
                "private sweep child controller sizing must be \"router\" or \"worker\"",
            ));
        }
    };

    if !controlled_by_sweep(metadata.get("ownerReferences"), &parent_name, &parent_uid) {
        return Err(refusal(
            "private sweep child has no matching parent owner reference",
        ));
    }

    Ok(Some(PrivateSweepChildBinding {
        run_config_name,
        run_digest,
        parent_name,
        parent_uid,
        parent_generation,
        worker_replicas,
        total_workers,
        controller_lowers_corpus,
        remote_dataset,
    }))
}

/// Verify the immutable ConfigMap's annotation and parent-owner fence.
///
/// This opaque handoff check does not establish payload integrity. Consumers
/// decoding the run must use [`verified_private_run_config`] instead.
///
/// # Errors
/// Returns a value-free refusal when immutable data or binding identity differs.
pub(crate) fn verify_private_config_map_metadata(
    configmap: &Value,
    binding: &PrivateSweepChildBinding,
) -> Result<(), PrivateSweepChildError> {
    if configmap["immutable"] != true || !configmap["data"]["run_config.json"].is_string() {
        return Err(refusal(
            "private sweep child run ConfigMap must be immutable and carry run_config.json",
        ));
    }
    let annotations = &configmap["metadata"]["annotations"];
    let generation = binding.parent_generation.to_string();
    if annotations[private_annotations::RUN_DIGEST] != binding.run_digest
        || annotations[private_annotations::SWEEP_NAME] != binding.parent_name
        || annotations[private_annotations::SWEEP_UID] != binding.parent_uid
        || annotations[private_annotations::SWEEP_GENERATION].as_str() != Some(generation.as_str())
    {
        return Err(refusal(
            "private sweep child run ConfigMap identity does not match its child binding",
        ));
    }
    if !controlled_by_sweep(
        configmap.pointer("/metadata/ownerReferences"),
        &binding.parent_name,
        &binding.parent_uid,
    ) {
        return Err(refusal(
            "private sweep child run ConfigMap has no matching AIPerfSweep owner",
        ));
    }
    Ok(())
}

/// Return the exact private run bytes after checking the supplied child binding.
///
/// The raw bytes, not reserialized JSON, are hashed against the supplied child's
/// run digest. Adaptive summary callers additionally fence that child digest to
/// durable trial identity; this helper alone does not establish that fence.
/// Duplicate keys are refused before any filename-only projection is decoded.
///
/// # Errors
/// Returns a value-free refusal for metadata, size, digest or JSON-key ambiguity.
pub fn verified_private_run_config<'a>(
    configmap: &'a Value,
    binding: &PrivateSweepChildBinding,
) -> Result<&'a str, PrivateSweepChildError> {
    use sha2::{Digest, Sha256};
    verify_private_config_map_metadata(configmap, binding)?;
    let raw = configmap["data"]["run_config.json"]
        .as_str()
        .ok_or_else(|| refusal("private sweep child run ConfigMap lacks canonical run"))?;
    // Matches the existing operator completion projection's ConfigMap bound.
    if raw.len() as u64 > CONFIGMAP_MAX_SIZE_BYTES {
        return Err(refusal(
            "private sweep child run ConfigMap payload exceeds the size bound",
        ));
    }
    if format!("sha256:{:x}", Sha256::digest(raw.as_bytes())) != binding.run_digest {
        return Err(refusal(
            "private sweep child run ConfigMap payload digest differs from its child binding",
        ));
    }
    if aiperf_core::model::exchange::redact::json_has_duplicate_keys(raw) {
        return Err(refusal(
            "private sweep child run ConfigMap payload has malformed or duplicate-key JSON",
        ));
    }
    Ok(raw)
}

/// Whether `owner_references` names the AIPerfSweep `name`/`uid` as controller.
fn controlled_by_sweep(owner_references: Option<&Value>, name: &str, uid: &str) -> bool {
    owner_references
        .and_then(Value::as_array)
        .is_some_and(|owners| {
            owners.iter().any(|owner| {
                owner["apiVersion"] == "aiperf.nvidia.com/v1alpha1"
                    && owner["kind"] == "AIPerfSweep"
                    && owner["name"] == name
                    && owner["uid"] == uid
                    && owner["controller"] == true
            })
        })
}

fn refusal(message: impl Into<String>) -> PrivateSweepChildError {
    PrivateSweepChildError(message.into())
}

/// A non-empty string annotation, or the verbatim Python refusal. The key is
/// one of this module's constants — never tenant content — so plain single
/// quotes render exactly what Python's `{key!r}` renders.
fn required_annotation(
    annotations: &serde_json::Map<String, Value>,
    key: &str,
) -> Result<String, PrivateSweepChildError> {
    annotations
        .get(key)
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| refusal(format!("private sweep child requires annotation '{key}'")))
}

/// An RFC 1123 DNS label; the Python regex additionally rejects non-ASCII
/// outright, so the byte-length bound and the character bound coincide.
fn dns_label(value: &str, field: &str) -> Result<String, PrivateSweepChildError> {
    if !is_dns_label(value) {
        return Err(refusal(format!(
            "private sweep child {field} must be a Kubernetes DNS label"
        )));
    }
    Ok(value.to_owned())
}

/// A decimal integer in `1..=maximum`.
///
/// Deliberate deviation: Python's `str.isdecimal` accepts non-ASCII decimal
/// digits ("٢", ARABIC-INDIC DIGIT TWO, parses as 2). These annotations are not
/// an authoring API — their only producer is
/// the native sweep role, which emits ASCII decimal — so an exotic digit is
/// pathological untrusted control input and this port fails closed on it.
/// An out-of-i64 value lands in the range refusal, matching Python's
/// arbitrary-precision `int` followed by the range check.
fn positive_decimal(value: &str, field: &str, maximum: i64) -> Result<i64, PrivateSweepChildError> {
    if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
        return Err(refusal(format!(
            "private sweep child {field} must be a decimal integer"
        )));
    }
    value
        .parse::<i64>()
        .ok()
        .filter(|parsed| (1..=maximum).contains(parsed))
        .ok_or_else(|| {
            refusal(format!(
                "private sweep child {field} must be between 1 and {maximum}"
            ))
        })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const DIGEST: &str = "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

    fn child_body() -> Value {
        json!({
            "metadata": {
                "name": "tuning-0000",
                "namespace": "bench",
                "annotations": {
                    "aiperf.nvidia.com/private-sweep-child": "v1",
                    "aiperf.nvidia.com/private-run-config": "aiperf-tuning-0000-config",
                    "aiperf.nvidia.com/private-run-digest": DIGEST,
                    "aiperf.nvidia.com/private-sweep-name": "tuning",
                    "aiperf.nvidia.com/private-sweep-uid": "sweep-uid",
                    "aiperf.nvidia.com/private-sweep-generation": "7",
                    "aiperf.nvidia.com/private-worker-replicas": "3",
                    "aiperf.nvidia.com/private-total-workers": "20",
                    "aiperf.nvidia.com/private-remote-dataset": "false",
                },
                "ownerReferences": [{
                    "apiVersion": "aiperf.nvidia.com/v1alpha1",
                    "kind": "AIPerfSweep",
                    "name": "tuning",
                    "uid": "sweep-uid",
                    "controller": true,
                }],
            },
            "spec": {"benchmark": {}},
        })
    }

    fn bound_config(raw: &str) -> (Value, PrivateSweepChildBinding) {
        use sha2::{Digest, Sha256};
        let mut child = child_body();
        child["metadata"]["annotations"][private_annotations::RUN_DIGEST] =
            json!(format!("sha256:{:x}", Sha256::digest(raw.as_bytes())));
        let binding = private_sweep_child_binding(&child).unwrap().unwrap();
        let config = json!({
            "immutable": true,
            "metadata": {
                "name": binding.run_config_name,
                "annotations": child["metadata"]["annotations"],
                "ownerReferences": child["metadata"]["ownerReferences"],
            },
            "data": {"run_config.json": raw},
        });
        (config, binding)
    }

    #[test]
    fn private_payload_checks_exact_bytes_and_the_durable_binding() {
        use sha2::{Digest, Sha256};
        let raw = r#"{"projection":{"run":{"cfg":{"artifacts":{"export_stem":"my bench λ"}}}}}"#;
        let (config, binding) = bound_config(raw);
        assert_eq!(verified_private_run_config(&config, &binding).unwrap(), raw);
        for mutation in [
            "owner",
            "immutable",
            "generation",
            "bytes",
            "rehashed-bytes",
            "parent-name",
            "parent-uid",
            "controller",
            "owner-kind",
            "owner-api-version",
            "missing-run",
            "non-string-run",
            "missing-immutable",
        ] {
            let mut changed = config.clone();
            match mutation {
                "owner" => changed["metadata"]["ownerReferences"][0]["uid"] = json!("foreign"),
                "immutable" => changed["immutable"] = json!(false),
                "generation" => {
                    changed["metadata"]["annotations"][private_annotations::SWEEP_GENERATION] =
                        json!("8")
                }
                "parent-name" => {
                    changed["metadata"]["annotations"][private_annotations::SWEEP_NAME] =
                        json!("foreign")
                }
                "parent-uid" => {
                    changed["metadata"]["annotations"][private_annotations::SWEEP_UID] =
                        json!("foreign")
                }
                "controller" => {
                    changed["metadata"]["ownerReferences"][0]["controller"] = json!(false)
                }
                "owner-kind" => {
                    changed["metadata"]["ownerReferences"][0]["kind"] = json!("AIPerfJob")
                }
                "owner-api-version" => {
                    changed["metadata"]["ownerReferences"][0]["apiVersion"] = json!("v1")
                }
                "missing-run" => {
                    changed["data"]
                        .as_object_mut()
                        .unwrap()
                        .remove("run_config.json");
                }
                "non-string-run" => changed["data"]["run_config.json"] = json!(123),
                "missing-immutable" => {
                    changed.as_object_mut().unwrap().remove("immutable");
                }
                "bytes" => changed["data"]["run_config.json"] = json!(format!("{raw}\n")),
                "rehashed-bytes" => {
                    let changed_raw = format!("{raw}\n");
                    changed["data"]["run_config.json"] = json!(changed_raw);
                    changed["metadata"]["annotations"][private_annotations::RUN_DIGEST] = json!(
                        format!("sha256:{:x}", Sha256::digest(changed_raw.as_bytes()))
                    );
                }
                _ => panic!("unexpected payload mutation {mutation}"),
            }
            assert!(
                verified_private_run_config(&changed, &binding).is_err(),
                "{mutation}"
            );
        }
        // A replacement ConfigMap with the same semantic identity is accepted;
        // its incidental Kubernetes UID is not a new trial identity.
        let mut replacement = config;
        replacement["metadata"]["uid"] = json!("replacement-config-uid");
        assert_eq!(
            verified_private_run_config(&replacement, &binding).unwrap(),
            raw
        );
    }

    #[test]
    fn private_payload_refuses_duplicate_keys_and_oversized_bytes() {
        let boundary = format!("{{{}}}", " ".repeat(1_048_574));
        assert_eq!(boundary.len(), 1_048_576);
        let (config, binding) = bound_config(&boundary);
        assert_eq!(
            verified_private_run_config(&config, &binding).unwrap(),
            boundary
        );
        for raw in [
            r#"{"cfg":{},"cfg":{}}"#.to_owned(),
            r#"{"cfg": "#.to_owned(),
            " ".repeat(1_048_577),
        ] {
            let (config, binding) = bound_config(&raw);
            assert!(verified_private_run_config(&config, &binding).is_err());
        }
    }

    #[test]
    fn an_ordinary_job_has_no_binding() {
        assert_eq!(private_sweep_child_binding(&json!({})).unwrap(), None);
        assert_eq!(
            private_sweep_child_binding(&json!({"metadata": "not an object"})).unwrap(),
            None
        );
        assert_eq!(
            private_sweep_child_binding(&json!({"metadata": {"annotations": {}}})).unwrap(),
            None
        );
        // A non-string annotation map is not a marker.
        assert_eq!(
            private_sweep_child_binding(&json!({"metadata": {"annotations": "v1"}})).unwrap(),
            None
        );
    }

    /// The native controller-sizing class reaches the binding; an
    /// older child without it is `router`, and an unknown value is refused.
    #[test]
    fn controller_sizing_annotation_is_bound_strictly() {
        let binding = private_sweep_child_binding(&child_body()).unwrap().unwrap();
        assert!(!binding.controller_lowers_corpus);
        for (value, expected) in [("router", false), ("worker", true)] {
            let mut body = child_body();
            body["metadata"]["annotations"][PRIVATE_CONTROLLER_SIZING] = json!(value);
            let binding = private_sweep_child_binding(&body).unwrap().unwrap();
            assert_eq!(binding.controller_lowers_corpus, expected, "{value}");
        }
        for value in [json!("huge"), json!(true)] {
            let mut body = child_body();
            body["metadata"]["annotations"][PRIVATE_CONTROLLER_SIZING] = value;
            assert!(private_sweep_child_binding(&body).is_err());
        }
    }

    #[test]
    fn remote_dataset_annotation_is_bound_strictly() {
        for (value, expected) in [("true", true), ("false", false)] {
            let mut body = child_body();
            body["metadata"]["annotations"][private_annotations::REMOTE_DATASET] = json!(value);
            let binding = private_sweep_child_binding(&body).unwrap().unwrap();
            assert_eq!(binding.remote_dataset, expected, "{value}");
        }
        for value in [json!("1"), json!("TRUE"), json!("yes")] {
            let mut body = child_body();
            body["metadata"]["annotations"][private_annotations::REMOTE_DATASET] = value;
            assert_eq!(
                private_sweep_child_binding(&body).unwrap_err().to_string(),
                "private sweep child remote dataset must be \"true\" or \"false\""
            );
        }
        // Annotation values are strings; a non-string value is no annotation.
        let mut body = child_body();
        body["metadata"]["annotations"][private_annotations::REMOTE_DATASET] = json!(true);
        assert_eq!(
            private_sweep_child_binding(&body).unwrap_err().to_string(),
            format!(
                "private sweep child requires annotation '{}'",
                private_annotations::REMOTE_DATASET
            )
        );
    }

    #[test]
    fn the_binding_is_identity_bound_and_opaque() {
        let binding = private_sweep_child_binding(&child_body()).unwrap().unwrap();
        assert_eq!(binding.run_config_name, "aiperf-tuning-0000-config");
        assert_eq!(binding.run_digest, DIGEST);
        assert_eq!(binding.parent_name, "tuning");
        assert_eq!(binding.parent_uid, "sweep-uid");
        assert_eq!(binding.parent_generation, 7);
        assert_eq!(binding.worker_replicas, 3);
        assert_eq!(binding.total_workers, 20);
    }

    #[test]
    fn the_marker_must_be_exactly_v1() {
        let mut body = child_body();
        body["metadata"]["annotations"]["aiperf.nvidia.com/private-sweep-child"] = json!("v2");
        assert_eq!(
            private_sweep_child_binding(&body).unwrap_err().to_string(),
            "private sweep child marker must be exactly 'v1'"
        );
        // A non-string marker is not "v1".
        body["metadata"]["annotations"]["aiperf.nvidia.com/private-sweep-child"] = json!(1);
        assert!(private_sweep_child_binding(&body).is_err());
    }

    #[test]
    fn every_required_annotation_is_named_in_its_refusal() {
        for key in [
            "aiperf.nvidia.com/private-run-config",
            "aiperf.nvidia.com/private-run-digest",
            "aiperf.nvidia.com/private-sweep-name",
            "aiperf.nvidia.com/private-sweep-uid",
            "aiperf.nvidia.com/private-sweep-generation",
            "aiperf.nvidia.com/private-worker-replicas",
            "aiperf.nvidia.com/private-total-workers",
            private_annotations::REMOTE_DATASET,
        ] {
            let mut body = child_body();
            body["metadata"]["annotations"]
                .as_object_mut()
                .unwrap()
                .remove(key);
            assert_eq!(
                private_sweep_child_binding(&body).unwrap_err().to_string(),
                format!("private sweep child requires annotation '{key}'")
            );
            let mut body = child_body();
            body["metadata"]["annotations"][key] = json!("");
            assert_eq!(
                private_sweep_child_binding(&body).unwrap_err().to_string(),
                format!("private sweep child requires annotation '{key}'")
            );
        }
    }

    #[test]
    fn dns_label_fields_refuse_non_labels() {
        let mut body = child_body();
        body["metadata"]["annotations"]["aiperf.nvidia.com/private-run-config"] =
            json!("Not_A_Label");
        assert_eq!(
            private_sweep_child_binding(&body).unwrap_err().to_string(),
            "private sweep child run ConfigMap name must be a Kubernetes DNS label"
        );
        let mut body = child_body();
        body["metadata"]["annotations"]["aiperf.nvidia.com/private-sweep-name"] =
            json!(&"a".repeat(64));
        assert_eq!(
            private_sweep_child_binding(&body).unwrap_err().to_string(),
            "private sweep child parent name must be a Kubernetes DNS label"
        );
    }

    #[test]
    fn the_run_digest_must_be_a_sha256_digest() {
        for bad in ["nothex", "sha256:ABC", "sha256:"] {
            let mut body = child_body();
            body["metadata"]["annotations"]["aiperf.nvidia.com/private-run-digest"] = json!(bad);
            assert_eq!(
                private_sweep_child_binding(&body).unwrap_err().to_string(),
                "private sweep child run digest must be a sha256 digest"
            );
        }
        // Uppercase hex is outside the pattern.
        let mut body = child_body();
        body["metadata"]["annotations"]["aiperf.nvidia.com/private-run-digest"] =
            json!(DIGEST.to_uppercase());
        assert!(private_sweep_child_binding(&body).is_err());
    }

    #[test]
    fn decimal_fields_refuse_non_decimals_and_out_of_range() {
        let mut body = child_body();
        body["metadata"]["annotations"]["aiperf.nvidia.com/private-sweep-generation"] =
            json!("3.0");
        assert_eq!(
            private_sweep_child_binding(&body).unwrap_err().to_string(),
            "private sweep child parent generation must be a decimal integer"
        );
        let mut body = child_body();
        body["metadata"]["annotations"]["aiperf.nvidia.com/private-sweep-generation"] = json!("0");
        assert_eq!(
            private_sweep_child_binding(&body).unwrap_err().to_string(),
            "private sweep child parent generation must be between 1 and 9223372036854775807"
        );
        // Beyond i64: a valid decimal that overflows lands in the range
        // refusal, as Python's arbitrary-precision int does.
        let mut body = child_body();
        body["metadata"]["annotations"]["aiperf.nvidia.com/private-sweep-generation"] =
            json!("99999999999999999999999999");
        assert_eq!(
            private_sweep_child_binding(&body).unwrap_err().to_string(),
            "private sweep child parent generation must be between 1 and 9223372036854775807"
        );
        let mut body = child_body();
        body["metadata"]["annotations"]["aiperf.nvidia.com/private-worker-replicas"] =
            json!("10001");
        assert_eq!(
            private_sweep_child_binding(&body).unwrap_err().to_string(),
            "private sweep child worker replicas must be between 1 and 10000"
        );
        let mut body = child_body();
        body["metadata"]["annotations"]["aiperf.nvidia.com/private-total-workers"] =
            json!("4294967296");
        assert_eq!(
            private_sweep_child_binding(&body).unwrap_err().to_string(),
            "private sweep child total workers must be between 1 and 4294967295"
        );
    }

    #[test]
    fn decimal_fields_refuse_non_ascii_digits() {
        // The deliberate deviation positive_decimal documents: Python's
        // isdecimal/int accepts "٢" (U+0662, ARABIC-INDIC DIGIT TWO) as 2; the
        // native publisher emits ASCII only, so the fence fails closed.
        let mut body = child_body();
        body["metadata"]["annotations"]["aiperf.nvidia.com/private-worker-replicas"] =
            json!("\u{0662}");
        assert_eq!(
            private_sweep_child_binding(&body).unwrap_err().to_string(),
            "private sweep child worker replicas must be a decimal integer"
        );
    }

    #[test]
    fn the_child_must_prove_its_parent_owner() {
        let mut replaced = child_body();
        replaced["metadata"]["ownerReferences"][0]["uid"] = json!("replacement-uid");
        assert_eq!(
            private_sweep_child_binding(&replaced)
                .unwrap_err()
                .to_string(),
            "private sweep child has no matching parent owner reference"
        );
        let mut foreign_kind = child_body();
        foreign_kind["metadata"]["ownerReferences"][0]["kind"] = json!("AIPerfJob");
        assert!(private_sweep_child_binding(&foreign_kind).is_err());
        let mut not_controller = child_body();
        not_controller["metadata"]["ownerReferences"][0]["controller"] = json!(false);
        assert!(private_sweep_child_binding(&not_controller).is_err());
        let mut no_owners = child_body();
        no_owners["metadata"]
            .as_object_mut()
            .unwrap()
            .remove("ownerReferences");
        assert!(private_sweep_child_binding(&no_owners).is_err());
    }
}
