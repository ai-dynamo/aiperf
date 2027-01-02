// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The per-run bootstrap Secret: one atomic, immutable handoff shared by the
//! create and sweep paths.
//!
//! Port of the bootstrap half of the Python AIPerf `role_material` module
//! (`ensure_run_bootstrap_secret` and `selected_trust`). One immutable Secret
//! carries the controller and worker projections of the same run identity,
//! PSK, and independent artifact certificate; only the controller projection
//! contains the TLS private key, and kubelet key projection — not an
//! application convention — keeps that key out of every worker pod.
//!
//! The mint itself is the sequence the sweep path already uses
//! (`aiperf::kube`): `PrivateBootstrapMaterial::generate` +
//! `ArtifactTlsIdentity::generate` + `with_artifact_identity` +
//! `encode_private`, published through
//! [`crate::operator::objects::secret::bootstrap_run_secret`]. What this module
//! adds is the *retry custody*: a create that meets a **409** re-reads the
//! existing Secret and adopts it only when the strict re-verification proves
//! it belongs to this exact run incarnation — a retry never remints one half
//! of a live controller/worker pair, changes a key in place, or adopts a
//! foreign Secret.
//!
//! # Error kinds
//!
//! The three [`BootstrapError`] kinds are mapped differently by the two call
//! sites (the ordinary create path and the private sweep child path), so the
//! enum exists to keep them distinguishable rather than to be handled
//! uniformly: `Bounds` is a deterministic contract violation, `Conflict` is
//! the 409 re-verification refusing adoption, and `Api` is an apiserver or
//! transport failure.

use crate::operator::engine::{client::api_error, error::EngineError};
use crate::operator::objects::placement::PodTemplateConfig;
use crate::operator::objects::secret::bootstrap_run_secret;
use aiperf_core::kubernetes_contracts::vocabulary::bootstrap as bootstrap_labels;
use aiperf_core::protocol::controller::PrivateBootstrapMaterial;
use aiperf_core::protocol::controller::join::projection::LocalSecretSlots;
use aiperf_core::protocol::controller::join::{DISTRIBUTED_TRUST_ENV, TrustMode};
use aiperf_core::protocol::controller::{ARTIFACT_TLS_SERVER_NAME, ArtifactTlsIdentity};
use base64::{Engine as _, engine::general_purpose::GeneralPurpose};
use kube::api::{ApiResource, DynamicObject, PostParams};
use kube::core::GroupVersionKind;
use serde_json::{Map, Value};
use sha2::{Digest as _, Sha256};
use x509_parser::oid_registry::OID_KEY_TYPE_EC_PUBLIC_KEY;
use x509_parser::prelude::{FromDer as _, GeneralName, X509Certificate};

use crate::operator::handlers::context::HandlerContext;

/// Python's `base64.b64decode(..., validate=True)`: the standard alphabet with canonical
/// padding, tolerating nonzero unused trailing bits, which Python discards.
/// The default `general_purpose::STANDARD` engine rejects them, which would
/// permanently refuse a Secret Python accepts; the decoded bytes are
/// identical either way, and this config's encoding is the canonical one.
const B64: GeneralPurpose = GeneralPurpose::new(
    &base64::alphabet::STANDARD,
    base64::engine::general_purpose::PAD.with_decode_allow_trailing_bits(true),
);

/// A bootstrap-Secret failure whose kind the caller maps per path.
#[derive(Debug, thiserror::Error)]
pub enum BootstrapError {
    /// A deterministic bounds violation a retry cannot fix: the trust
    /// selection, the slot encoding, or the Secret data limit.
    #[error("{0}")]
    Bounds(String),
    /// The 409 re-verification failed: the existing Secret does not belong to
    /// this run incarnation.
    #[error("{0}")]
    Conflict(String),
    /// An apiserver or transport failure.
    #[error(transparent)]
    Api(#[from] EngineError),
}

/// Select the exact public trust mode from authored pod env, never from the
/// operator's own environment.
///
/// Port of the Python `selected_trust`. An absent
/// `AIPERF_DISTRIBUTED_TRUST` entry defaults to [`TrustMode::Token`]; anything
/// else must be exactly one literal `token` or `mac` entry, or the selection
/// is refused.
///
/// # Errors
///
/// [`BootstrapError::Bounds`] — `"distributed trust must be one literal token
/// or mac mode"` when more than one entry exists or the literal is outside
/// `{token, mac}` (including an indirect-only entry, whose `value` is
/// absent), and `"distributed trust cannot be indirect"` when the single
/// literal entry also carries `valueFrom`.
pub fn selected_trust(environment: &[Value]) -> Result<TrustMode, BootstrapError> {
    let modes: Vec<&Value> = environment
        .iter()
        .filter(|item| item.get("name").and_then(Value::as_str) == Some(DISTRIBUTED_TRUST_ENV))
        .collect();
    if modes.is_empty() {
        return Ok(TrustMode::Token);
    }
    let value = modes[0].get("value").and_then(Value::as_str);
    if modes.len() != 1 || !matches!(value, Some("token" | "mac")) {
        return Err(BootstrapError::Bounds(
            "distributed trust must be one literal token or mac mode".to_owned(),
        ));
    }
    // Key presence, not truthiness: an explicit `"valueFrom": null` is still
    // an indirect entry.
    if modes[0].get("valueFrom").is_some() {
        return Err(BootstrapError::Bounds(
            "distributed trust cannot be indirect".to_owned(),
        ));
    }
    Ok(if value == Some("mac") {
        TrustMode::Mac
    } else {
        TrustMode::Token
    })
}

/// A denied tenant Secret read is a deterministic RBAC/authorization failure,
/// not a transient watch miss that should retry forever.
fn independent_slot_secret_read_error(error: kube::Error) -> BootstrapError {
    match error {
        kube::Error::Api(status) if matches!(status.code, 401 | 403) => {
            BootstrapError::Bounds("independent slot Secret read is forbidden".into())
        }
        other => BootstrapError::Api(api_error(other)),
    }
}

/// Read the tenant's independent slot payload through its authorized Secret.
async fn independent_slots_from_pod_template(
    ctx: &HandlerContext,
    namespace: &str,
    pod_template: &PodTemplateConfig,
) -> Result<LocalSecretSlots, BootstrapError> {
    let mut entries = pod_template.env.iter().filter(|entry| {
        entry.get("name").and_then(Value::as_str) == Some("AIPERF_INJECTED_SECRET_SLOTS")
    });
    let Some(entry) = entries.next() else {
        return Ok(LocalSecretSlots::default());
    };
    if entries.next().is_some() {
        return Err(BootstrapError::Bounds(
            "independent slot Secret reference must be unique".into(),
        ));
    }
    let name = entry
        .pointer("/valueFrom/secretKeyRef/name")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| BootstrapError::Bounds("independent slot Secret name is required".into()))?;
    let key = entry
        .pointer("/valueFrom/secretKeyRef/key")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| BootstrapError::Bounds("independent slot Secret key is required".into()))?;
    if entry
        .pointer("/valueFrom/secretKeyRef/optional")
        .and_then(Value::as_bool)
        == Some(true)
    {
        return Err(BootstrapError::Bounds(
            "independent slot Secret reference must not be optional".into(),
        ));
    }
    let Some(secret) = secrets_api(ctx, namespace)
        .get_opt(name)
        .await
        .map_err(independent_slot_secret_read_error)?
    else {
        return Err(BootstrapError::Bounds(
            "independent slot Secret is missing".into(),
        ));
    };
    let encoded = secret.data["data"][key]
        .as_str()
        .ok_or_else(|| BootstrapError::Bounds("independent slot Secret key is missing".into()))?;
    let bytes = B64.decode(encoded).map_err(|error| {
        BootstrapError::Bounds(format!(
            "independent slot Secret is not valid base64: {error}"
        ))
    })?;
    LocalSecretSlots::decode_private(&bytes).map_err(bounds)
}

/// Inputs for one immutable run-Secret mint or exact-incarnation adoption.
pub struct RunBootstrapSecretRequest<'a> {
    /// Tenant namespace containing the workload Secret.
    pub namespace: &'a str,
    /// Run identifier retained in Secret labels and ownership metadata.
    pub run_id: &'a str,
    /// Name of the run's immutable bootstrap Secret.
    pub secret_name: &'a str,
    /// Owner reference binding the Secret to this exact run incarnation.
    pub owner_reference: &'a Value,
    /// Encoded controller execution slots, including dataset credentials.
    pub execution_slots: &'a [u8],
    /// Join trust mode used to derive controller and worker material.
    pub trust: TrustMode,
    /// Tenant pod template containing independent Secret references.
    pub pod_template: &'a PodTemplateConfig,
}

/// Create one atomic immutable run Secret, reusing only its exact CR
/// incarnation.
///
/// Port of the Python `ensure_run_bootstrap_secret`. On a 409 the
/// existing Secret is re-read and adopted only when the strict
/// re-verification (metadata, projections, private cert/key identity, slots,
/// trust, and content hashes) proves it belongs to this run; otherwise a
/// [`BootstrapError::Conflict`] with one of the four distinct refusal
/// messages. Returns the manifest that was created — or, on the adopt path,
/// the verified existing Secret body, which is the run material actually
/// live in the cluster (every mint is unique, so a re-minted manifest never
/// describes the adopted Secret's bytes).
///
/// The manifest carries `aiperf.nvidia.com/job-id`, exactly as the Python
/// call sites pass it: both pass
/// `labels={"aiperf.nvidia.com/job-id": name}` with `run_id=name`, so this
/// port derives the label from `run_id` and needs no `labels` parameter. The
/// label is part of the Secret's identity contract: the reconciler and
/// surviving native tooling validate Secrets by these keys, and the 409
/// re-verification compares labels, so a
/// Secret missing it is another incarnation, never adopted.
///
/// # Errors
///
/// [`BootstrapError::Bounds`] for mint/encoding/limit violations,
/// [`BootstrapError::Conflict`] for a failed 409 re-verification, and
/// [`BootstrapError::Api`] for apiserver or transport failures.
pub async fn ensure_run_bootstrap_secret(
    ctx: &HandlerContext,
    request: RunBootstrapSecretRequest<'_>,
) -> Result<Value, BootstrapError> {
    let RunBootstrapSecretRequest {
        namespace,
        run_id,
        secret_name,
        owner_reference,
        execution_slots,
        trust,
        pod_template,
    } = request;
    let api = secrets_api(ctx, namespace);
    let existing = match api.get(secret_name).await {
        Ok(existing) => Some(serde_json::to_value(existing).map_err(|error| {
            BootstrapError::Api(EngineError::Transport(format!(
                "bootstrap Secret body does not re-encode: {error}"
            )))
        })?),
        Err(kube::Error::Api(status)) if status.code == 404 => None,
        Err(error) => return Err(BootstrapError::Api(api_error(error))),
    };
    // Adoption authenticates the immutable material already in the cluster;
    // tenant Secret rotation or deletion must not change an existing run.
    let independent = if existing.is_some() {
        LocalSecretSlots::default()
    } else {
        independent_slots_from_pod_template(ctx, namespace, pod_template)
            .await?
            .without_dataset_credentials()
    };
    let slots = LocalSecretSlots::decode_private(execution_slots).map_err(bounds)?;
    let identity = ArtifactTlsIdentity::generate()
        .map_err(|error| BootstrapError::Bounds(error.to_string()))?;
    let material = PrivateBootstrapMaterial::generate(trust, slots)
        .and_then(|material| material.with_artifact_identity(&identity))
        .map_err(bounds)?;
    let controller = material.encode_private().map_err(bounds)?;
    let worker = material
        .for_worker(
            material
                .execution_slots()
                .without_dataset_credentials()
                .union(&independent),
        )
        .and_then(|worker| worker.encode_private())
        .map_err(bounds)?;
    if controller.len() + worker.len() > 1_048_576 {
        return Err(BootstrapError::Bounds(
            "private run Secret exceeds Kubernetes data limit".to_owned(),
        ));
    }
    let sha256_hex = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
    // Python's call sites pass labels={"aiperf.nvidia.com/job-id": name} with
    // run_id=name; the label is part of the Secret's identity contract.
    let mut labels = Map::new();
    labels.insert(
        aiperf_core::kubernetes_contracts::vocabulary::labels::JOB_ID.to_owned(),
        Value::String(run_id.to_owned()),
    );
    let manifest = bootstrap_run_secret(
        secret_name,
        namespace,
        run_id,
        &B64.encode(&controller),
        &B64.encode(&worker),
        &sha256_hex(&controller),
        &sha256_hex(&worker),
        owner_reference,
        &labels,
    );

    if let Some(existing) = existing {
        verify_existing_bootstrap_secret(&existing, &manifest, execution_slots, trust)?;
        return Ok(existing);
    }
    let object = serde_json::from_value::<DynamicObject>(manifest.clone()).map_err(|error| {
        BootstrapError::Api(EngineError::Transport(format!(
            "bootstrap Secret manifest does not decode: {error}"
        )))
    })?;
    match api.create(&PostParams::default(), &object).await {
        Ok(_) => return Ok(manifest),
        Err(error) => {
            if !matches!(&error, kube::Error::Api(status) if status.code == 409) {
                return Err(BootstrapError::Api(api_error(error)));
            }
        }
    }
    let existing = api
        .get(secret_name)
        .await
        .map_err(|error| BootstrapError::Api(api_error(error)))?;
    let existing = serde_json::to_value(existing).map_err(|error| {
        BootstrapError::Api(EngineError::Transport(format!(
            "bootstrap Secret body does not re-encode: {error}"
        )))
    })?;
    verify_existing_bootstrap_secret(&existing, &manifest, execution_slots, trust)?;
    Ok(existing)
}

/// The strict 409 re-verification. Adopt only
/// when every check passes; the four refusal messages are user-visible and
/// distinct on purpose.
fn verify_existing_bootstrap_secret(
    existing: &Value,
    manifest: &Value,
    execution_slots: &[u8],
    trust: TrustMode,
) -> Result<(), BootstrapError> {
    let metadata = &existing["metadata"];
    let desired = &manifest["metadata"];
    if existing.get("immutable") != Some(&Value::Bool(true))
        || metadata.get("name") != desired.get("name")
        || metadata.get("namespace") != desired.get("namespace")
        || metadata.get("labels") != desired.get("labels")
        || metadata.get("ownerReferences") != desired.get("ownerReferences")
    {
        return Err(BootstrapError::Conflict(
            "private run Secret belongs to another incarnation".to_owned(),
        ));
    }
    let data = &existing["data"];
    let keys_ok = data.as_object().is_some_and(|data| {
        data.len() == 2 && data.contains_key("controller") && data.contains_key("worker")
    });
    if !keys_ok {
        return Err(BootstrapError::Conflict(
            "private run Secret has unexpected projections".to_owned(),
        ));
    }
    // A decode or framing failure is "invalid material"; a decoded Secret
    // whose content does not match is "does not match the current run".
    let verified = (|| -> Option<(Vec<u8>, Vec<u8>, bool)> {
        let controller_bytes = B64.decode(data["controller"].as_str()?).ok()?;
        let worker_bytes = B64.decode(data["worker"].as_str()?).ok()?;
        let controller = PrivateBootstrapMaterial::decode_private(&controller_bytes).ok()?;
        let worker = PrivateBootstrapMaterial::decode_private(&worker_bytes).ok()?;
        // Compared as RAW framed bytes, not as decoded-and-re-encoded slots.
        // `PrivateBootstrapMaterial` parses its slots into a map on decode, so
        // re-encoding compares canonical bytes against the requested ones and
        // accepts a Secret whose framing differs only in whitespace or key
        // order — where Python compares the stored bytes directly.
        let slots_match = aiperf_core::protocol::controller::raw_execution_slots(&controller_bytes)
            .ok()?
            == execution_slots;
        let worker_roundtrip = worker.encode_private().ok()?;
        let expected_worker = controller
            .for_worker(
                controller
                    .execution_slots()
                    .without_dataset_credentials()
                    .union(&worker.execution_slots().without_dataset_credentials()),
            )
            .ok()?
            .encode_private()
            .ok()?;
        let matching = controller.trust() == trust
            && slots_match
            && !controller.artifact_private_key().is_empty()
            && !controller.artifact_certificate().is_empty()
            && worker_roundtrip == expected_worker
            && valid_artifact_identity(
                controller.artifact_certificate(),
                controller.artifact_private_key(),
            );
        Some((controller_bytes, worker_bytes, matching))
    })();
    let Some((controller_bytes, worker_bytes, mut matching)) = verified else {
        return Err(BootstrapError::Conflict(
            "private run Secret has invalid material".to_owned(),
        ));
    };
    let annotations = existing
        .pointer("/metadata/annotations")
        .and_then(Value::as_object);
    for (key, bytes) in [("controller", &controller_bytes), ("worker", &worker_bytes)] {
        let expected = format!("{:x}", Sha256::digest(bytes));
        matching &= annotations
            .and_then(|annotations| {
                annotations.get(format!("{}{key}", bootstrap_labels::SHA256_PREFIX).as_str())
            })
            .and_then(Value::as_str)
            == Some(expected.as_str());
    }
    if !matching {
        return Err(BootstrapError::Conflict(
            "private run Secret does not match the current run".to_owned(),
        ));
    }
    Ok(())
}

/// The Python `_valid_artifact_identity`: the retained pin and the controller
/// key must be one usable artifact identity.
///
/// [`ArtifactTlsIdentity::from_private`] proves the key parses and pairs with
/// the certificate (rustls rejects a mismatched `with_single_cert`). The
/// X.509 parse then requires what the pairing cannot say: the certificate's
/// public key is EC (with the pairing proof, that is the Python
/// `isinstance(key, EllipticCurvePrivateKey)` check) and the certificate
/// carries the artifact DNS SAN. Never fails loudly — Python returns `False`.
fn valid_artifact_identity(certificate_der: &[u8], private_key_der: &[u8]) -> bool {
    if ArtifactTlsIdentity::from_private(certificate_der, private_key_der).is_err() {
        return false;
    }
    let Ok((remainder, certificate)) = X509Certificate::from_der(certificate_der) else {
        return false;
    };
    if !remainder.is_empty() {
        return false;
    }
    if certificate.public_key().algorithm.algorithm != OID_KEY_TYPE_EC_PUBLIC_KEY {
        return false;
    }
    let Ok(Some(san)) = certificate.subject_alternative_name() else {
        return false;
    };
    san.value
        .general_names
        .iter()
        .any(|name| matches!(name, GeneralName::DNSName(dns) if *dns == ARTIFACT_TLS_SERVER_NAME))
}

/// Map a native-material rejection to the bounds vocabulary. Python's
/// `PrivateRunMaterial.encode` raises `"private run material exceeds its
/// bound"` for an over-limit field; the remaining join rejections are closed,
/// content-free strings already.
fn bounds(error: aiperf_core::protocol::controller::join::JoinRejection) -> BootstrapError {
    match error {
        aiperf_core::protocol::controller::join::JoinRejection::Limit => {
            BootstrapError::Bounds("private run material exceeds its bound".to_owned())
        }
        other => BootstrapError::Bounds(other.to_string()),
    }
}

fn secrets_api(ctx: &HandlerContext, namespace: &str) -> kube::Api<DynamicObject> {
    let resource =
        ApiResource::from_gvk_with_plural(&GroupVersionKind::gvk("", "v1", "Secret"), "secrets");
    kube::Api::namespaced_with(ctx.client().clone(), namespace, &resource)
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::engine::general_purpose::STANDARD;

    #[test]
    fn b64_decode_tolerates_nonzero_trailing_bits_as_python_does() {
        // Python's base64.b64decode(..., validate=True) discards the unused
        // trailing bits: "aGl=" decodes to b"hi" even though 'l' sets a bit
        // the payload does not use. The strict
        // STANDARD engine rejects that spelling with InvalidLastSymbol.
        assert_eq!(B64.decode("aGl=").unwrap(), b"hi");
        assert!(STANDARD.decode("aGl=").is_err());
        // Padding and the alphabet stay strict, as validate=True requires.
        assert!(B64.decode("aGl").is_err());
        assert!(B64.decode("aG!=").is_err());
    }

    #[test]
    fn forbidden_independent_slot_secret_is_permanent() {
        let error =
            independent_slot_secret_read_error(kube::Error::Api(kube::core::ErrorResponse {
                status: "Failure".into(),
                message: "forbidden".into(),
                reason: "Forbidden".into(),
                code: 403,
            }));
        assert!(matches!(error, BootstrapError::Bounds(_)));
    }

    fn owner() -> Value {
        serde_json::json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1",
            "kind": "AIPerfJob",
            "name": "job",
            "uid": "uid",
            "controller": true,
            "blockOwnerDeletion": true,
        })
    }

    /// Mint one real material and build the manifest exactly as the create
    /// path does, returning (manifest, decoded controller bytes, worker
    /// bytes).
    fn minted_manifest(slots: &[u8], trust: TrustMode) -> (Value, Vec<u8>, Vec<u8>) {
        let slots = LocalSecretSlots::decode_private(slots).unwrap();
        let identity = ArtifactTlsIdentity::generate().unwrap();
        let material = PrivateBootstrapMaterial::generate(trust, slots)
            .unwrap()
            .with_artifact_identity(&identity)
            .unwrap();
        let controller = material.encode_private().unwrap();
        let worker = material
            .for_worker(material.execution_slots().without_dataset_credentials())
            .unwrap()
            .encode_private()
            .unwrap();
        let sha256_hex = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        // The same label map the production path derives from run_id.
        let mut labels = Map::new();
        labels.insert(
            aiperf_core::kubernetes_contracts::vocabulary::labels::JOB_ID.to_owned(),
            Value::String("job".to_owned()),
        );
        let manifest = bootstrap_run_secret(
            "job-bootstrap",
            "bench",
            "job",
            &STANDARD.encode(&controller),
            &STANDARD.encode(&worker),
            &sha256_hex(&controller),
            &sha256_hex(&worker),
            &owner(),
            &labels,
        );
        (manifest, controller, worker)
    }

    #[test]
    fn selected_trust_defaults_to_token_and_accepts_one_literal() {
        assert_eq!(selected_trust(&[]).unwrap(), TrustMode::Token);
        assert_eq!(
            selected_trust(&[serde_json::json!({"name": DISTRIBUTED_TRUST_ENV, "value": "mac"})])
                .unwrap(),
            TrustMode::Mac
        );
        assert_eq!(
            selected_trust(&[serde_json::json!({"name": DISTRIBUTED_TRUST_ENV, "value": "token"})])
                .unwrap(),
            TrustMode::Token
        );
        // Unrelated entries are ignored.
        assert_eq!(
            selected_trust(&[serde_json::json!({"name": "OTHER", "value": "mac"})]).unwrap(),
            TrustMode::Token
        );
    }

    #[test]
    fn selected_trust_refuses_duplicates_bad_literals_and_indirection() {
        let one_literal = || serde_json::json!({"name": DISTRIBUTED_TRUST_ENV, "value": "token"});
        for environment in [
            vec![one_literal(), one_literal()],
            vec![serde_json::json!({"name": DISTRIBUTED_TRUST_ENV, "value": "MAC"})],
            vec![serde_json::json!({"name": DISTRIBUTED_TRUST_ENV, "value": "token "})],
            vec![serde_json::json!({"name": DISTRIBUTED_TRUST_ENV, "value": ""})],
            // An indirect-only entry has no literal value, so it hits the
            // literal check first (Python's check order).
            vec![
                serde_json::json!({"name": DISTRIBUTED_TRUST_ENV, "valueFrom": {"secretKeyRef": {"name": "s", "key": "k"}}}),
            ],
        ] {
            assert_eq!(
                selected_trust(&environment).unwrap_err().to_string(),
                "distributed trust must be one literal token or mac mode",
                "{environment:?}"
            );
        }
        // A literal entry that ALSO carries valueFrom is refused as indirect.
        assert_eq!(
            selected_trust(&[serde_json::json!({
                "name": DISTRIBUTED_TRUST_ENV,
                "value": "mac",
                "valueFrom": {"secretKeyRef": {"name": "s", "key": "k"}},
            })])
            .unwrap_err()
            .to_string(),
            "distributed trust cannot be indirect"
        );
    }

    #[test]
    fn a_fresh_mint_verifies_against_its_own_manifest() {
        let (manifest, _controller, _worker) = minted_manifest(b"{}", TrustMode::Token);
        // The adopt path: the "existing" Secret is what the apiserver would
        // return for the manifest we just created.
        verify_existing_bootstrap_secret(&manifest, &manifest, b"{}", TrustMode::Token)
            .expect("a same-incarnation Secret adopts");
        let (manifest_mac, ..) = minted_manifest(b"{}", TrustMode::Mac);
        verify_existing_bootstrap_secret(&manifest_mac, &manifest_mac, b"{}", TrustMode::Mac)
            .expect("a mac-mode Secret adopts");
    }

    #[tokio::test]
    async fn ensure_bootstrap_reads_tenant_secret_reference() {
        let fake = crate::operator::handlers::fake_kube::FakeKube::start().await;
        let payload = serde_json::json!({
            "/cfg/endpoint_profiles/named/api_key": "endpoint-canary",
            "/cfg/datasets/0/path": "https://bucket.test/data?X-Amz-Signature=dataset-canary",
            "/cfg/input_config_datasets/0/path": "https://bucket.test/data?X-Amz-Signature=provenance-canary"
        })
        .to_string();
        fake.insert(
            "",
            "v1",
            "secrets",
            "bench",
            "endpoint-slots",
            serde_json::json!({
                "data": {"slots": STANDARD.encode(payload)}
            }),
        );
        let root = tempfile::tempdir().unwrap();
        let index = crate::runs_index::RunsIndex::open(&root.path().join("index.sqlite")).unwrap();
        let clock = crate::operator::engine::clock::EngineClock::simulated(
            std::rc::Rc::new(aiperf_core::clock::SimClock::new()),
            1_700_000_000_000_000_000,
        )
        .unwrap();
        let ctx = HandlerContext::new(
            fake.client(),
            clock,
            std::sync::Arc::new(
                crate::operator::config::OperatorConfig::from_map(
                    &std::collections::BTreeMap::new(),
                )
                .unwrap(),
            ),
            std::sync::Arc::new(
                crate::operator::objects::environment::ManifestEnvironment::default(),
            ),
            root.path().to_owned(),
            std::sync::Arc::new(index),
            std::rc::Rc::new(crate::operator::engine::cancellation::CancellationRegistry::new(200)),
            Some(std::path::PathBuf::from("/unused/native-aiperf")),
        );
        let pod_template = PodTemplateConfig::from_value(&serde_json::json!({
            "env": [{
                "name": "AIPERF_INJECTED_SECRET_SLOTS",
                "valueFrom": {"secretKeyRef": {"name": "endpoint-slots", "key": "slots"}}
            }]
        }));
        let execution_slots = serde_json::json!({
            "/cfg/datasets/0/path": "https://bucket.test/data?X-Amz-Signature=controller-dataset-canary",
            "/cfg/input_config_datasets/0/path": "https://bucket.test/data?X-Amz-Signature=controller-provenance-canary"
        })
        .to_string()
        .into_bytes();
        let manifest = ensure_run_bootstrap_secret(
            &ctx,
            RunBootstrapSecretRequest {
                namespace: "bench",
                run_id: "job",
                secret_name: "job-bootstrap",
                owner_reference: &owner(),
                execution_slots: &execution_slots,
                trust: TrustMode::Token,
                pod_template: &pod_template,
            },
        )
        .await
        .expect("tenant Secret payload reaches worker bootstrap");
        // Each role's bundle is framed private bootstrap material, not raw JSON.
        let role_slots = |role: &str| -> serde_json::Value {
            let material = PrivateBootstrapMaterial::decode_private(
                &STANDARD
                    .decode(manifest["data"][role].as_str().unwrap())
                    .expect("role bootstrap bytes"),
            )
            .expect("framed role bootstrap material");
            if role == "worker" {
                material
                    .validate_worker()
                    .expect("worker material carries no artifact key");
            }
            serde_json::from_slice(
                &material
                    .execution_slots()
                    .encode_private()
                    .expect("encode role slots"),
            )
            .expect("slot map")
        };
        let slots = role_slots("worker");
        assert_eq!(
            slots["/cfg/endpoint_profiles/named/api_key"],
            "endpoint-canary"
        );
        assert!(slots.get("/cfg/datasets/0/path").is_none());
        assert!(slots.get("/cfg/input_config_datasets/0/path").is_none());
        let controller = role_slots("controller");
        assert!(
            controller["/cfg/datasets/0/path"]
                .as_str()
                .is_some_and(|value| value.contains("controller-dataset-canary"))
        );
        assert!(
            controller["/cfg/input_config_datasets/0/path"]
                .as_str()
                .is_some_and(|value| value.contains("controller-provenance-canary"))
        );

        // Rotation cannot rewrite an existing immutable run. Adoption verifies
        // the stored worker bundle itself and never re-reads the tenant Secret.
        fake.insert(
            "",
            "v1",
            "secrets",
            "bench",
            "endpoint-slots",
            serde_json::json!({"data": {"slots": "rotated-invalid-base64"}}),
        );
        let adopted = ensure_run_bootstrap_secret(
            &ctx,
            RunBootstrapSecretRequest {
                namespace: "bench",
                run_id: "job",
                secret_name: "job-bootstrap",
                owner_reference: &owner(),
                execution_slots: &execution_slots,
                trust: TrustMode::Token,
                pod_template: &pod_template,
            },
        )
        .await
        .expect("existing immutable run adopts after tenant rotation");
        assert_eq!(manifest["data"], adopted["data"]);

        let missing_pod_template = PodTemplateConfig::from_value(&serde_json::json!({
            "env": [{
                "name": "AIPERF_INJECTED_SECRET_SLOTS",
                "valueFrom": {"secretKeyRef": {"name": "missing-slots", "key": "slots"}}
            }]
        }));
        let missing = ensure_run_bootstrap_secret(
            &ctx,
            RunBootstrapSecretRequest {
                namespace: "bench",
                run_id: "missing-job",
                secret_name: "missing-job-bootstrap",
                owner_reference: &owner(),
                execution_slots: &execution_slots,
                trust: TrustMode::Token,
                pod_template: &missing_pod_template,
            },
        )
        .await;
        assert!(matches!(missing, Err(BootstrapError::Bounds(_))));

        let duplicates = PodTemplateConfig::from_value(&serde_json::json!({
            "env": [
                {"name": "AIPERF_INJECTED_SECRET_SLOTS", "valueFrom": {"secretKeyRef": {"name": "a", "key": "slots"}}},
                {"name": "AIPERF_INJECTED_SECRET_SLOTS", "valueFrom": {"secretKeyRef": {"name": "b", "key": "slots"}}}
            ]
        }));
        let error = ensure_run_bootstrap_secret(
            &ctx,
            RunBootstrapSecretRequest {
                namespace: "bench",
                run_id: "other-job",
                secret_name: "other-job-bootstrap",
                owner_reference: &owner(),
                execution_slots: &execution_slots,
                trust: TrustMode::Token,
                pod_template: &duplicates,
            },
        )
        .await
        .expect_err("duplicate tenant slot references are ambiguous");
        assert!(error.to_string().contains("must be unique"));
    }

    #[test]
    fn adopt_refuses_foreign_metadata() {
        let (manifest, ..) = minted_manifest(b"{}", TrustMode::Token);
        for (label, mutate) in [
            (
                "immutable",
                Box::new(|m: &mut Value| m["immutable"] = Value::Bool(false))
                    as Box<dyn FnOnce(&mut Value)>,
            ),
            (
                "foreign owner uid",
                Box::new(|m: &mut Value| {
                    m["metadata"]["ownerReferences"][0]["uid"] = Value::String("foreign".to_owned())
                }),
            ),
            (
                "foreign namespace",
                Box::new(|m: &mut Value| {
                    m["metadata"]["namespace"] = Value::String("foreign".to_owned())
                }),
            ),
            (
                "labels",
                Box::new(|m: &mut Value| {
                    m["metadata"]["labels"]
                        .as_object_mut()
                        .unwrap()
                        .insert("extra".to_owned(), Value::String("label".to_owned()));
                }),
            ),
            (
                "missing the job-id label",
                Box::new(|m: &mut Value| {
                    m["metadata"]["labels"]
                        .as_object_mut()
                        .unwrap()
                        .remove(aiperf_core::kubernetes_contracts::vocabulary::labels::JOB_ID);
                }),
            ),
        ] {
            let mut existing = manifest.clone();
            mutate(&mut existing);
            assert_eq!(
                verify_existing_bootstrap_secret(&existing, &manifest, b"{}", TrustMode::Token,)
                    .unwrap_err()
                    .to_string(),
                "private run Secret belongs to another incarnation",
                "{label}"
            );
        }
    }

    #[test]
    fn adopt_refuses_unexpected_projections() {
        let (manifest, ..) = minted_manifest(b"{}", TrustMode::Token);
        let mut existing = manifest.clone();
        existing["data"]
            .as_object_mut()
            .unwrap()
            .insert("extra".to_owned(), Value::String("eA==".to_owned()));
        assert_eq!(
            verify_existing_bootstrap_secret(&existing, &manifest, b"{}", TrustMode::Token)
                .unwrap_err()
                .to_string(),
            "private run Secret has unexpected projections"
        );
        let mut existing = manifest.clone();
        existing["data"].as_object_mut().unwrap().remove("worker");
        assert_eq!(
            verify_existing_bootstrap_secret(&existing, &manifest, b"{}", TrustMode::Token)
                .unwrap_err()
                .to_string(),
            "private run Secret has unexpected projections"
        );
    }

    #[test]
    fn adopt_refuses_undecodable_material() {
        let (manifest, ..) = minted_manifest(b"{}", TrustMode::Token);
        let mut existing = manifest.clone();
        existing["data"]["controller"] = Value::String("!!notbase64".to_owned());
        assert_eq!(
            verify_existing_bootstrap_secret(&existing, &manifest, b"{}", TrustMode::Token)
                .unwrap_err()
                .to_string(),
            "private run Secret has invalid material"
        );
        let mut existing = manifest.clone();
        existing["data"]["worker"] = Value::String(STANDARD.encode(b"not framed material"));
        assert_eq!(
            verify_existing_bootstrap_secret(&existing, &manifest, b"{}", TrustMode::Token)
                .unwrap_err()
                .to_string(),
            "private run Secret has invalid material"
        );
    }

    #[test]
    fn adopt_refuses_mismatched_trust_slots_projection_or_hashes() {
        let (manifest, controller, _worker) = minted_manifest(b"{}", TrustMode::Token);
        // Trust from a different mint.
        assert_eq!(
            verify_existing_bootstrap_secret(&manifest, &manifest, b"{}", TrustMode::Mac)
                .unwrap_err()
                .to_string(),
            "private run Secret does not match the current run"
        );
        // Different slot bytes.
        assert_eq!(
            verify_existing_bootstrap_secret(
                &manifest,
                &manifest,
                br#"{"/cfg/endpoint/api_key":"changed"}"#,
                TrustMode::Token,
            )
            .unwrap_err()
            .to_string(),
            "private run Secret does not match the current run"
        );
        // The worker projection swapped for the controller's (has a key).
        let mut existing = manifest.clone();
        existing["data"]["worker"] = Value::String(STANDARD.encode(&controller));
        assert_eq!(
            verify_existing_bootstrap_secret(&existing, &manifest, b"{}", TrustMode::Token)
                .unwrap_err()
                .to_string(),
            "private run Secret does not match the current run"
        );
        // A hash annotation that does not cover the stored bytes.
        let mut existing = manifest.clone();
        existing["metadata"]["annotations"]
            .as_object_mut()
            .unwrap()
            .insert(
                format!("{}worker", bootstrap_labels::SHA256_PREFIX),
                Value::String("0".repeat(64)),
            );
        assert_eq!(
            verify_existing_bootstrap_secret(&existing, &manifest, b"{}", TrustMode::Token)
                .unwrap_err()
                .to_string(),
            "private run Secret does not match the current run"
        );
    }

    #[test]
    fn the_minted_identity_is_a_valid_artifact_identity_and_the_worker_is_not_one() {
        let (manifest, controller, worker) = minted_manifest(b"{}", TrustMode::Token);
        let controller = PrivateBootstrapMaterial::decode_private(&controller).unwrap();
        assert!(valid_artifact_identity(
            controller.artifact_certificate(),
            controller.artifact_private_key()
        ));
        // The worker projection retains no private key: not an identity.
        let worker = PrivateBootstrapMaterial::decode_private(&worker).unwrap();
        assert!(!valid_artifact_identity(
            worker.artifact_certificate(),
            worker.artifact_private_key()
        ));
        // A certificate without the artifact SAN is not an artifact identity.
        let foreign = rcgen_identity_without_the_artifact_san();
        assert!(!valid_artifact_identity(&foreign.0, &foreign.1));
        let _ = manifest;
    }

    /// A self-signed EC identity for a different DNS name, through the same
    /// generator, so only the SAN differs.
    fn rcgen_identity_without_the_artifact_san() -> (Vec<u8>, Vec<u8>) {
        let rcgen::CertifiedKey { cert, key_pair } =
            rcgen::generate_simple_self_signed(vec!["other.example.invalid".to_owned()]).unwrap();
        (cert.der().to_vec(), key_pair.serialize_der())
    }

    #[test]
    fn over_limit_material_is_a_bounds_violation() {
        // 600 KiB of slots: each projection carries them, so the pair
        // exceeds the 1 MiB Secret data limit.
        let slots = format!(
            r#"{{"/cfg/endpoint/api_key":"{}"}}"#,
            "x".repeat(600 * 1024)
        );
        let slots = LocalSecretSlots::decode_private(slots.as_bytes()).unwrap();
        let identity = ArtifactTlsIdentity::generate().unwrap();
        let material = PrivateBootstrapMaterial::generate(TrustMode::Token, slots)
            .unwrap()
            .with_artifact_identity(&identity)
            .unwrap();
        let controller = material.encode_private().unwrap();
        let worker = material
            .for_worker(material.execution_slots().without_dataset_credentials())
            .unwrap()
            .encode_private()
            .unwrap();
        assert!(controller.len() + worker.len() > 1_048_576);
        assert_eq!(
            bounds(aiperf_core::protocol::controller::join::JoinRejection::Limit).to_string(),
            "private run material exceeds its bound"
        );
    }
}
