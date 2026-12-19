// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure bounded operator validation. API origin, immutable observations, fencing and
//! protected-volume durability remain the caller's independent proof obligations.

use crate::kube::deployment::contracts::{
    allocation::AllocationSlot,
    contract_digest,
    deployment::{AIPerfEval, EvalRole},
    is_dns_label, is_uid, is_workload_namespace,
    receipt::{ReceiptBinding, ReleaseReceipt, ResultReceipt, WriterIdentity},
};
use aiperf_eval::model::report::generation::is_sha256;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

const MAX_BYTES: usize = 1 << 20;
const ADMISSION_SCHEMA: &str = "aiperf.eval.admission-digest/1";

/// Closed rejection vocabulary. No supplied values or decoder diagnostics escape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ValidationError {
    /// Request or encoded response exceeded the private protocol's bound.
    #[error("eval validation payload exceeds limit")]
    TooLarge,
    /// The strict bounded request could not be decoded.
    #[error("invalid eval validation request")]
    Request,
    /// A resource identity or required immutable digest was unavailable.
    #[error("invalid eval validation resource identity")]
    Resource,
    /// Receipt shape or binding did not match the supplied observations.
    #[error("invalid eval validation receipt")]
    Receipt,
}

// Match identity_projected_request, not arbitrary Kubernetes metadata/status.
// Keep spec opaque until identity decoding succeeds so invalid submissions can
// receive an honestly labelled submitted identity without pretending validity.
#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ResourceProjection {
    api_version: String,
    kind: String,
    metadata: ProjectionMetadata,
    #[serde(deserialize_with = "unique_json")]
    spec: Value,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ProjectionMetadata {
    name: String,
    namespace: String,
    uid: String,
    generation: u64,
    creation_timestamp: String,
}

impl ResourceProjection {
    fn validate_identity(&self) -> Result<(), ValidationError> {
        self.validate_submitted_identity()?;
        if !is_workload_namespace(&self.metadata.namespace) {
            return Err(ValidationError::Resource);
        }
        Ok(())
    }

    fn validate_submitted_identity(&self) -> Result<(), ValidationError> {
        if self.api_version != "aiperf.nvidia.com/v1alpha1"
            || self.kind != "AIPerfEval"
            || !is_dns_label(&self.metadata.name)
            || !is_dns_label(&self.metadata.namespace)
            || !is_uid(&self.metadata.uid)
            || self.metadata.generation == 0
            || self.metadata.creation_timestamp.is_empty()
            || self.metadata.creation_timestamp.len() > 128
            || !self.spec.is_object()
        {
            return Err(ValidationError::Resource);
        }
        Ok(())
    }

    fn resource(&self) -> Result<AIPerfEval, ValidationError> {
        let value = serde_json::to_value(self).map_err(|_| ValidationError::Resource)?;
        let resource: AIPerfEval =
            serde_json::from_value(value).map_err(|_| ValidationError::Resource)?;
        resource.validate().map_err(|_| ValidationError::Resource)?;
        Ok(resource)
    }

    fn digest_at(&self, pointer: &str) -> Result<String, ValidationError> {
        self.spec
            .pointer(pointer)
            .and_then(Value::as_str)
            .filter(|value| is_sha256(value))
            .map(str::to_owned)
            .ok_or(ValidationError::Resource)
    }
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ReceiptKind {
    Result,
    Release,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ReceiptObject {
    name: String,
    namespace: String,
    uid: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ReceiptRequest {
    resource: ResourceProjection,
    slot_sha256: String,
    spec_sha256: String,
    writer: WriterIdentity,
    expected_kind: ReceiptKind,
    receipt_object: ReceiptObject,
    receipt_json: String,
}

#[derive(Debug, Serialize)]
#[serde(tag = "kind", content = "receipt", rename_all = "snake_case")]
enum ValidatedReceipt {
    Result(ResultReceipt),
    Release(ReleaseReceipt),
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ReceiptResponse {
    source_sha256: String,
    validated: ValidatedReceipt,
}

/// Validates strict receipt bytes against the exact supplied CR/slot/writer and
/// API-object identity. This does not establish live origin or durable PVC state.
pub fn validate_receipt_bytes(input: &[u8]) -> Result<Vec<u8>, ValidationError> {
    let request: ReceiptRequest = decode(input)?;
    request.resource.validate_identity()?;
    let resource = request.resource.resource()?;
    if !is_sha256(&request.slot_sha256)
        || !is_sha256(&request.spec_sha256)
        || request.writer.validate().is_err()
        || resource.spec.runtime.slot.sha256 != request.slot_sha256
        || resource
            .spec
            .semantic_digest()
            .map_err(|_| ValidationError::Resource)?
            != request.spec_sha256
        || request.receipt_object.namespace != resource.spec.runtime.slot.namespace
        || !is_uid(&request.receipt_object.uid)
    {
        return Err(ValidationError::Resource);
    }
    let validated = match request.expected_kind {
        ReceiptKind::Result => {
            let receipt: ResultReceipt = serde_json::from_str(&request.receipt_json)
                .map_err(|_| ValidationError::Receipt)?;
            receipt.validate().map_err(|_| ValidationError::Receipt)?;
            bind_receipt(&request, &receipt.binding, "result")?;
            ValidatedReceipt::Result(receipt)
        }
        ReceiptKind::Release => {
            let receipt: ReleaseReceipt = serde_json::from_str(&request.receipt_json)
                .map_err(|_| ValidationError::Receipt)?;
            receipt.validate().map_err(|_| ValidationError::Receipt)?;
            bind_receipt(&request, &receipt.binding, "release")?;
            ValidatedReceipt::Release(receipt)
        }
    };
    encode(&ReceiptResponse {
        source_sha256: source_digest(input),
        validated,
    })
}

fn bind_receipt(
    request: &ReceiptRequest,
    binding: &ReceiptBinding,
    suffix: &str,
) -> Result<(), ValidationError> {
    binding.validate().map_err(|_| ValidationError::Receipt)?;
    let identity = contract_digest(&(&binding.eval_uid, &binding.publishing_writer))
        .map_err(|_| ValidationError::Receipt)?;
    let name = format!("ae-{}-{suffix}", &identity[..32]);
    if binding.eval_uid != request.resource.metadata.uid
        || binding.spec_sha256 != request.spec_sha256
        || binding.slot_sha256 != request.slot_sha256
        || binding.publishing_writer != request.writer
        || binding.sealing_writer != request.writer
        || request.receipt_object.name != name
    {
        return Err(ValidationError::Receipt);
    }
    Ok(())
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AdmissionRequest {
    resource: ResourceProjection,
    slot: Option<AllocationSlot>,
    writer_epoch: u64,
    role: EvalRole,
    admission_only: bool,
    // Update validation is pure: neither a prior spec nor a retained digest
    // grants slot authority or turns a submitted identity into admission.
    #[serde(default, deserialize_with = "present_non_null")]
    previous_spec: Option<crate::kube::deployment::contracts::deployment::AIPerfEvalSpec>,
    #[serde(default, deserialize_with = "present_non_null")]
    expected_spec_sha256: Option<String>,
}

// Omission selects ordinary admission; explicit null must not silently disable
// a requested update check at this control-input boundary.
fn present_non_null<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(deserializer).map(Some)
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct AdmissionDigest {
    schema: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    spec_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    submitted_spec_sha256: Option<String>,
    input_manifest_sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    slot_sha256: Option<String>,
    semantically_valid: bool,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct AdmissionResponse {
    source_sha256: String,
    admission: AdmissionDigest,
}

/// Computes no-execution admission identity without constructing a role Pod.
/// Invalid semantics or an absent descriptor use only submittedSpecSha256.
/// Unreadable input/slot digests are rejected. Neither identity proves cleanup.
pub fn admission_digest_bytes(input: &[u8]) -> Result<Vec<u8>, ValidationError> {
    let request: AdmissionRequest = decode(input)?;
    if !request.admission_only || request.writer_epoch != 0 || request.role != EvalRole::Controller
    {
        return Err(ValidationError::Request);
    }
    request.resource.validate_submitted_identity()?;
    if request.previous_spec.is_some() || request.expected_spec_sha256.is_some() {
        let resource = request.resource.resource()?;
        if let Some(previous) = &request.previous_spec {
            resource
                .spec
                .validate_update(previous)
                .map_err(|_| ValidationError::Resource)?;
        }
        if let Some(expected) = &request.expected_spec_sha256
            && (!is_sha256(expected)
                || resource
                    .spec
                    .semantic_digest()
                    .map_err(|_| ValidationError::Resource)?
                    != *expected)
        {
            return Err(ValidationError::Resource);
        }
    }
    let input_manifest_sha256 = request.resource.digest_at("/input/inputManifestSha256")?;
    let mut slot_sha256 = None;
    let semantic = if let Some(slot) = &request.slot {
        request.resource.validate_identity()?;
        slot.validate().map_err(|_| ValidationError::Resource)?;
        let digest = slot.digest().map_err(|_| ValidationError::Resource)?;
        if request.resource.digest_at("/runtime/slot/sha256")? != digest {
            return Err(ValidationError::Resource);
        }
        slot_sha256 = Some(digest);
        request.resource.resource().ok().and_then(|resource| {
            resource.spec.validate_slot(slot).ok()?;
            resource.spec.semantic_digest().ok()
        })
    } else {
        // No descriptor was admitted: bind the submitted spec without implying
        // semantic validity or authority over any slot or cluster resource.
        None
    };
    let submitted = if semantic.is_none() {
        Some(contract_digest(&request.resource.spec).map_err(|_| ValidationError::Resource)?)
    } else {
        None
    };
    encode(&AdmissionResponse {
        source_sha256: source_digest(input),
        admission: AdmissionDigest {
            schema: ADMISSION_SCHEMA,
            semantically_valid: semantic.is_some(),
            spec_sha256: semantic,
            submitted_spec_sha256: submitted,
            input_manifest_sha256,
            slot_sha256,
        },
    })
}

fn decode<T: serde::de::DeserializeOwned>(input: &[u8]) -> Result<T, ValidationError> {
    if input.len() > MAX_BYTES {
        return Err(ValidationError::TooLarge);
    }
    serde_json::from_slice(input).map_err(|_| ValidationError::Request)
}

fn encode(value: &impl Serialize) -> Result<Vec<u8>, ValidationError> {
    let bytes = serde_json::to_vec(value).map_err(|_| ValidationError::Request)?;
    if bytes.len() > MAX_BYTES {
        return Err(ValidationError::TooLarge);
    }
    Ok(bytes)
}

fn source_digest(input: &[u8]) -> String {
    format!("{:x}", Sha256::digest(input))
}

// Value normally overwrites duplicate map keys. An opaque invalid spec still
// needs one unambiguous submitted identity, so reject duplicates recursively.
fn unique_json<'de, D: serde::Deserializer<'de>>(decoder: D) -> Result<Value, D::Error> {
    struct UniqueValue(Value);
    impl<'de> Deserialize<'de> for UniqueValue {
        fn deserialize<D: serde::Deserializer<'de>>(decoder: D) -> Result<Self, D::Error> {
            decoder.deserialize_any(UniqueVisitor).map(Self)
        }
    }
    struct UniqueVisitor;
    impl<'de> serde::de::Visitor<'de> for UniqueVisitor {
        type Value = Value;
        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("unambiguous JSON")
        }
        fn visit_bool<E: serde::de::Error>(self, value: bool) -> Result<Value, E> {
            Ok(Value::Bool(value))
        }
        fn visit_i64<E: serde::de::Error>(self, value: i64) -> Result<Value, E> {
            Ok(value.into())
        }
        fn visit_u64<E: serde::de::Error>(self, value: u64) -> Result<Value, E> {
            Ok(value.into())
        }
        fn visit_f64<E: serde::de::Error>(self, value: f64) -> Result<Value, E> {
            serde_json::Number::from_f64(value)
                .map(Value::Number)
                .ok_or_else(|| E::custom("invalid number"))
        }
        fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<Value, E> {
            Ok(value.into())
        }
        fn visit_string<E: serde::de::Error>(self, value: String) -> Result<Value, E> {
            Ok(value.into())
        }
        fn visit_unit<E: serde::de::Error>(self) -> Result<Value, E> {
            Ok(Value::Null)
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut items: A) -> Result<Value, A::Error> {
            let mut values = Vec::new();
            while let Some(UniqueValue(value)) = items.next_element()? {
                values.push(value);
            }
            Ok(Value::Array(values))
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(self, mut items: A) -> Result<Value, A::Error> {
            let mut values = serde_json::Map::new();
            while let Some((key, UniqueValue(value))) = items.next_entry::<String, UniqueValue>()? {
                if values.insert(key, value).is_some() {
                    return Err(serde::de::Error::custom("duplicate key"));
                }
            }
            Ok(Value::Object(values))
        }
    }
    UniqueValue::deserialize(decoder).map(|value| value.0)
}

#[cfg(test)]
#[path = "validation_tests.rs"]
mod tests;
