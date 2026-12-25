// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The private per-sweep staging Secret read by the operator for child slots.
//!
//! Port of the Python AIPerf operator's sweep staging. The operator pre-creates one
//! mutable, sweep-owned Secret per AIPerfSweep. The native sweep controller
//! (which may `get`/`patch` only that exact name) publishes one record per
//! child before the child's public ConfigMap/AIPerfJob. The operator reads
//! the record for its child, fences it to the live parent incarnation and
//! public run digest, and passes the opaque slot bytes to the child's
//! immutable bootstrap Secret. The operator never writes, prunes, or logs
//! record content; pruning is native-only.
//!
//! Every refusal is a [`StageRecordInvalid`] whose message names the failed
//! check and never carries record content — the record is native-private
//! data passing through a shared Secret.

use crate::operator::engine::error::HandlerError;
use base64::{Engine as _, engine::general_purpose::GeneralPurpose};
use serde_json::Value;

use crate::operator::handlers::context::HandlerContext;
use crate::operator::handlers::private_sweep_child::PrivateSweepChildBinding;

/// Python's `base64.b64decode(..., validate=True)`:
/// the standard alphabet with canonical padding, tolerating nonzero unused
/// trailing bits, which Python discards. The default `general_purpose::STANDARD`
/// engine rejects them, which would permanently refuse a record Python
/// accepts; the decoded bytes are identical either way.
const B64: GeneralPurpose = GeneralPurpose::new(
    &base64::alphabet::STANDARD,
    base64::engine::general_purpose::PAD.with_decode_allow_trailing_bits(true),
);

/// The staged-record schema version.
pub const STAGE_RECORD_VERSION: i64 = 1;

/// Per-record hard limit the operator re-checks before trusting a record;
/// the native publisher enforces the aggregate 900 KiB decoded-record budget.
pub const MAX_RECORD_BYTES: usize = 900 * 1024;

/// Per-record slot hard limit.
pub const MAX_SLOTS_BYTES: usize = 480 * 1024;

/// Encoded-input bounds, checked before any decode allocates the payload
/// (`4 * ceil(limit / 3)` — the base64 inflation of the decoded bound).
const MAX_ENCODED_RECORD_CHARS: usize = 4 * MAX_RECORD_BYTES.div_ceil(3);
const MAX_ENCODED_SLOTS_CHARS: usize = 4 * MAX_SLOTS_BYTES.div_ceil(3);

/// The closed record field set.
const RECORD_FIELDS: [&str; 7] = [
    "v",
    "parentUid",
    "generation",
    "epoch",
    "child",
    "runDigest",
    "slots",
];

/// A staged record does not belong to this child incarnation or is malformed.
///
/// The message never carries record content.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct StageRecordInvalid(String);

impl StageRecordInvalid {
    fn new(message: &'static str) -> Self {
        Self(message.to_owned())
    }
}

/// The live child identity a staged record must match exactly.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageRecordFence {
    /// UID of the live parent AIPerfSweep.
    pub parent_uid: String,
    /// Generation of the live parent AIPerfSweep.
    pub generation: i64,
    /// The child's sweep run epoch label value.
    pub epoch: String,
    /// The child AIPerfJob name (the record key in the staging Secret).
    pub child: String,
    /// The public run digest of the child's ConfigMap.
    pub run_digest: String,
}

/// Opaque native slot bytes; never safe for logs.
#[derive(Clone, PartialEq, Eq)]
pub struct StagedSlots(Vec<u8>);

impl StagedSlots {
    /// The opaque slot bytes for the child bootstrap Secret.
    #[must_use]
    pub fn slots(&self) -> &[u8] {
        &self.0
    }

    /// Consume into the opaque slot bytes.
    #[must_use]
    pub fn into_slots(self) -> Vec<u8> {
        self.0
    }
}

impl std::fmt::Debug for StagedSlots {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("StagedSlots(<redacted>)")
    }
}

/// The deterministic staging Secret name for one sweep.
///
/// The name grammar itself is owned by
/// [`crate::operator::objects::names::sweep_stage_secret_name`]; this wrapper
/// preserves the Python error message.
///
/// # Errors
///
/// [`StageRecordInvalid`] with `"sweep staging Secret name exceeds the
/// Kubernetes limit"` when the derived name exceeds the object-name limit
/// (Python raises a plain `ValueError` here).
pub fn stage_secret_name(sweep_name: &str) -> Result<String, StageRecordInvalid> {
    crate::operator::objects::names::sweep_stage_secret_name(sweep_name).map_err(|_| {
        StageRecordInvalid::new("sweep staging Secret name exceeds the Kubernetes limit")
    })
}

/// Build the fence from fixed Kubernetes wrapper values, never from the run.
#[must_use]
pub fn stage_fence(
    binding: &PrivateSweepChildBinding,
    child: &str,
    epoch: &str,
) -> StageRecordFence {
    StageRecordFence {
        parent_uid: binding.parent_uid.clone(),
        generation: binding.parent_generation,
        epoch: epoch.to_owned(),
        child: child.to_owned(),
        run_digest: binding.run_digest.clone(),
    }
}

/// Strictly decode and fence one staged record; reject without echoing it.
///
/// The input is the base64 record string from the staging Secret's `data`
/// map, passed as bytes. Python also accepts (and length-checks as
/// characters) a non-string input via its `"staged record is not encoded
/// data"` refusal; a typed `&[u8]` parameter makes that branch
/// unrepresentable here. For the same reason the encoded-length bound counts
/// bytes where Python counts characters — identical for base64's ASCII
/// alphabet, and a non-ASCII input is refused either way (possibly with the
/// neighboring message).
///
/// # Errors
///
/// [`StageRecordInvalid`] with the exact Python message for each refusal, in
/// the Python check order.
pub fn decode_stage_record(
    encoded: &[u8],
    fence: &StageRecordFence,
) -> Result<StagedSlots, StageRecordInvalid> {
    if encoded.len() > MAX_ENCODED_RECORD_CHARS {
        return Err(StageRecordInvalid::new(
            "staged record exceeds its byte bound",
        ));
    }
    let raw = B64
        .decode(encoded)
        .map_err(|_| StageRecordInvalid::new("staged record is not valid base64"))?;
    if raw.len() > MAX_RECORD_BYTES {
        return Err(StageRecordInvalid::new(
            "staged record exceeds its byte bound",
        ));
    }
    let record: Value = serde_json::from_slice(&raw)
        .map_err(|_| StageRecordInvalid::new("staged record is not valid JSON"))?;
    // The native publisher emits compact JSON. serde_json keeps the last of
    // any duplicate key, so re-serializing and comparing bytes rejects
    // duplicate keys, whitespace, and other non-canonical aliases of a
    // record (Python does the same with orjson). A float that overflows f64
    // fails the parse above rather than this check — Python's orjson reads
    // it as inf and refuses it here instead; both refuse, with the
    // neighboring message, and real records carry only integers and strings.
    let object = match record.as_object() {
        Some(object)
            if serde_json::to_vec(&record).is_ok_and(|reserialized| reserialized == raw) =>
        {
            object
        }
        _ => {
            return Err(StageRecordInvalid::new(
                "staged record is not canonical compact JSON",
            ));
        }
    };
    let fields_ok = object.len() == RECORD_FIELDS.len()
        && object
            .keys()
            .all(|key| RECORD_FIELDS.contains(&key.as_str()));
    if !fields_ok {
        return Err(StageRecordInvalid::new(
            "staged record has unexpected fields",
        ));
    }
    // `v` must be the integer STAGE_RECORD_VERSION and `generation` an
    // integer; serde_json keeps bools and floats out of `as_i64`, matching
    // Python's `type(...) is int` checks. A generation beyond i64 is refused
    // here where Python refuses it at the fence comparison — both refuse.
    if record["v"].as_i64() != Some(STAGE_RECORD_VERSION) || record["generation"].as_i64().is_none()
    {
        return Err(StageRecordInvalid::new(
            "staged record version or generation is invalid",
        ));
    }
    let run_digest = &record["runDigest"];
    if !run_digest
        .as_str()
        .is_some_and(aiperf_core::kubernetes_contracts::vocabulary::digest::is_run_digest)
    {
        return Err(StageRecordInvalid::new("staged record digest is invalid"));
    }
    let fenced = record["parentUid"].as_str() == Some(fence.parent_uid.as_str())
        && record["generation"].as_i64() == Some(fence.generation)
        && record["epoch"].as_str() == Some(fence.epoch.as_str())
        && record["child"].as_str() == Some(fence.child.as_str())
        && run_digest.as_str() == Some(fence.run_digest.as_str());
    if !fenced {
        return Err(StageRecordInvalid::new(
            "staged record does not match this child",
        ));
    }
    let encoded_slots = &record["slots"];
    let Some(encoded_slots) = encoded_slots.as_str() else {
        return Err(StageRecordInvalid::new(
            "staged record slots are not bounded encoded data",
        ));
    };
    if encoded_slots.len() > MAX_ENCODED_SLOTS_CHARS {
        return Err(StageRecordInvalid::new(
            "staged record slots are not bounded encoded data",
        ));
    }
    let slots = B64
        .decode(encoded_slots)
        .map_err(|_| StageRecordInvalid::new("staged record slots are not valid base64"))?;
    if slots.len() > MAX_SLOTS_BYTES {
        return Err(StageRecordInvalid::new(
            "staged record slots exceed their byte bound",
        ));
    }
    Ok(StagedSlots(slots))
}

/// The failure of [`read_staged_slots`].
///
/// Python's `read_staged_slots` raises kopf errors directly — except the
/// staging-Secret name overflow, which is a plain `ValueError` that escapes
/// to the create handler's `except ValueError`: failed
/// status, an event, and a permanent refusal. The caller performs that
/// mapping; every other failure is already classified for the engine.
#[derive(Debug, thiserror::Error)]
pub enum StageReadError {
    /// The derived staging Secret name exceeds the Kubernetes limit — a
    /// deterministic refusal, never a retry.
    #[error("{0}")]
    InvalidChildName(StageRecordInvalid),
    /// A classified handler failure: temporary race, permanent record
    /// refusal, or apiserver failure.
    #[error("{0}")]
    Handler(#[from] HandlerError),
}

/// Read exactly one child's record from the sweep staging Secret.
///
/// Record digests are `^sha256:[0-9a-f]{64}$`. A missing Secret or key is a
/// retryable race with the native publisher (the
/// record is published before the child CR). Any identity mismatch or
/// malformed record is permanent and names no record content.
///
/// # Errors
///
/// [`StageReadError::InvalidChildName`] when the derived staging Secret name
/// exceeds the Kubernetes limit — the caller maps it to the create handler's
/// failed-status-plus-permanent refusal. The [`StageReadError::Handler`] arm
/// carries [`HandlerError::Temporary`] (state-retry delay) when the Secret or
/// the child's key is not yet readable, [`HandlerError::Permanent`] when the
/// Secret is owned by another sweep or the record is invalid, and
/// [`HandlerError::Unexpected`] for any other apiserver failure (Python
/// re-raises the raw `ApiException`, which kopf retries at the default
/// backoff).
pub async fn read_staged_slots(
    ctx: &HandlerContext,
    namespace: &str,
    sweep_name: &str,
    fence: &StageRecordFence,
) -> Result<Vec<u8>, StageReadError> {
    let retry =
        std::time::Duration::from_secs_f64(ctx.config().reconcile.state_retry_delay_seconds);
    let stage = stage_secret_name(sweep_name).map_err(StageReadError::InvalidChildName)?;
    let secret = match secrets_api(ctx, namespace).get(&stage).await {
        Ok(secret) => serde_json::to_value(secret).map_err(HandlerError::unexpected)?,
        Err(kube::Error::Api(response)) if response.code == 404 => {
            return Err(
                HandlerError::temporary("sweep staging Secret is not yet readable", retry).into(),
            );
        }
        Err(error) => return Err(HandlerError::unexpected(error).into()),
    };
    let owned = secret
        .pointer("/metadata/ownerReferences")
        .and_then(Value::as_array)
        .is_some_and(|owners| {
            owners.iter().any(|owner| {
                owner["apiVersion"] == "aiperf.nvidia.com/v1alpha1"
                    && owner["kind"] == "AIPerfSweep"
                    && owner["name"] == sweep_name
                    && owner["uid"] == fence.parent_uid
                    && owner["controller"] == true
            })
        });
    if !owned {
        return Err(
            HandlerError::permanent("sweep staging Secret is not owned by this sweep").into(),
        );
    }
    // Absent data, an absent key, or a JSON null is the retryable
    // not-yet-published race; a present non-string is malformed and permanent
    // (Python's `decode_stage_record` "not encoded data" refusal).
    let encoded = secret
        .get("data")
        .and_then(|data| data.get(&fence.child))
        .filter(|value| !value.is_null());
    let Some(encoded) = encoded else {
        return Err(HandlerError::temporary(
            "private slot record for this sweep child is not yet published",
            retry,
        )
        .into());
    };
    let Some(encoded) = encoded.as_str() else {
        return Err(HandlerError::permanent("staged record is not encoded data").into());
    };
    decode_stage_record(encoded.as_bytes(), fence)
        .map(StagedSlots::into_slots)
        .map_err(|error| HandlerError::permanent(error.to_string()).into())
}

fn secrets_api(ctx: &HandlerContext, namespace: &str) -> kube::Api<kube::api::DynamicObject> {
    let resource = kube::api::ApiResource::from_gvk_with_plural(
        &kube::core::GroupVersionKind::gvk("", "v1", "Secret"),
        "secrets",
    );
    kube::Api::namespaced_with(ctx.client().clone(), namespace, &resource)
}

#[cfg(test)]
mod tests {
    use base64::engine::general_purpose::STANDARD;
    use serde_json::json;

    use super::*;
    use crate::operator::handlers::private_sweep_child::PrivateSweepChildBinding;

    const DIGEST: &str = "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const SLOTS: &[u8] = br#"{"slots":"opaque"}"#;

    fn fence() -> StageRecordFence {
        StageRecordFence {
            parent_uid: "sweep-uid".to_owned(),
            generation: 3,
            epoch: "1714069323".to_owned(),
            child: "sweep-0001".to_owned(),
            run_digest: DIGEST.to_owned(),
        }
    }

    fn encode(raw: &[u8]) -> String {
        STANDARD.encode(raw)
    }

    /// The native publisher's wire shape: compact JSON of exactly the closed
    /// field set, base64-encoded.
    fn record(overrides: Value) -> String {
        let mut record = json!({
            "v": 1,
            "parentUid": "sweep-uid",
            "generation": 3,
            "epoch": "1714069323",
            "child": "sweep-0001",
            "runDigest": DIGEST,
            "slots": encode(SLOTS),
        });
        if let (Some(record), Some(overrides)) = (record.as_object_mut(), overrides.as_object()) {
            for (key, value) in overrides {
                record.insert(key.clone(), value.clone());
            }
        }
        encode(serde_json::to_string(&record).unwrap().as_bytes())
    }

    #[test]
    fn stage_secret_name_is_deterministic_and_bounded() {
        assert_eq!(
            stage_secret_name("mysweep").unwrap(),
            "aiperf-sweep-mysweep-stage"
        );
        assert_eq!(
            stage_secret_name(&"a".repeat(250)).unwrap_err().to_string(),
            "sweep staging Secret name exceeds the Kubernetes limit"
        );
    }

    /// A context with an inert client: the name-overflow refusal fires before
    /// any apiserver call.
    fn test_ctx() -> (HandlerContext, tempfile::TempDir) {
        crate::operator::handlers::fake_kube::initialize_crypto_provider();
        let root = tempfile::tempdir().expect("tempdir");
        let index = crate::runs_index::RunsIndex::open(&root.path().join("index.sqlite"))
            .expect("open index");
        let clock = crate::operator::engine::clock::EngineClock::simulated(
            std::rc::Rc::new(aiperf_core::clock::SimClock::new()),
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
                std::sync::Arc::new(
                    crate::operator::config::OperatorConfig::from_map(&Default::default())
                        .expect("default config"),
                ),
                std::sync::Arc::new(
                    crate::operator::objects::environment::ManifestEnvironment::default(),
                ),
                root.path().to_owned(),
                std::sync::Arc::new(index),
                std::rc::Rc::new(
                    crate::operator::engine::cancellation::CancellationRegistry::new(200),
                ),
                Some(std::path::PathBuf::from("/unused/native-aiperf")),
            ),
            root,
        )
    }

    #[tokio::test(flavor = "current_thread")]
    async fn name_overflow_is_a_distinct_permanent_refusal_not_a_retry() {
        // A plain `ValueError` that the create handler's `except ValueError`
        // turns into a failed status and a permanent refusal — the generic
        // `HandlerError::Unexpected` classification would retry a
        // deterministic refusal forever.
        let (ctx, _root) = test_ctx();
        let error = read_staged_slots(&ctx, "ns", &"a".repeat(250), &fence())
            .await
            .expect_err("an overflowing stage name is refused");
        let StageReadError::InvalidChildName(error) = error else {
            panic!("the name overflow is a distinct refusal, got {error:?}");
        };
        assert_eq!(
            error.to_string(),
            "sweep staging Secret name exceeds the Kubernetes limit"
        );
    }

    #[test]
    fn stage_fence_uses_wrapper_values_only() {
        let binding = PrivateSweepChildBinding {
            run_config_name: "aiperf-sweep-0001-config".to_owned(),
            run_digest: DIGEST.to_owned(),
            parent_name: "sweep".to_owned(),
            parent_uid: "sweep-uid".to_owned(),
            parent_generation: 3,
            worker_replicas: 1,
            total_workers: 1,
            controller_lowers_corpus: false,
            remote_dataset: false,
        };
        assert_eq!(stage_fence(&binding, "sweep-0001", "1714069323"), fence());
    }

    #[test]
    fn decode_returns_opaque_slots_and_hides_them_from_repr() {
        let staged = decode_stage_record(record(json!({})).as_bytes(), &fence()).unwrap();
        assert_eq!(staged.slots(), SLOTS);
        assert!(!format!("{staged:?}").contains("opaque"));
    }

    #[test]
    fn decode_rejects_any_fence_or_shape_mismatch() {
        for (overrides, message) in [
            (
                json!({"v": 2}),
                "staged record version or generation is invalid",
            ),
            (
                json!({"v": true}),
                "staged record version or generation is invalid",
            ),
            (
                json!({"generation": "3"}),
                "staged record version or generation is invalid",
            ),
            (
                json!({"parentUid": "other"}),
                "staged record does not match this child",
            ),
            (
                json!({"generation": 4}),
                "staged record does not match this child",
            ),
            (
                json!({"epoch": "1"}),
                "staged record does not match this child",
            ),
            (
                json!({"child": "sweep-0002"}),
                "staged record does not match this child",
            ),
            (
                json!({"runDigest": "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}),
                "staged record does not match this child",
            ),
            (
                json!({"runDigest": "nothex"}),
                "staged record digest is invalid",
            ),
            (
                json!({"slots": "!!notbase64"}),
                "staged record slots are not valid base64",
            ),
            (
                json!({"slots": 7}),
                "staged record slots are not bounded encoded data",
            ),
        ] {
            let error = decode_stage_record(record(overrides).as_bytes(), &fence()).unwrap_err();
            assert_eq!(error.to_string(), message);
            // The refusal never echoes record content.
            assert!(!error.to_string().contains("opaque"));
        }
        // Slots one byte over the decoded bound: the base64 inflation crosses
        // the encoded bound first, so the "bounded encoded data" refusal
        // fires — Python's check order does the same (its parametrized test
        // asserts only that this input is refused).
        let oversized = encode(&vec![b'x'; MAX_SLOTS_BYTES + 1]);
        assert_eq!(
            decode_stage_record(record(json!({"slots": oversized})).as_bytes(), &fence())
                .unwrap_err()
                .to_string(),
            "staged record slots are not bounded encoded data"
        );
    }

    #[test]
    fn decode_rejects_unknown_or_missing_fields_and_bad_encodings() {
        let mut extra: Value =
            serde_json::from_slice(&STANDARD.decode(record(json!({}))).unwrap()).unwrap();
        extra["extra"] = json!(1);
        let mut missing = extra.clone();
        missing.as_object_mut().unwrap().remove("extra");
        missing.as_object_mut().unwrap().remove("epoch");
        for payload in [extra, missing] {
            let encoded = encode(serde_json::to_string(&payload).unwrap().as_bytes());
            assert_eq!(
                decode_stage_record(encoded.as_bytes(), &fence())
                    .unwrap_err()
                    .to_string(),
                "staged record has unexpected fields"
            );
        }
        assert_eq!(
            decode_stage_record(b"###", &fence())
                .unwrap_err()
                .to_string(),
            "staged record is not valid base64"
        );
        assert_eq!(
            decode_stage_record(encode(b"not json").as_bytes(), &fence())
                .unwrap_err()
                .to_string(),
            "staged record is not valid JSON"
        );
    }

    #[test]
    fn decode_rejects_duplicate_keys_and_noncanonical_json() {
        let compact = STANDARD.decode(record(json!({}))).unwrap();
        // A duplicate key: serde keeps the last, so re-serialization drops the
        // first and the bytes differ.
        let mut duplicate = compact[..compact.len() - 1].to_vec();
        duplicate.extend_from_slice(br#","generation":3}"#);
        // Interior whitespace.
        let spaced = String::from_utf8(compact.clone())
            .unwrap()
            .replace(r#","child""#, r#", "child""#)
            .into_bytes();
        // A leading space.
        let mut leading = b" ".to_vec();
        leading.extend_from_slice(&compact);
        for raw in [duplicate, spaced, leading] {
            assert_eq!(
                decode_stage_record(encode(&raw).as_bytes(), &fence())
                    .unwrap_err()
                    .to_string(),
                "staged record is not canonical compact JSON"
            );
        }
    }

    /// Return the same payload encoded with the unused trailing bits set — a
    /// spelling Python's `b64decode(validate=True)` accepts and the strict
    /// [`STANDARD`] engine rejects.
    fn with_nonzero_trailing_bits(encoded: &str) -> String {
        const ALPHABET: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut bytes = encoded.as_bytes().to_vec();
        let pad = bytes.iter().rev().take_while(|&&b| b == b'=').count();
        assert!(pad > 0, "test input must carry base64 padding");
        let unused_mask = if pad == 1 { 0b11 } else { 0b1111 };
        let index = bytes.len() - pad - 1;
        let value = ALPHABET.iter().position(|&b| b == bytes[index]).unwrap();
        bytes[index] = ALPHABET[(value & !unused_mask) | 1];
        String::from_utf8(bytes).unwrap()
    }

    #[test]
    fn decode_tolerates_nonzero_trailing_bits_as_python_does() {
        // Python's b64decode(..., validate=True) discards nonzero unused
        // trailing bits: "Zh==" decodes to b"f". The
        // strict STANDARD engine rejects that spelling.
        assert!(STANDARD.decode("Zh==").is_err());
        let staged =
            decode_stage_record(record(json!({"slots": "Zh=="})).as_bytes(), &fence()).unwrap();
        assert_eq!(staged.slots(), b"f");
        // The outer record encoding gets the same treatment.
        // The child name is chosen so the encoded record
        // length is NOT a multiple of three, which is what makes base64 emit
        // padding and therefore what gives the unused trailing bits somewhere
        // to live: at `sweep-0001xy` the record is 211 bytes, so the encoding
        // ends in one `=` and one unused bit pair. `sweep-0001x` is 210 bytes —
        // an exact multiple of three — and silently produces no padding at all,
        // which is why `with_nonzero_trailing_bits` asserts on it.
        let mut outer_fence = fence();
        outer_fence.child = "sweep-0001xy".to_owned();
        let outer = with_nonzero_trailing_bits(&record(json!({"child": "sweep-0001xy"})));
        assert!(STANDARD.decode(&outer).is_err());
        let staged = decode_stage_record(outer.as_bytes(), &outer_fence).unwrap();
        assert_eq!(staged.slots(), SLOTS);
    }

    #[test]
    fn decode_prebounds_encoded_input_before_decoding() {
        let oversized = "A".repeat(4 * MAX_RECORD_BYTES.div_ceil(3) + 4);
        assert_eq!(
            decode_stage_record(oversized.as_bytes(), &fence())
                .unwrap_err()
                .to_string(),
            "staged record exceeds its byte bound"
        );
        let huge_slots = "A".repeat(4 * MAX_SLOTS_BYTES.div_ceil(3) + 4);
        assert_eq!(
            decode_stage_record(record(json!({"slots": huge_slots})).as_bytes(), &fence())
                .unwrap_err()
                .to_string(),
            "staged record slots are not bounded encoded data"
        );
    }
}
