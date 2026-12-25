// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Closed Kubernetes-only carriage for one inline records owner. Validation
//! never makes a decoded numeric view authoritative or establishes privacy;
//! publishers must separately reject unsupported credential-slot requirements.

use std::io::{self, Write};

use crate::fsio::raw_json::RawJsonError;
use crate::fsio::raw_json::RawJsonLimits;
use crate::fsio::raw_json::validate_inline_authoring;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use thiserror::Error;

/// Aggregate outgoing custom-resource budget, including JSON escaping.
pub const MAX_INLINE_RECORDS_CR_BYTES: usize = 1_048_576;
/// Match the existing executable controller projection nesting budget.
pub const MAX_INLINE_RECORDS_DEPTH: usize = 96;
const VERSION: u32 = 1;
const DIGEST_DOMAIN: &[u8] = b"aiperf.kube.inline-records\0";

/// The only two v1 associations; these are not general JSON pointers.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize, Serialize)]
pub enum InlineRecordsOwner {
    /// Singular Config-v2 dataset shorthand.
    #[serde(rename = "/dataset/records")]
    Dataset,
    /// The sole dataset in the plural Config-v2 spelling.
    #[serde(rename = "/datasets/0/records")]
    Datasets,
}

impl InlineRecordsOwner {
    /// Exact wire identity included in the framed content digest.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dataset => "/dataset/records",
            Self::Datasets => "/datasets/0/records",
        }
    }
}

/// Where the carried records text sits relative to template/environment
/// rendering: the one canonical materializer must see authored text exactly
/// once through that pipeline and resolved text never again.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize, Serialize)]
pub enum InlineRecordsPhase {
    /// Exact pre-render authored text. The consumer restores it before the
    /// template/environment pipeline so embedded references render exactly
    /// once, as if the records had been authored inline.
    #[serde(rename = "authored")]
    Authored,
    /// Resolved text from the effective typed run. The consumer restores it
    /// after rendering and never re-renders it: an intentional
    /// template-looking literal stays literal.
    #[serde(rename = "effective")]
    Effective,
}

impl InlineRecordsPhase {
    /// Exact wire identity included in the framed content digest.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Authored => "authored",
            Self::Effective => "effective",
        }
    }
}

/// Closed, value-free failures safe for diagnostics and Debug.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Error)]
pub enum InlineRecordsError {
    /// Unrecognized carrier version.
    #[error("unsupported inline records version")]
    UnsupportedVersion,
    /// A present v1 carrier must provide exactly one non-null source.
    #[error("inline records requires one non-null entry")]
    InvalidEntry,
    /// Inner JSON does not meet the inline authoring admission policy.
    #[error("invalid inline records JSON")]
    InvalidJson,
    /// UTF-8 bytes, escaping, or nesting exceeded the bound.
    #[error("inline records exceeds the carriage budget")]
    TooLarge,
    /// The digest does not bind the exact version, owner and source text.
    #[error("inline records digest mismatch")]
    DigestMismatch,
    /// The closed association does not identify one explicit file dataset.
    #[error("inline records owner does not match the file dataset")]
    InvalidAssociation,
    /// Ordinary inline or path sources cannot coexist with the carrier.
    #[error("inline records conflicts with another dataset source")]
    ConflictingSources,
    /// A present carrier does not decode as a closed v1 carrier.
    #[error("malformed inline records carrier")]
    Malformed,
}

/// One exact UTF-8 JSON subtree and its association. Debug intentionally omits
/// both text and digest, including when nested in another derived Debug.
#[derive(Clone, Eq, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct InlineRecordsEntry {
    owner: InlineRecordsOwner,
    phase: InlineRecordsPhase,
    json: String,
    digest: String,
}

impl std::fmt::Debug for InlineRecordsEntry {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("InlineRecordsEntry")
            .finish_non_exhaustive()
    }
}

impl InlineRecordsEntry {
    /// Closed association, relative to the authored benchmark.
    pub const fn owner(&self) -> InlineRecordsOwner {
        self.owner
    }

    /// Whether the text is as-authored (rendered once at the consumer) or
    /// resolved from the effective run (never re-rendered).
    pub const fn phase(&self) -> InlineRecordsPhase {
        self.phase
    }

    /// Authoritative exact source text, not a parsed Value representation.
    pub fn json(&self) -> &str {
        &self.json
    }

    /// Content binding; never put it in redacted diagnostic/display copies.
    pub fn digest(&self) -> &str {
        &self.digest
    }
}

/// Versioned Kubernetes envelope sidecar, never a local Config-v2 option.
#[derive(Clone, Eq, PartialEq, Deserialize, Serialize)]
#[serde(try_from = "InlineRecordsWire")]
pub struct InlineRecords {
    version: u32,
    entries: Vec<InlineRecordsEntry>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct InlineRecordsWire {
    version: u32,
    entries: Vec<InlineRecordsEntry>,
}

impl std::fmt::Debug for InlineRecords {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("InlineRecords")
            .finish_non_exhaustive()
    }
}

impl TryFrom<InlineRecordsWire> for InlineRecords {
    type Error = InlineRecordsError;

    fn try_from(wire: InlineRecordsWire) -> Result<Self, Self::Error> {
        if wire.version != VERSION {
            return Err(InlineRecordsError::UnsupportedVersion);
        }
        let [entry] = wire.entries.as_slice() else {
            return Err(InlineRecordsError::InvalidEntry);
        };
        validate_source(&entry.json)?;
        if entry.digest != source_digest(entry.owner, entry.phase, &entry.json) {
            return Err(InlineRecordsError::DigestMismatch);
        }
        let carrier = Self {
            version: wire.version,
            entries: wire.entries,
        };
        validate_serialized_size(&carrier)?;
        Ok(carrier)
    }
}

impl InlineRecords {
    /// Validate before copying text; the publisher still owns credential and
    /// native format policy. Existing inline authoring rejects duplicate keys.
    pub fn new(
        owner: InlineRecordsOwner,
        phase: InlineRecordsPhase,
        json: &str,
    ) -> Result<Self, InlineRecordsError> {
        validate_source(json)?;
        let carrier = Self {
            version: VERSION,
            entries: vec![InlineRecordsEntry {
                owner,
                phase,
                digest: source_digest(owner, phase, json),
                json: json.to_owned(),
            }],
        };
        validate_serialized_size(&carrier)?;
        Ok(carrier)
    }

    /// The sole entry; construction and deserialization both enforce count.
    pub fn entry(&self) -> &InlineRecordsEntry {
        &self.entries[0]
    }

    /// Verify a detached skeleton without creating parents or selecting a
    /// fallback source. Restoration itself belongs to the lossless tree owner.
    pub fn validate_benchmark(&self, benchmark: &Value) -> Result<(), InlineRecordsError> {
        let fields = benchmark
            .as_object()
            .ok_or(InlineRecordsError::InvalidAssociation)?;
        if fields.contains_key("dataset") && fields.contains_key("datasets") {
            return Err(InlineRecordsError::InvalidAssociation);
        }
        let dataset = match self.entry().owner {
            InlineRecordsOwner::Dataset => fields.get("dataset"),
            InlineRecordsOwner::Datasets => fields
                .get("datasets")
                .and_then(Value::as_array)
                .filter(|datasets| datasets.len() == 1)
                .and_then(|datasets| datasets.first()),
        }
        .and_then(Value::as_object)
        .ok_or(InlineRecordsError::InvalidAssociation)?;
        // Authored type strings still cross the canonical renderer; the
        // consumer must prove file+records association after that rendering.
        // Effective carriage never gains another render opportunity.
        let dataset_type = dataset.get("type").and_then(Value::as_str);
        if dataset_type.is_none()
            || (self.entry().phase == InlineRecordsPhase::Effective && dataset_type != Some("file"))
        {
            return Err(InlineRecordsError::InvalidAssociation);
        }
        if dataset.contains_key("records")
            || dataset.get("path").is_some_and(|path| !path.is_null())
        {
            return Err(InlineRecordsError::ConflictingSources);
        }
        Ok(())
    }
}

fn validate_source(json: &str) -> Result<(), InlineRecordsError> {
    if json.len() > MAX_INLINE_RECORDS_CR_BYTES {
        return Err(InlineRecordsError::TooLarge);
    }
    if json.trim() == "null" {
        return Err(InlineRecordsError::InvalidEntry);
    }
    validate_inline_authoring(
        json,
        RawJsonLimits {
            max_bytes: MAX_INLINE_RECORDS_CR_BYTES,
            max_depth: MAX_INLINE_RECORDS_DEPTH,
        },
    )
    .map_err(|error| match error {
        RawJsonError::Limit => InlineRecordsError::TooLarge,
        _ => InlineRecordsError::InvalidJson,
    })
}

fn source_digest(owner: InlineRecordsOwner, phase: InlineRecordsPhase, json: &str) -> String {
    let owner = owner.as_str().as_bytes();
    let phase = phase.as_str().as_bytes();
    let mut hash = Sha256::new();
    hash.update(DIGEST_DOMAIN);
    hash.update(VERSION.to_be_bytes());
    hash.update((phase.len() as u64).to_be_bytes());
    hash.update(phase);
    hash.update((owner.len() as u64).to_be_bytes());
    hash.update(owner);
    hash.update((json.len() as u64).to_be_bytes());
    hash.update(json.as_bytes());
    format!("sha256:{:x}", hash.finalize())
}

/// Bound the actual whole outgoing resource, not only its records text. No
/// serialized scratch copy is allocated; escaping and every sibling are charged.
pub fn validate_outgoing_cr(document: &Value) -> Result<(), InlineRecordsError> {
    validate_serialized_size(document)
}

fn validate_serialized_size(value: &impl Serialize) -> Result<(), InlineRecordsError> {
    struct Budget(usize);
    impl Write for Budget {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if bytes.len() > MAX_INLINE_RECORDS_CR_BYTES.saturating_sub(self.0) {
                return Err(io::Error::other("Kubernetes carriage budget exceeded"));
            }
            self.0 += bytes.len();
            Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    serde_json::to_writer(Budget(0), value).map_err(|_| InlineRecordsError::TooLarge)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const RECORDS: &str =
        r#"[{"hash_ids":[18446744073709551616,18446744073709551617],"text":"é"}]"#;

    #[test]
    fn exact_text_roundtrip_and_closed_owner_binding() {
        for owner in [InlineRecordsOwner::Dataset, InlineRecordsOwner::Datasets] {
            let carrier = InlineRecords::new(owner, InlineRecordsPhase::Authored, RECORDS).unwrap();
            let wire = serde_json::to_vec(&carrier).unwrap();
            let decoded: InlineRecords = serde_json::from_slice(&wire).unwrap();
            assert_eq!(decoded.entry().json(), RECORDS);
            assert_eq!(decoded.entry().phase(), InlineRecordsPhase::Authored);
            assert_eq!(decoded, carrier);
            let mut changed: Value = serde_json::from_slice(&wire).unwrap();
            changed["entries"][0]["owner"] = if owner == InlineRecordsOwner::Dataset {
                "/datasets/0/records".into()
            } else {
                "/dataset/records".into()
            };
            assert!(serde_json::from_value::<InlineRecords>(changed).is_err());
        }
    }

    #[test]
    fn version_count_unknown_fields_and_raw_edits_refuse() {
        let valid = serde_json::to_value(
            InlineRecords::new(
                InlineRecordsOwner::Dataset,
                InlineRecordsPhase::Authored,
                RECORDS,
            )
            .unwrap(),
        )
        .unwrap();
        for (pointer, value) in [
            ("/version", json!(2)),
            ("/entries", json!([])),
            ("/entries/0/owner", json!("/datasets/00/records")),
            ("/entries/0/digest", json!("sha256:bad")),
            ("/entries/0/json", json!(RECORDS.replace("51617", "51618"))),
            // An unknown phase spelling fails the closed enum decode; the
            // other valid phase fails the framed digest binding.
            ("/entries/0/phase", json!("resolved")),
            ("/entries/0/phase", json!("effective")),
        ] {
            let mut wire = valid.clone();
            *wire.pointer_mut(pointer).unwrap() = value;
            assert!(
                serde_json::from_value::<InlineRecords>(wire).is_err(),
                "{pointer}"
            );
        }
        let mut missing_phase = valid.clone();
        missing_phase["entries"][0]
            .as_object_mut()
            .unwrap()
            .remove("phase");
        assert!(serde_json::from_value::<InlineRecords>(missing_phase).is_err());
        let mut extra = valid.clone();
        extra["extension"] = true.into();
        assert!(serde_json::from_value::<InlineRecords>(extra).is_err());
        let mut extra = valid.clone();
        extra["entries"][0]["extension"] = true.into();
        assert!(serde_json::from_value::<InlineRecords>(extra).is_err());
        let mut duplicate = valid;
        let entry = duplicate["entries"][0].clone();
        duplicate["entries"].as_array_mut().unwrap().push(entry);
        assert!(serde_json::from_value::<InlineRecords>(duplicate).is_err());
    }

    #[test]
    fn source_json_and_aggregate_escaped_budgets_refuse() {
        for raw in ["null", "[1e999]", r#"{"x":1,"x":2}"#] {
            assert!(
                InlineRecords::new(
                    InlineRecordsOwner::Dataset,
                    InlineRecordsPhase::Authored,
                    raw
                )
                .is_err()
            );
        }
        let deep = format!("{}0{}", "[".repeat(97), "]".repeat(97));
        assert_eq!(
            InlineRecords::new(
                InlineRecordsOwner::Dataset,
                InlineRecordsPhase::Authored,
                &deep
            ),
            Err(InlineRecordsError::TooLarge)
        );
        let escaped = serde_json::to_string(&"\n".repeat(MAX_INLINE_RECORDS_CR_BYTES / 3)).unwrap();
        assert_eq!(
            InlineRecords::new(
                InlineRecordsOwner::Dataset,
                InlineRecordsPhase::Authored,
                &escaped
            ),
            Err(InlineRecordsError::TooLarge)
        );
        assert!(
            validate_outgoing_cr(&json!({"unrelated": "x".repeat(MAX_INLINE_RECORDS_CR_BYTES)}))
                .is_err()
        );
        let exact = Value::String("x".repeat(MAX_INLINE_RECORDS_CR_BYTES - 2));
        validate_outgoing_cr(&exact).unwrap();
        let over = Value::String("x".repeat(MAX_INLINE_RECORDS_CR_BYTES - 1));
        assert_eq!(
            validate_outgoing_cr(&over),
            Err(InlineRecordsError::TooLarge)
        );
    }

    #[test]
    fn association_rejects_ambiguous_missing_and_competing_sources() {
        let carrier = InlineRecords::new(
            InlineRecordsOwner::Dataset,
            InlineRecordsPhase::Authored,
            RECORDS,
        )
        .unwrap();
        carrier
            .validate_benchmark(&json!({"dataset":{"type":"file"}}))
            .unwrap();
        for benchmark in [
            json!({}),
            json!({"datasets":[{"type":"file"}]}),
            json!({"dataset":{}}),
            json!({"dataset":{"type":null}}),
            json!({"dataset":{"type":17}}),
            json!({"dataset":{"type":"file"},"datasets":[{"type":"file"}]}),
            json!({"dataset":{"type":"file","records":null}}),
            json!({"dataset":{"type":"file","path":"input.json"}}),
        ] {
            assert!(carrier.validate_benchmark(&benchmark).is_err());
        }
        let plural = InlineRecords::new(
            InlineRecordsOwner::Datasets,
            InlineRecordsPhase::Authored,
            RECORDS,
        )
        .unwrap();
        plural
            .validate_benchmark(&json!({"datasets":[{"type":"file"}]}))
            .unwrap();
        assert!(
            plural
                .validate_benchmark(&json!({"datasets":[{"type":"file"},{"type":"file"}]}))
                .is_err()
        );
    }

    #[test]
    fn authored_type_association_is_structural_but_effective_requires_literal_file() {
        for phase in [InlineRecordsPhase::Authored, InlineRecordsPhase::Effective] {
            let carrier = InlineRecords::new(InlineRecordsOwner::Dataset, phase, RECORDS).unwrap();
            for dataset_type in [
                "file",
                "{{ 'file' }}",
                "${W3_DATASET_TYPE:file}",
                "synthetic",
            ] {
                assert_eq!(
                    carrier
                        .validate_benchmark(&json!({"dataset":{"type":dataset_type}}))
                        .is_ok(),
                    phase == InlineRecordsPhase::Authored || dataset_type == "file",
                    "authored association delegates rendered file+records proof to the canonical consumer"
                );
            }
        }
    }

    #[test]
    fn debug_never_exposes_source_or_digest() {
        let carrier = InlineRecords::new(
            InlineRecordsOwner::Dataset,
            InlineRecordsPhase::Authored,
            RECORDS,
        )
        .unwrap();
        let debug = format!("{carrier:?} {:?}", carrier.entry());
        assert!(!debug.contains(RECORDS));
        assert!(!debug.contains(carrier.entry().digest()));
        assert!(!debug.contains("18446744073709551616"));
    }
}
