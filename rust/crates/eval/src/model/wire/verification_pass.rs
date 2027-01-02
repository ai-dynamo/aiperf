// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Immutable verification-pass lineage and independent completion observations.

use crate::model::wire::task::runtime::TrialKeyExecution;
use serde::{Deserialize, Deserializer, Serialize};

/// The directory-name prefix of one verification generation beneath a
/// trial directory.
pub const GENERATION_DIRECTORY_PREFIX: &str = "verify-";

/// The canonical directory name of one verification generation. Generation
/// zero names the original full execution's verification, so this axis is
/// `u32`; explicit passes are the nonzero generations.
pub fn generation_directory_name(generation: u32) -> String {
    format!("{GENERATION_DIRECTORY_PREFIX}{generation}")
}

/// Why a `verify-`-prefixed directory name is not a canonical generation name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum GenerationNameError {
    /// The name is not UTF-8, has no usable digits, or overflows `u32`.
    #[error("invalid verification generation name")]
    Invalid,
    /// The digits are numerically valid but not the canonical spelling
    /// (`verify-01`, `verify-+1`).
    #[error("noncanonical verification generation name")]
    Noncanonical,
}

/// Parses one directory entry as a canonical verification generation.
/// Entries without the prefix are not verification generations and return
/// `Ok(None)`; prefixed entries must be UTF-8, numeric and canonically
/// spelled. Generation zero parses: it names the original execution's
/// verification, not a pass.
pub fn parse_generation_directory(
    name: &std::ffi::OsStr,
) -> Result<Option<u32>, GenerationNameError> {
    let prefixed = name
        .as_encoded_bytes()
        .starts_with(GENERATION_DIRECTORY_PREFIX.as_bytes());
    if !prefixed {
        return Ok(None);
    }
    let name = name.to_str().ok_or(GenerationNameError::Invalid)?;
    let generation: u32 = name[GENERATION_DIRECTORY_PREFIX.len()..]
        .parse()
        .map_err(|_| GenerationNameError::Invalid)?;
    if name != generation_directory_name(generation) {
        return Err(GenerationNameError::Noncanonical);
    }
    Ok(Some(generation))
}

/// A new pass over original sealed inputs; decoding alone grants no execution authority.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VerificationPassRecord {
    #[serde(deserialize_with = "deserialize_closed_schema")]
    schema: String,
    /// Original trial; a verification pass never advances the Agent's trial.
    pub trial: crate::model::wire::trial::identity::TrialKey,
    /// Fresh nonzero logical verifier generation.
    pub generation: std::num::NonZeroU32,
    /// Original explicit Agent closure and exact association/stage hashes.
    pub original: crate::model::wire::agent_stage::ClosedAgentStageRecord,
    /// Authenticated original capture, not a newly captured workspace.
    pub capture: crate::model::wire::artifact_capture::ArtifactCaptureSeal,
    /// Original selected independent verifier pin; explicit null stays unrecorded.
    #[serde(deserialize_with = "Option::deserialize")]
    pub verifier_image_id: Option<String>,
}

impl VerificationPassRecord {
    /// Records an explicit regrade generation after original lineage validation.
    pub fn regrade(
        trial: crate::model::wire::trial::identity::TrialKey,
        generation: std::num::NonZeroU32,
        original: crate::model::wire::agent_stage::ClosedAgentStageRecord,
        capture: crate::model::wire::artifact_capture::ArtifactCaptureSeal,
        verifier_image_id: Option<String>,
    ) -> Self {
        Self {
            schema: "aiperf.eval.terminal-regrade-pass/1".into(),
            trial,
            generation,
            original,
            capture,
            verifier_image_id,
        }
    }

    /// New physical verifier resources carry this logical execution, never generation zero.
    pub fn execution(&self) -> crate::model::wire::task::runtime::TrialExecutionContext {
        self.trial.execution_identity(self.generation.get())
    }
}

/// Completion of this pass only; the original reward and completion are never substituted.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VerificationPassCompletion {
    /// Complete admission descriptor, matched against the original start before reuse.
    pub pass: VerificationPassRecord,
    /// New verifier observation, independent of the original Agent result.
    pub verification: crate::model::wire::trial::record::VerifyRecord,
    /// New pass cancellation, not original command disposition.
    pub interrupted: bool,
    /// Resource uncertainty is retained independently of any verifier reward.
    pub teardown_errors: Vec<String>,
    /// Reaper backstop observations; nonzero does not establish clean explicit closure.
    pub leaked_environments: u64,
    /// Unrecorded capture provenance is never promoted by a new pass.
    pub has_unrecorded_capture_provenance: bool,
}

impl VerificationPassCompletion {
    /// Whether another explicit pass may proceed without unresolved resource custody.
    pub fn has_closed_resources(&self) -> bool {
        !self.interrupted && self.teardown_errors.is_empty() && self.leaked_environments == 0
    }
}

/// Immutable reason a completed verifier pass cannot itself establish released resources.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerificationPassIncompleteReason {
    /// The pass was admitted but never published a terminal verification record.
    FinalRecordAbsent,
    /// The terminal record retained cancellation or cleanup uncertainty.
    CompletedWithUnclosedResources,
}

/// Exact retained state reconciled without creating a verification outcome.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VerificationPassIncompleteState {
    /// Exact create-new admission descriptor bytes.
    pub started_sha256: String,
    /// The prior final-record state; absent remains distinct from an unclean final record.
    pub reason: VerificationPassIncompleteReason,
    /// Exact prior final verification record bytes when it existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verification_sha256: Option<String>,
}

/// Qualified resource cleanup closure for one prior pass, never a verification completion.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VerificationPassReconciliation {
    #[serde(deserialize_with = "deserialize_reconciliation_schema")]
    schema: String,
    /// Exact prior pass admission; a reconciliation never creates a new pass identity.
    pub pass: VerificationPassRecord,
    /// Immutable prior terminal-state facts, not a replacement outcome.
    pub incomplete: VerificationPassIncompleteState,
    /// Selected backend that qualified cleanup without exposing connection credentials.
    pub provider_backend: crate::model::wire::task::runtime::TaskMechanismBackend,
    /// Verified prefix after provider-qualified cleanup; a journal alone is insufficient.
    pub qualified_cleanup: crate::model::wire::task::runtime::TaskCustodyPrefix,
}

impl VerificationPassReconciliation {
    /// Binds a provider-qualified cleanup result to the original incomplete pass.
    pub fn new(
        pass: VerificationPassRecord,
        incomplete: VerificationPassIncompleteState,
        provider_backend: crate::model::wire::task::runtime::TaskMechanismBackend,
        qualified_cleanup: crate::model::wire::task::runtime::TaskCustodyPrefix,
    ) -> Result<Self, ReconciliationError> {
        if !is_sha256(&incomplete.started_sha256)
            || incomplete
                .verification_sha256
                .as_deref()
                .is_some_and(|sha256| !is_sha256(sha256))
            || matches!(
                (&incomplete.reason, &incomplete.verification_sha256),
                (VerificationPassIncompleteReason::FinalRecordAbsent, Some(_))
                    | (
                        VerificationPassIncompleteReason::CompletedWithUnclosedResources,
                        None
                    )
            )
            || qualified_cleanup.records == 0
            || qualified_cleanup.bytes == 0
            || !is_sha256(&qualified_cleanup.sha256)
        {
            return Err(ReconciliationError);
        }
        Ok(Self {
            schema: "aiperf.eval.terminal-regrade-reconciliation/1".into(),
            pass,
            incomplete,
            provider_backend,
            qualified_cleanup,
        })
    }

    /// Validates the strict stored closure before it can permit a distinct later pass.
    pub fn validate(&self) -> Result<(), ReconciliationError> {
        Self::new(
            self.pass.clone(),
            self.incomplete.clone(),
            self.provider_backend,
            self.qualified_cleanup.clone(),
        )
        .map(|_| ())
    }
}

/// The retained reconciliation is malformed or cannot prove its required bindings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("invalid terminal verification reconciliation")]
pub struct ReconciliationError;

fn is_sha256(value: &str) -> bool {
    crate::model::wire::image::is_sha256_hex(value)
}

fn deserialize_closed_schema<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<String, D::Error> {
    let schema = String::deserialize(deserializer)?;
    if schema != "aiperf.eval.terminal-regrade-pass/1" {
        return Err(serde::de::Error::custom(
            "unknown terminal verification-pass schema",
        ));
    }
    Ok(schema)
}

fn deserialize_reconciliation_schema<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<String, D::Error> {
    let schema = String::deserialize(deserializer)?;
    if schema != "aiperf.eval.terminal-regrade-reconciliation/1" {
        return Err(serde::de::Error::custom(
            "unknown terminal verification reconciliation schema",
        ));
    }
    Ok(schema)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn generation_names_are_canonical_decimal_and_round_trip() {
        assert_eq!(generation_directory_name(0), "verify-0");
        assert_eq!(generation_directory_name(1), "verify-1");
        assert_eq!(generation_directory_name(u32::MAX), "verify-4294967295");
        for generation in [0, 1, 2, 9, 10, u32::MAX] {
            let name = generation_directory_name(generation);
            assert_eq!(
                parse_generation_directory(OsStr::new(&name)),
                Ok(Some(generation)),
                "{name}"
            );
        }
    }

    #[test]
    fn parse_skips_unprefixed_and_refuses_malformed_or_noncanonical() {
        // Generation zero is a canonical name (the original execution's
        // verification), never a pass generation.
        assert_eq!(
            parse_generation_directory(OsStr::new("verify-0")),
            Ok(Some(0))
        );
        for name in ["verify-", "verify-x", "verify-4294967296"] {
            assert_eq!(
                parse_generation_directory(OsStr::new(name)),
                Err(GenerationNameError::Invalid),
                "{name}"
            );
        }
        for name in ["verify-01", "verify-+1"] {
            assert_eq!(
                parse_generation_directory(OsStr::new(name)),
                Err(GenerationNameError::Noncanonical),
                "{name}"
            );
        }
        for name in ["verify", "verification.json", "results.jsonl"] {
            assert_eq!(
                parse_generation_directory(OsStr::new(name)),
                Ok(None),
                "{name}"
            );
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            assert_eq!(
                parse_generation_directory(OsStr::from_bytes(b"verify-\xff")),
                Err(GenerationNameError::Invalid)
            );
            assert_eq!(
                parse_generation_directory(OsStr::from_bytes(b"other-\xff")),
                Ok(None)
            );
        }
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStringExt;
            for (prefix, expected) in [
                ("verify-", Err(GenerationNameError::Invalid)),
                ("other-", Ok(None)),
            ] {
                let mut units: Vec<u16> = prefix.encode_utf16().collect();
                units.push(0xd800);
                let name = std::ffi::OsString::from_wide(&units);
                assert_eq!(parse_generation_directory(&name), expected);
            }
        }
    }

    /// Pins the reconciliation constructor where the uppercase divergence
    /// originated: the shared owner admits lowercase hex only, so a non-canonical
    /// `A–F` digest must be refused here rather than admitted.
    #[test]
    fn reconciliation_refuses_a_noncanonical_uppercase_started_sha256() {
        use crate::model::core::verification::VerificationAuthority;

        let file = crate::model::wire::artifact_capture::ArtifactCaptureFileIdentity {
            length: 0,
            sha256: [0; 32],
        };
        let identity = crate::model::wire::task::runtime::OwnedTaskIdentity {
            task_id: "original-task".into(),
            backend: "docker-cli".into(),
            site: "original-site".into(),
            resource: "original-resource".into(),
            generation: "original-generation".into(),
            container_generation: None,
            container: "main".into(),
            image: "original-image".into(),
        };
        let original = crate::model::wire::agent_stage::ClosedAgentStageRecord::new(
            [1; 32],
            [2; 32],
            identity,
            VerificationAuthority::DeclaredArtifacts,
            crate::model::wire::policy::DisclosedNetwork::Public,
        )
        .unwrap();
        let pass = VerificationPassRecord::regrade(
            crate::model::wire::trial::identity::TrialKey {
                repetition: crate::model::wire::trial::identity::RepetitionKey {
                    endpoint_profile_id: "external".into(),
                    task_id: "original".into(),
                    repetition_index: 0,
                },
                trial_index: 0,
            },
            std::num::NonZeroU32::MIN,
            original,
            crate::model::wire::artifact_capture::ArtifactCaptureSeal {
                version: 1,
                artifacts: 0,
                members: 0,
                descriptor: file.clone(),
                payloads: file.clone(),
                names: file,
            },
            None,
        );
        let cleanup = crate::model::wire::task::runtime::TaskCustodyPrefix {
            records: 1,
            bytes: 1,
            sha256: "b".repeat(64),
        };

        let uppercase = "A".repeat(64);
        assert!(
            VerificationPassReconciliation::new(
                pass.clone(),
                VerificationPassIncompleteState {
                    started_sha256: uppercase.clone(),
                    reason: VerificationPassIncompleteReason::FinalRecordAbsent,
                    verification_sha256: None,
                },
                crate::model::wire::task::runtime::TaskMechanismBackend::Scripted,
                cleanup.clone(),
            )
            .is_err(),
            "uppercase {uppercase} is not a canonical digest and must be refused"
        );

        // The lowercase counterpart is admitted, so the refusal above is the
        // case rule and not an unrelated field failing its own check.
        assert!(
            VerificationPassReconciliation::new(
                pass,
                VerificationPassIncompleteState {
                    started_sha256: "a".repeat(64),
                    reason: VerificationPassIncompleteReason::FinalRecordAbsent,
                    verification_sha256: None,
                },
                crate::model::wire::task::runtime::TaskMechanismBackend::Scripted,
                cleanup,
            )
            .is_ok()
        );
    }
}
