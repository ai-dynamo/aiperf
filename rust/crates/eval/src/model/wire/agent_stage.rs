// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original descriptive Agent-stage binding; neither completion nor execution authority.

use crate::model::wire::{
    artifact_capture::ArtifactCaptureSeal, task::runtime::TrialExecutionContext,
};
use serde::{Deserialize, Deserializer, Serialize};

const SCHEMA: &str = "aiperf.eval.agent-stage/1";

/// Durable original stage inputs, published before independent verification.
/// Decoding preserves descriptive facts; it neither validates capture bytes nor proves completion.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentStageRecord {
    #[serde(deserialize_with = "deserialize_schema")]
    schema: String,
    /// Original logical execution, distinct from a physical task generation.
    pub execution: TrialExecutionContext,
    /// Original authored member and acquired source identities.
    pub task: AgentStageTask,
    /// Original observed agent image; required null when unrecorded.
    #[serde(deserialize_with = "Option::deserialize")]
    pub image_id: Option<String>,
    /// Original independent verifier selection; not evidence it executed.
    #[serde(deserialize_with = "Option::deserialize")]
    pub selected_verifier_image_id: Option<String>,
    /// Original expected private capture identities, including a genuine empty capture.
    pub artifact_capture: ArtifactCaptureSeal,
}

impl AgentStageRecord {
    /// Retains the original publisher's descriptive inputs without granting live authority.
    pub fn new(
        execution: TrialExecutionContext,
        task: AgentStageTask,
        image_id: Option<String>,
        selected_verifier_image_id: Option<String>,
        artifact_capture: ArtifactCaptureSeal,
    ) -> Self {
        Self {
            schema: SCHEMA.into(),
            execution,
            task,
            image_id,
            selected_verifier_image_id,
            artifact_capture,
        }
    }
}

/// The exact seven original member fields; standalone dataset identities remain empty.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentStageTask {
    /// Authored member name, not an execution path component.
    pub name: String,
    /// Original member ordinal, including sparse selected releases.
    pub ordinal: u32,
    /// Acquired original source digest.
    pub source_digest: String,
    /// Original normalized package digest.
    pub normalized_package_digest: String,
    /// Original Harbor identity, empty for a standalone package.
    pub harbor_sha256: String,
    /// Original complete lock identity, empty for a standalone package.
    pub lock_sha256: String,
    /// Original selection identity, empty for a standalone package.
    pub selection_sha256: String,
}

/// Original Agent closure preceding independent verifier effects; descriptive data only.
/// Stage and association hashes bind the exact original published control bytes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClosedAgentStageRecord {
    #[serde(deserialize_with = "deserialize_closed_schema")]
    schema: String,
    /// SHA-256 of the original protected association document.
    pub association_sha256: [u8; 32],
    /// SHA-256 of the exact original `agent-stage.json` bytes.
    pub stage_sha256: [u8; 32],
    /// Exact original physical Agent generation whose explicit close succeeded.
    #[serde(with = "crate::model::wire::task::runtime::OwnedTaskIdentityWire")]
    pub agent: crate::model::wire::task::runtime::OwnedTaskIdentity,
    /// Original independent grading-input kind, never live-environment authority.
    #[serde(deserialize_with = "deserialize_closed_authority")]
    pub verification_authority: crate::model::core::verification::VerificationAuthority,
    /// Original effective independent-verifier network.
    #[serde(deserialize_with = "deserialize_closed_network")]
    pub verifier_network: crate::model::wire::policy::DisclosedNetwork,
}

impl ClosedAgentStageRecord {
    /// Retains original closed-stage facts without granting execution or recovery authority.
    pub fn new(
        association_sha256: [u8; 32],
        stage_sha256: [u8; 32],
        agent: crate::model::wire::task::runtime::OwnedTaskIdentity,
        verification_authority: crate::model::core::verification::VerificationAuthority,
        verifier_network: crate::model::wire::policy::DisclosedNetwork,
    ) -> Result<Self, InvalidClosedAgentStage> {
        if !verification_authority.is_replayable_kind() {
            return Err(InvalidClosedAgentStage);
        }
        Ok(Self {
            schema: "aiperf.eval.closed-agent-stage/1".into(),
            association_sha256,
            stage_sha256,
            agent,
            verification_authority,
            verifier_network,
        })
    }
}

/// A closure checkpoint cannot describe live-environment grading.
#[derive(Debug, thiserror::Error)]
#[error("invalid original closed Agent-stage record")]
pub struct InvalidClosedAgentStage;

fn deserialize_closed_schema<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<String, D::Error> {
    let schema = String::deserialize(deserializer)?;
    if schema != "aiperf.eval.closed-agent-stage/1" {
        return Err(serde::de::Error::custom(
            "unknown original closed Agent-stage schema",
        ));
    }
    Ok(schema)
}

fn deserialize_closed_authority<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<crate::model::core::verification::VerificationAuthority, D::Error> {
    use crate::model::core::verification::VerificationAuthority;
    match String::deserialize(deserializer)?.as_str() {
        "declared_artifacts" => Ok(VerificationAuthority::DeclaredArtifacts),
        "frozen_patch" => Ok(VerificationAuthority::FrozenPatch),
        _ => Err(serde::de::Error::custom(
            "unknown original independent verification classification",
        )),
    }
}

fn deserialize_closed_network<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<crate::model::wire::policy::DisclosedNetwork, D::Error> {
    match String::deserialize(deserializer)?.as_str() {
        "public" => Ok(crate::model::wire::policy::DisclosedNetwork::Public),
        "no-network" => Ok(crate::model::wire::policy::DisclosedNetwork::NoNetwork),
        _ => Err(serde::de::Error::custom(
            "unknown original verifier network",
        )),
    }
}

fn deserialize_schema<'de, D: Deserializer<'de>>(deserializer: D) -> Result<String, D::Error> {
    let schema = String::deserialize(deserializer)?;
    if schema != SCHEMA {
        return Err(serde::de::Error::custom(
            "unknown original agent-stage schema",
        ));
    }
    Ok(schema)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::wire::artifact_capture::ArtifactCaptureFileIdentity;

    fn fixture() -> AgentStageRecord {
        let file = ArtifactCaptureFileIdentity {
            length: 0,
            sha256: [0; 32],
        };
        AgentStageRecord::new(
            TrialExecutionContext {
                profile: "external".into(),
                task: "storage-key".into(),
                repetition_index: 0,
                trial: 0,
                generation: 0,
            },
            AgentStageTask {
                name: "authored / Unicode ☃".into(),
                ordinal: 7,
                source_digest: "original-source".into(),
                normalized_package_digest: "original-package".into(),
                harbor_sha256: String::new(),
                lock_sha256: String::new(),
                selection_sha256: String::new(),
            },
            None,
            None,
            ArtifactCaptureSeal {
                version: 1,
                artifacts: 0,
                members: 0,
                descriptor: file.clone(),
                payloads: file.clone(),
                names: file,
            },
        )
    }

    #[test]
    fn closed_stage_is_strict_original_data_not_live_grading_authority() {
        use crate::model::core::verification::VerificationAuthority;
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
        assert!(
            ClosedAgentStageRecord::new(
                [1; 32],
                [2; 32],
                identity.clone(),
                VerificationAuthority::LiveEnvironment,
                crate::model::wire::policy::DisclosedNetwork::Public
            )
            .is_err()
        );
        for authority in [
            VerificationAuthority::DeclaredArtifacts,
            VerificationAuthority::FrozenPatch,
        ] {
            let record = ClosedAgentStageRecord::new(
                [1; 32],
                [2; 32],
                identity.clone(),
                authority,
                crate::model::wire::policy::DisclosedNetwork::Public,
            )
            .unwrap();
            let bytes = serde_json::to_vec(&record).unwrap();
            assert_eq!(
                serde_json::from_slice::<ClosedAgentStageRecord>(&bytes).unwrap(),
                record
            );
            let key = crate::model::wire::trial::identity::TrialKey {
                repetition: crate::model::wire::trial::identity::RepetitionKey {
                    endpoint_profile_id: "external".into(),
                    task_id: "original".into(),
                    repetition_index: 0,
                },
                trial_index: 0,
            };
            let pass = crate::model::wire::verification_pass::VerificationPassRecord::regrade(
                key,
                std::num::NonZeroU32::MIN,
                record.clone(),
                fixture().artifact_capture,
                None,
            );
            let pass_bytes = serde_json::to_vec(&pass).unwrap();
            assert_eq!(
                serde_json::from_slice::<
                    crate::model::wire::verification_pass::VerificationPassRecord,
                >(&pass_bytes)
                .unwrap(),
                pass
            );
            let pass_value = serde_json::to_value(&pass).unwrap();
            for field in [
                "schema",
                "trial",
                "generation",
                "original",
                "capture",
                "verifier_image_id",
            ] {
                let mut missing = pass_value.clone();
                missing.as_object_mut().unwrap().remove(field);
                assert!(
                    serde_json::from_value::<
                        crate::model::wire::verification_pass::VerificationPassRecord,
                    >(missing)
                    .is_err()
                );
            }
            for invalid in [
                format!(
                    "{{\"generation\":1,{}",
                    String::from_utf8(pass_bytes.clone())
                        .unwrap()
                        .trim_start_matches('{')
                ),
                String::from_utf8(pass_bytes.clone())
                    .unwrap()
                    .replace("\"generation\":1", "\"generation\":0"),
                String::from_utf8(pass_bytes.clone())
                    .unwrap()
                    .replace("terminal-regrade-pass/1", "terminal-regrade-pass/2"),
            ] {
                assert!(
                    serde_json::from_str::<
                        crate::model::wire::verification_pass::VerificationPassRecord,
                    >(&invalid)
                    .is_err()
                );
            }
            let value = serde_json::to_value(&record).unwrap();
            for field in [
                "schema",
                "association_sha256",
                "stage_sha256",
                "agent",
                "verification_authority",
                "verifier_network",
            ] {
                let mut missing = value.clone();
                missing.as_object_mut().unwrap().remove(field);
                assert!(serde_json::from_value::<ClosedAgentStageRecord>(missing).is_err());
            }
            for (pointer, invalid) in [
                ("/schema", serde_json::json!("foreign-private-canary")),
                (
                    "/verification_authority",
                    serde_json::json!("live_environment"),
                ),
                (
                    "/verification_authority",
                    serde_json::json!({"declared_artifacts":null}),
                ),
                ("/verifier_network", serde_json::json!({"public":null})),
                (
                    "/verifier_network",
                    serde_json::json!("foreign-private-canary"),
                ),
            ] {
                let mut invalid_record = value.clone();
                *invalid_record.pointer_mut(pointer).unwrap() = invalid;
                let error =
                    serde_json::from_value::<ClosedAgentStageRecord>(invalid_record).unwrap_err();
                assert!(!error.to_string().contains("foreign-private-canary"));
            }
            let raw = String::from_utf8(bytes).unwrap();
            let duplicate =
                raw.replacen('{', "{\"schema\":\"aiperf.eval.closed-agent-stage/1\",", 1);
            assert!(serde_json::from_str::<ClosedAgentStageRecord>(&duplicate).is_err());
            for pointer in ["", "/agent"] {
                let mut extra = value.clone();
                extra
                    .pointer_mut(pointer)
                    .unwrap()
                    .as_object_mut()
                    .unwrap()
                    .insert("unexpected".into(), serde_json::json!(true));
                assert!(serde_json::from_value::<ClosedAgentStageRecord>(extra).is_err());
            }
        }
    }

    #[test]
    fn typed_stage_matches_original_assembler_bytes_and_nullable_omissions() {
        let record = fixture();
        let original = serde_json::json!({
            "schema": "aiperf.eval.agent-stage/1",
            "execution": record.execution,
            "task": {
                "name": record.task.name,
                "ordinal": record.task.ordinal,
                "source_digest": record.task.source_digest,
                "normalized_package_digest": record.task.normalized_package_digest,
                "harbor_sha256": record.task.harbor_sha256,
                "lock_sha256": record.task.lock_sha256,
                "selection_sha256": record.task.selection_sha256,
            },
            "image_id": record.image_id,
            "selected_verifier_image_id": record.selected_verifier_image_id,
            "artifact_capture": record.artifact_capture,
        });
        let bytes = serde_json::to_vec_pretty(&record).unwrap();
        assert_eq!(bytes, serde_json::to_vec_pretty(&original).unwrap());
        assert_eq!(
            serde_json::from_slice::<AgentStageRecord>(&bytes).unwrap(),
            record
        );
    }

    #[test]
    fn original_stage_decode_refuses_missing_nulls_unknown_fields_and_duplicate_bytes() {
        let record = fixture();
        let value = serde_json::to_value(&record).unwrap();
        for key in [
            "image_id",
            "selected_verifier_image_id",
            "artifact_capture",
            "schema",
        ] {
            let mut changed = value.clone();
            changed.as_object_mut().unwrap().remove(key);
            assert!(
                serde_json::from_slice::<AgentStageRecord>(&serde_json::to_vec(&changed).unwrap())
                    .is_err(),
                "{key}"
            );
        }
        for pointer in [
            "",
            "/execution",
            "/task",
            "/artifact_capture",
            "/artifact_capture/descriptor",
        ] {
            let mut changed = value.clone();
            changed
                .pointer_mut(pointer)
                .unwrap()
                .as_object_mut()
                .unwrap()
                .insert("unknown".into(), true.into());
            assert!(
                serde_json::from_slice::<AgentStageRecord>(&serde_json::to_vec(&changed).unwrap())
                    .is_err(),
                "{pointer}"
            );
        }
        let wire = serde_json::to_string(&record).unwrap();
        for (old, new) in [
            ("\"image_id\":null", "\"image_id\":null,\"image_id\":null"),
            ("\"ordinal\":7", "\"ordinal\":7,\"ordinal\":8"),
            ("\"version\":1", "\"version\":1,\"version\":1"),
            ("aiperf.eval.agent-stage/1", "aiperf.eval.agent-stage/2"),
        ] {
            assert!(wire.contains(old));
            assert!(
                serde_json::from_str::<AgentStageRecord>(&wire.replacen(old, new, 1)).is_err(),
                "{old}"
            );
        }
    }
}
