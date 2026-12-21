// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Passive byte identities for qualified per-window baseline reconstruction.
//! Decoding these records grants no runtime, cleanup or continuation authority.

use serde::{Deserialize, Deserializer, Serialize};

use crate::model::wire::{
    agent_stage::AgentStageTask,
    artifact_capture::{ArtifactCaptureFileIdentity, ArtifactCaptureSeal},
    step::identity::StepKey,
};

/// Fixed original-input descriptor leaf, relative to held step custody.
pub const DESCRIPTOR_PATH: &str = "verification-input/fresh-replay/descriptor.json";
/// Fixed original-input snapshot leaf, relative to held step custody.
pub const SNAPSHOT_PATH: &str = "verification-input/fresh-replay/baseline.snapshot";
const SCHEMA: &str = "aiperf.eval.fresh-baseline-replay/1";

/// Exact original descriptor bytes, not a runtime admission token.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FreshReplaySeal {
    /// The descriptor authenticates the snapshot and original window delta.
    pub descriptor: ArtifactCaptureFileIdentity,
}

/// Actual combined freeze publication result; compare both parts before ACK.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StepInputSeal {
    /// Original declared-artifact capture only; never implicitly covers replay.
    pub artifacts: ArtifactCaptureSeal,
    /// Absent for non-replay captures, never a fabricated empty replay input.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fresh_replay: Option<FreshReplaySeal>,
}

/// The one supported interpretation of a per-window baseline snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FreshReplayRole {
    /// Materialize actual Bi, then apply original Di through the existing kernel.
    WindowBaselineReconstruction,
}

/// Snapshot envelope version, independent of its byte identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FreshReplayFormat {
    /// Original baseline header followed by its complete tree-only Git pack.
    GitTreeSnapshotV1,
}

/// Git object identity format of the original captured tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GitObjectFormat {
    /// Twenty-byte Git object IDs.
    Sha1,
    /// Thirty-two-byte Git object IDs.
    Sha256,
}

impl GitObjectFormat {
    /// Git's exact object-format command spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sha1 => "sha1",
            Self::Sha256 => "sha256",
        }
    }

    /// Byte width of one object ID before hexadecimal encoding.
    pub fn object_id_bytes(self) -> usize {
        match self {
            Self::Sha1 => 20,
            Self::Sha256 => 32,
        }
    }
}

/// Sealed DATA correspondence, not reconstructed Agent/runtime authority.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FreshReplayDescriptor {
    #[serde(deserialize_with = "deserialize_schema")]
    schema: String,
    /// Original full trial/plan/program-step identity.
    pub step: StepKey,
    /// Original dataset member identity; its ordinal is not the program ordinal.
    pub source: AgentStageTask,
    /// Actual admitted original Agent image at baseline capture.
    pub image_id: String,
    /// Actual resolved original window Git scope.
    pub effective_workdir: String,
    /// Explicit reconstruction semantics.
    pub role: FreshReplayRole,
    /// Explicit envelope version.
    pub format: FreshReplayFormat,
    /// Object format of the tree and complete pack.
    pub object_format: GitObjectFormat,
    /// Original HEAD annotation only; its history is not part of the pack.
    pub base_commit: String,
    /// Original per-window Bi, not a synthetic global baseline.
    pub base_tree: String,
    /// Exact original Di bytes, still published as patch.diff.
    pub patch: ArtifactCaptureFileIdentity,
    /// Exact baseline.snapshot bytes, including its original baseline header.
    pub baseline: ArtifactCaptureFileIdentity,
}

impl FreshReplayDescriptor {
    /// Records original observations without granting capture or execution custody.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        step: StepKey,
        source: AgentStageTask,
        image_id: String,
        effective_workdir: String,
        object_format: GitObjectFormat,
        base_commit: String,
        base_tree: String,
        patch: ArtifactCaptureFileIdentity,
        baseline: ArtifactCaptureFileIdentity,
    ) -> Self {
        Self {
            schema: SCHEMA.into(),
            step,
            source,
            image_id,
            effective_workdir,
            role: FreshReplayRole::WindowBaselineReconstruction,
            format: FreshReplayFormat::GitTreeSnapshotV1,
            object_format,
            base_commit,
            base_tree,
            patch,
            baseline,
        }
    }
}

fn deserialize_schema<'de, D: Deserializer<'de>>(deserializer: D) -> Result<String, D::Error> {
    let schema = String::deserialize(deserializer)?;
    if schema != SCHEMA {
        return Err(serde::de::Error::custom(
            "unknown Fresh replay descriptor schema",
        ));
    }
    Ok(schema)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::wire::trial::identity::{RepetitionKey, TrialKey};

    #[test]
    fn replay_descriptor_decodes_strict_source_scope_and_format_fields() {
        let identity = ArtifactCaptureFileIdentity {
            length: 1,
            sha256: [5; 32],
        };
        let descriptor = FreshReplayDescriptor::new(
            StepKey {
                attempt: TrialKey {
                    repetition: RepetitionKey {
                        endpoint_profile_id: "profile".into(),
                        task_id: "task".into(),
                        repetition_index: 0,
                    },
                    trial_index: 0,
                },
                plan_digest: "a".repeat(64),
                ordinal: 1,
            },
            AgentStageTask {
                name: "member".into(),
                ordinal: 7,
                source_digest: "b".repeat(64),
                normalized_package_digest: "c".repeat(64),
                harbor_sha256: String::new(),
                lock_sha256: String::new(),
                selection_sha256: String::new(),
            },
            "sha256:image".into(),
            "/work".into(),
            GitObjectFormat::Sha1,
            "d".repeat(40),
            "e".repeat(40),
            identity.clone(),
            identity,
        );
        let value = serde_json::to_value(&descriptor).unwrap();
        assert_eq!(
            serde_json::from_value::<FreshReplayDescriptor>(value.clone()).unwrap(),
            descriptor
        );
        for pointer in ["", "/source", "/step", "/patch", "/baseline"] {
            let mut extra = value.clone();
            extra
                .pointer_mut(pointer)
                .unwrap()
                .as_object_mut()
                .unwrap()
                .insert("unexpected".into(), serde_json::json!(true));
            assert!(serde_json::from_value::<FreshReplayDescriptor>(extra).is_err());
        }
        for field in ["schema", "role", "format", "object_format"] {
            let mut unknown = value.clone();
            unknown[field] = serde_json::json!("unsupported");
            assert!(serde_json::from_value::<FreshReplayDescriptor>(unknown).is_err());
        }
        assert_eq!(descriptor.step.ordinal, 1);
        assert_eq!(descriptor.source.ordinal, 7);
    }
}
