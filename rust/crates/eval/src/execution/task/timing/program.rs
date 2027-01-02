// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Streamed original program input descriptions, never preparation or runtime authority.

#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::io::Write;

use crate::model::wire::budget::{ReferenceProgramTimingBinding, ReferenceTaskTiming};
use crate::model::wire::plan::{BenchmarkStepPlan, MultiStepRewardStrategy, StepMinReward};
use crate::model::wire::verifier::VerifierMode;
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use crate::execution::task::harbor::BoundHarborTask;
use crate::execution::task::image::{
    ImageEmulation, PreparedRegistryImage, PreparedVerifierImage, TaskImage,
};

/// Original prepared selection, or honest absence of pre-execution image pinning.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ReferenceImageBinding {
    /// The original trial must acquire its own actual image; no pin is claimed.
    Build {},
    /// The exact original prepared Docker-local binding.
    Prepared {
        /// Actual selected immutable Docker image ID.
        image_id: String,
        /// Original complete ledger row identity.
        entry_sha256: String,
        /// Actual retained uv qualification.
        uv_is_proven: bool,
        /// Actual retained emulation observation; None preserves its native value.
        emulation: Option<ImageEmulation>,
    },
    /// The exact original registry binding, without copying manifest/config bulk.
    Registry {
        /// Actual registry manifest/config/platform tuple.
        identity: crate::model::wire::image::RegistryImageIdentity,
        /// Original prepared registry entry identity.
        entry_sha256: String,
        /// Actual retained uv qualification.
        uv_is_proven: bool,
    },
}

impl ReferenceImageBinding {
    fn registry(image: &PreparedRegistryImage) -> Self {
        Self::Registry {
            identity: image.identity.clone(),
            entry_sha256: image.entry_sha256.clone(),
            uv_is_proven: image.uv_is_proven,
        }
    }

    fn agent(task: &BoundHarborTask) -> Self {
        match &task.image {
            TaskImage::Build => Self::Build {},
            TaskImage::Prepared(image) => Self::Prepared {
                image_id: image.image_id.clone(),
                entry_sha256: image.entry_sha256.clone(),
                uv_is_proven: image.uv_is_proven,
                emulation: image.emulation.clone(),
            },
            TaskImage::Registry(image) => Self::registry(image),
        }
    }
}

/// Original independent verifier selection, not proof that it executed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReferenceVerifierBinding {
    /// Original selected private verifier source.
    pub source_digest: ArtifactDigest,
    /// Selected authored/image workdir, with unresolved absence preserved.
    pub workdir: Option<String>,
    /// Actual prepared Docker selection, including original platform qualifiers.
    pub image: Option<PreparedVerifierImage>,
    /// Actual registry selection when that provider path was prepared.
    pub registry_image: Option<ReferenceImageBinding>,
}

/// One original selected ordinal's effective inputs. These rows belong only in a
/// streamed companion; the key and plan carry their fixed-size cumulative binding.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReferenceProgramStepBinding {
    /// Position in the independently selected member cohort.
    pub selection_index: usize,
    /// Dense original authored ordinal within this member.
    pub step_ordinal: usize,
    /// Original member identity and exact effective allowances.
    pub timing: ReferenceTaskTiming,
    /// Raw source identity retained by the original bound member.
    pub source_digest: ArtifactDigest,
    /// Original normalized package identity, including consumed private sources.
    pub normalized_package_digest: ArtifactDigest,
    /// Original acquired Harbor receipt; genuinely empty for standalone packages.
    pub harbor_sha256: String,
    /// Original acquired selection; genuinely empty for standalone packages.
    pub selection_sha256: String,
    /// One full original live-plan identity, computed once per member.
    pub plan_sha256: String,
    /// Original authored step name, not a storage-key or ordinal substitute.
    pub name: String,
    /// Original authored aggregation rule.
    pub strategy: String,
    /// Original authored gate, preserving an explicitly empty metric map.
    pub min_reward: Option<BTreeMap<String, f64>>,
    /// Original authored verification topology.
    pub verifier_mode: VerifierMode,
    /// Actual resolved workdir, or honest unresolved image-default absence.
    pub workdir: Option<String>,
    /// Original Agent command user, never a provider credential.
    pub user: Option<String>,
    /// Original verifier command user.
    pub verifier_user: Option<String>,
    /// Original selected phase policy labels, before operator verifier egress.
    pub agent_network: String,
    /// Original selected verifier phase policy label.
    pub verifier_network: String,
    /// Actual original Agent image selection.
    pub image: ReferenceImageBinding,
    /// Actual independent verifier selection, absent for inherited Agent inputs.
    pub verifier: Option<ReferenceVerifierBinding>,
}

impl ReferenceProgramStepBinding {
    /// Describes an actual original binding. This does not admit it or rebind it.
    pub fn from_binding(
        selection_index: usize,
        step_ordinal: usize,
        timing: ReferenceTaskTiming,
        task: &BoundHarborTask,
        step: &BenchmarkStepPlan,
        strategy: MultiStepRewardStrategy,
        plan_sha256: &str,
    ) -> Self {
        Self {
            selection_index,
            step_ordinal,
            timing,
            source_digest: task.manifest.source_digest.clone(),
            normalized_package_digest: task.manifest.normalized_package_digest.clone(),
            harbor_sha256: task.manifest.harbor_sha256.clone(),
            selection_sha256: task.manifest.selection_sha256.clone(),
            plan_sha256: plan_sha256.into(),
            name: step.name().into(),
            strategy: match strategy {
                MultiStepRewardStrategy::Mean => "mean",
                MultiStepRewardStrategy::Final => "final",
            }
            .into(),
            min_reward: step.min_reward().map(|gate| match gate {
                StepMinReward::Reward(value) => BTreeMap::from([("reward".into(), *value)]),
                StepMinReward::Metrics(metrics) => metrics.clone(),
            }),
            verifier_mode: task.verifier_mode(),
            workdir: (!task.has_deferred_image_workdir()).then(|| task.manifest.workdir.clone()),
            user: task.manifest.user.clone(),
            verifier_user: task.manifest.verifier_user.clone(),
            agent_network: task.manifest.agent_network.label().into(),
            verifier_network: task.manifest.verifier_network.label().into(),
            image: ReferenceImageBinding::agent(task),
            verifier: task
                .verifier
                .as_ref()
                .map(|verifier| ReferenceVerifierBinding {
                    source_digest: verifier.source_digest.clone(),
                    workdir: verifier.workdir.clone(),
                    image: verifier.image.clone(),
                    registry_image: verifier
                        .registry_image
                        .as_ref()
                        .map(ReferenceImageBinding::registry),
                }),
        }
    }

    /// Writes the exact canonical row and its LF through one streaming writer.
    /// No runtime or preparation authority follows from these descriptive bytes.
    pub fn write_canonical<W: Write + ?Sized>(
        &self,
        output: &mut W,
    ) -> Result<(), serde_json::Error> {
        if self
            .min_reward
            .as_ref()
            .is_some_and(|metrics| metrics.values().any(|value| !value.is_finite()))
        {
            return Err(<serde_json::Error as serde::ser::Error>::custom(
                "nonfinite original program threshold",
            ));
        }
        serde_json::to_writer(&mut *output, self)?;
        output.write_all(b"\n").map_err(serde_json::Error::io)
    }
}

/// Computes the full source plan identity once, without serializing live state.
pub fn execution_plan_sha256(plan: &crate::model::wire::plan::BenchmarkExecutionPlan) -> String {
    let mut material = Vec::new();
    plan.append_identity_material(&mut material);
    format!("{:x}", Sha256::digest(material))
}

/// Incremental input identity only; it grants no execution, closure or grading authority.
pub struct ReferenceProgramBindingHasher {
    separated: Sha256,
    encoded: Sha256,
    encoded_length: u64,
}

impl Default for ReferenceProgramBindingHasher {
    fn default() -> Self {
        let mut separated = Sha256::new();
        separated.update(b"aiperf:reference-program-binding-v2\0");
        Self {
            separated,
            encoded: Sha256::new(),
            encoded_length: 0,
        }
    }
}

impl ReferenceProgramBindingHasher {
    /// Appends one original row in selection/member/ordinal order.
    pub fn push(&mut self, row: &ReferenceProgramStepBinding) -> Result<(), serde_json::Error> {
        row.write_canonical(self)
    }

    /// Hashes already encoded bytes so a reader can compare the independently
    /// expected binding before decoding any untrusted row. Shape/order validation
    /// remains separate; this operation grants no provenance or execution authority.
    pub fn update_encoded(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        self.write_all(bytes)
    }

    /// Finishes the descriptor without adding per-step bulk to key/plan metadata.
    pub fn finish(
        self,
        programs: usize,
        agent_multiplier_bits: Option<u64>,
    ) -> Option<ReferenceProgramTimingBinding> {
        (programs > 0).then(|| ReferenceProgramTimingBinding {
            sha256: format!("{:x}", self.separated.finalize()),
            encoded_sha256: format!("{:x}", self.encoded.finalize()),
            encoded_length: self.encoded_length,
            programs,
            agent_multiplier_bits,
        })
    }
}

impl Write for ReferenceProgramBindingHasher {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let count = u64::try_from(bytes.len()).map_err(|_| std::io::ErrorKind::InvalidData)?;
        let length = self
            .encoded_length
            .checked_add(count)
            .ok_or(std::io::ErrorKind::InvalidData)?;
        self.separated.update(bytes);
        self.encoded.update(bytes);
        self.encoded_length = length;
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
