// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Append-only immutable evidence identities for evaluation trials.

use std::fmt::{self, Display, Formatter};

use serde::Serialize;

use crate::model::core::identity::append_identity_field;
use crate::model::core::{
    EvalTaskRef, MaterializedArtifactManifest, ScoreVersion, TrialDefinition, TrialId,
};
use aiperf_core::digest::artifact_digest::ArtifactDigest;

use super::VerifierResult;
use crate::model::wire::evidence::EvidenceEvent;

/// Completed local Shared verification, not independent or isolated verification.
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct SharedVerifierExecutionReceiptV1 {
    trial: ArtifactDigest,
    task: EvalTaskRef,
    trial_id: TrialId,
    source: ArtifactDigest,
    verifier: ArtifactDigest,
    verifier_test_root: String,
    image: crate::execution::DockerImageEvidence,
    artifacts: MaterializedArtifactManifest,
    agent_completion: ArtifactDigest,
    verifier_exit_status: u8,
    reward_artifact: ArtifactDigest,
    has_reward_json: bool,
    reward: ArtifactDigest,
    workspace_scope: &'static str,
    digest: ArtifactDigest,
}

impl SharedVerifierExecutionReceiptV1 {
    // A provider may call this only after agent, Shared files, and owned-resource cleanup.
    // The Shared-custody regression tests are the current minters; production flows carry
    // receipts only as already-validated optional evidence on `LocalExecutionResult`.
    #[cfg(any(test, feature = "test-util"))]
    #[allow(clippy::too_many_arguments)]
    pub fn from_completed_shared_execution(
        trial: &TrialDefinition,
        trial_id: TrialId,
        source_digest: ArtifactDigest,
        image_binding: &crate::execution::DockerUnverifiedNativeBinding,
        verifier_test_root: &str,
        artifacts: MaterializedArtifactManifest,
        agent_completion_digest: ArtifactDigest,
        verifier_exit_status: u8,
        reward_artifact_digest: ArtifactDigest,
        has_reward_json: bool,
        reward: &crate::model::wire::verifier::RewardDocument,
    ) -> Result<Self, SharedVerifierExecutionReceiptError> {
        if image_binding.source_digest() != &source_digest {
            return Err(SharedVerifierExecutionReceiptError::SourceMismatch);
        }
        let root = std::path::Path::new(verifier_test_root);
        if verifier_test_root.is_empty()
            || root.is_absolute()
            || root
                .components()
                .any(|part| !matches!(part, std::path::Component::Normal(_)))
        {
            return Err(SharedVerifierExecutionReceiptError::VerifierMismatch);
        }
        let canonical = MaterializedArtifactManifest::new(artifacts.artifacts.clone())
            .map_err(|_| SharedVerifierExecutionReceiptError::ArtifactMismatch)?;
        if canonical != artifacts {
            return Err(SharedVerifierExecutionReceiptError::ArtifactMismatch);
        }
        let reward = reward_identity(reward)?;
        let trial_definition_digest = trial.identity_digest();
        let identity = image_binding.identity();
        let mut bytes = Vec::new();
        for (tag, value) in [
            ("domain", "aiperf-eval-shared-verifier-execution-v1"),
            ("trial", trial_definition_digest.as_str()),
            ("task-id", trial.task.id.as_str()),
            ("task", trial.task.digest.as_str()),
            ("trial_id", trial_id.as_str()),
            ("source", source_digest.as_str()),
            ("verifier", trial.verifier.as_str()),
            ("verifier-test-root", verifier_test_root),
            ("image-id", identity.image_id()),
            ("image-os", identity.os()),
            ("image-architecture", identity.architecture()),
            ("platform-admission", image_binding.platform_admission()),
            ("artifacts", artifacts.digest.as_str()),
            ("agent-completion", agent_completion_digest.as_str()),
            ("reward-artifact", reward_artifact_digest.as_str()),
            ("reward", reward.as_str()),
            ("workspace", "shared_unisolated"),
            ("agent-cleanup", "completed"),
            ("shared-file-cleanup", "completed"),
            ("owned-resource-cleanup", "completed"),
        ] {
            append_identity_field(&mut bytes, tag, value.as_bytes());
        }
        append_identity_field(&mut bytes, "verifier-exit", &[verifier_exit_status]);
        append_identity_field(&mut bytes, "reward-json", &[u8::from(has_reward_json)]);
        Ok(Self {
            trial: trial_definition_digest,
            task: trial.task.clone(),
            trial_id,
            source: source_digest,
            verifier: trial.verifier.clone(),
            verifier_test_root: verifier_test_root.to_owned(),
            image: image_binding.evidence(),
            artifacts,
            agent_completion: agent_completion_digest,
            verifier_exit_status,
            reward_artifact: reward_artifact_digest,
            has_reward_json,
            reward,
            workspace_scope: "shared_unisolated",
            digest: ArtifactDigest::from_bytes(&bytes),
        })
    }

    /// Borrows the completed execution identity.
    pub fn identity_digest(&self) -> &ArtifactDigest {
        &self.digest
    }

    /// Reports the fixed, non-isolated workspace qualification.
    #[cfg(any(test, feature = "test-util"))]
    pub fn workspace_scope(&self) -> &'static str {
        self.workspace_scope
    }

    // Collection keys are relative transfer destinations, not task-container paths.
    pub fn materialized_collection(
        artifacts: &[(String, ArtifactDigest)],
    ) -> Result<MaterializedArtifactManifest, SharedVerifierExecutionReceiptError> {
        let mut rooted = Vec::with_capacity(artifacts.len());
        for (path, digest) in artifacts {
            if path.is_empty()
                || !std::path::Path::new(path)
                    .components()
                    .all(|part| matches!(part, std::path::Component::Normal(_)))
            {
                return Err(SharedVerifierExecutionReceiptError::ArtifactMismatch);
            }
            rooted.push((format!("/{path}"), digest.clone()));
        }
        MaterializedArtifactManifest::new(rooted)
            .map_err(|_| SharedVerifierExecutionReceiptError::ArtifactMismatch)
    }

    pub(crate) fn trial_id(&self) -> &TrialId {
        &self.trial_id
    }

    pub(crate) fn verifier(&self) -> &ArtifactDigest {
        &self.verifier
    }

    pub fn declared_evidence(&self) -> Vec<ArtifactDigest> {
        self.artifacts
            .artifacts
            .iter()
            .map(|(_, digest)| digest.clone())
            .collect()
    }

    pub(crate) fn validate_trial_definition_digest(
        &self,
        trial: &ArtifactDigest,
    ) -> Result<(), SharedVerifierExecutionReceiptError> {
        if trial != &self.trial {
            return Err(SharedVerifierExecutionReceiptError::TrialMismatch);
        }
        Ok(())
    }

    pub(crate) fn validate_verifier_result(
        &self,
        result: &VerifierResult,
    ) -> Result<(), SharedVerifierExecutionReceiptError> {
        if result.trial_id != self.trial_id {
            return Err(SharedVerifierExecutionReceiptError::TrialIdMismatch);
        }
        if result.verifier != self.verifier {
            return Err(SharedVerifierExecutionReceiptError::VerifierMismatch);
        }
        if result.evidence != self.declared_evidence() {
            return Err(SharedVerifierExecutionReceiptError::ArtifactMismatch);
        }
        if reward_identity(&result.reward)? != self.reward {
            return Err(SharedVerifierExecutionReceiptError::RewardMismatch);
        }
        Ok(())
    }

    pub fn validate_completed_execution(
        &self,
        imported: &crate::source::import::ImportedTask,
        trial: &TrialDefinition,
        trial_id: &TrialId,
        execution: &crate::execution::LocalExecutionResult,
    ) -> Result<(), SharedVerifierExecutionReceiptError> {
        self.validate_trial_definition_digest(&trial.identity_digest())?;
        if imported.task != self.task || trial.task != self.task {
            return Err(SharedVerifierExecutionReceiptError::TaskMismatch);
        }
        if imported.report.source_digest != self.source {
            return Err(SharedVerifierExecutionReceiptError::SourceMismatch);
        }
        self.validate_execution_result(trial_id, execution)?;
        if trial.verifier != self.verifier {
            return Err(SharedVerifierExecutionReceiptError::VerifierMismatch);
        }
        let artifacts = &self.artifacts;
        let plan = imported.package.execution_plan();
        let [step] = plan.steps() else {
            return Err(SharedVerifierExecutionReceiptError::VerifierMismatch);
        };
        if step.verifier().mode() != crate::model::wire::verifier::VerifierMode::Shared
            || step.verifier_test_root() != self.verifier_test_root
        {
            return Err(SharedVerifierExecutionReceiptError::VerifierMismatch);
        }
        if step.artifacts().is_empty() && !artifacts.artifacts.is_empty() {
            return Err(SharedVerifierExecutionReceiptError::ArtifactMismatch);
        }
        for declaration in step
            .artifacts()
            .iter()
            .filter(|artifact| artifact.is_exact_file())
        {
            let target = format!("/{}", declaration.output_target());
            if !artifacts.artifacts.iter().any(|(path, _)| path == &target) {
                return Err(SharedVerifierExecutionReceiptError::ArtifactMismatch);
            }
        }
        Ok(())
    }

    pub fn validate_execution_result(
        &self,
        trial_id: &TrialId,
        execution: &crate::execution::LocalExecutionResult,
    ) -> Result<(), SharedVerifierExecutionReceiptError> {
        if trial_id != &self.trial_id {
            return Err(SharedVerifierExecutionReceiptError::TrialIdMismatch);
        }
        if execution.verifier != self.verifier {
            return Err(SharedVerifierExecutionReceiptError::VerifierMismatch);
        }
        if execution
            .image_binding
            .as_ref()
            .map(|binding| binding.evidence())
            .as_ref()
            != Some(&self.image)
        {
            return Err(SharedVerifierExecutionReceiptError::ImageMismatch);
        }
        if Self::materialized_collection(&execution.artifacts)? != self.artifacts {
            return Err(SharedVerifierExecutionReceiptError::ArtifactMismatch);
        }
        if reward_identity(&execution.reward)? != self.reward {
            return Err(SharedVerifierExecutionReceiptError::RewardMismatch);
        }
        Ok(())
    }
}

fn reward_identity(
    reward: &crate::model::wire::verifier::RewardDocument,
) -> Result<ArtifactDigest, SharedVerifierExecutionReceiptError> {
    if reward.metrics.is_empty()
        || reward
            .metrics
            .iter()
            .any(|(name, value)| name.trim().is_empty() || !value.is_finite())
    {
        return Err(SharedVerifierExecutionReceiptError::InvalidReward);
    }
    let mut bytes = Vec::new();
    append_identity_field(&mut bytes, "domain", b"aiperf-eval-reward-document-v1");
    for (name, value) in &reward.metrics {
        append_identity_field(&mut bytes, "metric", name.as_bytes());
        append_identity_field(&mut bytes, "value", &value.to_bits().to_be_bytes());
    }
    Ok(ArtifactDigest::from_bytes(&bytes))
}

/// A completed Shared receipt disagrees with its immutable execution inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SharedVerifierExecutionReceiptError {
    /// Imported package identity changed.
    TaskMismatch,
    /// Opened source identity changed.
    SourceMismatch,
    /// Resolved trial identity changed.
    TrialMismatch,
    /// Execution trial identity changed.
    TrialIdMismatch,
    /// Selected verifier or topology changed.
    VerifierMismatch,
    /// Inspected local image binding changed.
    ImageMismatch,
    /// Declared or materialized artifacts changed.
    ArtifactMismatch,
    /// Parsed reward changed.
    RewardMismatch,
    /// Reward metrics are empty, unnamed, or non-finite.
    InvalidReward,
}

impl Display for SharedVerifierExecutionReceiptError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::TaskMismatch => "Shared execution task mismatch",
            Self::SourceMismatch => "Shared execution source mismatch",
            Self::TrialMismatch => "Shared execution trial mismatch",
            Self::TrialIdMismatch => "Shared execution trial identity mismatch",
            Self::VerifierMismatch => "Shared execution verifier mismatch",
            Self::ImageMismatch => "Shared execution image mismatch",
            Self::ArtifactMismatch => "Shared execution artifact mismatch",
            Self::RewardMismatch => "Shared execution reward mismatch",
            Self::InvalidReward => "Shared execution reward is invalid",
        })
    }
}

impl std::error::Error for SharedVerifierExecutionReceiptError {}

/// Immutable evidence and score lineage frozen from one completed Harbor trial.
#[derive(Clone, Debug, PartialEq)]
pub struct FrozenTrialBundle {
    trial_definition_digest: ArtifactDigest,
    trial_id: TrialId,
    lifecycle_evidence: Vec<EvidenceEvent>,
    verifier_result: VerifierResult,
    score_lineage: Vec<ScoreVersion>,
}

impl FrozenTrialBundle {
    /// Computes an identity that covers the frozen lifecycle, verifier inputs, and score lineage.
    pub fn identity_digest(&self) -> ArtifactDigest {
        let mut bytes = Vec::new();
        append_identity_field(&mut bytes, "domain", b"aiperf-eval-frozen-trial-v1");
        append_identity_field(
            &mut bytes,
            "trial",
            self.trial_definition_digest.as_str().as_bytes(),
        );
        append_identity_field(&mut bytes, "trial_id", self.trial_id.as_str().as_bytes());
        append_identity_field(
            &mut bytes,
            "lifecycle",
            self.lifecycle_evidence_digest().as_str().as_bytes(),
        );
        for evidence in self.verifier_input_evidence() {
            append_identity_field(&mut bytes, "verifier-input", evidence.as_str().as_bytes());
        }
        if let Some(receipt) = self.verifier_execution_receipt() {
            append_identity_field(
                &mut bytes,
                "shared-verifier-execution",
                receipt.identity_digest().as_str().as_bytes(),
            );
        }
        for score in &self.score_lineage {
            append_identity_field(
                &mut bytes,
                "score",
                score.identity_digest().as_str().as_bytes(),
            );
        }
        ArtifactDigest::from_bytes(&bytes)
    }

    /// Borrows the immutable verifier result over the declared artifact inputs.
    pub fn verifier_result(&self) -> &VerifierResult {
        &self.verifier_result
    }

    /// Borrows the append-only trial identity.
    pub fn trial_id(&self) -> &TrialId {
        &self.trial_id
    }

    /// Borrows the immutable trial-definition content digest.
    pub fn trial_definition_digest(&self) -> &ArtifactDigest {
        &self.trial_definition_digest
    }

    /// Freezes a completed trial without treating lifecycle facts as verifier inputs.
    pub fn new(
        trial_definition_digest: ArtifactDigest,
        verifier_result: VerifierResult,
        lifecycle_evidence: Vec<EvidenceEvent>,
        score_lineage: Vec<ScoreVersion>,
    ) -> Result<Self, FrozenTrialError> {
        let trial_id = verifier_result.trial_id.clone();
        if lifecycle_evidence.is_empty() {
            return Err(FrozenTrialError::EmptyLifecycleEvidence);
        }
        if let Some(receipt) = verifier_result.shared_execution_receipt() {
            receipt
                .validate_trial_definition_digest(&trial_definition_digest)
                .and_then(|()| receipt.validate_verifier_result(&verifier_result))
                .map_err(FrozenTrialError::InvalidSharedExecution)?;
        } else if verifier_result.evidence.is_empty() {
            return Err(FrozenTrialError::EmptyVerifierInputEvidence);
        }
        let score_evidence = verifier_result
            .score_evidence()
            .map_err(|_| FrozenTrialError::EmptyVerifierInputEvidence)?;
        for (index, evidence) in lifecycle_evidence.iter().enumerate() {
            if evidence.trial_id != trial_id {
                return Err(FrozenTrialError::LifecycleTrialMismatch { index });
            }
            let expected = u64::try_from(index)
                .map_err(|_| FrozenTrialError::LifecycleSequenceOverflow { index })?;
            if evidence.sequence != expected {
                return Err(FrozenTrialError::NonContiguousLifecycleSequence {
                    index,
                    expected,
                    actual: evidence.sequence,
                });
            }
        }
        if score_lineage.is_empty() {
            return Err(FrozenTrialError::EmptyScoreLineage);
        }
        let mut predecessor = None;
        for (index, score) in score_lineage.iter().enumerate() {
            if score.trial_id != trial_id {
                return Err(FrozenTrialError::ScoreTrialMismatch { index });
            }
            let expected = u32::try_from(index)
                .map_err(|_| FrozenTrialError::ScoreVersionOverflow { index })?;
            if score.version != expected {
                return Err(FrozenTrialError::NonContiguousScoreVersion {
                    index,
                    expected,
                    actual: score.version,
                });
            }
            if score.evidence != score_evidence {
                return Err(FrozenTrialError::ScoreVerifierInputMismatch { index });
            }
            if score.evaluator != verifier_result.verifier {
                return Err(FrozenTrialError::ScoreEvaluatorMismatch { index });
            }
            if verifier_result
                .reward
                .metrics
                .get(&score.metric)
                .is_none_or(|value| value.to_bits() != score.value.to_bits())
            {
                return Err(FrozenTrialError::ScoreRewardMismatch { index });
            }
            if score.predecessor != predecessor {
                return Err(FrozenTrialError::ScorePredecessorMismatch { index });
            }
            predecessor = Some(score.identity_digest());
        }
        Ok(Self {
            trial_definition_digest,
            trial_id,
            lifecycle_evidence,
            verifier_result,
            score_lineage,
        })
    }

    /// Borrows the ordered lifecycle facts without relabeling them as verifier inputs.
    pub fn lifecycle_evidence(&self) -> &[EvidenceEvent] {
        &self.lifecycle_evidence
    }

    /// Borrows exactly the declared-artifact evidence supplied to the verifier.
    pub fn verifier_input_evidence(&self) -> &[ArtifactDigest] {
        &self.verifier_result.evidence
    }

    /// Borrows completed Shared provenance separately from declared verifier inputs.
    pub fn verifier_execution_receipt(&self) -> Option<&SharedVerifierExecutionReceiptV1> {
        self.verifier_result.shared_execution_receipt()
    }

    /// Borrows every append-only score revision for the frozen trial.
    pub fn score_lineage(&self) -> &[ScoreVersion] {
        &self.score_lineage
    }

    /// Borrows the selected latest immutable score revision.
    #[cfg(any(test, feature = "test-util"))]
    pub fn selected_score(&self) -> Option<&ScoreVersion> {
        self.score_lineage.last()
    }

    /// Computes a stable identity for the ordered lifecycle facts only.
    pub fn lifecycle_evidence_digest(&self) -> ArtifactDigest {
        let mut bytes = Vec::new();
        append_identity_field(&mut bytes, "domain", b"aiperf-eval-lifecycle-evidence-v1");
        for evidence in &self.lifecycle_evidence {
            append_identity_field(
                &mut bytes,
                "lifecycle-evidence",
                evidence.identity_digest().as_str().as_bytes(),
            );
        }
        ArtifactDigest::from_bytes(&bytes)
    }
}

/// Invalid evidence or score lineage supplied for a frozen trial.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FrozenTrialError {
    /// A completed trial must retain at least one lifecycle fact.
    EmptyLifecycleEvidence,
    /// A verifier must receive at least one declared artifact identity.
    EmptyVerifierInputEvidence,
    /// Completed Shared provenance disagrees with the frozen trial or result.
    InvalidSharedExecution(SharedVerifierExecutionReceiptError),
    /// A lifecycle fact belonged to another trial.
    LifecycleTrialMismatch {
        /// Index of the mismatched lifecycle fact.
        index: usize,
    },
    /// The lifecycle index did not fit in its wire sequence field.
    LifecycleSequenceOverflow {
        /// Index that could not be represented.
        index: usize,
    },
    /// Lifecycle sequences must begin at zero and append without gaps.
    NonContiguousLifecycleSequence {
        /// Index of the invalid lifecycle fact.
        index: usize,
        /// Required sequence value.
        expected: u64,
        /// Observed sequence value.
        actual: u64,
    },
    /// A frozen trial requires an initial score and its regrades.
    EmptyScoreLineage,
    /// A score belonged to another trial.
    ScoreTrialMismatch {
        /// Index of the mismatched score.
        index: usize,
    },
    /// The score index did not fit in its immutable version field.
    ScoreVersionOverflow {
        /// Index that could not be represented.
        index: usize,
    },
    /// Score versions must begin at zero and append without gaps.
    NonContiguousScoreVersion {
        /// Index of the invalid score.
        index: usize,
        /// Required version value.
        expected: u32,
        /// Observed version value.
        actual: u32,
    },
    /// A score changed the declared artifact evidence supplied to the verifier.
    ScoreVerifierInputMismatch {
        /// Index of the score with different verifier inputs.
        index: usize,
    },
    /// A score was not produced by the frozen verifier identity.
    ScoreEvaluatorMismatch {
        /// Index of the score with a foreign evaluator identity.
        index: usize,
    },
    /// A score did not preserve a named value emitted by the frozen verifier.
    ScoreRewardMismatch {
        /// Index of the score outside the frozen verifier reward document.
        index: usize,
    },
    /// A score did not name the immediately preceding immutable revision.
    ScorePredecessorMismatch {
        /// Index of the score with an invalid predecessor.
        index: usize,
    },
}

impl Display for FrozenTrialError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyLifecycleEvidence => {
                formatter.write_str("frozen trial requires lifecycle evidence")
            }
            Self::EmptyVerifierInputEvidence => {
                formatter.write_str("frozen trial requires verifier input evidence")
            }
            Self::InvalidSharedExecution(error) => error.fmt(formatter),
            Self::LifecycleTrialMismatch { index } => {
                write!(
                    formatter,
                    "lifecycle evidence {index} belongs to another trial"
                )
            }
            Self::LifecycleSequenceOverflow { index } => {
                write!(
                    formatter,
                    "lifecycle evidence {index} exceeds sequence capacity"
                )
            }
            Self::NonContiguousLifecycleSequence {
                index,
                expected,
                actual,
            } => write!(
                formatter,
                "lifecycle evidence {index} has sequence {actual}, expected {expected}"
            ),
            Self::EmptyScoreLineage => formatter.write_str("frozen trial requires score lineage"),
            Self::ScoreTrialMismatch { index } => {
                write!(formatter, "score {index} belongs to another trial")
            }
            Self::ScoreVersionOverflow { index } => {
                write!(formatter, "score {index} exceeds version capacity")
            }
            Self::NonContiguousScoreVersion {
                index,
                expected,
                actual,
            } => write!(
                formatter,
                "score {index} has version {actual}, expected {expected}"
            ),
            Self::ScoreVerifierInputMismatch { index } => {
                write!(formatter, "score {index} changed verifier input evidence")
            }
            Self::ScoreEvaluatorMismatch { index } => {
                write!(formatter, "score {index} has a foreign evaluator identity")
            }
            Self::ScoreRewardMismatch { index } => {
                write!(formatter, "score {index} differs from the verifier reward")
            }
            Self::ScorePredecessorMismatch { index } => {
                write!(formatter, "score {index} has an invalid predecessor")
            }
        }
    }
}

impl std::error::Error for FrozenTrialError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::wire::verifier::RewardDocument;

    #[test]
    fn collection_projection_rejects_unsafe_keys_and_invalid_reward_or_manifest() {
        for path in ["", "/absolute", "../parent", "dir/../file"] {
            assert!(
                SharedVerifierExecutionReceiptV1::materialized_collection(&[(
                    path.to_owned(),
                    ArtifactDigest::from_bytes(b"file")
                )])
                .is_err()
            );
        }
        let mut invalid = RewardDocument::parse(None, Some(b"0")).unwrap();
        invalid.metrics.insert("reward".to_owned(), f64::NAN);
        assert_eq!(
            reward_identity(&invalid),
            Err(SharedVerifierExecutionReceiptError::InvalidReward)
        );
        let projected = SharedVerifierExecutionReceiptV1::materialized_collection(&[(
            "dir/file".to_owned(),
            ArtifactDigest::from_bytes(b"file"),
        )])
        .unwrap();
        assert_eq!(projected.artifacts[0].0, "/dir/file");
    }
}
