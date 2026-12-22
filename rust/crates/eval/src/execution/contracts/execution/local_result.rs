// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The immutable outcome of one completed native evaluation and its score derivation.

use crate::model::core::{ScoreVersion, TrialId};
use aiperf_core::digest::artifact_digest::ArtifactDigest;

use crate::execution::{
    RegradeError, SharedVerifierExecutionReceiptV1, VerifierResult,
    execution::{DockerUnverifiedNativeBinding, RetainedVerifierOutput},
};
use crate::model::wire::verifier::RewardDocument;

/// Immutable artifacts and reward emitted by one completed native local evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct LocalExecutionResult {
    /// Declared artifact paths paired with content digests.
    pub artifacts: Vec<(String, ArtifactDigest)>,
    /// Finite verifier reward metrics.
    pub reward: RewardDocument,
    /// Immutable verifier implementation identity that produced the reward.
    pub verifier: ArtifactDigest,
    /// Local Docker image facts, absent for local and unadmitted image sources.
    pub image_binding: Option<DockerUnverifiedNativeBinding>,
    /// Completed Shared verification lineage, absent outside its authorized producer.
    pub shared_execution_receipt: Option<SharedVerifierExecutionReceiptV1>,
    /// Bounded, redacted verifier stdout/stderr retained for the trial record
    /// (ordinary Harbor live). Diagnostic only: it never feeds the reward.
    pub verifier_output: Option<RetainedVerifierOutput>,
}

impl LocalExecutionResult {
    /// Binds this outcome's reward to the trial, through the Shared execution
    /// receipt when one was produced.
    pub fn verifier_result(
        &self,
        trial_id: TrialId,
        rationale: ArtifactDigest,
    ) -> Result<VerifierResult, RegradeError> {
        match &self.shared_execution_receipt {
            Some(receipt) => {
                receipt
                    .validate_execution_result(&trial_id, self)
                    .map_err(RegradeError::InvalidSharedExecution)?;
                VerifierResult::from_shared_execution(
                    receipt.clone(),
                    self.reward.clone(),
                    rationale,
                )
            }
            None => VerifierResult::new(
                trial_id,
                self.verifier.clone(),
                self.artifacts
                    .iter()
                    .map(|(_, digest)| digest.clone())
                    .collect(),
                self.reward.clone(),
                rationale,
            ),
        }
    }

    /// Produces the initial immutable score revision from this verifier result.
    pub fn initial_score(
        &self,
        trial_id: TrialId,
        metric: impl Into<String>,
        rationale: ArtifactDigest,
    ) -> Result<ScoreVersion, RegradeError> {
        let metric = metric.into();
        let value = self
            .reward
            .metrics
            .get(&metric)
            .copied()
            .ok_or_else(|| RegradeError::MetricNotFound(metric.clone()))?;
        let result = self.verifier_result(trial_id.clone(), rationale.clone())?;
        ScoreVersion::initial(
            trial_id,
            self.verifier.clone(),
            result.score_evidence()?,
            metric,
            value,
            rationale,
        )
        .map_err(RegradeError::InvalidScore)
    }
}
