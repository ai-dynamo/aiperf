// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The immutable facts of one completed local native Harbor evaluation.

use crate::model::core::{ScoreVersion, TrialDefinition};

use crate::execution::{
    FrozenTrialBundle, FrozenTrialError, VerifierResult, execution::DockerImageEvidence,
};
use crate::model::wire::evidence::EvidenceEvent;
use crate::source::import::ImportedTask;

/// Immutable outputs from a completed local native evaluation trial.
pub struct HarborCompletedEvaluation {
    /// Imported owned task snapshot.
    pub imported: ImportedTask,
    /// Resolved trial identity constructed before sandbox provisioning.
    pub trial: TrialDefinition,
    /// Initial immutable score revision.
    pub initial_score: ScoreVersion,
    /// Append-only score regrade.
    pub regraded_score: ScoreVersion,
    /// Completed verifier result over declared artifacts.
    pub verifier_result: VerifierResult,
    /// Inspected local Docker image provenance, not verifier or score authority.
    pub image_evidence: Option<DockerImageEvidence>,
    /// Ordered immutable lifecycle evidence.
    pub evidence: Vec<EvidenceEvent>,
}

impl HarborCompletedEvaluation {
    /// Freezes completed Harbor facts for an evaluator without rerunning a verifier.
    pub fn freeze(&self) -> Result<FrozenTrialBundle, FrozenTrialError> {
        FrozenTrialBundle::new(
            self.trial.identity_digest(),
            self.verifier_result.clone(),
            self.evidence.clone(),
            vec![self.initial_score.clone(), self.regraded_score.clone()],
        )
    }
}
