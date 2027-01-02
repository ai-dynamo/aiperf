// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original per-step retained-input publication at the real freeze boundary.
//! These observations authorize no runtime, live-state continuation, or grading.

use crate::model::wire::fresh_replay::{FreshReplaySeal, StepInputSeal};
use crate::model::wire::step::identity::StepKey;
use crate::model::wire::trial::record::agent::AgentOutcomeDocument;
use crate::runs::trial::TrialRecord;

use crate::runs::scheduler::trial_worker::{PatchDocument, TrialDocument};

/// Original selected inputs persisted before the step seal is acknowledged.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct FrozenStepInputs {
    pub(super) schema: String,
    pub(super) step: StepKey,
    pub(super) inputs: TrialDocument,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) fresh_replay: Option<FreshReplaySeal>,
    pub(super) agent_failure: Option<crate::model::wire::trial::record::OrdinaryAgentFailure>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) reference_solution:
        Option<crate::model::wire::trial::record::reference_solution::ReferenceSolutionRecord>,
}

impl FrozenStepInputs {
    pub(super) fn seal(&self) -> Option<StepInputSeal> {
        self.inputs
            .artifacts
            .clone()
            .map(|artifacts| StepInputSeal {
                artifacts,
                fresh_replay: self.fresh_replay.clone(),
            })
    }
}

/// Persists the original capture and selected input observations, without rebinding.
pub(super) fn publish(
    directory: &super::StepDirectory,
    step: &StepKey,
    record: &TrialRecord,
    seal: StepInputSeal,
) -> Result<(), String> {
    // The shared input codec already created and synced the original Di.
    let inputs = TrialDocument {
        verification_authority: record.verification_authority,
        schema: crate::model::core::TRIAL_SCHEMA.to_owned(),
        key: step.attempt.clone(),
        image_id: record.image_id.clone(),
        image_emulation: record.image_emulation.clone(),
        effective_workdir: record.effective_workdir.clone(),
        selected_verifier_image_id: record.selected_verifier_image_id.clone(),
        verifier_image_id: record.verifier_image_id.clone(),
        artifacts: Some(seal.artifacts),
        base_commit: record.base_commit.clone(),
        base_tree: record.base_tree.clone(),
        agent: record
            .agent
            .as_ref()
            .map(AgentOutcomeDocument::from_outcome),
        provider_setup: record.provider_setup.clone(),
        external_agent: None,
        patch: record.patch.as_ref().map(|patch| PatchDocument {
            oversized: patch.bytes.len() as u64 > crate::runs::trial::PATCH_ANOMALY_BYTES,
            path: "patch.diff".to_owned(),
            bytes: patch.bytes.len() as u64,
            sha256: patch.sha256.clone(),
        }),
        client_capture: None,
        token_source: None,
        clock: None,
    };
    let payload = serde_json::to_vec_pretty(&FrozenStepInputs {
        schema: if seal.fresh_replay.is_some() {
            "aiperf.eval.frozen-step-inputs/2"
        } else {
            "aiperf.eval.frozen-step-inputs/1"
        }
        .to_owned(),
        step: step.clone(),
        inputs,
        fresh_replay: seal.fresh_replay,
        agent_failure: record.agent_failure.clone(),
        reference_solution: record.reference_solution,
    })
    .map_err(|error| format!("serializing original frozen step inputs: {error}"))?;
    directory.write("frozen-inputs.json", &payload)
}
