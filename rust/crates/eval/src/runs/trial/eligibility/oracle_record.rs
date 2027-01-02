// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original Oracle reporting projections. Decoding never recreates live state or grading authority.

use crate::execution::task::image::ImageEmulation;
use crate::model::wire::artifact_capture::ArtifactCaptureSeal;
use crate::model::wire::fresh_replay::FreshReplaySeal;
use crate::model::wire::step::identity::StepKey;
use crate::model::wire::trial::record::StageFailure;
use crate::model::wire::trial::record::VerifyRecord;
use crate::model::wire::trial::record::reference_solution::ReferenceSolutionRecord;
use crate::model::wire::trial::stage::TrialStage;
use crate::runs::trial::{OracleRun, StepProgramError, TrialRecord};
use serde::{Deserialize, Serialize};

/// Actual retained patch identity; the original bytes are a separate streamed file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct OraclePatchObservation {
    pub(super) sha256: String,
    pub(super) base_tree: String,
}

/// Original returned observations, separate from the earlier immutable verifier witness.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct OracleStepObservation {
    pub(super) schema: String,
    pub(super) step: StepKey,
    pub(super) reference_solution: Option<ReferenceSolutionRecord>,
    pub(super) verification: VerifyRecord,
    pub(super) secondary_stage_failures: Vec<StageFailure>,
    pub(super) teardown_errors: Vec<String>,
    pub(super) image_id: Option<String>,
    pub(super) verifier_image_id: Option<String>,
    pub(super) selected_verifier_image_id: Option<String>,
    pub(super) effective_workdir: Option<String>,
    pub(super) image_emulation: Option<ImageEmulation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) base_commit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) base_tree: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) fresh_replay: Option<FreshReplaySeal>,
    pub(super) patch: Option<OraclePatchObservation>,
    pub(super) has_patch_file: bool,
    pub(super) capture: Option<ArtifactCaptureSeal>,
    pub(super) verifier_capture: Option<ArtifactCaptureSeal>,
    pub(super) has_verifier_output: bool,
    pub(super) has_session_file: bool,
}

impl OracleStepObservation {
    pub(super) const SCHEMA: &str = "aiperf.eval.oracle-step-record/1";

    pub(super) fn from_record(step: StepKey, record: &TrialRecord) -> anyhow::Result<Self> {
        anyhow::ensure!(
            record.agent.is_none()
                && record.agent_failure.is_none()
                && record.external_terminal.is_none(),
            "Oracle record contains non-reference Agent observations"
        );
        Ok(Self {
            schema: Self::SCHEMA.into(),
            step,
            reference_solution: record.reference_solution,
            verification: record.verification.clone(),
            secondary_stage_failures: record.secondary_stage_failures.clone(),
            teardown_errors: record.teardown_errors.clone(),
            image_id: record.image_id.clone(),
            verifier_image_id: record.verifier_image_id.clone(),
            selected_verifier_image_id: record.selected_verifier_image_id.clone(),
            effective_workdir: record.effective_workdir.clone(),
            image_emulation: record.image_emulation.clone(),
            base_commit: record.base_commit.clone(),
            base_tree: record.base_tree.clone(),
            // Only the actual durable freeze result supplies this byte seal.
            fresh_replay: None,
            patch: record.patch.as_ref().map(|patch| OraclePatchObservation {
                sha256: patch.sha256.clone(),
                base_tree: patch.base_tree.clone(),
            }),
            has_patch_file: false,
            capture: None,
            verifier_capture: None,
            has_verifier_output: false,
            has_session_file: false,
        })
    }
}

pub(super) fn has_selection_failure(
    verification: &VerifyRecord,
    reference: Option<ReferenceSolutionRecord>,
    secondary: &[StageFailure],
    teardown: &[String],
) -> bool {
    !secondary.is_empty()
        || !teardown.is_empty()
        || matches!(verification, VerifyRecord::Failed { .. })
        || matches!(
            reference,
            Some(ReferenceSolutionRecord::MissingSolution { .. })
        )
}

/// Actual returned kernel disposition, never inferred from diagnostics or a stop reason.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum OracleProgramDisposition {
    Completed {},
    StepFailed {
        step: StepKey,
        stage: TrialStage,
        reason: String,
    },
    PublicationFailed {
        step: StepKey,
    },
    SelectionFailed {
        reason: String,
    },
}

/// Projects borrowed original records without fabricating a missing or failed step.
pub(super) fn original_records(
    run: &OracleRun,
) -> anyhow::Result<(OracleProgramDisposition, Vec<&TrialRecord>)> {
    let OracleRun::Program {
        result,
        completed_prefix,
    } = run
    else {
        anyhow::bail!("original Oracle program returned a singleton disposition");
    };
    match result {
        Ok(outcome) => {
            anyhow::ensure!(
                completed_prefix.is_empty(),
                "successful Oracle result has a foreign prefix"
            );
            Ok((
                OracleProgramDisposition::Completed {},
                outcome.steps.iter().collect(),
            ))
        }
        Err(StepProgramError::Step {
            step,
            stage,
            reason,
            record,
        }) => {
            anyhow::ensure!(
                completed_prefix.len() == step.ordinal as usize,
                "original Oracle failure prefix is incomplete"
            );
            let mut records: Vec<_> = completed_prefix.iter().collect();
            records.push(record.as_ref());
            Ok((
                OracleProgramDisposition::StepFailed {
                    step: step.as_ref().clone(),
                    stage: *stage,
                    reason: reason.clone(),
                },
                records,
            ))
        }
        Err(StepProgramError::Publication { step, record, .. }) => {
            anyhow::ensure!(
                completed_prefix.len() == step.ordinal as usize,
                "original Oracle publication prefix is incomplete"
            );
            let mut records: Vec<_> = completed_prefix.iter().collect();
            records.push(record.as_ref());
            Ok((
                OracleProgramDisposition::PublicationFailed {
                    step: step.as_ref().clone(),
                },
                records,
            ))
        }
        Err(StepProgramError::Selection(error)) => Ok((
            OracleProgramDisposition::SelectionFailed {
                reason: error.to_string(),
            },
            completed_prefix.iter().collect(),
        )),
    }
}
