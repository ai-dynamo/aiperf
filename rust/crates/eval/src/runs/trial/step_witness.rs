// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original per-step witness persistence, shared by application compositions.
//! A durable witness is descriptive; only its owning journal's closure ACK
//! admits a successor or selects it as a program constituent.

#[cfg(unix)]
use std::fs::File;
#[cfg(not(unix))]
use std::path::Path;

use crate::model::wire::step::identity::{StepKey, StepPublicationError};
use crate::model::wire::step::result::{
    ProgramStepWitness, StepCaptureReference, StepVerificationWitness,
};
use crate::model::wire::trial::record::VerifyRecord;
use aiperf_core::model::agent::trajectory::BlobRef;
use sha2::{Digest, Sha256};

use crate::runs::trial::TrialRecord;

#[cfg(test)]
mod tests;

/// Schema of the original step's descriptive verifier witness.
pub const WITNESS_SCHEMA: &str = "aiperf.eval.step-verification/1";
const VERIFICATION_RECORD: &str = "verification.json";

/// Writes an original witness under its already-held generation directory.
/// The caller seals the exact verifier report through its original blob owner
/// and validates the directory's trial/generation binding before this call.
#[cfg(unix)]
pub fn write_at(
    directory: &File,
    step: &StepKey,
    generation: u32,
    record: &TrialRecord,
    report: Option<BlobRef>,
    capture: Option<StepCaptureReference>,
) -> Result<ProgramStepWitness, StepPublicationError> {
    let (payload, reference) = payload(step, generation, record, report, capture)?;
    aiperf_core::fsio::artifact_file::write_create_new_at(directory, VERIFICATION_RECORD, &payload)
        .map_err(|_| StepPublicationError::NotDurable)?;
    directory
        .sync_all()
        .map_err(|_| StepPublicationError::NotDurable)?;
    Ok(reference)
}

/// Writes an original witness on a host without descriptor-relative custody.
/// This path makes no held-directory guarantee; publication is not closure.
#[cfg(not(unix))]
pub fn write(
    directory: &Path,
    step: &StepKey,
    generation: u32,
    record: &TrialRecord,
    report: Option<BlobRef>,
    capture: Option<StepCaptureReference>,
) -> Result<ProgramStepWitness, StepPublicationError> {
    let (payload, reference) = payload(step, generation, record, report, capture)?;
    aiperf_core::fsio::artifact_file::write_create_new(
        &directory.join(VERIFICATION_RECORD),
        &payload,
    )
    .map_err(|_| StepPublicationError::NotDurable)?;
    Ok(reference)
}

fn payload(
    step: &StepKey,
    generation: u32,
    record: &TrialRecord,
    report: Option<BlobRef>,
    capture: Option<StepCaptureReference>,
) -> Result<(Vec<u8>, ProgramStepWitness), StepPublicationError> {
    if matches!(
        record.verification,
        VerifyRecord::Verified { .. }
            | VerifyRecord::PatchTooLarge { .. }
            | VerifyRecord::PatchApplyFailed {}
    ) && report.is_none()
    {
        return Err(StepPublicationError::NotDurable);
    }
    let witness = StepVerificationWitness {
        schema: WITNESS_SCHEMA.to_owned(),
        step: step.clone(),
        generation,
        stop: record.agent.as_ref().map(|outcome| outcome.stop),
        agent: record
            .agent
            .as_ref()
            .map(crate::model::wire::trial::record::agent::AgentOutcomeDocument::from_outcome),
        agent_failure: record.agent_failure.clone(),
        reference_solution: record.reference_solution,
        verification: record.verification.clone(),
        report,
        secondary_stage_failures: Some(record.secondary_stage_failures.clone()),
        capture,
        teardown_errors: record.teardown_errors.clone(),
    };
    let payload =
        serde_json::to_vec_pretty(&witness).map_err(|_| StepPublicationError::NotDurable)?;
    let reference = step
        .attempt
        .directory()
        .join(&crate::model::wire::verification_pass::generation_directory_name(generation))
        .and_then(|path| path.join(VERIFICATION_RECORD))
        .map_err(|_| StepPublicationError::NotDurable)?;

    let witness = ProgramStepWitness {
        step: step.clone(),
        record: reference,
        sha256: format!("{:x}", Sha256::digest(&payload)),
    };
    Ok((payload, witness))
}
