// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Data-only journal/witness capture correspondence. Optional capture loss never
//! modifies a verifier result, reward, retirement fact or runtime authority.
//!
//! No producer writes a cumulative writer prefix, so a valid observation states
//! the correspondence exists without claiming a copy.

use crate::model::wire::step::identity::StepKey;
use crate::model::wire::step::result::StepVerificationWitness;
use crate::runs::reporting::ReportError;
use std::collections::BTreeMap;
use std::path::Path;

#[cfg(all(test, unix))]
#[expect(
    clippy::unwrap_used,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
mod tests;

/// Content-free public labels for a cumulative prefix, never per-step metrics.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StepCaptureStatus {
    /// No original capture reference or completed parent witness is recorded.
    Unrecorded,
    /// An optional observation/copy is missing, pending or inaccessible.
    Unavailable,
    /// Persisted data differs from its journal, witness, receipt or digest.
    Mismatch,
    /// This host has no implemented strict capture reader.
    UnsupportedHost,
}

impl StepCaptureStatus {
    /// Fixed content-free label, with no paths, diagnostics or private values.
    pub fn label(self) -> &'static str {
        match self {
            Self::Unrecorded => "unrecorded",
            Self::Unavailable => "unavailable",
            Self::Mismatch => "mismatch",
            Self::UnsupportedHost => "unsupported_host",
        }
    }
}

/// Protected coordinates retained for the report's existing display-id bridge.
#[derive(Clone, Debug)]
pub struct StepCaptureReading {
    /// Original journal-selected source step, not execution authority.
    pub step: StepKey,
    /// Independent descriptive capture result; never score eligibility.
    pub status: StepCaptureStatus,
}

pub(super) fn read(run_dir: &Path) -> Result<Vec<StepCaptureReading>, ReportError> {
    use crate::model::wire::journal::EvalJournalEvent;
    let paths = match crate::runs::scheduler::journal_paths(run_dir) {
        Ok(paths) => paths,
        Err(crate::runs::scheduler::EvalRunError::Journal(
            crate::runs::journal::JournalError::Io { path, source },
        )) if path == run_dir.join("journal.jsonl")
            && source.kind() == std::io::ErrorKind::NotFound =>
        {
            return Ok(Vec::new());
        }
        Err(_) => {
            return Err(ReportError::Corrupt {
                path: run_dir.display().to_string(),
                reason: "step capture journal unavailable".into(),
            });
        }
    };
    let mut journal_openings = Vec::new();
    let mut has_step_records = false;
    let mut agents = BTreeMap::new();
    let mut closed = BTreeMap::new();
    let mut parents = BTreeMap::new();
    let mut selected_plan = None;
    for path in paths {
        // Reports observe complete records without repairing an interrupted tail.
        // Complete malformed lines still fail closed in the bounded parser.
        let (records, _) =
            crate::runs::journal::read_records(&path).map_err(|_| ReportError::Corrupt {
                path: path.display().to_string(),
                reason: "step capture journal is invalid".into(),
            })?;
        journal_openings.push(records.first().cloned());
        has_step_records |= records.iter().any(|record| {
            matches!(
                &record.event,
                EvalJournalEvent::StepAgentRecorded { .. }
                    | EvalJournalEvent::StepSealed { .. }
                    | EvalJournalEvent::StepClosed { .. }
            )
        });
        for record in records {
            match record.event {
                EvalJournalEvent::Opened { plan_digest, .. } => {
                    selected_plan = Some(plan_digest);
                }
                EvalJournalEvent::StepAgentRecorded { step, record } => {
                    agents.insert(step, record);
                }
                EvalJournalEvent::StepClosed { closure } => {
                    closed.insert(closure.step, (closure.record, selected_plan.clone()));
                }
                EvalJournalEvent::TrialFinished { key, record, .. } => {
                    parents.insert(key, record);
                }
                _ => {}
            }
        }
    }
    // Non-step reports need no executable plan. Any step evidence,
    // including an incomplete program, still binds every journal generation.
    if !has_step_records {
        return Ok(Vec::new());
    }
    let plan_path = run_dir.join("plan.json");
    let bytes = super::read_artifact_bytes(&plan_path, super::MAX_JSON_ARTIFACT_BYTES)?;
    let corrupt_plan = || ReportError::Corrupt {
        path: plan_path.display().to_string(),
        reason: "step capture suite plan identity is invalid".into(),
    };
    let plan: crate::runs::scheduler::plan::EvalRunPlanDocument =
        serde_json::from_slice(&bytes).map_err(|_| corrupt_plan())?;
    if !plan.is_scheduled_plan() {
        return Err(corrupt_plan());
    }
    let actual_plan_digest = plan.digest().map_err(|_| corrupt_plan())?;
    for (generation, opening) in journal_openings.into_iter().enumerate() {
        let generation = u32::try_from(generation).map_err(|_| corrupt_plan())?;
        crate::runs::scheduler::check_opened(opening.as_slice(), &actual_plan_digest, generation)
            .map_err(|_| corrupt_plan())?;
    }
    let mut observations = BTreeMap::new();
    for (key, record) in parents {
        let path = run_dir.join(record.as_str());
        // Ordinary singleton and verify-only records are not step programs.
        let Ok(value) = super::read_json_artifact(&path, super::MAX_TRIAL_JSON_BYTES) else {
            continue;
        };
        if value.get("program").is_none() {
            continue;
        }
        let Ok(program) = super::read_program_evidence(run_dir, &path, &key) else {
            for step in closed.keys().filter(|step| step.attempt == key) {
                observations.insert(step.clone(), StepCaptureStatus::Mismatch);
            }
            continue;
        };
        for (original, witness) in program.witnesses {
            let status = inspect(run_dir, &witness);
            let step = original.step;
            let canonical_session = step
                .attempt
                .directory()
                .join(&format!("step-{}", step.ordinal))
                .and_then(|path| path.join("session.json"));
            let has_agent_record = canonical_session.ok().as_ref() == agents.get(&step)
                && agents
                    .get(&step)
                    .and_then(|record| {
                        super::read_json_artifact(
                            &run_dir.join(record.as_str()),
                            super::MAX_TRIAL_JSON_BYTES,
                        )
                        .ok()
                    })
                    .is_some_and(|session| {
                        session["schema"] == "aiperf.eval.step-session/1"
                            && serde_json::from_value::<StepKey>(session["step"].clone())
                                .ok()
                                .as_ref()
                                == Some(&step)
                            && serde_json::to_value(&witness.agent).ok().as_ref()
                                == Some(&session["agent"])
                    });
            let has_closure = closed.get(&step).is_some_and(|(record, plan)| {
                record == &original.record
                    && plan.as_ref() == Some(&step.plan_digest)
                    && step.plan_digest == actual_plan_digest
            });
            observations.insert(
                step,
                if has_agent_record && has_closure {
                    status
                } else {
                    StepCaptureStatus::Mismatch
                },
            );
        }
    }
    Ok(closed
        .into_keys()
        .map(|step| {
            let status = observations
                .remove(&step)
                .unwrap_or(StepCaptureStatus::Unrecorded);
            StepCaptureReading { step, status }
        })
        .collect())
}

pub(super) fn inspect(run_dir: &Path, witness: &StepVerificationWitness) -> StepCaptureStatus {
    let Some(reference) = &witness.capture else {
        return StepCaptureStatus::Unrecorded;
    };
    let canonical = witness
        .step
        .attempt
        .directory()
        .join(&format!("step-{}", witness.step.ordinal))
        .and_then(|path| path.join("capture-quiesced.json"));
    if canonical.ok().as_ref() != Some(&reference.record)
        || witness.generation != witness.step.ordinal
    {
        return StepCaptureStatus::Mismatch;
    }
    #[cfg(not(unix))]
    {
        let _ = run_dir;
        StepCaptureStatus::UnsupportedHost
    }
    #[cfg(unix)]
    {
        match inspect_copy(run_dir, witness, reference) {
            Ok(status) => status,
            Err(ReportError::Io { source, .. })
                if matches!(
                    source.kind(),
                    std::io::ErrorKind::NotFound | std::io::ErrorKind::PermissionDenied
                ) || aiperf_core::fsio::artifact_file::is_resource_unavailable(&source) =>
            {
                StepCaptureStatus::Unavailable
            }
            Err(_) => StepCaptureStatus::Mismatch,
        }
    }
}

#[cfg(unix)]
fn inspect_copy(
    run_dir: &Path,
    witness: &StepVerificationWitness,
    reference: &crate::model::wire::step::result::StepCaptureReference,
) -> Result<StepCaptureStatus, ReportError> {
    use crate::runs::scheduler::step_program::capture::QuiescedCaptureObservation;
    use sha2::{Digest as _, Sha256};
    let path = run_dir.join(reference.record.as_str());
    let mismatch = || ReportError::Corrupt {
        path: path.display().to_string(),
        reason: "step capture correspondence differs".into(),
    };
    let bytes = super::read_artifact_bytes(&path, super::MAX_TRIAL_JSON_BYTES)?;
    if format!("{:x}", Sha256::digest(&bytes)) != reference.sha256 {
        return Err(mismatch());
    }
    let observation: QuiescedCaptureObservation =
        serde_json::from_slice(&bytes).map_err(|_| mismatch())?;
    if observation.schema != "aiperf.eval.quiesced-capture-observation/2"
        || observation.step != witness.step
        || observation.observer_ordinal != witness.step.ordinal
        || observation.original_task_id.is_empty()
        || observation.original_task_generation.is_empty()
        || observation.agent_outcome_observed != witness.agent.is_some()
        || observation.ordinary_agent_failure != witness.agent_failure
        || observation.request_attribution != "unestablished"
    {
        return Err(mismatch());
    }
    // The observation is intact; no capture copy exists to correspond with.
    Ok(StepCaptureStatus::Unavailable)
}
