// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Direct program presentation joins separate parent bytes to original closure
//! ACKs. Descriptive readback never recreates a Session, freeze or grading owner.

use std::path::Path;

use crate::model::report::classification::TrialClassification;
use crate::model::wire::journal::{EvalJournalEvent, JOURNAL_SCHEMA};
use crate::model::wire::step::result::ProgramAggregateReference;
use crate::model::wire::trial::identity::TrialKey;
use crate::model::wire::trial::record::VerifyRecord;
use crate::model::wire::trial::record::classification::classify_program_execution;
use crate::runs::journal::{read_journal, read_records};
use aiperf_core::model::agent::trajectory::AgentOutcome;
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::{MAX_JSON_ARTIFACT_BYTES, MAX_TRIAL_JSON_BYTES, read_artifact_bytes};
use crate::runs::reporting::ReportError;

#[cfg(test)]
mod tests;

pub(super) fn requires_reference(run_dir: &Path, key: &TrialKey) -> Result<bool, ReportError> {
    let path = run_dir.join("journal.jsonl");
    match std::fs::symlink_metadata(&path) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(source) => return Err(ReportError::io("inspecting", &path, source)),
        Ok(_) => {}
    }
    // Descriptive detection only: an interrupted (newline-less) final line is
    // a crash artifact, so read the complete prefix without repairing it; the
    // run's `complete` flag already reports the torn tail. Complete malformed
    // lines and overlong records or torn suffixes still fail closed, and program
    // evidence itself is validated separately by `read`.
    let (records, _) = read_records(&path).map_err(|_| ReportError::Corrupt {
        path: path.display().to_string(),
        reason: "direct program journal is invalid".into(),
    })?;
    for record in records {
        match record.event {
            EvalJournalEvent::StepSealed { seal } if seal.step.attempt == *key => return Ok(true),
            EvalJournalEvent::StepClosed { closure } if closure.step.attempt == *key => {
                return Ok(true);
            }
            EvalJournalEvent::TrialFinished {
                key: finished,
                record,
                ..
            } if finished == *key => {
                let parent = super::read_json_artifact(
                    &run_dir.join(record.as_str()),
                    MAX_TRIAL_JSON_BYTES,
                )?;
                if parent.get("program").is_some() {
                    return Ok(true);
                }
            }
            _ => {}
        }
    }
    Ok(false)
}

pub(super) fn read(
    run_dir: &Path,
    trial_dir: &Path,
    key: &TrialKey,
    reference: &ProgramAggregateReference,
) -> Result<(TrialClassification, Option<f64>), ReportError> {
    let corrupt = || ReportError::Corrupt {
        path: trial_dir.display().to_string(),
        reason: "direct program evidence differs from its original journal lineage".into(),
    };
    reference.validate().map_err(|_| corrupt())?;
    let path = run_dir.join(reference.record.as_str());
    let bytes = read_artifact_bytes(&path, MAX_TRIAL_JSON_BYTES)?;
    if reference.sha256 != format!("{:x}", Sha256::digest(&bytes)) {
        return Err(corrupt());
    }
    let parent: Value = serde_json::from_slice(&bytes).map_err(|_| corrupt())?;
    let readback = super::read_program_evidence_bytes(run_dir, &path, key, &bytes)?;
    let program = &readback.program;
    let canonical = key
        .directory()
        .join(
            &crate::model::wire::verification_pass::generation_directory_name(
                program.required_steps,
            ),
        )
        .and_then(|path| path.join("verification.json"))
        .map_err(|_| corrupt())?;
    if reference.record != canonical
        || parent["key"] != serde_json::to_value(key).map_err(|_| corrupt())?
        || parent["generation"] != serde_json::json!(program.required_steps)
    {
        return Err(corrupt());
    }
    let original_plan = read_artifact_bytes(&run_dir.join("plan.json"), MAX_JSON_ARTIFACT_BYTES)?;
    if program.plan_digest != format!("{:x}", Sha256::digest(&original_plan)) {
        return Err(corrupt());
    }
    // Authoritative program classification requires the complete original
    // journal; only descriptive reference detection tolerates a torn tail.
    let records = read_journal(&run_dir.join("journal.jsonl")).map_err(|_| corrupt())?;
    if !matches!(records.first().map(|record| &record.event),
        Some(EvalJournalEvent::Opened { schema, generation: 0, plan_digest, .. })
        if schema == JOURNAL_SCHEMA && plan_digest == &program.plan_digest)
    {
        return Err(corrupt());
    }
    let mut has_started = false;
    let mut seals = Vec::new();
    let mut closures = Vec::new();
    let mut terminal = None;
    let mut has_closed = false;
    for record in &records[1..] {
        if has_closed {
            return Err(corrupt());
        }
        match &record.event {
            EvalJournalEvent::TrialStarted {
                key: started,
                verify_only: false,
            } if started == key && !has_started && terminal.is_none() => {
                has_started = true;
            }
            EvalJournalEvent::StepSealed { seal }
                if has_started
                    && terminal.is_none()
                    && seal.step.attempt == *key
                    && seal.step.plan_digest == program.plan_digest
                    && seal.step.ordinal as usize == seals.len()
                    && seals.len() == closures.len() =>
            {
                seals.push(&seal.step);
            }
            EvalJournalEvent::StepClosed { closure }
                if has_started
                    && terminal.is_none()
                    && seals.get(closures.len()).copied() == Some(&closure.step) =>
            {
                closures.push(closure);
            }
            EvalJournalEvent::TrialFinished {
                key: finished,
                record,
                classification,
                reward,
                stop,
                ..
            } if has_started
                && finished == key
                && terminal.is_none()
                && record == &reference.record =>
            {
                terminal = Some((*classification, *reward, *stop));
            }
            EvalJournalEvent::Closed { .. } if terminal.is_some() => has_closed = true,
            // Other direct-program events carry no selection authority here.
            EvalJournalEvent::StepAgentRecorded { .. }
            | EvalJournalEvent::AgentStageSealed { .. }
                if has_started && terminal.is_none() => {}
            _ => return Err(corrupt()),
        }
    }
    let (classification, reward, stop) = terminal.ok_or_else(corrupt)?;
    if closures.len() != readback.witnesses.len() {
        return Err(corrupt());
    }
    for (closure, (original, witness)) in closures.iter().zip(&readback.witnesses) {
        let scalar = match &witness.verification {
            VerifyRecord::Verified { metrics, .. } => metrics.get("reward").copied(),
            _ => None,
        };
        if closure.step != original.step
            || closure.record != original.record
            || witness.generation != original.step.ordinal
            || closure.reward != scalar
            || (program.settled
                && !matches!(
                    closure.closure,
                    crate::model::wire::step::identity::StepClosure::Closed {}
                ))
        {
            return Err(corrupt());
        }
    }
    let root = super::read_json_artifact(&trial_dir.join("trial.json"), MAX_TRIAL_JSON_BYTES)?;
    let verification: VerifyRecord =
        serde_json::from_value(root["verification"].clone()).map_err(|_| corrupt())?;
    let root_stop: Option<aiperf_core::model::agent::stop::AgentStopReason> =
        serde_json::from_value(root["stop"].clone()).map_err(|_| corrupt())?;
    if root_stop != stop
        || parent["classification"]
            != serde_json::to_value(classification).map_err(|_| corrupt())?
        || root["reward"] != serde_json::to_value(reward).map_err(|_| corrupt())?
        || root["program_failure"] != parent["program_failure"]
    {
        return Err(corrupt());
    }
    let closing = parent["closing_step_ordinal"]
        .as_u64()
        .ok_or_else(corrupt)?;
    if closing >= u64::from(program.required_steps) {
        return Err(corrupt());
    }
    let publication_failure = parent["program_failure"]["kind"] == "publication"
        && serde_json::from_value::<crate::model::wire::step::identity::StepKey>(
            parent["program_failure"]["step"].clone(),
        )
        .ok()
        .is_some_and(|step| {
            step.attempt == *key
                && step.plan_digest == program.plan_digest
                && u64::from(step.ordinal) == closing
        });
    match readback
        .witnesses
        .last()
        .filter(|(original, _)| u64::from(original.step.ordinal) == closing)
    {
        Some((_, witness)) => {
            if witness.stop != stop
                || serde_json::to_value(&witness.verification).map_err(|_| corrupt())?
                    != root["verification"]
            {
                return Err(corrupt());
            }
        }
        // A genuine hard/publication failure can close an unwitnessed next
        // ordinal. It cannot claim an earlier witnessed ordinary result or
        // skip a source step, and it never grants a program score.
        None if !program.settled
            && closing == readback.witnesses.len() as u64
            && (matches!(
                &verification,
                VerifyRecord::Failed(_) | VerifyRecord::NotRun {}
            ) || publication_failure) => {}
        None => return Err(corrupt()),
    }
    // Only observations used by classification are projected; absent ledger,
    // trajectory and submit-call data are not reconstructed from public output.
    let agent = stop.map(|stop| AgentOutcome {
        stop,
        counters: Default::default(),
        ledger: Default::default(),
        trajectory: None,
        submit_call: None,
        child_fault: None,
    });
    let expected =
        classify_program_execution(agent.as_ref(), &verification, program, readback.report);
    if expected != (classification, reward) {
        return Err(corrupt());
    }
    Ok(expected)
}
