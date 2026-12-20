// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original Oracle companion semantics, independent of byte transport or live authority.

#[cfg(all(test, unix))]
#[expect(
    clippy::unwrap_used,
    clippy::unreachable,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
mod tests;

use std::io::{self, BufReader, Write};

use crate::execution::task::timing::program::{ReferenceImageBinding, ReferenceProgramStepBinding};
use crate::model::wire::agent_stage::AgentStageTask;
use crate::model::wire::artifact_capture::{ArtifactCaptureFileIdentity, ArtifactCaptureSeal};
use crate::model::wire::fresh_replay::{DESCRIPTOR_PATH, SNAPSHOT_PATH};
use crate::model::wire::journal::{EvalJournalEvent, JOURNAL_SCHEMA};
use crate::model::wire::policy::VerifyMode;
use crate::model::wire::step::identity::{StepClosure, StepClosureRecord, StepKey, StepSealRecord};
use crate::model::wire::step::result::{
    ProgramAggregate, ProgramAggregateReference, StepVerificationWitness,
};
use crate::model::wire::trial::identity::RepetitionKey;
use crate::model::wire::trial::identity::RunRelativePath;
use crate::model::wire::trial::identity::TrialKey;
use crate::model::wire::trial::record::{
    VerifyRecord, reference_solution::ReferenceSolutionRecord,
};
use crate::model::wire::verifier::RewardDocument;
use crate::runs::journal::EvalJournalRecord;
use crate::runs::trial::fresh_replay::{
    FreshReplayDescriptorLimit, FreshReplayExpectation, FreshReplayObservation,
    fresh_replay_descriptor_bound, observe_fresh_replay_descriptor,
    validate_fresh_replay_observation, validate_fresh_replay_snapshot,
};
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use aiperf_core::model::agent::trajectory::BlobRef;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use super::oracle_record::{OracleProgramDisposition, OracleStepObservation};
use super::program_evidence::{ProgramEvidenceFiles, ProgramEvidenceReference, stream_file};
use super::program_inputs::{HeldReader, expected_reference};
use super::program_stream::ProgramStreamReader;
use super::{EligibilityKey, EligibilityTask, EligibilityVerdict, ExclusionReason};

pub(super) const SCHEMA: &str = "aiperf.eval.oracle-program/1";

/// Bounded-size per-program header. Full-cohort definitions occur only once, in
/// the independently key-bound input companion, including partial documents.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BundleHeader {
    pub(super) schema: String,
    pub(super) selection_index: usize,
    pub(super) key_sha256: String,
    pub(super) inputs: ProgramEvidenceReference,
    pub trial: TrialKey,
    pub(super) plan_digest: String,
    pub(super) verifier: ArtifactDigest,
    pub(super) returned_steps: usize,
    pub(super) witness_steps: usize,
    pub(super) sealed_steps: usize,
    pub(super) was_cancelled: bool,
    pub(super) parent: ProgramAggregateReference,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SessionObservation {
    schema: String,
    step: StepKey,
    reference_solution: Option<ReferenceSolutionRecord>,
    original_generation: String,
}

/// Storage identity is separate from arbitrary authored display names. Original
/// member identity remains in the independently bound selection row.
pub(super) fn trial(ordinal: u32) -> TrialKey {
    TrialKey {
        repetition: RepetitionKey {
            endpoint_profile_id: "oracle".into(),
            task_id: format!("member-{ordinal:08}"),
            repetition_index: 0,
        },
        trial_index: 0,
    }
}

/// Checks semantic correspondence for reporting/cache/copy. This never admits
/// execution, recreates custody or turns decoded journal entries into ACKs.
pub(super) fn verify(
    files: &ProgramEvidenceFiles,
    reference: &ProgramEvidenceReference,
    key: &EligibilityKey,
    selection_index: usize,
    bindings: &[ReferenceProgramStepBinding],
    row: &EligibilityTask,
) -> anyhow::Result<()> {
    anyhow::ensure!(!bindings.is_empty(), "original program bindings are empty");
    anyhow::ensure!(
        stream_file(files.file(reference)?, reference.length, None)? == reference.sha256,
        "original program companion bytes differ"
    );
    let mut stream = ProgramStreamReader::new(BufReader::new(HeldReader::new(
        files.file(reference)?,
        reference.length,
    )?))?;
    let first = &bindings[0];
    let expected_trial = trial(first.timing.ordinal);
    let directory = expected_trial.directory();
    let (header, _): (BundleHeader, _) = stream
        .file(&directory.join("oracle-program.json")?, |body, _| {
            Ok(serde_json::from_reader(body)?)
        })?;
    anyhow::ensure!(
        header.schema == SCHEMA
            && header.selection_index == selection_index
            && header.key_sha256 == key.digest()?
            && Some(&header.inputs) == expected_reference(key).as_ref()
            && header.trial == expected_trial
            && header.plan_digest == first.plan_sha256
            && header.verifier == first.source_digest
            && header.returned_steps <= bindings.len()
            && header.witness_steps <= header.returned_steps
            && header.sealed_steps <= header.returned_steps,
        "original program header differs from independent selection"
    );
    header.parent.validate().map_err(anyhow::Error::msg)?;
    anyhow::ensure!(
        header.parent.record == directory.join("verify-0/program-aggregate.json")?,
        "foreign original parent path"
    );
    let (disposition, _): (OracleProgramDisposition, _) = stream
        .file(&directory.join("disposition.json")?, |body, _| {
            Ok(serde_json::from_reader(body)?)
        })?;
    let (parent, identity): (ProgramAggregate, _) = stream
        .file(&header.parent.record, |body, _| {
            Ok(serde_json::from_reader(body)?)
        })?;
    parent.validate().map_err(anyhow::Error::msg)?;
    anyhow::ensure!(
        identity.sha256 == header.parent.sha256
            && parent.trial == expected_trial
            && parent.plan_digest == first.plan_sha256
            && parent.strategy == first.strategy
            && parent.required_steps as usize == bindings.len()
            && parent.steps.len() <= header.witness_steps
            && parent.steps.len() <= header.sealed_steps,
        "original parent identity, source or coverage differs"
    );
    let mut observations = Vec::with_capacity(header.returned_steps);
    let mut witnesses = Vec::with_capacity(header.witness_steps);
    let mut rewards = Vec::with_capacity(header.witness_steps);
    for (ordinal, binding) in bindings.iter().take(header.returned_steps).enumerate() {
        let step = StepKey {
            attempt: expected_trial.clone(),
            plan_digest: first.plan_sha256.clone(),
            ordinal: u32::try_from(ordinal)?,
        };
        let step_directory = directory.join(&format!("step-{ordinal}"))?;
        let verify_directory = directory.join(&format!("verify-{ordinal}"))?;
        let (observation, _): (OracleStepObservation, _) = stream
            .file(&step_directory.join("outcome.json")?, |body, _| {
                Ok(serde_json::from_reader(body)?)
            })?;
        anyhow::ensure!(
            observation.schema == OracleStepObservation::SCHEMA && observation.step == step,
            "original step outcome lineage differs"
        );
        verify_observed_binding(binding, &observation)?;
        if observation.has_session_file {
            let (session, _): (SessionObservation, _) = stream.file(
                &step.session_record_path().map_err(anyhow::Error::msg)?,
                |body, _| Ok(serde_json::from_reader(body)?),
            )?;
            anyhow::ensure!(
                session.schema == "aiperf.eval.oracle-step-session/1"
                    && session.step == step
                    && session.reference_solution == observation.reference_solution
                    && !session.original_generation.is_empty(),
                "original reference session observation differs"
            );
        }
        let patch_identity = if observation.has_patch_file {
            let patch = observation
                .patch
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("original patch bytes lack their observation"))?;
            let (identity, actual) =
                stream.file(&step_directory.join("patch.diff")?, |body, _| {
                    let mut output = DigestWriter {
                        hash: Sha256::new(),
                        length: 0,
                    };
                    io::copy(body, &mut output)?;
                    Ok(ArtifactCaptureFileIdentity {
                        length: output.length,
                        sha256: output.hash.finalize().into(),
                    })
                })?;
            check_capture_identity(&actual, &identity)?;
            anyhow::ensure!(actual.sha256 == patch.sha256, "original patch bytes differ");
            Some(identity)
        } else {
            None
        };
        if let Some(capture) = &observation.capture {
            capture_files(&mut stream, &step_directory, capture)?;
        }
        let replay = if observation.fresh_replay.is_some() {
            anyhow::ensure!(
                observation.capture.is_some(),
                "original replay lacks combined inputs"
            );
            let limit = replay_descriptor_limit(binding, key, &step, &observation)?;
            let (observed, actual) = stream
                .file(&step_directory.join(DESCRIPTOR_PATH)?, |body, length| {
                    Ok(observe_fresh_replay_descriptor(body, length, limit)?)
                })?;
            check_capture_identity(&actual, observed.identity())?;
            let (_, actual) = stream.file(&step_directory.join(SNAPSHOT_PATH)?, |body, _| {
                validate_fresh_replay_snapshot(body, &observed)?;
                Ok(())
            })?;
            check_capture_identity(&actual, &observed.descriptor().baseline)?;
            Some(observed)
        } else {
            None
        };
        if ordinal < header.witness_steps {
            let (original, _): (OracleStepObservation, _) = stream
                .file(&step_directory.join("reference.json")?, |body, _| {
                    Ok(serde_json::from_reader(body)?)
                })?;
            anyhow::ensure!(
                original.step == step
                    && original.schema == OracleStepObservation::SCHEMA
                    && original.reference_solution == observation.reference_solution
                    && original.verification == observation.verification
                    && original.image_id == observation.image_id
                    && original.verifier_image_id == observation.verifier_image_id
                    && original.selected_verifier_image_id
                        == observation.selected_verifier_image_id
                    && original.effective_workdir == observation.effective_workdir
                    && original.image_emulation == observation.image_emulation
                    && original.base_commit == observation.base_commit
                    && original.base_tree == observation.base_tree
                    && original.fresh_replay == observation.fresh_replay
                    && original.patch == observation.patch
                    && original.capture == observation.capture
                    && original.verifier_capture == observation.verifier_capture
                    && original.has_patch_file == observation.has_patch_file
                    && original.has_verifier_output == observation.has_verifier_output,
                "original immutable reference differs from returned outcome"
            );
            check_fresh_replay(
                replay.as_ref(),
                binding,
                key,
                &original,
                patch_identity.as_ref(),
            )?;
            let (witness, identity): (StepVerificationWitness, _) = stream
                .file(&verify_directory.join("verification.json")?, |body, _| {
                    Ok(serde_json::from_reader(body)?)
                })?;
            anyhow::ensure!(
                witness.schema == crate::runs::trial::step_witness::WITNESS_SCHEMA
                    && witness.step == step
                    && witness.generation == step.ordinal
                    && witness.agent.is_none()
                    && witness.agent_failure.is_none()
                    && witness.stop.is_none()
                    && witness.reference_solution == original.reference_solution
                    && witness.verification == original.verification
                    && witness.secondary_stage_failures.as_ref()
                        == Some(&original.secondary_stage_failures)
                    && witness.teardown_errors == original.teardown_errors,
                "original verifier witness differs"
            );
            if let Some(expected) = parent.steps.get(ordinal) {
                anyhow::ensure!(
                    expected.record == verify_directory.join("verification.json")?
                        && expected.sha256 == identity.sha256,
                    "original parent constituent bytes differ"
                );
            }
            anyhow::ensure!(
                witness.report.is_some()
                    == matches!(
                        witness.verification,
                        VerifyRecord::Verified { .. }
                            | VerifyRecord::PatchTooLarge { .. }
                            | VerifyRecord::PatchApplyFailed { .. }
                    )
                    && witness.capture.is_none(),
                "original Oracle witness report or capture form differs"
            );
            if let Some(report) = &witness.report {
                let expected = canonical_identity(&witness.verification)?;
                anyhow::ensure!(
                    matches!(report, BlobRef::Stored { blob_seq: 0, len } if *len == expected.length),
                    "original selected report reference differs"
                );
                stream.file(&verify_directory.join("blobs.idx")?, |body, _| {
                    aiperf_workloads::agent::blobs::validate_single_blob_index(
                        body,
                        report,
                        &expected.sha256,
                    )?;
                    Ok(())
                })?;
                let (_, actual) = stream.file(
                    &verify_directory.join(&format!("blobs/{}", expected.sha256))?,
                    |_, _| Ok(()),
                )?;
                anyhow::ensure!(actual == expected, "original selected report bytes differ");
            } else {
                anyhow::ensure!(
                    !matches!(
                        witness.verification,
                        VerifyRecord::Verified { .. }
                            | VerifyRecord::PatchTooLarge { .. }
                            | VerifyRecord::PatchApplyFailed { .. }
                    ),
                    "original graded witness lacks its selected report"
                );
            }
            rewards.push(match &witness.verification {
                VerifyRecord::Verified { metrics, .. } => {
                    Some(RewardDocument::new(metrics.clone())?)
                }
                _ => None,
            });
            witnesses.push(witness);
        } else {
            // Unpublished verifier witnesses remain an unqualified diagnostic
            // prefix; observed replay bytes cannot manufacture their closure.
            check_fresh_replay(
                replay.as_ref(),
                binding,
                key,
                &observation,
                patch_identity.as_ref(),
            )?;
        }
        if observation.has_verifier_output {
            stream.file(&verify_directory.join("stdout.txt")?, |_, _| Ok(()))?;
            stream.file(&verify_directory.join("stderr.txt")?, |_, _| Ok(()))?;
        }
        if let Some(capture) = &observation.verifier_capture {
            capture_files(&mut stream, &verify_directory, capture)?;
        }
        observations.push(observation);
    }
    let expected_complete = matches!(disposition, OracleProgramDisposition::Completed { .. })
        && !header.was_cancelled
        && !observations.iter().any(|record| {
            super::oracle_record::has_selection_failure(
                &record.verification,
                record.reference_solution,
                &record.secondary_stage_failures,
                &record.teardown_errors,
            )
        });
    let mut seals = Vec::new();
    let mut closures = Vec::new();
    let mut sessions = std::collections::BTreeSet::new();
    let mut next_seq = 0_u64;
    let mut is_started = false;
    let mut is_closed = false;
    stream.file(&directory.join("journal.jsonl")?, |body, _| {
        for record in serde_json::Deserializer::from_reader(body).into_iter::<EvalJournalRecord>() {
            let record = record?;
            anyhow::ensure!(
                record.seq == next_seq && !is_closed,
                "original journal order differs"
            );
            next_seq = next_seq
                .checked_add(1)
                .ok_or_else(|| anyhow::anyhow!("journal sequence overflow"))?;
            match record.event {
                EvalJournalEvent::Opened {
                    schema,
                    generation,
                    plan_digest,
                    comparability_key,
                    ..
                } if record.seq == 0
                    && schema == JOURNAL_SCHEMA
                    && generation == 0
                    && plan_digest == first.plan_sha256
                    && comparability_key == first.plan_sha256 => {}
                EvalJournalEvent::TrialStarted {
                    key,
                    verify_only: false,
                } if record.seq == 1 && key == expected_trial => {
                    is_started = true;
                }
                EvalJournalEvent::StepAgentRecorded { step, record } if is_started => {
                    let ordinal = step.ordinal as usize;
                    anyhow::ensure!(
                        observations
                            .get(ordinal)
                            .is_some_and(|observation| observation.step == step
                                && observation.has_session_file)
                            && step.session_record_path().map_err(anyhow::Error::msg)? == record
                            && sessions.insert(ordinal),
                        "original reference session journal lineage differs"
                    );
                }
                EvalJournalEvent::StepSealed { seal } if is_started => {
                    let ordinal = seals.len();
                    if ordinal > 0 {
                        anyhow::ensure!(
                            sessions.contains(&(ordinal - 1)),
                            "original successor precedes predecessor publication"
                        );
                        let predecessor = bindings
                            .get(ordinal - 1)
                            .ok_or_else(|| anyhow::anyhow!("foreign original predecessor"))?;
                        if let Some(gate) = &predecessor.min_reward {
                            let reward = rewards.get(ordinal - 1).ok_or_else(|| {
                                anyhow::anyhow!("original predecessor reward observation absent")
                            })?;
                            let gate =
                                crate::model::wire::plan::StepMinReward::metrics(gate.clone())?;
                            anyhow::ensure!(
                                gate.failure(reward.as_ref().map(|reward| &reward.metrics))
                                    .is_none(),
                                "original successor follows a stopped reward gate"
                            );
                        }
                    }
                    check_seal(
                        &seal,
                        &observations,
                        bindings,
                        &header,
                        seals.len(),
                        closures.len(),
                    )?;
                    seals.push(seal);
                }
                EvalJournalEvent::StepClosed { closure } if is_started => {
                    check_closure(
                        &closure,
                        &parent,
                        &witnesses,
                        &rewards,
                        closures.len(),
                        seals.len(),
                    )?;
                    closures.push(closure);
                }
                EvalJournalEvent::Closed { complete }
                    if is_started && complete == expected_complete =>
                {
                    is_closed = true;
                }
                _ => anyhow::bail!("foreign original Oracle journal event"),
            }
        }
        Ok(())
    })?;
    anyhow::ensure!(
        is_closed && seals.len() == header.sealed_steps && closures.len() == parent.steps.len(),
        "original journal lacks its complete recorded lineage"
    );
    stream.finish()?;
    verify_selection(&header, &disposition, &observations, &parent, &rewards, row)?;
    anyhow::ensure!(
        stream_file(files.file(reference)?, reference.length, None)? == reference.sha256,
        "original program companion changed during semantic read"
    );
    Ok(())
}

fn original_source(binding: &ReferenceProgramStepBinding, key: &EligibilityKey) -> AgentStageTask {
    AgentStageTask {
        name: binding.timing.name.clone(),
        ordinal: binding.timing.ordinal,
        source_digest: binding.source_digest.as_str().to_owned(),
        normalized_package_digest: binding.normalized_package_digest.as_str().to_owned(),
        harbor_sha256: binding.harbor_sha256.clone(),
        lock_sha256: key.lock_sha256.clone(),
        selection_sha256: binding.selection_sha256.clone(),
    }
}

fn replay_descriptor_limit(
    binding: &ReferenceProgramStepBinding,
    key: &EligibilityKey,
    step: &StepKey,
    observation: &OracleStepObservation,
) -> anyhow::Result<FreshReplayDescriptorLimit> {
    let source = original_source(binding, key);
    let image_id = match &binding.image {
        ReferenceImageBinding::Prepared { image_id, .. } => image_id.as_str(),
        _ => observation
            .image_id
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("original replay image observation is missing"))?,
    };
    // Deferred/Build observations supply allocation lengths only. Their VALUES
    // still need the original immutable-reference and source/scope late join.
    let workdir = binding
        .workdir
        .as_deref()
        .or(observation.effective_workdir.as_deref())
        .ok_or_else(|| anyhow::anyhow!("original replay scope observation is missing"))?;
    Ok(fresh_replay_descriptor_bound(
        step, &source, image_id, workdir,
    )?)
}

fn check_fresh_replay(
    observed: Option<&FreshReplayObservation>,
    binding: &ReferenceProgramStepBinding,
    key: &EligibilityKey,
    original: &OracleStepObservation,
    patch: Option<&ArtifactCaptureFileIdentity>,
) -> anyhow::Result<()> {
    let requires_replay = key.verify == VerifyMode::Fresh
        && binding.verifier_mode == crate::model::wire::verifier::VerifierMode::Shared
        && matches!(
            original.verification,
            VerifyRecord::Verified { .. }
                | VerifyRecord::NoReward { .. }
                | VerifyRecord::PatchApplyFailed { .. }
                | VerifyRecord::PatchTooLarge { .. }
        );
    let Some(expected) = &original.fresh_replay else {
        anyhow::ensure!(
            !requires_replay,
            "original graded Fresh inputs lack their replay seal"
        );
        anyhow::ensure!(observed.is_none(), "foreign original replay observation");
        return Ok(());
    };
    let observed = observed.ok_or_else(|| anyhow::anyhow!("original replay bytes are missing"))?;
    let patch = patch.ok_or_else(|| anyhow::anyhow!("original replay delta bytes are missing"))?;
    let base_commit = original
        .base_commit
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("original window HEAD observation is missing"))?;
    let base_tree = original
        .base_tree
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("original window baseline observation is missing"))?;
    anyhow::ensure!(
        original
            .patch
            .as_ref()
            .is_some_and(|patch| patch.base_tree == base_tree),
        "original delta baseline differs from its window"
    );
    let source = original_source(binding, key);
    validate_fresh_replay_observation(
        observed,
        expected,
        FreshReplayExpectation {
            step: &original.step,
            source: &source,
            image_id: original
                .image_id
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("original replay image observation is missing"))?,
            effective_workdir: original
                .effective_workdir
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("original replay scope observation is missing"))?,
            base_commit,
            base_tree,
            patch,
        },
    )?;
    Ok(())
}

fn capture_files<R: io::BufRead>(
    stream: &mut ProgramStreamReader<R>,
    directory: &RunRelativePath,
    seal: &ArtifactCaptureSeal,
) -> anyhow::Result<()> {
    anyhow::ensure!(seal.version == 1, "unknown original capture version");
    let directory = directory.join("verification-input/artifacts")?;
    for (leaf, expected) in [
        ("descriptor.json", &seal.descriptor),
        ("payloads.bin", &seal.payloads),
        ("names.bin", &seal.names),
    ] {
        let (_, actual) = stream.file(&directory.join(leaf)?, |_, _| Ok(()))?;
        check_capture_identity(&actual, expected)?;
    }
    Ok(())
}

pub(super) fn check_capture_identity(
    actual: &ProgramEvidenceReference,
    expected: &ArtifactCaptureFileIdentity,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        actual.length == expected.length && actual.sha256 == hex_digest(&expected.sha256),
        "original captured bytes differ from the retained seal"
    );
    Ok(())
}

fn hex_digest(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(&mut text, "{byte:02x}");
    }
    text
}

pub(super) fn canonical_identity(
    value: &impl Serialize,
) -> anyhow::Result<ProgramEvidenceReference> {
    let mut output = DigestWriter {
        hash: Sha256::new(),
        length: 0,
    };
    serde_json::to_writer(&mut output, value)?;
    Ok(ProgramEvidenceReference {
        sha256: format!("{:x}", output.hash.finalize()),
        length: output.length,
    })
}

struct DigestWriter {
    hash: Sha256,
    length: u64,
}
impl Write for DigestWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.length = self
            .length
            .checked_add(u64::try_from(bytes.len()).map_err(|_| io::ErrorKind::InvalidData)?)
            .ok_or(io::ErrorKind::InvalidData)?;
        self.hash.update(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn verify_observed_binding(
    binding: &ReferenceProgramStepBinding,
    observation: &OracleStepObservation,
) -> anyhow::Result<()> {
    let was_graded = matches!(observation.verification, VerifyRecord::Verified { .. });
    if let ReferenceImageBinding::Prepared {
        image_id,
        emulation,
        ..
    } = &binding.image
        && (was_graded || observation.image_id.is_some())
    {
        anyhow::ensure!(
            observation.image_id.as_ref() == Some(image_id)
                && emulation == &observation.image_emulation,
            "original prepared Agent image differs or is missing"
        );
    }
    if let Some(expected) = &binding.workdir
        && (was_graded || observation.effective_workdir.is_some())
    {
        anyhow::ensure!(
            observation.effective_workdir.as_ref() == Some(expected),
            "original workdir differs or is missing"
        );
    }
    if let Some(verifier) = &binding.verifier
        && let Some(expected) = &verifier.image
        && (was_graded || observation.selected_verifier_image_id.is_some())
    {
        anyhow::ensure!(
            observation.selected_verifier_image_id.as_ref() == Some(&expected.image_id),
            "original independent verifier image differs or is missing"
        );
    }
    Ok(())
}

fn check_seal(
    seal: &StepSealRecord,
    observations: &[OracleStepObservation],
    bindings: &[ReferenceProgramStepBinding],
    header: &BundleHeader,
    ordinal: usize,
    closed: usize,
) -> anyhow::Result<()> {
    let observation = observations
        .get(ordinal)
        .ok_or_else(|| anyhow::anyhow!("foreign original seal"))?;
    anyhow::ensure!(
        ordinal == closed
            && seal.step == observation.step
            && seal.verifier == header.verifier
            && bindings
                .get(ordinal)
                .is_some_and(|binding| binding.name == seal.name)
            && observation.capture.as_ref() == Some(&seal.input_seal)
            && observation.fresh_replay == seal.fresh_replay,
        "original seal lineage differs"
    );
    Ok(())
}

fn check_closure(
    closure: &StepClosureRecord,
    parent: &ProgramAggregate,
    witnesses: &[StepVerificationWitness],
    rewards: &[Option<RewardDocument>],
    ordinal: usize,
    seals: usize,
) -> anyhow::Result<()> {
    let witness = parent
        .steps
        .get(ordinal)
        .ok_or_else(|| anyhow::anyhow!("foreign original closure"))?;
    let original = witnesses
        .get(ordinal)
        .ok_or_else(|| anyhow::anyhow!("original closure witness absent"))?;
    let scalar = rewards
        .get(ordinal)
        .and_then(Option::as_ref)
        .and_then(|reward| reward.metrics.get("reward"));
    anyhow::ensure!(
        seals == ordinal + 1
            && closure.step == witness.step
            && original.step == witness.step
            && closure.record == witness.record
            && matches!(closure.closure, StepClosure::Closed { .. })
            && closure.reward.map(f64::to_bits) == scalar.map(|value| value.to_bits()),
        "original closure differs from its verifier witness"
    );
    Ok(())
}

fn verify_selection(
    header: &BundleHeader,
    disposition: &OracleProgramDisposition,
    observations: &[OracleStepObservation],
    parent: &ProgramAggregate,
    rewards: &[Option<RewardDocument>],
    row: &EligibilityTask,
) -> anyhow::Result<()> {
    let is_completed = matches!(disposition, OracleProgramDisposition::Completed { .. });
    match disposition {
        OracleProgramDisposition::StepFailed { step, .. }
        | OracleProgramDisposition::PublicationFailed { step } => {
            anyhow::ensure!(
                observations
                    .last()
                    .is_some_and(|observation| &observation.step == step),
                "original failed-step disposition differs"
            );
        }
        _ => {}
    }
    let has_failure = observations.iter().any(|record| {
        super::oracle_record::has_selection_failure(
            &record.verification,
            record.reference_solution,
            &record.secondary_stage_failures,
            &record.teardown_errors,
        )
    });
    let is_ready = is_completed
        && !header.was_cancelled
        && !has_failure
        && !observations.is_empty()
        && parent.steps.len() == observations.len()
        && !observations
            .last()
            .is_some_and(|record| matches!(record.verification, VerifyRecord::NoReward { .. }));
    anyhow::ensure!(
        parent.settled == is_ready,
        "original parent readiness differs"
    );
    let rewards = &rewards[..parent.steps.len()];
    let expected = parent.select(rewards).map_err(anyhow::Error::msg)?;
    let diagnostic = parent
        .select_diagnostic(rewards)
        .map_err(anyhow::Error::msg)?;
    anyhow::ensure!(
        serde_json::to_vec(&parent.reward)? == serde_json::to_vec(&expected)?
            && serde_json::to_vec(&parent.diagnostic_reward)? == serde_json::to_vec(&diagnostic)?,
        "original strategy reward or unscored diagnostic differs"
    );
    let expected = verdict(header.was_cancelled, disposition, observations, parent);
    anyhow::ensure!(
        row.verdict == expected,
        "original program row qualification differs"
    );
    let last = observations.last();
    anyhow::ensure!(
        row.image_id == last.and_then(|record| record.image_id.clone())
            && row.solve
                == last.and_then(|record| match record.reference_solution {
                    Some(ReferenceSolutionRecord::Terminated { termination }) => Some(termination),
                    _ => None,
                }),
        "original program row terminal observation differs"
    );
    Ok(())
}

pub(super) fn verdict(
    was_cancelled: bool,
    disposition: &OracleProgramDisposition,
    records: &[OracleStepObservation],
    parent: &ProgramAggregate,
) -> EligibilityVerdict {
    if was_cancelled {
        return EligibilityVerdict::InfrastructureFailed {
            stage: "oracle".into(),
            reason: "original reference execution was cancelled".into(),
        };
    }
    if records.iter().any(|record| {
        matches!(
            record.reference_solution,
            Some(ReferenceSolutionRecord::MissingSolution { .. })
        )
    }) {
        return EligibilityVerdict::Excluded {
            reason: ExclusionReason::NoSolution,
            reward: None,
        };
    }
    if let Some(failure) = records
        .iter()
        .flat_map(|record| &record.secondary_stage_failures)
        .next()
    {
        return EligibilityVerdict::InfrastructureFailed {
            stage: failure.stage.label().into(),
            reason: "original reference stage failed".into(),
        };
    }
    if records
        .iter()
        .any(|record| !record.teardown_errors.is_empty())
    {
        return EligibilityVerdict::InfrastructureFailed {
            stage: "teardown".into(),
            reason: "original reference cleanup failed".into(),
        };
    }
    if !matches!(disposition, OracleProgramDisposition::Completed { .. }) {
        return EligibilityVerdict::InfrastructureFailed {
            stage: "oracle".into(),
            reason: "original reference program did not complete".into(),
        };
    }
    if let Some(last) = records.last() {
        match &last.verification {
            VerifyRecord::NoReward { .. } => {
                return EligibilityVerdict::Excluded {
                    reason: ExclusionReason::OracleFailed,
                    reward: None,
                };
            }
            VerifyRecord::PatchTooLarge { .. } => {
                return EligibilityVerdict::Excluded {
                    reason: ExclusionReason::PatchTooLarge,
                    reward: None,
                };
            }
            VerifyRecord::PatchApplyFailed { .. } => {
                return EligibilityVerdict::Excluded {
                    reason: ExclusionReason::PatchApplyFailed,
                    reward: None,
                };
            }
            VerifyRecord::Failed(failure) => {
                return EligibilityVerdict::InfrastructureFailed {
                    stage: failure.stage.label().into(),
                    reason: "original reference verifier failed".into(),
                };
            }
            _ => {}
        }
    }
    if !parent.settled {
        return EligibilityVerdict::InfrastructureFailed {
            stage: "oracle".into(),
            reason: "original reference program is unqualified".into(),
        };
    }
    match parent
        .reward
        .as_ref()
        .and_then(|reward| reward.metrics.get("reward"))
        .copied()
    {
        Some(reward) if reward == 1.0 => EligibilityVerdict::Eligible { reward },
        Some(reward) => EligibilityVerdict::Excluded {
            reason: ExclusionReason::OracleFailed,
            reward: Some(reward),
        },
        None => EligibilityVerdict::InfrastructureFailed {
            stage: "verify".into(),
            reason: "the verifier reported no reward metric".into(),
        },
    }
}
