// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Verification passes over original per-step inputs, never reconstructed live state.

use std::io::Read as _;

use crate::model::wire::plan::BenchmarkExecutionPlan;
use crate::model::wire::step::identity::{StepClosure, StepClosureRecord, StepSealRecord};
use crate::model::wire::step::result::{ProgramStepWitness, StepVerificationWitness};
use crate::model::wire::task::runtime::TrialKeyExecution;
use crate::model::wire::trial::identity::RunRelativePath;
use crate::model::wire::trial::identity::TrialKey;
use crate::model::wire::trial::record::VerifyRecord;
use crate::model::wire::verifier::RewardDocument;
#[cfg(not(unix))]
use aiperf_workloads::agent::blobs::{BlobResolver as _, FileBlobResolver};
use sha2::{Digest as _, Sha256};

use super::frozen_inputs::FrozenStepInputs;
use super::{StepDirectory, TrialDirectory, VerifyDirectory};

use crate::runs::scheduler::trial_worker::MAX_TRIAL_RECORD_BYTES;

fn read_metadata(
    directory: Option<&std::fs::File>,
    path: &std::path::Path,
    name: &str,
) -> Result<Vec<u8>, String> {
    #[cfg(unix)]
    let file = aiperf_core::fsio::artifact_file::open_regular_file_at(
        directory.ok_or("original metadata directory custody unavailable")?,
        name,
    )
    .map_err(|error| format!("opening original {name}: {error}"))?;
    #[cfg(not(unix))]
    let file = {
        let _ = directory;
        aiperf_core::fsio::artifact_file::open_no_follow(&path.join(name))
            .map_err(|error| format!("opening original {name}: {error}"))?
    };
    let _ = path;
    if file.metadata().map_err(|error| error.to_string())?.len() > MAX_TRIAL_RECORD_BYTES {
        return Err(format!("original {name} exceeds the trial metadata budget"));
    }
    let mut bytes = Vec::new();
    file.take(MAX_TRIAL_RECORD_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| format!("reading original {name}: {error}"))?;
    if bytes.len() as u64 > MAX_TRIAL_RECORD_BYTES {
        return Err(format!("original {name} exceeds the trial metadata budget"));
    }
    Ok(bytes)
}

fn open_step(trial: &TrialDirectory, ordinal: u32) -> Result<StepDirectory, String> {
    let name = super::step_capture_directory_name(ordinal);
    let path = trial.path().join(&name);
    #[cfg(unix)]
    let custody = aiperf_core::fsio::artifact_file::open_directory_at(trial.custody(), &name)
        .map_err(|error| format!("opening original step custody: {error}"))?;
    #[cfg(not(unix))]
    if !std::fs::symlink_metadata(&path)
        .map_err(|error| error.to_string())?
        .is_dir()
    {
        return Err("original step is not a directory".to_owned());
    }
    Ok(StepDirectory {
        path,
        #[cfg(unix)]
        custody,
        #[cfg(unix)]
        capture: std::cell::RefCell::new(None),
    })
}

/// Reads the original freeze publication and joins its exact journaled capture.
fn frozen_inputs(
    trial: &TrialDirectory,
    seal: &StepSealRecord,
    plan_digest: &str,
) -> Result<(StepDirectory, FrozenStepInputs), String> {
    if seal.step.attempt != *trial.key() || seal.step.plan_digest != plan_digest {
        return Err("original frozen step differs from the admitted trial/plan".to_owned());
    }
    let directory = open_step(trial, seal.step.ordinal)?;
    let bytes = read_metadata(directory.custody(), &directory.path, "frozen-inputs.json")?;
    let retained: FrozenStepInputs = serde_json::from_slice(&bytes)
        .map_err(|error| format!("decoding original frozen step inputs: {error}"))?;
    let schema = if seal.fresh_replay.is_some() {
        "aiperf.eval.frozen-step-inputs/2"
    } else {
        "aiperf.eval.frozen-step-inputs/1"
    };
    if retained.schema != schema
        || retained.step != seal.step
        || retained.inputs.schema != crate::model::core::TRIAL_SCHEMA
        || retained.inputs.key != seal.step.attempt
        || retained.seal() != Some(seal.inputs())
    {
        return Err("original frozen inputs differ from their journaled step seal".to_owned());
    }
    if let Some(failure) = &retained.agent_failure {
        failure.validate().map_err(str::to_owned)?;
    }
    Ok((directory, retained))
}

/// Reads terminal observations only; no freeze, grade or continuation authority.
fn unsealed_session(
    trial: &TrialDirectory,
    step: &crate::model::wire::step::identity::StepKey,
    record_path: &RunRelativePath,
) -> Result<super::StepSessionDocument, String> {
    if step.attempt != *trial.key() || step.session_record_path()? != *record_path {
        return Err("original session differs from its journaled trial/path".to_owned());
    }
    let directory = open_step(trial, step.ordinal)?;
    let bytes = read_metadata(
        directory.custody(),
        &directory.path,
        super::StepKey::SESSION_RECORD_FILE,
    )?;
    let retained: super::StepSessionDocument = serde_json::from_slice(&bytes)
        .map_err(|error| format!("decoding original session observations: {error}"))?;
    if retained.schema != "aiperf.eval.step-session/1" || retained.step != *step {
        return Err("original session differs from its journaled step".to_owned());
    }
    if let Some(failure) = &retained.agent_failure {
        failure.validate().map_err(str::to_owned)?;
    }
    Ok(retained)
}

struct WitnessReadback {
    reference: ProgramStepWitness,
    original: StepVerificationWitness,
    reward: Option<RewardDocument>,
}

fn witness_generation(
    step: &crate::model::wire::step::identity::StepKey,
    path: &RunRelativePath,
) -> Result<u32, String> {
    let name = std::path::Path::new(path.as_str())
        .parent()
        .and_then(std::path::Path::file_name)
        .ok_or("original witness has no verification generation")?;
    let generation = crate::model::wire::verification_pass::parse_generation_directory(name)
        .map_err(|error| error.to_string())?
        .ok_or("original witness generation is not canonical")?;
    let expected = step
        .attempt
        .directory()
        .join(&crate::model::wire::verification_pass::generation_directory_name(generation))
        .map_err(|error| error.to_string())?
        .join(crate::runs::scheduler::trial_worker::VERIFICATION_RECORD)
        .map_err(|error| error.to_string())?;
    if expected != *path {
        return Err("original witness path differs from its trial/generation".to_owned());
    }
    Ok(generation)
}

fn read_witness(
    trial: &TrialDirectory,
    seal: &StepSealRecord,
    closure: &StepClosureRecord,
) -> Result<WitnessReadback, String> {
    if closure.step != seal.step {
        return Err("original closure differs from its own frozen step".to_owned());
    }
    let generation = witness_generation(&seal.step, &closure.record)?;
    let verify = VerifyDirectory::open(trial, generation)?;
    #[cfg(unix)]
    let custody = Some(verify.custody());
    #[cfg(not(unix))]
    let custody = None;
    let bytes = read_metadata(
        custody,
        verify.path(),
        crate::runs::scheduler::trial_worker::VERIFICATION_RECORD,
    )?;
    let witness: StepVerificationWitness = serde_json::from_slice(&bytes)
        .map_err(|error| format!("decoding original step witness: {error}"))?;
    if witness.schema != crate::runs::trial::step_witness::WITNESS_SCHEMA
        || witness.step != seal.step
        || witness.generation != generation
        || witness.stop != witness.agent.as_ref().map(|agent| agent.stop)
    {
        return Err("original witness differs from its journaled step closure".to_owned());
    }
    if let Some(report) = witness.report {
        #[cfg(unix)]
        {
            // The actual publisher seals this same compact typed serialization.
            // Its report digest is not the verifier's selected reward-file digest.
            let expected = serde_json::to_vec(&witness.verification)
                .map_err(|error| format!("encoding original verifier correspondence: {error}"))?;
            aiperf_engine::kernel::agent::trajectory::verify_single_blob_store_at(
                verify.custody(),
                &report,
                &format!("{:x}", Sha256::digest(&expected)),
            )
            .map_err(|error| {
                format!("checking original sealed verifier correspondence: {error}")
            })?;
        }
        #[cfg(not(unix))]
        {
            let report = FileBlobResolver::open(verify.path())
                .map_err(|error| format!("opening original verifier report: {error}"))?
                .resolve(&report)
                .map_err(|error| format!("reading original verifier report: {error}"))?;
            let original: VerifyRecord = serde_json::from_slice(&report)
                .map_err(|error| format!("decoding original sealed verifier report: {error}"))?;
            if original != witness.verification {
                return Err("original sealed verifier differs from its witness".to_owned());
            }
        }
    } else if matches!(
        witness.verification,
        VerifyRecord::Verified { .. }
            | VerifyRecord::PatchTooLarge { .. }
            | VerifyRecord::PatchApplyFailed {}
    ) {
        return Err("original reward witness has no sealed verifier report".to_owned());
    }
    let reward = match &witness.verification {
        VerifyRecord::Verified { metrics, .. } => {
            Some(RewardDocument::new(metrics.clone()).map_err(|error| error.to_string())?)
        }
        _ => None,
    };
    if closure.reward
        != reward
            .as_ref()
            .and_then(|reward| reward.metrics.get("reward").copied())
    {
        return Err("original closure scalar differs from its verifier witness".to_owned());
    }
    Ok(WitnessReadback {
        reference: ProgramStepWitness {
            step: seal.step.clone(),
            record: closure.record.clone(),
            sha256: format!("{:x}", Sha256::digest(&bytes)),
        },
        original: witness,
        reward,
    })
}

/// Only actual authored completion or an authentic original threshold stop closes a prefix.
fn original_prefix_complete(
    plan: &BenchmarkExecutionPlan,
    sealed: usize,
    last: Option<&WitnessReadback>,
) -> bool {
    if sealed == plan.steps().len() {
        return true;
    }
    let Some(last) = last else {
        return false;
    };
    let ordinal = last.original.step.ordinal as usize;
    ordinal + 1 == sealed
        && !matches!(
            last.original.verification,
            VerifyRecord::Failed(_) | VerifyRecord::NoReward { .. }
        )
        && plan
            .steps()
            .get(ordinal)
            .and_then(|step| step.min_reward())
            .is_some_and(|gate| {
                gate.failure(last.reward.as_ref().map(|reward| &reward.metrics))
                    .is_some()
            })
}

/// Checks retry scope from original closed evidence, never a later pass's changed grade.
pub(crate) fn original_inputs_complete(
    trial: &TrialDirectory,
    policy: &crate::runs::scheduler::driver::ProgramRecoveryPolicy,
    steps: &crate::runs::scheduler::driver::ReplaySteps,
) -> Result<bool, String> {
    if !policy.all_independent(steps) {
        return Ok(false);
    }
    original_scope_complete(trial, policy, steps)
}

/// Checks original attempted scope without granting independent verification.
pub(crate) fn original_scope_complete(
    trial: &TrialDirectory,
    policy: &crate::runs::scheduler::driver::ProgramRecoveryPolicy,
    steps: &crate::runs::scheduler::driver::ReplaySteps,
) -> Result<bool, String> {
    if steps.poisoned || steps.sealed.is_empty() {
        return Ok(false);
    }
    if steps
        .sealed
        .iter()
        .enumerate()
        .any(|(ordinal, (held, seal))| {
            *held as usize != ordinal
                || seal.step.attempt != *trial.key()
                || seal.verifier != policy.source
        })
    {
        return Err(
            "original retry inputs differ from the selected source/ordinal lineage".to_owned(),
        );
    }
    if steps.sealed.len() == policy.authorities.len() {
        return Ok(true);
    }
    let Some(ordinal) = steps.sealed.len().checked_sub(1) else {
        return Ok(false);
    };
    let Some(closure) = steps
        .original_closed
        .get(&(ordinal as u32))
        .filter(|closure| matches!(closure.closure, StepClosure::Closed {}))
    else {
        return Ok(false);
    };
    let witness = read_witness(trial, &steps.sealed[&(ordinal as u32)], closure)?;
    Ok(!matches!(
        witness.original.verification,
        VerifyRecord::Failed(_) | VerifyRecord::NoReward { .. }
    ) && policy
        .gates
        .get(ordinal)
        .and_then(Option::as_ref)
        .is_some_and(|gate| {
            gate.failure(witness.reward.as_ref().map(|reward| &reward.metrics))
                .is_some()
        }))
}

fn retained_record(
    inputs: &FrozenStepInputs,
    verification: VerifyRecord,
) -> crate::runs::trial::TrialRecord {
    let mut record = crate::runs::trial::TrialRecord::failed(
        crate::model::wire::trial::stage::TrialStage::Freeze,
        "original continuation is unavailable",
    );
    record.verification = verification;
    record.verification_authority = inputs.inputs.verification_authority;
    record.image_id = inputs.inputs.image_id.clone();
    record.image_emulation = inputs.inputs.image_emulation.clone();
    record.effective_workdir = inputs.inputs.effective_workdir.clone();
    record.selected_verifier_image_id = inputs.inputs.selected_verifier_image_id.clone();
    record.verifier_image_id = inputs.inputs.verifier_image_id.clone();
    record.base_commit = inputs.inputs.base_commit.clone();
    record.base_tree = inputs.inputs.base_tree.clone();
    record.agent = inputs
        .inputs
        .agent
        .as_ref()
        .map(crate::model::wire::trial::record::agent::AgentOutcomeDocument::to_outcome);
    record.agent_failure = inputs.agent_failure.clone();
    record.reference_solution = inputs.reference_solution;
    record.provider_setup = inputs.inputs.provider_setup.clone();
    record
}

/// Keeps the last attempted step's own option, never an earlier step's reward.
fn unavailable_record(
    inputs: &FrozenStepInputs,
    witness: Option<&WitnessReadback>,
) -> crate::runs::trial::TrialRecord {
    retained_record(
        inputs,
        witness
            .map(|witness| witness.original.verification.clone())
            .unwrap_or(VerifyRecord::NotRun {}),
    )
}

fn payload(directory: &StepDirectory, name: &str, bound: u64) -> Result<Vec<u8>, String> {
    #[cfg(unix)]
    let file = aiperf_core::fsio::artifact_file::open_regular_file_at(&directory.custody, name)
        .map_err(|error| format!("opening original {name}: {error}"))?;
    #[cfg(not(unix))]
    let file = aiperf_core::fsio::artifact_file::open_no_follow(&directory.path.join(name))
        .map_err(|error| format!("opening original {name}: {error}"))?;
    if file.metadata().map_err(|error| error.to_string())?.len() > bound {
        return Err(format!(
            "original {name} exceeds its owning artifact budget"
        ));
    }
    let mut bytes = Vec::new();
    file.take(bound + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| error.to_string())?;
    if bytes.len() as u64 > bound {
        return Err(format!(
            "original {name} exceeds its owning artifact budget"
        ));
    }
    Ok(bytes)
}

/// Passive current-pass NotRun readback never creates a grading selection.
fn readback_authority(
    retained: &FrozenStepInputs,
    witness: &WitnessReadback,
    selected: crate::model::core::verification::VerificationAuthority,
) -> Option<crate::model::core::verification::VerificationAuthority> {
    if retained.inputs.verification_authority.is_none()
        && matches!(witness.original.verification, VerifyRecord::NotRun {})
    {
        None
    } else {
        Some(selected)
    }
}

#[allow(clippy::too_many_arguments)]
async fn verification_inputs<'a>(
    services: &crate::runs::trial::TrialServices<'_>,
    cancellation: Option<&aiperf_workloads::agent::api::cancel::CancelLatch>,
    directory: &StepDirectory,
    seal: &StepSealRecord,
    retained: &FrozenStepInputs,
    binding: &crate::execution::task::harbor::BoundHarborTask,
    authority: Option<crate::model::core::verification::VerificationAuthority>,
    custody_root: Option<&'a std::fs::File>,
) -> Result<crate::runs::trial::VerifyOnlyInputs<'a>, String> {
    use crate::model::core::verification::VerificationAuthority;
    // Both bindings are consumed only by the unix custody path below.
    #[cfg(not(unix))]
    let _ = (services, cancellation);
    if retained.inputs.verification_authority != authority
        || retained.seal() != Some(seal.inputs())
        || (authority == Some(VerificationAuthority::FrozenPatch)) != seal.fresh_replay.is_some()
    {
        return Err(
            "original input authority or whole seal differs from the selected route".to_owned(),
        );
    }
    #[cfg(unix)]
    let artifacts =
        crate::runs::trial::reload_raw_artifacts_at(&directory.custody, &seal.input_seal);
    #[cfg(not(unix))]
    let artifacts = crate::runs::trial::reload_raw_artifacts(&directory.path, &seal.input_seal);
    let artifacts =
        artifacts.map_err(|error| format!("restoring original step capture: {error}"))?;
    if artifacts
        .iter()
        .any(|artifact| artifact.declaration.service_presence().is_none())
        || artifacts
            .iter()
            .map(|artifact| &artifact.declaration)
            .ne(binding.inputs.declared_artifacts().iter())
    {
        return Err(
            "original step artifact declarations differ from the retained selected binding"
                .to_owned(),
        );
    }
    let patch = retained
        .inputs
        .patch
        .as_ref()
        .map(|patch| {
            if patch.path != "patch.diff" {
                return Err("original patch leaf is not canonical".to_owned());
            }
            let bytes = payload(
                directory,
                "patch.diff",
                aiperf_core::model::agent::trajectory::MAX_BLOB_PAYLOAD_BYTES,
            )?;
            if bytes.len() as u64 != patch.bytes
                || format!("{:x}", Sha256::digest(&bytes)) != patch.sha256
            {
                return Err("original step patch differs from its freeze observation".to_owned());
            }
            Ok(crate::runs::trial::FrozenPatch {
                bytes,
                sha256: patch.sha256.clone(),
                base_tree: retained
                    .inputs
                    .base_tree
                    .clone()
                    .ok_or("original patch has no baseline tree")?,
            })
        })
        .transpose()?;
    let fresh_replay = match &seal.fresh_replay {
        Some(expected) => {
            #[cfg(unix)]
            {
                Some(
                    crate::runs::trial::fresh_replay::reload_fresh_replay_at(
                        services,
                        cancellation,
                        &directory.custody,
                        expected,
                        crate::runs::trial::fresh_replay::FreshReplayAdmission {
                            step: &seal.step,
                            task: binding,
                            image_id: retained
                                .inputs
                                .image_id
                                .as_deref()
                                .ok_or("original Fresh capture has no image observation")?,
                            effective_workdir: retained
                                .inputs
                                .effective_workdir
                                .as_deref()
                                .ok_or("original Fresh capture has no resolved workdir")?,
                            base_commit: retained
                                .inputs
                                .base_commit
                                .as_deref()
                                .ok_or("original Fresh capture has no HEAD observation")?,
                            patch: patch
                                .as_ref()
                                .ok_or("original Fresh capture has no Di/Bi")?,
                        },
                    )
                    .await
                    .map_err(|error| {
                        format!("restoring original qualified Fresh inputs: {error}")
                    })?,
                )
            }
            #[cfg(not(unix))]
            {
                let _ = expected;
                return Err("original Fresh inputs require held directory custody".to_owned());
            }
        }
        None => None,
    };
    Ok(crate::runs::trial::VerifyOnlyInputs {
        custody_root,
        patch,
        fresh_replay,
        artifacts,
        expected_verifier_image_id: retained.inputs.selected_verifier_image_id.clone(),
    })
}

/// The actual original start publication, not execution or cleanup authority.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ProgramVerificationStart {
    schema: String,
    step: crate::model::wire::step::identity::StepKey,
    generation: u32,
    original_seal: StepSealRecord,
    kind: String,
}

/// Validated placement facts; these cannot authorize provider mutation or release.
pub(crate) struct ProgramCustodyPlacement {
    /// Original authored ordinal selected before this verifier's effects.
    pub(crate) ordinal: u32,
    /// Explicit Shared artifact replay is valid only in a real regrade pass.
    pub(crate) requires_regrade: bool,
}

/// Joins an actual provider-reported quarantine identity to its original held
/// start, source seal and resource journal. Readback never constructs a writer.
pub(crate) fn program_custody_placement(
    trial: &TrialDirectory,
    generation: u32,
    policy: &crate::runs::scheduler::driver::ProgramRecoveryPolicy,
    steps: &crate::runs::scheduler::driver::ReplaySteps,
) -> Result<ProgramCustodyPlacement, String> {
    #[cfg(unix)]
    use crate::execution::task_custody::recording::TaskResourceCustodyRecorder;
    #[cfg(unix)]
    use crate::model::wire::task::runtime::TaskRole;
    let verify = VerifyDirectory::open(trial, generation)?;
    #[cfg(unix)]
    let custody = Some(verify.custody());
    #[cfg(not(unix))]
    let custody = None;
    let bytes = read_metadata(custody, verify.path(), "started.json")?;
    let start: ProgramVerificationStart = serde_json::from_slice(&bytes)
        .map_err(|error| format!("decoding original program verification start: {error}"))?;
    let ordinal = start.step.ordinal;
    if start.schema != "aiperf.eval.program-verification-pass/1"
        || start.generation != generation
        || generation == 0
        || start.step.attempt != *trial.key()
        || start.original_seal.step != start.step
        || steps.sealed.get(&ordinal) != Some(&start.original_seal)
        || start.original_seal.verifier != policy.source
    {
        return Err("provider custody differs from its original program start/seal".to_owned());
    }
    let requires_regrade = match start.kind.as_str() {
        "independent_original_inputs" if policy.admits_independent(&start.original_seal) => false,
        // A mixed replay keeps its weaker whole-pass label on later Separate
        // steps too; selected independent inputs do not restore live equivalence.
        "artifact_replay_not_equivalent_shared_live_state" => true,
        _ => return Err("provider custody has no admitted selected verification kind".to_owned()),
    };
    // Only the unix custody path below reads the regrade disposition.
    #[cfg(not(unix))]
    let _ = requires_regrade;
    #[cfg(unix)]
    {
        let mut directory = verify
            .custody()
            .try_clone()
            .map_err(|error| error.to_string())?;
        let name = format!("gen-{generation}");
        for component in ["custody", name.as_str(), "verifier"] {
            directory = aiperf_core::fsio::artifact_file::open_directory_at(&directory, component)
                .map_err(|error| format!("opening original verifier custody: {error}"))?;
        }
        TaskResourceCustodyRecorder::read_existing(
            &directory,
            &trial.key().execution_identity(generation),
            TaskRole::Verifier,
        )
        .map_err(|error| format!("reading original verifier custody scope: {error}"))?;
    }
    #[cfg(not(unix))]
    {
        Err("original program custody cannot be established on this host".to_owned())
    }
    #[cfg(unix)]
    Ok(ProgramCustodyPlacement {
        ordinal,
        requires_regrade,
    })
}

fn started(
    directory: &VerifyDirectory,
    step: &crate::model::wire::step::identity::StepKey,
    generation: u32,
    seal: &StepSealRecord,
    kind: &'static str,
) -> Result<(), String> {
    let bytes = serde_json::to_vec(&ProgramVerificationStart {
        schema: "aiperf.eval.program-verification-pass/1".to_owned(),
        step: step.clone(),
        generation,
        original_seal: seal.clone(),
        kind: kind.to_owned(),
    })
    .map_err(|error| error.to_string())?;
    #[cfg(unix)]
    {
        aiperf_core::fsio::artifact_file::write_create_new_at(
            directory.custody(),
            "started.json",
            &bytes,
        )
        .map_err(|error| format!("publishing original verification pass: {error}"))?;
        directory
            .custody()
            .sync_all()
            .map_err(|error| error.to_string())?;
    }
    #[cfg(not(unix))]
    aiperf_core::fsio::artifact_file::write_create_new(
        &directory.path().join("started.json"),
        &bytes,
    )
    .map_err(|error| error.to_string())?;
    Ok(())
}

/// Runs only the original verify-only kernel; no Agent, successor or live carrier is rebuilt.
pub(crate) async fn run(
    worker: &crate::runs::scheduler::trial_worker::HarborWorker,
    key: &TrialKey,
    requested_generation: u32,
    events: &crate::runs::scheduler::worker::WorkerEvents,
) -> Result<
    Option<crate::runs::scheduler::worker::TrialReport>,
    crate::runs::scheduler::trial_worker::TrialWorkerError,
> {
    use crate::model::wire::step::result::ProgramAggregate;
    use crate::model::wire::trial::record::StageFailure;
    use crate::model::wire::trial::stage::TrialStage;

    if events.cancellation().source().is_some() {
        return Ok(None);
    }
    let snapshot = events
        .program_replay(key)
        .await
        .map_err(|error| error.to_string())?;
    if snapshot.plan_digest != worker.ctx.plan_digest || snapshot.steps.poisoned {
        return Err(
            "original program replay differs from the admitted plan or has broken lineage".into(),
        );
    }
    let task = worker
        .ctx
        .task_for(&key.repetition)
        .ok_or("original program task is unavailable")?;
    let imported = task
        .imported()
        .ok_or("original program import is unavailable")?;
    let plan = imported
        .package
        .live_execution_plan()
        .map_err(|error| error.to_string())?;
    let bindings = task
        .prepared_program()
        .map(|program| program.bindings())
        .unwrap_or_else(|| std::slice::from_ref(task));
    if !plan.has_explicit_steps || bindings.len() != plan.steps().len() {
        return Err("original program bindings are incomplete".into());
    }
    let policy = crate::runs::scheduler::driver::ProgramRecoveryPolicy::from_task(
        task,
        worker.sandbox().verify,
    )
    .map_err(|error| error.to_string())?
    .ok_or("original selected program recovery policy is unavailable")?;
    let trial = TrialDirectory::open(&worker.ctx, key)?;
    let mut frozen = Vec::with_capacity(snapshot.steps.sealed.len());
    let mut closed = Vec::with_capacity(snapshot.steps.sealed.len());
    for (ordinal, seal) in &snapshot.steps.sealed {
        if *ordinal as usize != frozen.len()
            || *ordinal as usize >= bindings.len()
            || seal.verifier != imported.package.source_digest()
            || bindings[*ordinal as usize].original_step().ordinal() != *ordinal as usize
        {
            return Err("original frozen lineage differs from the selected program".into());
        }
        let inputs = frozen_inputs(&trial, seal, &snapshot.plan_digest)?;
        let witness = snapshot
            .steps
            .closed
            .get(ordinal)
            .map(|closure| read_witness(&trial, seal, closure))
            .transpose()?;
        if let Some(witness) = &witness
            && let (Some(frozen), Some(closed)) = (
                &inputs.1.reference_solution,
                &witness.original.reference_solution,
            )
            && frozen != closed
        {
            return Err("original reference observation differs between freeze and witness".into());
        }
        frozen.push(inputs);
        closed.push(witness);
    }
    if snapshot
        .steps
        .closed
        .keys()
        .any(|ordinal| !snapshot.steps.sealed.contains_key(ordinal))
    {
        return Err("original closure has no matching frozen step".into());
    }
    let original_last = frozen
        .len()
        .checked_sub(1)
        .and_then(|ordinal| {
            snapshot
                .steps
                .original_closed
                .get(&(ordinal as u32))
                .filter(|closure| matches!(closure.closure, StepClosure::Closed {}))
                .map(|closure| (ordinal, closure))
        })
        .map(|(ordinal, closure)| {
            read_witness(&trial, &snapshot.steps.sealed[&(ordinal as u32)], closure)
        })
        .transpose()?;
    let original_complete = original_prefix_complete(&plan, frozen.len(), original_last.as_ref());
    let unsealed = snapshot
        .steps
        .sessions
        .last_key_value()
        .filter(|(ordinal, _)| **ordinal as usize >= frozen.len())
        .map(|(ordinal, path)| {
            if *ordinal as usize != frozen.len()
                || *ordinal as usize >= plan.steps().len()
                || original_complete
            {
                return Err(
                    "original unsealed session is outside the admitted program frontier".to_owned(),
                );
            }
            unsealed_session(
                &trial,
                &super::StepKey {
                    attempt: key.clone(),
                    plan_digest: snapshot.plan_digest.clone(),
                    ordinal: *ordinal,
                },
                path,
            )
        })
        .transpose()?;

    let required = if original_complete {
        frozen.len()
    } else {
        plan.steps().len()
    };
    let recovery = snapshot.steps.recovery(
        key,
        &snapshot.plan_digest,
        u32::try_from(required).map_err(|_| "program ordinal space is exhausted")?,
    );

    let mut references = Vec::new();
    let mut rewards = Vec::new();
    let mut final_record = None;
    let mut next_generation = requested_generation.max(snapshot.next_generation);
    let mut replay_kind = "original_closed_pass_recovery";
    let mut failed = matches!(
        recovery,
        crate::runs::scheduler::driver::StepRecovery::FailAttempt
    );
    for (ordinal, (directory, retained)) in frozen.iter().enumerate() {
        let binding = &bindings[ordinal];
        let authority = policy.authorities[ordinal];
        if snapshot.is_regrade && !authority.is_replayable_kind() {
            replay_kind = "artifact_replay_not_equivalent_shared_live_state";
        }
        let budgets = worker
            .ctx
            .config
            .resolve_topology_budgets(
                binding
                    .advisory_environment
                    .startup_timeout
                    .map(|time| time.as_secs_f64()),
                binding.topology().map(|request| &request.topology),
            )
            .map_err(|error| error.to_string())?;
        let mut services = worker.services(&budgets);
        if snapshot.steps.pass_covered.contains(&(ordinal as u32)) {
            if !snapshot
                .steps
                .closed
                .get(&(ordinal as u32))
                .is_some_and(|closure| matches!(closure.closure, StepClosure::Closed {}))
            {
                return Err("current pass coverage is not a successful original closure".into());
            }
            let witness = closed[ordinal]
                .as_ref()
                .ok_or("current pass coverage has no original closed witness")?;
            references.push(witness.reference.clone());
            rewards.push(witness.reward.clone());
            let inputs = verification_inputs(
                &services,
                Some(events.cancellation()),
                directory,
                &snapshot.steps.sealed[&(ordinal as u32)],
                retained,
                &bindings[ordinal],
                readback_authority(retained, witness, authority),
                None, // Readback only; this branch admits no fresh verifier.
            )
            .await;
            if events.cancellation().source().is_some() {
                return Ok(None);
            }
            let inputs = inputs?;
            let mut record = retained_record(retained, witness.original.verification.clone());
            record.patch = inputs.patch;
            record.fresh_replay = inputs.fresh_replay;
            record.artifacts = inputs.artifacts;
            record.reference_solution = retained
                .reference_solution
                .or(witness.original.reference_solution);
            if let Some(failures) = &witness.original.secondary_stage_failures {
                record.secondary_stage_failures = failures.clone();
            }
            final_record = Some(record);
            if matches!(
                witness.original.verification,
                VerifyRecord::Failed(_) | VerifyRecord::NoReward { .. }
            ) {
                failed = true;
                break;
            }
            continue;
        }
        let can_verify = matches!(recovery,
            crate::runs::scheduler::driver::StepRecovery::VerifyFromSeal { ordinal: first } if ordinal as u32 >= first);
        if !can_verify
            || (!snapshot.is_regrade
                && !policy.admits_independent(&snapshot.steps.sealed[&(ordinal as u32)]))
        {
            failed = true;
            let failure = StageFailure {
                stage: TrialStage::Freeze,
                reason: "original continuation is unavailable; replay metadata alone does not admit verification or Agent work".to_owned(),
                admission: None,
            };
            // Recovery admission did not trial a verifier. Keep the last
            // original attempted step, not an earlier grade or a new verdict.
            let last = frozen.len() - 1; // This branch is inside the nonempty frozen loop.
            let mut record = unavailable_record(&frozen[last].1, closed[last].as_ref());
            record.secondary_stage_failures.push(failure);
            final_record = Some(record);
            break;
        }
        if events.cancellation().source().is_some() {
            return Ok(None);
        }
        let seal = &snapshot.steps.sealed[&(ordinal as u32)];
        if !authority.is_replayable_kind() {
            replay_kind = "artifact_replay_not_equivalent_shared_live_state";
        } else if replay_kind != "artifact_replay_not_equivalent_shared_live_state" {
            replay_kind = "independent_original_inputs";
        }
        let (generation, verify) = VerifyDirectory::reserve(&trial, next_generation)?;
        #[cfg(unix)]
        let custody_root = Some(verify.custody());
        #[cfg(not(unix))]
        let custody_root = None;
        let inputs = verification_inputs(
            &services,
            Some(events.cancellation()),
            directory,
            seal,
            retained,
            binding,
            Some(authority),
            custody_root,
        )
        .await;
        if events.cancellation().source().is_some() {
            return Ok(None);
        }
        let inputs = inputs?;
        started(&verify, &seal.step, generation, seal, replay_kind)?;
        next_generation = generation
            .checked_add(1)
            .ok_or("verification generation space is exhausted")?;
        let execution = key.execution_identity(generation);
        services.execution = Some(&execution);
        if worker.ctx.provider.binds_trial_custody_directory() {
            services.custody_directory = Some(trial.path().to_path_buf());
        }
        let networks = crate::execution::task::policy::attempt_networks(binding, worker.sandbox())?;
        worker.stage(key, TrialStage::Verify);
        // Once started, await this same original verifier through its cleanup.
        // Cancellation suppresses publication, not custody or resource settlement.
        let mut record = crate::runs::trial::run_verify_only(
            binding,
            &services,
            retained
                .inputs
                .image_id
                .as_deref()
                .ok_or("original frozen step has no task image observation")?,
            networks.verifier,
            Some(events.cancellation()),
            inputs,
        )
        .await;
        // Original capture provenance is not a new verifier observation.
        record.base_commit = retained.inputs.base_commit.clone();
        record.base_tree = retained.inputs.base_tree.clone();
        record.effective_workdir = retained.inputs.effective_workdir.clone();
        record.agent = retained
            .inputs
            .agent
            .as_ref()
            .map(crate::model::wire::trial::record::agent::AgentOutcomeDocument::to_outcome);
        record.agent_failure = retained.agent_failure.clone();
        record.reference_solution = retained.reference_solution.or_else(|| {
            closed[ordinal]
                .as_ref()
                .and_then(|witness| witness.original.reference_solution)
        });
        if events.cancellation().source().is_some() {
            return Ok(None);
        }
        let witness =
            super::publish_verification_witness(&verify, &seal.step, generation, &record, None)
                .map_err(|error| error.to_string())?;
        failed = matches!(
            record.verification,
            VerifyRecord::Failed(_) | VerifyRecord::NoReward { .. }
        ) || !record.teardown_errors.is_empty();
        if !failed {
            let reward = match &record.verification {
                VerifyRecord::Verified { metrics, .. } => {
                    Some(RewardDocument::new(metrics.clone()).map_err(|error| error.to_string())?)
                }
                _ => None,
            };
            events
                .step_closed(StepClosureRecord::new(
                    seal.step.clone(),
                    witness.record.clone(),
                    reward
                        .as_ref()
                        .and_then(|reward| reward.metrics.get("reward").copied()),
                    StepClosure::Closed {},
                ))
                .await
                .map_err(|error| error.to_string())?;
            references.push(witness);
            rewards.push(reward);
        }
        final_record = Some(record);
        if failed {
            break;
        }
    }
    if let Some(session) = unsealed {
        let mut record = crate::runs::trial::TrialRecord::failed(
            TrialStage::Freeze,
            "original session has no durable frozen verification inputs",
        );
        // Without a seal the original verifier was not admitted. Omitted
        // terminal diagnostics remain unknown, not an inferred Agent fault.
        record.verification = session.verification.unwrap_or(VerifyRecord::NotRun {});
        record.agent = session
            .agent
            .as_ref()
            .map(crate::model::wire::trial::record::agent::AgentOutcomeDocument::to_outcome);
        record.agent_failure = session.agent_failure;
        record.reference_solution = session.reference_solution;
        final_record = Some(record);
    }
    let mut record = final_record.unwrap_or_else(|| {
        crate::runs::trial::TrialRecord::failed(
            TrialStage::Freeze,
            "original program freeze is incomplete; continuation workspace is unavailable",
        )
    });
    if !original_complete {
        failed = true;
        record.secondary_stage_failures.push(StageFailure {
            stage: TrialStage::Freeze,
            reason: "original required step inputs are incomplete; a new Agent trial needs explicit retry lineage".to_owned(),
            admission: None,
        });
    }
    let mut program = ProgramAggregate {
        schema: "aiperf.eval.program-aggregate/1".to_owned(),
        trial: key.clone(),
        plan_digest: snapshot.plan_digest,
        strategy: match plan.multi_step_reward_strategy() {
            Some(crate::model::wire::plan::MultiStepRewardStrategy::Final) => "final",
            Some(crate::model::wire::plan::MultiStepRewardStrategy::Mean) => "mean",
            None => return Err("original program has no reward strategy".into()),
        }
        .to_owned(),
        required_steps: u32::try_from(plan.steps().len())
            .map_err(|_| "program ordinal space is exhausted")?,
        settled: !failed && references.len() == frozen.len(),
        steps: references,
        reward: None,
        diagnostic_reward: None,
    };
    program.reward = program.select(&rewards)?;
    program.diagnostic_reward = program.select_diagnostic(&rewards)?;
    program.validate()?;
    if events.cancellation().source().is_some() {
        return Ok(None);
    }
    let (generation, verify) = VerifyDirectory::reserve(&trial, next_generation)?;
    let agent = record.agent.clone();
    let mut report = worker
        .finish_execution(
            key,
            &key.directory(),
            &trial,
            generation,
            Some(&program),
            agent.as_ref(),
            &record,
            false,
            false,
            0,
            None,
            crate::model::core::outcome::TrialFidelity::Unspecified,
            Some(crate::runs::scheduler::trial_worker::RecoveryPublication {
                directory: verify,
                kind: Some(replay_kind),
            }),
        )
        .await?;
    // Only a complete set of independent original inputs can retry verification.
    // A lost continuing workspace must retry under a new Agent identity instead.
    report.retained_artifacts = original_complete
        && !frozen.is_empty()
        && bindings[..frozen.len()]
            .iter()
            .all(|binding| binding.verifier.is_some());
    Ok(Some(report))
}

#[cfg(all(test, unix))]
#[expect(
    clippy::unwrap_used,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
mod tests;
