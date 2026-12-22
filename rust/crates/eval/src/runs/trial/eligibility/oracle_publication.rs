// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original Oracle output custody and genuine freeze/witness/journal ACK ports.
//! Persisted observations never recreate live state or grading authority.

use std::cell::{Cell, RefCell};
use std::fs::File;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use crate::execution::task::harbor::{BoundHarborTask, OriginalHarborStep};
use crate::model::wire::artifact_capture::ArtifactCaptureSeal;
use crate::model::wire::execution_error::EvalExecutionError;
use crate::model::wire::fresh_replay::{FreshReplaySeal, StepInputSeal};
use crate::model::wire::journal::{EvalJournalEvent, JOURNAL_SCHEMA};
use crate::model::wire::plan::{BenchmarkExecutionPlan, BenchmarkStepPlan};
use crate::model::wire::step::identity::{
    StepClosure, StepClosureRecord, StepClosureSink, StepKey, StepPublicationError, StepSealRecord,
};
use crate::model::wire::step::result::{
    ProgramAggregate, ProgramAggregateReference, ProgramStepWitness,
};
use crate::model::wire::trial::identity::RunRelativePath;
use crate::model::wire::trial::identity::TrialKey;
use crate::model::wire::trial::record::StageFailure;
use crate::model::wire::trial::record::VerifyRecord;
use crate::model::wire::trial::stage::TrialStage;
use crate::runs::journal::EvalJournal;
use crate::runs::trial::{TrialRecord, TrialServices};
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use aiperf_core::fsio::artifact_file::create_new_file_at;
use aiperf_core::fsio::artifact_file::create_private_directory_at;
use aiperf_core::fsio::artifact_file::open_regular_file_at;
use aiperf_workloads::agent::api::cancel::CancelLatch;
use serde::Serialize;

use super::program_evidence::{ensure_same_file, stream_file};

struct OriginalOutput<'a> {
    trial: TrialKey,
    plan_digest: String,
    verifier: ArtifactDigest,
    plan: BenchmarkExecutionPlan,
    bindings: &'a [BoundHarborTask],
    directory: File,
    label: PathBuf,
    steps: Vec<File>,
    verification: Vec<File>,
    frozen: RefCell<Vec<Option<StepInputSeal>>>,
    verifier_captures: RefCell<Vec<Option<ArtifactCaptureSeal>>>,
    has_patch_file: RefCell<Vec<bool>>,
    has_verifier_output: RefCell<Vec<bool>>,
    has_session_file: RefCell<Vec<bool>>,
    is_journal_closed: Cell<bool>,
    seals: RefCell<Vec<StepSealRecord>>,
    witnesses: RefCell<Vec<ProgramStepWitness>>,
    rewards: RefCell<Vec<Option<crate::model::wire::verifier::RewardDocument>>>,
    closures: RefCell<Vec<StepClosureRecord>>,
    journal: RefCell<EvalJournal>,
}

/// Ports over one original admitted output namespace, not decoded record authority.
pub(super) struct OraclePublications<'a> {
    original: Rc<OriginalOutput<'a>>,
    pub(super) freeze: OracleFreeze<'a>,
    pub(super) witness: OracleWitness<'a>,
    pub(super) sink: OracleSink<'a>,
    pub(super) lifecycle: OracleLifecycle<'a>,
}

impl<'a> OraclePublications<'a> {
    pub(super) fn create(
        directory: &File,
        label: &Path,
        trial: TrialKey,
        plan_digest: &str,
        bindings: &'a [BoundHarborTask],
        services: &TrialServices<'a>,
        cancellation: Option<&'a CancelLatch>,
    ) -> anyhow::Result<Self> {
        trial.repetition.validate().map_err(anyhow::Error::msg)?;
        anyhow::ensure!(
            label.is_absolute(),
            "original Oracle output label must be absolute"
        );
        let first = bindings
            .first()
            .ok_or_else(|| anyhow::anyhow!("original Oracle bindings are empty"))?;
        let imported = first
            .imported()
            .ok_or_else(|| anyhow::anyhow!("original Oracle source is unavailable"))?;
        let plan = imported.package.live_execution_plan()?;
        anyhow::ensure!(
            plan.has_explicit_steps
                && plan.steps().len() == bindings.len()
                && first.step_ordinal() == 0
                && bindings
                    .windows(2)
                    .all(|pair| pair[0].original_step().is_followed_by(&pair[1])),
            "original Oracle output differs from the selected source chain"
        );
        let mut steps = Vec::with_capacity(bindings.len());
        let mut verification = Vec::with_capacity(bindings.len());
        for ordinal in 0..bindings.len() {
            steps.push(create_private_directory_at(
                directory,
                &format!("step-{ordinal}"),
            )?);
            verification.push(create_private_directory_at(
                directory,
                &crate::model::wire::verification_pass::generation_directory_name(u32::try_from(
                    ordinal,
                )?),
            )?);
        }
        let mut journal = EvalJournal::create_at(
            directory,
            "journal.jsonl",
            services.clock.clone(),
            EvalJournalEvent::Opened {
                schema: JOURNAL_SCHEMA.into(),
                generation: 0,
                plan_digest: plan_digest.into(),
                comparability_key: plan_digest.into(),
                aiperf: env!("CARGO_PKG_VERSION").into(),
            },
        )?;
        journal.verify_entry_at(directory, "journal.jsonl")?;
        journal.append(EvalJournalEvent::TrialStarted {
            key: trial.clone(),
            verify_only: false,
        })?;
        journal.verify_entry_at(directory, "journal.jsonl")?;
        let original = Rc::new(OriginalOutput {
            trial,
            plan_digest: plan_digest.into(),
            verifier: imported.package.source_digest(),
            plan,
            bindings,
            directory: directory.try_clone()?,
            label: label.to_owned(),
            steps,
            verification,
            frozen: RefCell::new(vec![None; bindings.len()]),
            verifier_captures: RefCell::new(vec![None; bindings.len()]),
            has_patch_file: RefCell::new(vec![false; bindings.len()]),
            has_verifier_output: RefCell::new(vec![false; bindings.len()]),
            has_session_file: RefCell::new(vec![false; bindings.len()]),
            is_journal_closed: Cell::new(false),
            seals: RefCell::new(Vec::new()),
            witnesses: RefCell::new(Vec::new()),
            rewards: RefCell::new(Vec::new()),
            closures: RefCell::new(Vec::new()),
            journal: RefCell::new(journal),
        });
        Ok(Self {
            freeze: OracleFreeze {
                original: original.clone(),
                services: services.clone(),
                cancellation,
            },
            witness: OracleWitness(original.clone()),
            sink: OracleSink(original.clone()),
            lifecycle: OracleLifecycle(original.clone()),
            original,
        })
    }

    pub(super) fn program_context<'p>(
        &'p mut self,
        plans: &'p [crate::runs::trial::TrialPlan],
    ) -> anyhow::Result<crate::runs::trial::OracleProgramContext<'p>> {
        anyhow::ensure!(
            plans.len() == self.original.bindings.len() && !self.original.is_journal_closed.get(),
            "original Oracle context coverage or publication phase differs"
        );
        Ok(crate::runs::trial::OracleProgramContext {
            plans,
            step_directories: &self.original.steps,
            trial: &self.original.trial,
            plan_digest: &self.original.plan_digest,
            verifier: self.original.verifier.clone(),
            freeze: &mut self.freeze,
            publisher: &mut self.witness,
            sink: &mut self.sink,
            lifecycle: &mut self.lifecycle,
        })
    }

    #[cfg(test)]
    pub(super) fn verifier(&self) -> ArtifactDigest {
        self.original.verifier.clone()
    }

    pub(super) fn closed_witnesses(&self) -> anyhow::Result<Vec<ProgramStepWitness>> {
        let witnesses = self.original.witnesses.borrow();
        let closures = self.original.closures.borrow();
        anyhow::ensure!(
            closures.len() <= witnesses.len(),
            "original Oracle closure coverage differs"
        );
        for (closure, witness) in closures.iter().zip(witnesses.iter()) {
            anyhow::ensure!(
                closure.step == witness.step && closure.record == witness.record,
                "original Oracle closure differs from its published witness"
            );
        }
        Ok(witnesses[..closures.len()].to_vec())
    }

    pub(super) fn describe_returned_observations(
        &self,
        run: &crate::runs::trial::OracleRun,
    ) -> anyhow::Result<Vec<super::oracle_record::OracleStepObservation>> {
        let (_, records) = super::oracle_record::original_records(run)?;
        records
            .iter()
            .enumerate()
            .map(|(ordinal, record)| self.original.observation(ordinal, record))
            .collect()
    }

    pub(super) fn publish_returned_observations(
        &self,
        run: &crate::runs::trial::OracleRun,
    ) -> anyhow::Result<(super::oracle_record::OracleProgramDisposition, usize)> {
        use super::oracle_record::{OracleProgramDisposition, original_records};
        anyhow::ensure!(
            !self.original.is_journal_closed.get(),
            "original Oracle journal already closed"
        );
        let (disposition, records) = original_records(run)?;
        anyhow::ensure!(
            records.len() <= self.original.bindings.len(),
            "original Oracle returned foreign step coverage"
        );
        match &disposition {
            OracleProgramDisposition::StepFailed { step, .. }
            | OracleProgramDisposition::PublicationFailed { step } => {
                self.original.ordinal(step)?;
            }
            _ => {}
        }
        for (ordinal, record) in records.iter().enumerate() {
            let observation = self.original.observation(ordinal, record)?;
            write_original_json(&self.original.steps[ordinal], "outcome.json", &observation)?;
        }
        write_original_json(&self.original.directory, "disposition.json", &disposition)?;
        Ok((disposition, records.len()))
    }

    /// Publishes a distinct parent from this run's original durable constituents.
    /// Admission uses the originating live latch, never a decoded stop or closure.
    pub(super) fn publish_parent(
        &self,
        run: &crate::runs::trial::OracleRun,
        cancellation: &aiperf_workloads::agent::api::cancel::CancelLatch,
    ) -> anyhow::Result<(ProgramAggregate, ProgramAggregateReference, bool)> {
        use crate::model::wire::plan::MultiStepRewardStrategy;
        use crate::runs::trial::OracleRun;

        anyhow::ensure!(
            !self.original.is_journal_closed.get(),
            "original Oracle journal already closed"
        );
        let (_, records) = super::oracle_record::original_records(run)?;
        anyhow::ensure!(
            records.len() <= self.original.bindings.len(),
            "original Oracle parent coverage differs"
        );
        let outcome = match run {
            OracleRun::Program {
                result: Ok(outcome),
                ..
            } => {
                anyhow::ensure!(
                    outcome.verifier == self.original.verifier,
                    "original Oracle parent verifier differs"
                );
                Some(outcome)
            }
            _ => None,
        };
        let steps = self.closed_witnesses()?;
        let was_cancelled = cancellation.source().is_some();
        let has_failed_observation = records.iter().any(|record| {
            super::oracle_record::has_selection_failure(
                &record.verification,
                record.reference_solution,
                &record.secondary_stage_failures,
                &record.teardown_errors,
            )
        });
        let has_final_no_reward = records
            .last()
            .is_some_and(|record| matches!(record.verification, VerifyRecord::NoReward { .. }));
        let strategy = self
            .original
            .plan
            .multi_step_reward_strategy()
            .ok_or_else(|| anyhow::anyhow!("original Oracle parent strategy unavailable"))?;
        let mut parent = ProgramAggregate {
            schema: "aiperf.eval.program-aggregate/1".into(),
            trial: self.original.trial.clone(),
            plan_digest: self.original.plan_digest.clone(),
            strategy: match strategy {
                MultiStepRewardStrategy::Final => "final",
                MultiStepRewardStrategy::Mean => "mean",
            }
            .into(),
            required_steps: u32::try_from(self.original.bindings.len())?,
            settled: outcome.is_some()
                && !was_cancelled
                && !has_failed_observation
                && !has_final_no_reward
                && !records.is_empty()
                && steps.len() == records.len(),
            steps,
            reward: None,
            diagnostic_reward: None,
        };
        let rewards = self.original.rewards.borrow();
        anyhow::ensure!(
            rewards.len() >= parent.steps.len(),
            "original Oracle parent rewards lack their closed witnesses"
        );
        let closed_rewards = &rewards[..parent.steps.len()];
        parent.reward = parent.select(closed_rewards).map_err(anyhow::Error::msg)?;
        parent.diagnostic_reward = parent
            .select_diagnostic(closed_rewards)
            .map_err(anyhow::Error::msg)?;
        if parent.settled {
            let outcome =
                outcome.ok_or_else(|| anyhow::anyhow!("original Oracle outcome absent"))?;
            anyhow::ensure!(
                serde_json::to_vec(&parent.reward)? == serde_json::to_vec(&outcome.reward)?,
                "original Oracle parent differs from the shared reward kernel"
            );
        }
        parent.validate().map_err(anyhow::Error::msg)?;
        let (_, sha256) = write_original_json(
            &self.original.verification[0],
            "program-aggregate.json",
            &parent,
        )?;
        let reference = ProgramAggregateReference {
            record: self
                .original
                .trial
                .directory()
                .join("verify-0/program-aggregate.json")?,
            sha256,
        };
        Ok((parent, reference, was_cancelled))
    }

    /// Streams canonical original evidence after its original journal is closed.
    /// Extracted Harbor views are not substituted for the sealed raw captures.
    pub(super) fn pack(
        &self,
        key: &super::EligibilityKey,
        selection_index: usize,
        run: &crate::runs::trial::OracleRun,
        parent: &ProgramAggregateReference,
        was_cancelled: bool,
        files: &mut super::program_evidence::ProgramEvidenceFiles,
    ) -> anyhow::Result<super::program_evidence::ProgramEvidenceReference> {
        use super::program_stream::ProgramStreamWriter;
        anyhow::ensure!(
            self.original.is_journal_closed.get(),
            "original Oracle journal is not closed"
        );
        let (_, records) = super::oracle_record::original_records(run)?;
        let header = super::program_bundle::BundleHeader {
            schema: super::program_bundle::SCHEMA.into(),
            selection_index,
            key_sha256: key.digest()?,
            inputs: super::program_inputs::expected_reference(key)
                .ok_or_else(|| anyhow::anyhow!("original program input reference unavailable"))?,
            trial: self.original.trial.clone(),
            plan_digest: self.original.plan_digest.clone(),
            verifier: self.original.verifier.clone(),
            returned_steps: records.len(),
            witness_steps: self.original.witnesses.borrow().len(),
            sealed_steps: self.original.seals.borrow().len(),
            was_cancelled,
            parent: parent.clone(),
        };
        write_original_json(&self.original.directory, "oracle-program.json", &header)?;
        // Rows stream into a private process-unique stage; the physical stream is
        // published as `program-{sha256}.jsonl`, named by the bytes it holds.
        let name = super::program_evidence::publish_physical_stream(
            &self.original.directory,
            "program",
            |staged| {
                let mut writer = ProgramStreamWriter::new(staged)?;
                let directory = self.original.trial.directory();
                writer.file(
                    &self.original.directory,
                    "oracle-program.json",
                    &directory.join("oracle-program.json")?,
                )?;
                writer.file(
                    &self.original.directory,
                    "disposition.json",
                    &directory.join("disposition.json")?,
                )?;
                let actual_parent = writer.file(
                    &self.original.verification[0],
                    "program-aggregate.json",
                    &parent.record,
                )?;
                anyhow::ensure!(
                    actual_parent.sha256 == parent.sha256,
                    "original parent bytes changed before transfer"
                );
                for (ordinal, record) in records.iter().enumerate() {
                    let step_directory = directory.join(&format!("step-{ordinal}"))?;
                    let verify_directory = directory.join(&format!("verify-{ordinal}"))?;
                    let step = &self.original.steps[ordinal];
                    let verification = &self.original.verification[ordinal];
                    let observation = self.original.observation(ordinal, record)?;
                    writer.file(step, "outcome.json", &step_directory.join("outcome.json")?)?;
                    if observation.has_session_file {
                        writer.file(
                            step,
                            StepKey::SESSION_RECORD_FILE,
                            &step_directory.join(StepKey::SESSION_RECORD_FILE)?,
                        )?;
                    }
                    if observation.has_patch_file {
                        let actual =
                            writer.file(step, "patch.diff", &step_directory.join("patch.diff")?)?;
                        anyhow::ensure!(
                            observation
                                .patch
                                .as_ref()
                                .is_some_and(|patch| patch.sha256 == actual.sha256),
                            "original patch bytes changed before transfer"
                        );
                    }
                    if let Some(capture) = &observation.capture {
                        pack_capture(&mut writer, step, &step_directory, capture)?;
                    }
                    if let Some(replay) = &observation.fresh_replay {
                        pack_fresh_replay(
                            &mut writer,
                            step,
                            &step_directory,
                            replay,
                            &self.original.bindings[ordinal],
                            &observation,
                        )?;
                    }
                    if ordinal < header.witness_steps {
                        writer.file(
                            step,
                            "reference.json",
                            &step_directory.join("reference.json")?,
                        )?;
                        let original = open_regular_file_at(verification, "verification.json")?;
                        let witness: crate::model::wire::step::result::StepVerificationWitness =
                            serde_json::from_reader(&original)?;
                        let actual = writer.file(
                            verification,
                            "verification.json",
                            &verify_directory.join("verification.json")?,
                        )?;
                        anyhow::ensure!(
                            actual.sha256 == self.original.witnesses.borrow()[ordinal].sha256,
                            "original verifier witness changed before transfer"
                        );
                        if let Some(report) = &witness.report {
                            let expected =
                                super::program_bundle::canonical_identity(&witness.verification)?;
                            aiperf_engine::kernel::agent::trajectory::verify_single_blob_store_at(
                                verification,
                                report,
                                &expected.sha256,
                            )?;
                            writer.file(
                                verification,
                                "blobs.idx",
                                &verify_directory.join("blobs.idx")?,
                            )?;
                            let blobs = aiperf_core::fsio::artifact_file::open_directory_at(
                                verification,
                                "blobs",
                            )?;
                            let actual = writer.file(
                                &blobs,
                                &expected.sha256,
                                &verify_directory.join(&format!("blobs/{}", expected.sha256))?,
                            )?;
                            anyhow::ensure!(
                                actual == expected,
                                "original selected report changed before transfer"
                            );
                            aiperf_engine::kernel::agent::trajectory::verify_single_blob_store_at(
                                verification,
                                report,
                                &expected.sha256,
                            )?;
                        }
                    }
                    if observation.has_verifier_output {
                        writer.file(
                            verification,
                            "stdout.txt",
                            &verify_directory.join("stdout.txt")?,
                        )?;
                        writer.file(
                            verification,
                            "stderr.txt",
                            &verify_directory.join("stderr.txt")?,
                        )?;
                    }
                    if let Some(capture) = &observation.verifier_capture {
                        pack_capture(&mut writer, verification, &verify_directory, capture)?;
                    }
                }
                writer.file(
                    &self.original.directory,
                    "journal.jsonl",
                    &directory.join("journal.jsonl")?,
                )?;
                writer.finish()?.sync_all()?;
                Ok(())
            },
        )?;
        self.original.directory.sync_all()?;
        files.retain(&self.original.directory, &name)
    }

    pub(super) fn finish_journal(&self, complete: bool) -> anyhow::Result<()> {
        self.original
            .append(EvalJournalEvent::Closed { complete })?;
        Ok(())
    }
}

fn pack_capture<W: std::io::Write>(
    writer: &mut super::program_stream::ProgramStreamWriter<W>,
    parent: &File,
    path: &RunRelativePath,
    seal: &ArtifactCaptureSeal,
) -> anyhow::Result<()> {
    use aiperf_core::fsio::artifact_file::open_directory_at;
    let input = open_directory_at(parent, "verification-input")?;
    let artifacts = open_directory_at(&input, "artifacts")?;
    let path = path.join("verification-input/artifacts")?;
    for (leaf, expected) in [
        ("descriptor.json", &seal.descriptor),
        ("payloads.bin", &seal.payloads),
        ("names.bin", &seal.names),
    ] {
        let actual = writer.file(&artifacts, leaf, &path.join(leaf)?)?;
        super::program_bundle::check_capture_identity(&actual, expected)?;
    }
    ensure_same_file(&artifacts, &open_directory_at(&input, "artifacts")?)?;
    ensure_same_file(&input, &open_directory_at(parent, "verification-input")?)?;
    Ok(())
}

fn pack_fresh_replay<W: std::io::Write>(
    writer: &mut super::program_stream::ProgramStreamWriter<W>,
    parent: &File,
    path: &RunRelativePath,
    seal: &FreshReplaySeal,
    task: &BoundHarborTask,
    observation: &super::oracle_record::OracleStepObservation,
) -> anyhow::Result<()> {
    use crate::model::wire::fresh_replay::{DESCRIPTOR_PATH, SNAPSHOT_PATH};
    use crate::runs::trial::fresh_replay::{
        fresh_replay_descriptor_bound, observe_fresh_replay_descriptor,
        validate_fresh_replay_snapshot,
    };
    use aiperf_core::fsio::artifact_file::open_directory_at;

    let input = open_directory_at(parent, "verification-input")?;
    let replay = open_directory_at(&input, "fresh-replay")?;
    let descriptor = open_regular_file_at(&replay, "descriptor.json")?;
    let manifest = &task.manifest;
    let source = crate::model::wire::agent_stage::AgentStageTask {
        name: manifest.name.clone(),
        ordinal: manifest.ordinal,
        source_digest: manifest.source_digest.as_str().to_owned(),
        normalized_package_digest: manifest.normalized_package_digest.as_str().to_owned(),
        harbor_sha256: manifest.harbor_sha256.clone(),
        lock_sha256: manifest.lock_sha256.clone(),
        selection_sha256: manifest.selection_sha256.clone(),
    };
    let limit = fresh_replay_descriptor_bound(
        &observation.step,
        &source,
        observation
            .image_id
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("original replay image observation is missing"))?,
        observation
            .effective_workdir
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("original replay scope observation is missing"))?,
    )?;
    let observed =
        observe_fresh_replay_descriptor(&descriptor, descriptor.metadata()?.len(), limit)?;
    anyhow::ensure!(
        observed.identity() == &seal.descriptor,
        "original replay descriptor differs before transfer"
    );
    let actual = writer.file(&replay, "descriptor.json", &path.join(DESCRIPTOR_PATH)?)?;
    super::program_bundle::check_capture_identity(&actual, &seal.descriptor)?;
    let snapshot = open_regular_file_at(&replay, "baseline.snapshot")?;
    validate_fresh_replay_snapshot(&snapshot, &observed)?;
    let actual = writer.file(&replay, "baseline.snapshot", &path.join(SNAPSHOT_PATH)?)?;
    super::program_bundle::check_capture_identity(&actual, &observed.descriptor().baseline)?;
    ensure_same_file(&replay, &open_directory_at(&input, "fresh-replay")?)?;
    ensure_same_file(&input, &open_directory_at(parent, "verification-input")?)?;
    Ok(())
}

impl OriginalOutput<'_> {
    fn ordinal(&self, step: &StepKey) -> Result<usize, StepPublicationError> {
        let ordinal = step.ordinal as usize;
        if step.attempt != self.trial
            || step.plan_digest != self.plan_digest
            || self
                .bindings
                .get(ordinal)
                .is_none_or(|binding| binding.step_ordinal() != ordinal)
        {
            return Err(StepPublicationError::NotDurable);
        }
        Ok(ordinal)
    }

    fn observation(
        &self,
        ordinal: usize,
        record: &TrialRecord,
    ) -> anyhow::Result<super::oracle_record::OracleStepObservation> {
        anyhow::ensure!(
            ordinal < self.bindings.len(),
            "foreign original Oracle observation ordinal"
        );
        let step = StepKey {
            attempt: self.trial.clone(),
            plan_digest: self.plan_digest.clone(),
            ordinal: u32::try_from(ordinal)?,
        };
        let mut observation =
            super::oracle_record::OracleStepObservation::from_record(step, record)?;
        if let Some(inputs) = &self.frozen.borrow()[ordinal] {
            observation.capture = Some(inputs.artifacts.clone());
            observation.fresh_replay = inputs.fresh_replay.clone();
        }
        observation.verifier_capture = self.verifier_captures.borrow()[ordinal].clone();
        observation.has_patch_file = self.has_patch_file.borrow()[ordinal];
        observation.has_verifier_output = self.has_verifier_output.borrow()[ordinal];
        observation.has_session_file = self.has_session_file.borrow()[ordinal];
        Ok(observation)
    }

    fn append(&self, event: EvalJournalEvent) -> Result<(), StepPublicationError> {
        if self.is_journal_closed.get() {
            return Err(StepPublicationError::NotDurable);
        }
        let is_closing = matches!(&event, EvalJournalEvent::Closed { .. });
        let mut journal = self.journal.borrow_mut();
        journal
            .verify_entry_at(&self.directory, "journal.jsonl")
            .map_err(|_| StepPublicationError::NotDurable)?;
        journal
            .append(event)
            .map_err(|_| StepPublicationError::NotDurable)?;
        journal
            .verify_entry_at(&self.directory, "journal.jsonl")
            .map_err(|_| StepPublicationError::NotDurable)?;
        self.directory
            .sync_all()
            .map_err(|_| StepPublicationError::NotDurable)?;
        if is_closing {
            self.is_journal_closed.set(true);
        }
        Ok(())
    }

    fn session(
        &self,
        ordinal: usize,
        record: &TrialRecord,
        generation: &impl Serialize,
    ) -> Result<(), StepPublicationError> {
        if self.is_journal_closed.get() || record.agent.is_some() {
            return Err(StepPublicationError::NotDurable);
        }
        let step = StepKey {
            attempt: self.trial.clone(),
            plan_digest: self.plan_digest.clone(),
            ordinal: u32::try_from(ordinal).map_err(|_| StepPublicationError::NotDurable)?,
        };
        write_original_json(
            &self.steps[ordinal],
            StepKey::SESSION_RECORD_FILE,
            &serde_json::json!({
                "schema": "aiperf.eval.oracle-step-session/1", "step": step,
                "reference_solution": record.reference_solution, "original_generation": generation,
            }),
        )
        .map_err(|_| StepPublicationError::NotDurable)?;
        self.has_session_file.borrow_mut()[ordinal] = true;
        let path = step
            .session_record_path()
            .map_err(|_| StepPublicationError::NotDurable)?;
        self.append(EvalJournalEvent::StepAgentRecorded { step, record: path })
    }
}

pub(super) struct OracleFreeze<'a> {
    original: Rc<OriginalOutput<'a>>,
    services: TrialServices<'a>,
    cancellation: Option<&'a CancelLatch>,
}

#[async_trait::async_trait(?Send)]
impl crate::runs::trial::StepArtifactFreeze for OracleFreeze<'_> {
    async fn freeze_step_artifacts(
        &mut self,
        step: &StepKey,
        record: &TrialRecord,
    ) -> Result<StepInputSeal, EvalExecutionError> {
        let ordinal = self
            .original
            .ordinal(step)
            .map_err(|_| EvalExecutionError::InvalidRecipe("original Oracle freeze identity"))?;
        let is_frozen = self.original.frozen.borrow()[ordinal].is_some();
        if self.original.is_journal_closed.get() || is_frozen {
            return Err(EvalExecutionError::InvalidRecipe(
                "original Oracle capture already published",
            ));
        }
        // No RefCell borrow crosses supervised I/O. The originating worker and
        // latch retain cleanup custody; only a completed whole seal enters ACK state.
        let seal = crate::runs::trial::fresh_replay::persist_step_inputs_at(
            &self.services,
            self.cancellation,
            &self.original.steps[ordinal],
            step,
            record,
        )
        .await
        .map_err(|_| {
            EvalExecutionError::ArtifactCollection(
                "original Oracle capture publication failed".into(),
            )
        })?;
        self.original.has_patch_file.borrow_mut()[ordinal] = record.patch.is_some();
        self.original.frozen.borrow_mut()[ordinal] = Some(seal.clone());
        Ok(seal)
    }
}

pub(super) struct OracleWitness<'a>(Rc<OriginalOutput<'a>>);

#[async_trait::async_trait(?Send)]
impl crate::runs::trial::StepVerificationPublisher for OracleWitness<'_> {
    async fn publish_witness(
        &mut self,
        step: &StepKey,
        record: &TrialRecord,
    ) -> Result<RunRelativePath, StepPublicationError> {
        let ordinal = self.0.ordinal(step)?;
        if self
            .0
            .seals
            .borrow()
            .get(ordinal)
            .is_none_or(|seal| &seal.step != step)
            || self.0.is_journal_closed.get()
            || self.0.witnesses.borrow().len() != ordinal
        {
            return Err(StepPublicationError::NotDurable);
        }
        #[cfg(test)]
        eprintln!("Oracle witness {ordinal}: begin artifact publication");
        let directory = &self.0.verification[ordinal];
        // This original absolute label interprets artifact links only; all
        // publication authority remains the already-held generation directory.
        let label = self
            .0
            .label
            .join(crate::model::wire::verification_pass::generation_directory_name(step.ordinal));
        crate::runs::trial::write_harbor_trial_artifacts_at(
            directory,
            &label,
            record,
            crate::runs::trial::HarborArtifactLayout::VerificationGeneration,
        )
        .map_err(|_| StepPublicationError::NotDurable)?;
        #[cfg(test)]
        eprintln!("Oracle witness {ordinal}: Harbor artifacts published");
        self.0.has_verifier_output.borrow_mut()[ordinal] = record.verifier_output.is_some();
        if let Some(artifact) = &record.verifier_artifact {
            let capture = crate::runs::trial::persist_raw_artifacts_at(
                directory,
                std::slice::from_ref(artifact),
            )
            .map_err(|_| StepPublicationError::NotDurable)?;
            self.0.verifier_captures.borrow_mut()[ordinal] = Some(capture);
        }
        #[cfg(test)]
        eprintln!("Oracle witness {ordinal}: raw capture published");
        let report = match &record.verification {
            VerifyRecord::Verified { .. }
            | VerifyRecord::PatchTooLarge { .. }
            | VerifyRecord::PatchApplyFailed {} => {
                let bytes = serde_json::to_vec(&record.verification)
                    .map_err(|_| StepPublicationError::NotDurable)?;
                Some(
                    aiperf_engine::kernel::agent::trajectory::seal_single_blob_store_at(
                        directory, &bytes,
                    )
                    .map_err(|_| StepPublicationError::NotDurable)?,
                )
            }
            _ => None,
        };
        #[cfg(test)]
        eprintln!("Oracle witness {ordinal}: report sealed");
        let observation = self
            .0
            .observation(ordinal, record)
            .map_err(|_| StepPublicationError::NotDurable)?;
        write_original_json(&self.0.steps[ordinal], "reference.json", &observation)
            .map_err(|_| StepPublicationError::NotDurable)?;
        let witness = crate::runs::trial::step_witness::write_at(
            directory,
            step,
            step.ordinal,
            record,
            report,
            None,
        )?;
        let actual = open_regular_file_at(directory, "verification.json")
            .map_err(|_| StepPublicationError::NotDurable)?;
        if stream_file(
            &actual,
            actual
                .metadata()
                .map_err(|_| StepPublicationError::NotDurable)?
                .len(),
            None,
        )
        .map_err(|_| StepPublicationError::NotDurable)?
            != witness.sha256
        {
            return Err(StepPublicationError::NotDurable);
        }
        let reward = match &record.verification {
            VerifyRecord::Verified { metrics, .. } => Some(
                crate::model::wire::verifier::RewardDocument::new(metrics.clone())
                    .map_err(|_| StepPublicationError::NotDurable)?,
            ),
            _ => None,
        };
        let path = witness.record.clone();
        self.0.witnesses.borrow_mut().push(witness);
        self.0.rewards.borrow_mut().push(reward);
        #[cfg(test)]
        eprintln!("Oracle witness {ordinal}: durable ACK");
        Ok(path)
    }
}

pub(super) struct OracleSink<'a>(Rc<OriginalOutput<'a>>);

#[async_trait::async_trait(?Send)]
impl StepClosureSink for OracleSink<'_> {
    async fn publish_seal(&mut self, seal: StepSealRecord) -> Result<(), StepPublicationError> {
        let ordinal = self.0.ordinal(&seal.step)?;
        if ordinal != self.0.closures.borrow().len()
            || ordinal != self.0.seals.borrow().len()
            || self.0.frozen.borrow()[ordinal].as_ref() != Some(&seal.inputs())
            || seal.name != self.0.plan.steps()[ordinal].name()
            || seal.verifier != self.0.verifier
        {
            return Err(StepPublicationError::NotDurable);
        }
        self.0
            .append(EvalJournalEvent::StepSealed { seal: seal.clone() })?;
        self.0.seals.borrow_mut().push(seal);
        Ok(())
    }

    async fn publish_closure(
        &mut self,
        closure: StepClosureRecord,
    ) -> Result<(), StepPublicationError> {
        let ordinal = self.0.ordinal(&closure.step)?;
        if ordinal != self.0.closures.borrow().len()
            || self
                .0
                .seals
                .borrow()
                .get(ordinal)
                .is_none_or(|seal| seal.step != closure.step)
            || self
                .0
                .witnesses
                .borrow()
                .get(ordinal)
                .is_none_or(|witness| {
                    witness.step != closure.step || witness.record != closure.record
                })
            || self.0.rewards.borrow().get(ordinal).is_none_or(|original| {
                original
                    .as_ref()
                    .and_then(|document| document.metrics.get("reward"))
                    .map(|value| value.to_bits())
                    != closure.reward.map(f64::to_bits)
            })
            || closure.closure != (StepClosure::Closed {})
        {
            return Err(StepPublicationError::NotDurable);
        }
        self.0.append(EvalJournalEvent::StepClosed {
            closure: closure.clone(),
        })?;
        self.0.closures.borrow_mut().push(closure);
        Ok(())
    }
}

pub(super) struct OracleLifecycle<'a>(Rc<OriginalOutput<'a>>);

#[async_trait::async_trait(?Send)]
impl crate::runs::trial::OracleProgramPublication for OracleLifecycle<'_> {
    async fn publish_completed(
        &mut self,
        successor: &BenchmarkStepPlan,
        record: &TrialRecord,
        original: &OriginalHarborStep,
        identity: &crate::model::wire::task::runtime::OwnedTaskIdentity,
    ) -> Result<(), StageFailure> {
        let ordinal = original.ordinal();
        #[cfg(test)]
        eprintln!("Oracle predecessor {ordinal}: begin original session publication");
        let result = (|| {
            if self
                .0
                .bindings
                .get(ordinal)
                .is_none_or(|binding| !original.is_bound_to(binding))
                || self.0.plan.steps().get(ordinal + 1) != Some(successor)
                || self.0.closures.borrow().get(ordinal).is_none()
            {
                return Err(StepPublicationError::NotDurable);
            }
            self.0.session(ordinal, record, &identity.generation)
        })();
        #[cfg(test)]
        eprintln!("Oracle predecessor {ordinal}: session publication result {result:?}");
        result.map_err(|_| StageFailure {
            stage: TrialStage::Freeze,
            reason: "original Oracle predecessor publication failed".into(),
            admission: None,
        })
    }

    async fn agent_closed(
        &mut self,
        step: &BenchmarkStepPlan,
        closed: crate::runs::trial::ClosedAgentForFreshVerify<'_>,
    ) -> Result<(), crate::runs::trial::FreshVerifyPublicationError> {
        let ordinal = self.0.bindings.len() - 1;
        if self.0.plan.steps().get(ordinal) != Some(step) {
            return Err(crate::runs::trial::FreshVerifyPublicationError);
        }
        self.0
            .session(ordinal, closed.record(), &closed.identity().generation)
            .map_err(|_| crate::runs::trial::FreshVerifyPublicationError)
    }
}

#[cfg(test)]
mod tests;

fn write_original_json(
    directory: &File,
    name: &str,
    value: &impl Serialize,
) -> anyhow::Result<(File, String)> {
    let mut writer = std::io::BufWriter::new(create_new_file_at(directory, name)?);
    serde_json::to_writer_pretty(&mut writer, value)?;
    writer.flush()?;
    let original = writer.into_inner().map_err(|error| {
        anyhow::anyhow!(
            "original Oracle JSON flush failed: {}",
            error.error().kind()
        )
    })?;
    original.sync_all()?;
    directory.sync_all()?;
    let reader = open_regular_file_at(directory, name)?;
    ensure_same_file(&original, &reader)?;
    let sha256 = stream_file(&reader, reader.metadata()?.len(), None)?;
    let named = open_regular_file_at(directory, name)?;
    ensure_same_file(&reader, &named)?;
    Ok((reader, sha256))
}
