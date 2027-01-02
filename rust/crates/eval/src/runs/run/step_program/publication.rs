// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native held output publication and observations of the original journal ACKs.

use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;

use aiperf_core::clock::cancellation::RunCancellation;
use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};

use crate::execution::task::harbor::BoundHarborTask;
use crate::model::wire::artifact_capture::ArtifactCaptureSeal;
use crate::model::wire::execution_error::EvalExecutionError;
use crate::model::wire::fresh_replay::StepInputSeal;
use crate::model::wire::journal::EvalJournalEvent;
use crate::model::wire::step::identity::{
    StepClosureRecord, StepClosureSink, StepKey, StepPublicationError, StepSealRecord,
};
use crate::model::wire::step::result::ProgramStepWitness;
use crate::model::wire::task::runtime::TrialExecutionContext;
use crate::model::wire::trial::clock::TrialClock;
use crate::model::wire::trial::identity::RunRelativePath;
use crate::model::wire::trial::identity::TrialKey;
use crate::model::wire::trial::record::StageFailure;
use crate::model::wire::trial::record::VerifyRecord;
use crate::model::wire::trial::stage::TrialStage;
use crate::model::wire::verifier::RewardDocument;
use crate::runs::journal::EvalJournal;
use crate::runs::trial::{
    HarborArtifactLayout, StepArtifactFreeze, StepVerificationPublisher, TrialRecord, TrialServices,
};
use aiperf_workloads::agent::api::cancel::CancelLatch;

pub(super) struct Directory {
    pub(super) path: PathBuf,
    #[cfg(unix)]
    pub(super) custody: std::fs::File,
}

impl Directory {
    pub(super) fn trial(
        owner: &crate::runs::run_plan::ownership::DirectRunOwner,
        key: &TrialKey,
    ) -> Result<Self> {
        Ok(Self {
            path: owner.root_label().join(key.directory().as_str()),
            #[cfg(unix)]
            custody: owner.open_trial_directory(key)?,
        })
    }

    pub(super) fn child(&self, name: &str) -> Result<Rc<Self>> {
        let path = self.path.join(name);
        #[cfg(unix)]
        let custody =
            aiperf_core::fsio::artifact_file::create_private_directory_at(&self.custody, name)?;
        #[cfg(not(unix))]
        {
            if !crate::model::wire::task::identity::is_safe_task_name(name) {
                bail!("output directory name is not one safe component");
            }
            std::fs::create_dir(&path)?;
        }
        Ok(Rc::new(Self {
            path,
            #[cfg(unix)]
            custody,
        }))
    }

    pub(super) fn clone_custody(&self) -> Result<std::fs::File> {
        #[cfg(unix)]
        {
            Ok(self.custody.try_clone()?)
        }
        #[cfg(not(unix))]
        {
            bail!("original descriptor-relative step custody is unavailable on this host")
        }
    }

    pub(super) fn write(&self, name: &str, bytes: &[u8]) -> Result<()> {
        #[cfg(unix)]
        {
            aiperf_core::fsio::artifact_file::write_create_new_at(&self.custody, name, bytes)?;
            self.custody.sync_all()?;
        }
        #[cfg(not(unix))]
        aiperf_core::fsio::artifact_file::write_create_new(&self.path.join(name), bytes)?;
        Ok(())
    }

    pub(super) fn capture(&self, record: &TrialRecord) -> Result<ArtifactCaptureSeal> {
        #[cfg(unix)]
        {
            Ok(crate::runs::trial::persist_raw_artifacts_at(
                &self.custody,
                &record.artifacts,
            )?)
        }
        #[cfg(not(unix))]
        {
            Ok(crate::runs::trial::persist_raw_artifacts(
                &self.path,
                &record.artifacts,
            )?)
        }
    }

    pub(super) fn report(
        &self,
        bytes: &[u8],
    ) -> Result<aiperf_core::model::agent::trajectory::BlobRef> {
        #[cfg(unix)]
        {
            Ok(
                aiperf_engine::kernel::agent::trajectory::seal_single_blob_store_at(
                    &self.custody,
                    bytes,
                )?,
            )
        }
        #[cfg(not(unix))]
        {
            Ok(
                aiperf_engine::kernel::agent::trajectory::seal_single_blob_store(
                    &self.path, bytes,
                )?,
            )
        }
    }
}

#[derive(Clone)]
pub(super) struct StepDirectories {
    pub(super) evidence: Rc<Directory>,
    pub(super) session: Rc<Directory>,
}

pub(super) struct ProgramFiles {
    pub(super) root: Rc<Directory>,
    key: TrialKey,
    plan_digest: String,
    names: Vec<String>,
    steps: RefCell<Option<Rc<Directory>>>,
    directories: RefCell<Vec<StepDirectories>>,
    pub(super) seals: RefCell<Vec<ArtifactCaptureSeal>>,
}

impl ProgramFiles {
    pub(super) fn new(
        root: Directory,
        key: TrialKey,
        plan_digest: String,
        names: Vec<String>,
    ) -> Self {
        Self {
            root: Rc::new(root),
            key,
            plan_digest,
            names,
            steps: RefCell::new(None),
            directories: RefCell::new(Vec::new()),
            seals: RefCell::new(Vec::new()),
        }
    }

    pub(super) fn prepare_step(&self, ordinal: usize) -> Result<StepDirectories> {
        if let Some(directories) = self.directories.borrow().get(ordinal) {
            return Ok(directories.clone());
        }
        if ordinal != self.directories.borrow().len() {
            bail!("step output creation is not in original ordinal order");
        }
        let name = self
            .names
            .get(ordinal)
            .context("original step output binding is unavailable")?;
        let steps = {
            let mut original = self.steps.borrow_mut();
            match original.as_ref() {
                Some(steps) => steps.clone(),
                None => {
                    let steps = self.root.child("steps")?;
                    *original = Some(steps.clone());
                    steps
                }
            }
        };
        let evidence = steps.child(name)?;
        let session = if ordinal + 1 == self.names.len() {
            self.root.clone()
        } else {
            evidence.clone()
        };
        let directories = StepDirectories { evidence, session };
        self.directories.borrow_mut().push(directories.clone());
        Ok(directories)
    }

    fn check(&self, step: &StepKey) -> Result<(), StepPublicationError> {
        if step.attempt != self.key
            || step.plan_digest != self.plan_digest
            || step.ordinal as usize >= self.names.len()
        {
            return Err(StepPublicationError::NotDurable);
        }
        Ok(())
    }

    pub(super) fn seal(&self, ordinal: usize) -> Option<ArtifactCaptureSeal> {
        self.seals.borrow().get(ordinal).cloned()
    }
}

pub(super) struct PublishedStep {
    pub(super) witness: ProgramStepWitness,
    pub(super) record: TrialRecord,
    pub(super) reward: Option<RewardDocument>,
}

#[derive(Default)]
pub(super) struct ProgramObservations {
    pub(super) published: Vec<PublishedStep>,
    pub(super) closed: Vec<StepClosureRecord>,
}

impl ProgramObservations {
    pub(super) fn require_closed(
        &self,
        ordinal: usize,
        verification: &VerifyRecord,
    ) -> Result<(), StageFailure> {
        let matches = self
            .closed
            .get(ordinal)
            .zip(self.published.get(ordinal))
            .is_some_and(|(closed, published)| {
                closed.step == published.witness.step
                    && closed.record == published.witness.record
                    && &published.record.verification == verification
            });
        if !matches {
            return Err(StageFailure {
                stage: TrialStage::Verify,
                reason: "original predecessor publication has no matching durable closure ACK"
                    .into(),
                admission: None,
            });
        }
        Ok(())
    }

    pub(super) fn constituents(
        &self,
    ) -> Result<(Vec<ProgramStepWitness>, Vec<Option<RewardDocument>>)> {
        let mut witnesses = Vec::new();
        let mut rewards = Vec::new();
        for (ordinal, closure) in self.closed.iter().enumerate() {
            let published = self
                .published
                .get(ordinal)
                .context("original closed witness is unavailable")?;
            if closure.step.ordinal as usize != ordinal
                || closure.step != published.witness.step
                || closure.record != published.witness.record
                || closure.reward
                    != published
                        .reward
                        .as_ref()
                        .and_then(|reward| reward.metrics.get("reward").copied())
            {
                bail!("original closure differs from its published witness");
            }
            witnesses.push(published.witness.clone());
            rewards.push(published.reward.clone());
        }
        Ok((witnesses, rewards))
    }
}

pub(super) struct NativeFreeze<'a> {
    pub(super) cancellation: &'a RunCancellation,
    // The canonical publisher is unix-only; on other hosts the freeze refuses a
    // Fresh record instead of publishing, so these two go unread.
    #[cfg_attr(not(unix), allow(dead_code))]
    pub(super) services: &'a TrialServices<'a>,
    #[cfg_attr(not(unix), allow(dead_code))]
    pub(super) shutdown: &'a CancelLatch,
    pub(super) files: &'a ProgramFiles,
    pub(super) bindings: &'a [BoundHarborTask],
    pub(super) execution: &'a TrialExecutionContext,
}

#[async_trait::async_trait(?Send)]
impl StepArtifactFreeze for NativeFreeze<'_> {
    async fn freeze_step_artifacts(
        &mut self,
        step: &StepKey,
        record: &TrialRecord,
    ) -> Result<StepInputSeal, EvalExecutionError> {
        let result: Result<StepInputSeal> = async {
            if self.cancellation.is_cancelled() {
                bail!("original program interrupted before step artifact publication");
            }
            self.files.check(step)?;
            let ordinal = step.ordinal as usize;
            let directories = self.files.prepare_step(ordinal)?;
            // The canonical publisher owns the combined step-input seal: the
            // declared artifacts plus the original window patch and, for a
            // qualified Fresh step, the authenticated replay descriptor and
            // snapshot. It writes under this step's held evidence custody —
            // the same custody `NativeStepFactory::step_custody` hands to
            // verification — through the worker's supervised I/O. A bare
            // artifact seal would break the driver's authority/record/seal
            // agreement and settle a Fresh step unverified.
            #[cfg(unix)]
            let seal = crate::runs::trial::fresh_replay::persist_step_inputs_at(
                self.services,
                Some(self.shutdown),
                &directories.evidence.custody,
                step,
                record,
            )
            .await
            .map_err(|error| anyhow::anyhow!("persisting original step inputs: {error}"))?;
            // Hosts without descriptor custody cannot publish replay inputs.
            // A record carrying them is refused rather than sealed artifact-only;
            // a Fresh-authority record without replay evidence is already an
            // invalid state the driver's agreement check fails closed on.
            #[cfg(not(unix))]
            let seal = {
                if record.fresh_replay.is_some() {
                    bail!("qualified Fresh publication requires original directory custody");
                }
                StepInputSeal {
                    artifacts: directories.evidence.capture(record)?,
                    fresh_replay: None,
                }
            };
            write_agent_stage(
                &directories.evidence,
                self.execution,
                &self.bindings[ordinal],
                record,
                &seal.artifacts,
            )?;
            if !Rc::ptr_eq(&directories.session, &directories.evidence) {
                let root_seal = directories.session.capture(record)?;
                if root_seal != seal.artifacts {
                    bail!("original final capture copies differ");
                }
                write_agent_stage(
                    &directories.session,
                    self.execution,
                    &self.bindings[ordinal],
                    record,
                    &seal.artifacts,
                )?;
            }
            let mut seals = self.files.seals.borrow_mut();
            if seals.len() != ordinal {
                bail!("original step freeze is not a dense prefix");
            }
            seals.push(seal.artifacts.clone());
            Ok(seal)
        }
        .await;
        result.map_err(|error| EvalExecutionError::ArtifactCollection(error.to_string()))
    }
}

pub(super) struct NativePublisher<'a> {
    pub(super) cancellation: &'a RunCancellation,
    pub(super) files: &'a ProgramFiles,
    pub(super) observations: &'a RefCell<ProgramObservations>,
    pub(super) bindings: &'a [BoundHarborTask],
    pub(super) config: &'a crate::capture::run_config::EvalRunConfig,
    pub(super) plans: &'a [crate::runs::trial::TrialPlan],
    pub(super) clock: &'a TrialClock,
}

#[async_trait::async_trait(?Send)]
impl StepVerificationPublisher for NativePublisher<'_> {
    async fn publish_witness(
        &mut self,
        step: &StepKey,
        record: &TrialRecord,
    ) -> Result<RunRelativePath, StepPublicationError> {
        let result = (|| -> Result<RunRelativePath> {
            if self.cancellation.is_cancelled() {
                bail!("original program interrupted before witness publication");
            }
            self.files.check(step)?;
            let ordinal = step.ordinal as usize;
            if self.observations.borrow().published.len() != ordinal {
                bail!("original witness publication is not a dense prefix");
            }
            let name =
                crate::model::wire::verification_pass::generation_directory_name(step.ordinal);
            let verify = self.files.root.child(&name)?;
            write_artifacts(
                &verify,
                record,
                HarborArtifactLayout::VerificationGeneration,
            )?;
            let report = match record.verification {
                VerifyRecord::Verified { .. }
                | VerifyRecord::PatchTooLarge { .. }
                | VerifyRecord::PatchApplyFailed {} => {
                    Some(verify.report(&serde_json::to_vec(&record.verification)?)?)
                }
                _ => None,
            };
            #[cfg(unix)]
            let witness = crate::runs::trial::step_witness::write_at(
                &verify.custody,
                step,
                step.ordinal,
                record,
                report,
                None,
            )?;
            #[cfg(not(unix))]
            let witness = crate::runs::trial::step_witness::write(
                &verify.path,
                step,
                step.ordinal,
                record,
                report,
                None,
            )?;
            let reward = match &record.verification {
                VerifyRecord::Verified { metrics, .. } => {
                    Some(RewardDocument::new(metrics.clone())?)
                }
                _ => None,
            };
            let directories = self.files.prepare_step(ordinal)?;
            let mut fields = crate::runs::trial::harbor_trial_fields(
                self.config
                    .sandbox
                    .as_ref()
                    .context("original native sandbox is unavailable")?,
                self.plans[ordinal].networks,
                record,
                0,
            )?;
            let artifacts =
                write_artifacts(&directories.evidence, record, HarborArtifactLayout::Trial)?;
            if !artifacts.is_empty() {
                fields.insert("artifacts".into(), serde_json::Value::Array(artifacts));
            }
            if let Some(seal) = self.files.seal(ordinal) {
                fields.insert("artifact_capture".into(), serde_json::to_value(seal)?);
            }
            #[cfg(unix)]
            crate::runs::run_plan::write_trial_json_at(
                &directories.evidence.custody,
                &self.bindings[ordinal].manifest.name,
                record.agent.as_ref(),
                self.clock,
                fields,
            )?;
            #[cfg(not(unix))]
            crate::runs::run_plan::write_trial_json(
                &directories.evidence.path,
                &self.bindings[ordinal].manifest.name,
                record.agent.as_ref(),
                self.clock,
                fields,
            )?;
            let reference = witness.record.clone();
            self.observations
                .borrow_mut()
                .published
                .push(PublishedStep {
                    witness,
                    record: record.clone(),
                    reward,
                });
            Ok(reference)
        })();
        result.map_err(|_| StepPublicationError::NotDurable)
    }
}

pub(super) struct NativeJournal<'a> {
    pub(super) cancellation: &'a RunCancellation,
    pub(super) journal: EvalJournal,
    pub(super) files: &'a ProgramFiles,
    pub(super) observations: &'a RefCell<ProgramObservations>,
}

#[async_trait::async_trait(?Send)]
impl StepClosureSink for NativeJournal<'_> {
    async fn publish_seal(&mut self, seal: StepSealRecord) -> Result<(), StepPublicationError> {
        if self.cancellation.is_cancelled()
            || self.files.seal(seal.step.ordinal as usize).as_ref() != Some(&seal.input_seal)
        {
            return Err(StepPublicationError::NotDurable);
        }
        self.files.check(&seal.step)?;
        self.journal
            .append(EvalJournalEvent::StepSealed { seal })
            .map_err(|_| StepPublicationError::NotDurable)?;
        Ok(())
    }

    async fn publish_closure(
        &mut self,
        closure: StepClosureRecord,
    ) -> Result<(), StepPublicationError> {
        if self.cancellation.is_cancelled() {
            return Err(StepPublicationError::NotDurable);
        }
        self.files.check(&closure.step)?;
        {
            let observations = self.observations.borrow();
            let ordinal = observations.closed.len();
            let published = observations
                .published
                .get(ordinal)
                .ok_or(StepPublicationError::NotDurable)?;
            if closure.step.ordinal as usize != ordinal
                || closure.step != published.witness.step
                || closure.record != published.witness.record
                || closure.reward
                    != published
                        .reward
                        .as_ref()
                        .and_then(|reward| reward.metrics.get("reward").copied())
            {
                return Err(StepPublicationError::NotDurable);
            }
        }
        self.journal
            .append(EvalJournalEvent::StepClosed {
                closure: closure.clone(),
            })
            .map_err(|_| StepPublicationError::NotDurable)?;
        self.observations.borrow_mut().closed.push(closure);
        Ok(())
    }
}

fn write_artifacts(
    directory: &Directory,
    record: &TrialRecord,
    layout: HarborArtifactLayout,
) -> Result<Vec<serde_json::Value>> {
    #[cfg(unix)]
    {
        crate::runs::trial::write_harbor_trial_artifacts_at(
            &directory.custody,
            &directory.path,
            record,
            layout,
        )
    }
    #[cfg(not(unix))]
    {
        crate::runs::trial::write_harbor_trial_artifacts(&directory.path, record, layout)
    }
}

pub(super) fn write_agent_stage(
    directory: &Directory,
    execution: &TrialExecutionContext,
    task: &BoundHarborTask,
    record: &TrialRecord,
    seal: &ArtifactCaptureSeal,
) -> Result<()> {
    let original = crate::model::wire::agent_stage::AgentStageRecord::new(
        execution.clone(),
        crate::model::wire::agent_stage::AgentStageTask {
            name: task.manifest.name.clone(),
            ordinal: task.manifest.ordinal,
            source_digest: task.manifest.source_digest.as_str().to_owned(),
            normalized_package_digest: task.manifest.normalized_package_digest.as_str().to_owned(),
            harbor_sha256: task.manifest.harbor_sha256.clone(),
            lock_sha256: task.manifest.lock_sha256.clone(),
            selection_sha256: task.manifest.selection_sha256.clone(),
        },
        record.image_id.clone(),
        record.selected_verifier_image_id.clone(),
        seal.clone(),
    );
    directory.write("agent-stage.json", &serde_json::to_vec_pretty(&original)?)
}

pub(super) fn payload_digest(payload: &[u8]) -> String {
    format!("{:x}", Sha256::digest(payload))
}
