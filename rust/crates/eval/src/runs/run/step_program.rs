// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The native authored program on the original shared trial lifecycle.
//! Prepared bindings, held publication and journal ACKs retain their own owners;
//! a descriptive step directory never grants continuation or grading authority.

mod factory;
mod publication;

#[cfg(test)]
mod tests;

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use crate::capture::run_config::EvalRunConfig;
use crate::execution::task::harbor::BoundHarborTask;
use crate::model::report::classification::TrialClassification;
use crate::model::wire::artifact_capture::ArtifactCaptureSeal;
use crate::model::wire::journal::{EvalJournalEvent, JOURNAL_SCHEMA};
use crate::model::wire::plan::BenchmarkExecutionPlan;
use crate::model::wire::step::result::{ProgramAggregate, ProgramAggregateReference};
use crate::model::wire::task::runtime::TrialExecutionContext;
use crate::model::wire::trial::clock::TrialClock;
use crate::model::wire::trial::identity::RepetitionKey;
use crate::model::wire::trial::identity::TrialKey;
use crate::model::wire::trial::record::StageFailure;
use crate::model::wire::trial::record::VerifyRecord;
use crate::model::wire::trial::record::classification::classify_program_execution;
use crate::model::wire::trial::stage::TrialStage;
use crate::runs::journal::EvalJournal;
use crate::runs::run_plan::ownership::DirectRunOwner;
use crate::runs::trial::{
    LifecycleStepDriver, StepProgramError, TrialPlan, TrialRecord, TrialServices,
    execute_step_program,
};
use aiperf_core::clock::cancellation::RunCancellation;
use aiperf_core::model::agent::cancel::CancelSource;
use aiperf_core::model::agent::trajectory::AgentOutcome;
use aiperf_core::model::exchange::redact::PersistenceSecrets;
use aiperf_workloads::agent::api::cancel::CancelLatch;
use aiperf_workloads::agent::cancel::SessionCancel;
use anyhow::{Context, Result, bail};
use {
    aiperf_engine::phase::agent::plane::TrialRequestPlane,
    aiperf_engine::phase::agent::session_runner::AgentSessionRunner,
};

use factory::NativeFactory;
use publication::{
    Directory, NativeFreeze, NativeJournal, NativePublisher, ProgramFiles, ProgramObservations,
};

pub(super) struct PreparedProgram<'a> {
    bindings: &'a [BoundHarborTask],
    plan: BenchmarkExecutionPlan,
    plans: Vec<TrialPlan>,
}

/// Consume the original preparation carrier without materialization, private
/// input lookup, image selection or a first-step-to-successor binding adapter.
pub(super) fn prepare<'a>(
    config: &EvalRunConfig,
    task: &'a BoundHarborTask,
) -> Result<PreparedProgram<'a>> {
    let imported = task
        .imported()
        .context("an authored program needs its original source")?;
    let plan = imported.package.live_execution_plan()?;
    let bindings = match task.prepared_program() {
        Some(program) => program.bindings(),
        // Ingress deliberately keeps an explicit one-step program as its
        // original prepared singleton, without a redundant dense carrier.
        None if plan.steps().len() == 1 => std::slice::from_ref(task),
        None => bail!("the authored program needs its original dense preparation carrier"),
    };
    if bindings.len() != plan.steps().len()
        || bindings
            .first()
            .is_none_or(|first| !task.original_step().is_bound_to(first))
    {
        bail!("original prepared bindings do not cover the admitted program");
    }
    let sandbox = config
        .sandbox
        .as_ref()
        .context("the original task sandbox is unavailable")?;
    let plans = bindings
        .iter()
        .map(|binding| {
            Ok(TrialPlan {
                verify: sandbox.verify,
                agent_budget: crate::execution::task::timing::agent_allowance(
                    config,
                    binding.manifest.agent_timeout,
                )?,
                networks: crate::execution::task::policy::attempt_networks(binding, sandbox)
                    .map_err(anyhow::Error::msg)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(PreparedProgram {
        bindings,
        plan,
        plans,
    })
}

pub(super) struct Request<'a> {
    pub(super) config: &'a EvalRunConfig,
    pub(super) prepared: &'a PreparedProgram<'a>,
    pub(super) owner: &'a DirectRunOwner,
    pub(super) services: &'a TrialServices<'a>,
    pub(super) execution: &'a TrialExecutionContext,
    pub(super) clock: &'a TrialClock,
    pub(super) plane: &'a TrialRequestPlane,
    pub(super) runner: AgentSessionRunner,
    pub(super) cancel: SessionCancel,
    pub(super) shutdown: &'a CancelLatch,
    pub(super) cancellation: &'a RunCancellation,
    pub(super) has_callback_begun: &'a Cell<bool>,
    pub(super) settled_agent: &'a RefCell<Option<AgentOutcome>>,
    pub(super) scope_registry: &'a std::sync::Mutex<Vec<PersistenceSecrets>>,
    pub(super) initial_scope: &'a PersistenceSecrets,
}

pub(super) struct Outcome {
    pub(super) record: Option<TrialRecord>,
    pub(super) capture: Option<ArtifactCaptureSeal>,
    pub(super) steps: Vec<serde_json::Value>,
    pub(super) scopes: Vec<PersistenceSecrets>,
    pub(super) completion: Option<Completion>,
    pub(super) diagnostic: Option<ProgramFailureDiagnostic>,
}

/// Application-owned failure observations; never a replacement VerifyRecord.
pub(super) enum ProgramFailureDiagnostic {
    Stage {
        step: crate::model::wire::step::identity::StepKey,
        stage: TrialStage,
        reason: String,
    },
    Publication {
        step: crate::model::wire::step::identity::StepKey,
        reason: String,
    },
}

impl ProgramFailureDiagnostic {
    pub(super) fn as_value(&self) -> serde_json::Value {
        match self {
            Self::Stage {
                step,
                stage,
                reason,
            } => serde_json::json!({ "kind":"stage", "step":step, "stage":stage, "reason":reason }),
            Self::Publication { step, reason } => {
                serde_json::json!({ "kind":"publication", "step":step, "reason":reason })
            }
        }
    }
}

fn redact_reason(
    initial: &PersistenceSecrets,
    registry: &std::sync::Mutex<Vec<PersistenceSecrets>>,
    reason: &str,
) -> String {
    let safe = (|| -> std::io::Result<String> {
        let scopes = registry
            .lock()
            .map_err(|_| std::io::Error::other("persistence registry unavailable"))?
            .clone();
        let mut values = initial.snapshot()?;
        for scope in scopes {
            values = values.union(&scope.snapshot()?);
        }
        Ok(values.redact_text(reason))
    })();
    safe.unwrap_or_else(|_| "[diagnostic withheld: persistence provenance unavailable]".into())
}

pub(super) struct Completion {
    pub(super) reference: ProgramAggregateReference,
    pub(super) reward: Option<f64>,
    journal: EvalJournal,
    key: TrialKey,
    classification: TrialClassification,
    trajectory_sha256: Option<String>,
    stop: Option<aiperf_core::model::agent::stop::AgentStopReason>,
    frozen_patch: bool,
    is_reward_ready: bool,
}

impl Completion {
    /// Publish the actual request-plane retirement observation only after the
    /// root trial and model records have become durable.
    pub(super) fn finish(
        mut self,
        retire_errors: u64,
        is_complete: bool,
        cancellation: &RunCancellation,
    ) -> Result<()> {
        if cancellation.is_cancelled() {
            return Ok(());
        }
        self.journal.append(EvalJournalEvent::TrialFinished {
            key: self.key,
            classification: self.classification,
            reward: self.reward,
            record: self.reference.record,
            trajectory_sha256: self.trajectory_sha256,
            stop: self.stop,
            frozen_patch: self.frozen_patch,
            // No direct program recovery/eligibility evidence is fabricated.
            session_retire_errors: retire_errors,
        })?;
        self.journal.append(EvalJournalEvent::Closed {
            complete: self.is_reward_ready && is_complete && retire_errors == 0,
        })?;
        Ok(())
    }
}

pub(super) fn agent_failure(error: impl std::fmt::Display) -> StageFailure {
    StageFailure {
        stage: TrialStage::Agent,
        reason: error.to_string(),
        admission: None,
    }
}

pub(super) async fn run(request: Request<'_>) -> Result<Outcome> {
    let prepared = request.prepared;
    let generation = u32::try_from(prepared.plan.steps().len())
        .context("program verification generation overflow")?;
    let key = TrialKey {
        repetition: RepetitionKey {
            endpoint_profile_id: request.execution.profile.clone(),
            task_id: request.execution.task.clone(),
            repetition_index: request.execution.repetition_index,
        },
        trial_index: request.execution.trial,
    };
    let original_plan = request.owner.plan_bytes()?;
    let plan_digest = publication::payload_digest(&original_plan);
    let files = ProgramFiles::new(
        Directory::trial(request.owner, &key)?,
        key.clone(),
        plan_digest.clone(),
        prepared
            .plan
            .steps()
            .iter()
            .map(|step| step.name().to_owned())
            .collect(),
    );
    let observations = RefCell::new(ProgramObservations::default());
    let scopes = RefCell::new(Vec::new());
    let opened = EvalJournalEvent::Opened {
        schema: JOURNAL_SCHEMA.into(),
        generation: 0,
        plan_digest: plan_digest.clone(),
        // A direct plan records no suite comparison key. Empty is explicitly
        // unrecorded, not a claim that separately produced runs are comparable.
        comparability_key: String::new(),
        aiperf: env!("CARGO_PKG_VERSION").into(),
    };
    #[cfg(unix)]
    let mut journal = EvalJournal::create_at(
        request.owner.directory()?,
        "journal.jsonl",
        request.services.clock.clone(),
        opened,
    )?;
    #[cfg(not(unix))]
    let mut journal = EvalJournal::create(
        &request.owner.root_label().join("journal.jsonl"),
        request.services.clock.clone(),
        opened,
    )?;
    journal.append(EvalJournalEvent::TrialStarted {
        key: key.clone(),
        verify_only: false,
    })?;
    let factory = NativeFactory {
        config: request.config,
        cancellation: request.cancellation,
        plane: request.plane,
        bindings: prepared.bindings,
        step_ordinals: prepared
            .plan
            .steps()
            .iter()
            .enumerate()
            .map(|(ordinal, step)| (std::ptr::from_ref(step), ordinal))
            .collect(),
        plans: &prepared.plans,
        files: &files,
        observations: &observations,
        clock: request.services.allowance_clock.clone(),
        cancel: request.cancel.clone(),
        has_callback_begun: request.has_callback_begun,
        settled_agent: request.settled_agent,
        scopes: &scopes,
        scope_registry: request.scope_registry,
        initial_runner: Some(request.runner),
    };
    let mut driver = LifecycleStepDriver::new(
        request.services,
        Some(request.shutdown),
        None,
        prepared.bindings.iter().cloned().collect(),
        factory,
    );
    let mut freeze = NativeFreeze {
        cancellation: request.cancellation,
        services: request.services,
        shutdown: request.shutdown,
        files: &files,
        bindings: prepared.bindings,
        execution: request.execution,
    };
    let mut publisher = NativePublisher {
        cancellation: request.cancellation,
        files: &files,
        observations: &observations,
        bindings: prepared.bindings,
        config: request.config,
        plans: &prepared.plans,
        clock: request.clock,
    };
    let mut sink = NativeJournal {
        cancellation: request.cancellation,
        journal,
        files: &files,
        observations: &observations,
    };
    let execution = Box::pin(execute_step_program(
        &prepared.plan,
        &key,
        &plan_digest,
        prepared.bindings[0].manifest.source_digest.clone(),
        &mut driver,
        &mut freeze,
        &mut publisher,
        &mut sink,
    ));
    let mut execution = execution;
    let result = tokio::select! {
        biased;
        _ = request.cancellation.cancelled() => {
            request.shutdown.fire(CancelSource::Operator);
            request.cancel.abort.fire(CancelSource::Operator);
            if request.has_callback_begun.get() { Some(execution.as_mut().await) } else { None }
        },
        result = &mut execution => Some(result),
    };
    drop(execution);
    drop(driver);
    let Some(result) = result else {
        return Ok(Outcome {
            record: None,
            capture: None,
            steps: Vec::new(),
            scopes: scopes.into_inner(),
            completion: None,
            diagnostic: None,
        });
    };
    let (record, last_ordinal, was_completed, diagnostic) = match result {
        Ok(outcome) => {
            let ordinal = outcome
                .steps
                .len()
                .checked_sub(1)
                .context("the original program returned no step")?;
            let record = outcome
                .steps
                .into_iter()
                .next_back()
                .context("the original closing step is unavailable")?;
            (record, ordinal, true, None)
        }
        Err(StepProgramError::Step {
            record,
            step,
            stage,
            reason,
        }) => {
            let ordinal = step.ordinal as usize;
            let diagnostic = ProgramFailureDiagnostic::Stage {
                step: *step,
                stage,
                reason: redact_reason(request.initial_scope, request.scope_registry, &reason),
            };
            (*record, ordinal, false, Some(diagnostic))
        }
        Err(StepProgramError::Publication {
            record,
            step,
            error,
        }) => {
            let ordinal = step.ordinal as usize;
            let diagnostic = ProgramFailureDiagnostic::Publication {
                step: *step,
                reason: redact_reason(
                    request.initial_scope,
                    request.scope_registry,
                    &error.to_string(),
                ),
            };
            (*record, ordinal, false, Some(diagnostic))
        }
        Err(error) => return Err(anyhow::Error::msg(error.to_string())),
    };
    if request.cancellation.is_cancelled() {
        // The same original execution has settled its pending q/cleanup owner.
        // Interruption grants no new aggregate report seal or journal terminal.
        return Ok(Outcome {
            record: Some(record),
            capture: None,
            steps: Vec::new(),
            scopes: scopes.into_inner(),
            completion: None,
            diagnostic,
        });
    }
    let (witnesses, rewards) = observations.borrow().constituents()?;
    let is_reward_ready = was_completed
        && !request.cancellation.is_cancelled()
        && witnesses.len() == last_ordinal + 1
        && !matches!(
            record.verification,
            VerifyRecord::Failed(_) | VerifyRecord::NoReward { .. }
        );
    let mut program = ProgramAggregate {
        schema: "aiperf.eval.program-aggregate/1".into(),
        trial: key.clone(),
        plan_digest,
        strategy: match prepared
            .plan
            .multi_step_reward_strategy()
            .context("original program reward strategy is unavailable")?
        {
            crate::model::wire::plan::MultiStepRewardStrategy::Final => "final",
            crate::model::wire::plan::MultiStepRewardStrategy::Mean => "mean",
        }
        .into(),
        required_steps: generation,
        settled: is_reward_ready,
        steps: witnesses,
        reward: None,
        diagnostic_reward: None,
    };
    program.reward = program.select(&rewards).map_err(anyhow::Error::msg)?;
    program.diagnostic_reward = program
        .select_diagnostic(&rewards)
        .map_err(anyhow::Error::msg)?;
    program.validate().map_err(anyhow::Error::msg)?;
    let parent_name = crate::model::wire::verification_pass::generation_directory_name(generation);
    let parent = files.root.child(&parent_name)?;
    let report = parent.report(&serde_json::to_vec(&program)?)?;
    let (classification, reward) = classify_program_execution(
        record.agent.as_ref(),
        &record.verification,
        &program,
        Some(report),
    );
    let payload = serde_json::to_vec_pretty(
        &serde_json::json!({ "key": key, "generation": generation, "closing_step_ordinal": last_ordinal, "program_failure": diagnostic.as_ref().map(ProgramFailureDiagnostic::as_value), "program": program, "report": report, "classification": classification }),
    )?;
    parent.write("verification.json", &payload)?;
    let reference = ProgramAggregateReference {
        record: key
            .directory()
            .join(&parent_name)?
            .join("verification.json")?,
        sha256: publication::payload_digest(&payload),
    };
    let mut capture = files.seal(last_ordinal);
    if capture.is_some() && !request.cancellation.is_cancelled() {
        let directories = files.prepare_step(last_ordinal)?;
        if !Rc::ptr_eq(&directories.session, &files.root) {
            let root_seal = files.root.capture(&record)?;
            if Some(&root_seal) != capture.as_ref() {
                bail!("original root capture differs from the closed step");
            }
            publication::write_agent_stage(
                &files.root,
                request.execution,
                &prepared.bindings[last_ordinal],
                &record,
                &root_seal,
            )?;
            if let Some(trajectory) = record
                .agent
                .as_ref()
                .and_then(|agent| agent.trajectory.as_ref())
                .filter(|trajectory| !trajectory.sha256.is_empty())
            {
                #[cfg(unix)]
                aiperf_workloads::agent::blobs::FileBlobResolver::copy_closed_at(
                    &directories.session.custody,
                    &files.root.custody,
                    trajectory,
                )?;
                #[cfg(not(unix))]
                let _ = trajectory;
                #[cfg(not(unix))]
                bail!(
                    "original closed trajectory copying lacks held directory custody on this host"
                );
            }
            capture = Some(root_seal);
        }
    }
    let steps = observations.borrow().closed.iter().map(|closed| {
        let ordinal = closed.step.ordinal as usize;
        let observations = observations.borrow();
        let published = &observations.published[ordinal];
        serde_json::json!({ "name": prepared.plan.steps()[ordinal].name(), "ordinal": ordinal, "reward": published.record.reward(), "verification": published.record.verification })
    }).collect();
    let completion = Completion {
        reference,
        reward,
        journal: sink.journal,
        key,
        classification,
        trajectory_sha256: record
            .agent
            .as_ref()
            .and_then(|agent| agent.trajectory.as_ref())
            .map(|trajectory| trajectory.sha256.clone())
            .filter(|digest| !digest.is_empty()),
        stop: record.agent.as_ref().map(|agent| agent.stop),
        frozen_patch: record.patch.is_some(),
        is_reward_ready,
    };
    Ok(Outcome {
        record: Some(record),
        capture,
        steps,
        scopes: scopes.into_inner(),
        completion: Some(completion),
        diagnostic,
    })
}
