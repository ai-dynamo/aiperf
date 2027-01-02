// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `aiperf eval run` single-worker driver.
//!
//! One task, one endpoint profile, one worker, one trial: the trial runs
//! on its own `ScheduledRuntime` (opened through [`TrialRequestPlane::open`],
//! so eval names no runtime internals), writes its `records.jsonl`
//! (create-new, no-follow, fsync) before the run closes, and the single
//! worker assembles `records/<profile>.jsonl` at close. The run-directory
//! layout and its share-safety classes are a fixed contract.
//!
//! [`run`] drives the environment-free instruction dataset;
//! [`run_task`] drives one bound Harbor lock member through the trial
//! lifecycle ([`crate::runs::trial::`]): provision, the agent session in a sealed
//! Docker environment, freeze, and fresh or in-place verification.

pub mod cleanup;
mod step_program;

use crate::capture::endpoint_profile::prepare_endpoint_profile;
use crate::runs::run_plan::{
    INSTRUCTION_TASK_ID, assemble_profile_records, capture_trial_clock, create_run_directory,
    endpoint_profiles_metadata, resolve_agent_spec, trial_directory, write_task_plan,
    write_trial_json, write_trial_records,
};
use aiperf_core::digest::lower_hex;
use std::path::Path;
use std::rc::Rc;

use anyhow::{Context, Result, anyhow};
use serde_json::Value;
use sha2::Digest as _;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::clock::cancellation::RunCancellation;
use aiperf_core::dispatch::identity::{IdentityScope, absolute_lane};
use aiperf_core::model::agent::cancel::CancelSource;
use aiperf_engine::kernel::agent::trajectory::TrajectoryStore;
use aiperf_workloads::agent::api::cancel::CancelLatch;
use aiperf_workloads::agent::cancel::SessionCancel;
use {
    aiperf_engine::phase::agent::plane::TrialRequestPlane,
    aiperf_engine::phase::agent::session_runner::AgentSessionRequest,
    aiperf_engine::phase::agent::session_runner::AgentTask,
};

use crate::capture::run_config::{DatasetConfig, EvalRunConfig};
use crate::execution::contracts::terminal_result::{
    TerminalCommandDisposition, TerminalCompletionRecord,
};
use crate::execution::task::harbor::BoundHarborTask;
use crate::execution::task::policy::attempt_networks;
use crate::runs::trial::{
    EvalRunSummary, HarborWorker, LocalProvider, TrialPlan, harbor_trial_fields, task_plan_dataset,
    task_runtime_plan, write_harbor_trial_artifacts,
};

/// One direct driver's single trial plane occupies lane zero in its own run.
fn direct_trial_identity_scope(config: &EvalRunConfig) -> IdentityScope {
    IdentityScope {
        seed: config.run_or_default().seed,
        phase: "eval".to_owned(),
        lane: absolute_lane(0, 0),
        mint: Default::default(),
    }
}

#[cfg(any(test, feature = "test-util"))]
std::thread_local! {
    static CANCEL_TRIAL_BEFORE_WORKER_DRAIN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// One-shot cancellation after the trial stage settles and before worker cleanup drains.
#[doc(hidden)]
#[cfg(any(test, feature = "test-util"))]
pub fn cancel_trial_before_worker_drain_once() {
    CANCEL_TRIAL_BEFORE_WORKER_DRAIN.with(|armed| assert!(!armed.replace(true)));
}

/// Hold a spawned CLI at the post-stage boundary until the test releases or cancels it.
#[cfg(any(test, feature = "test-util"))]
async fn hold_before_worker_drain_for_test(
    clock: &Rc<dyn Clock>,
    cancellation: &RunCancellation,
) -> Result<()> {
    let Some(gate) = std::env::var_os("AIPERF_EVAL_TEST_BEFORE_WORKER_DRAIN_GATE") else {
        return Ok(());
    };
    let gate = std::path::PathBuf::from(gate);
    aiperf_core::fsio::artifact_file::write_create_new(&gate.join("ready"), &[])
        .context("publishing the pre-drain test gate")?;
    loop {
        if std::fs::symlink_metadata(gate.join("release")).is_ok() {
            return Ok(());
        }
        tokio::select! {
            _ = cancellation.cancelled() => return Ok(()),
            _ = clock.clone().sleep(10_000_000) => {}
        }
    }
}

/// Run one `aiperf.eval/1` document to completion. The caller drives this on a
/// `tokio::task::LocalSet` (the request plane is worker-local).
pub async fn run(
    config: &EvalRunConfig,
    output_dir: &Path,
    cancellation: &RunCancellation,
) -> Result<EvalRunSummary> {
    config.validate()?;
    let DatasetConfig::Instruction { instruction } = &config.dataset else {
        return Err(anyhow!(
            "dataset.kind: harbor runs through run_task with a bound task"
        ));
    };
    let (profile_id, profile) = config.endpoint_profile();
    let prepared = prepare_endpoint_profile(profile)?;
    let run_dir = create_run_directory(output_dir, profile_id, INSTRUCTION_TASK_ID)?;
    let trial_dir = trial_directory(&run_dir, profile_id, INSTRUCTION_TASK_ID)?;
    #[cfg(unix)]
    let trial_custody = aiperf_core::fsio::artifact_file::open_directory_no_follow(&trial_dir)?;
    // The instruction digest enters the comparability preimage: two
    // echo runs with different instructions are not comparable.
    write_task_plan(
        &run_dir,
        &config.schema,
        endpoint_profiles_metadata(profile_id, profile),
        serde_json::json!({
            "kind": "instruction",
            "instruction_sha256": lower_hex(
                &sha2::Sha256::new_with_prefix(b"aiperf:eval-instruction-v1\0")
                    .chain_update(instruction.as_bytes())
                    .finalize(),
            ),
        }),
        native_agent_plan(config)?,
        config.capture.as_ref(),
        None,
    )?;

    let clock: Rc<dyn Clock> = RealClock::new();
    let trial_clock = capture_trial_clock(&clock);
    let raw_capture = config.capture_raw_enabled();
    let plane = TrialRequestPlane::open(
        &prepared,
        clock.clone(),
        raw_capture,
        None,
        direct_trial_identity_scope(config),
    )
    .context("opening the trial request plane")?;
    let trajectories = Rc::new(TrajectoryStore::new());
    let runner = plane.session_runner(trajectories);
    #[cfg(unix)]
    let runner = runner.with_output_custody(trial_custody.try_clone()?);

    let spec = resolve_agent_spec(config, instruction, None)?;
    let task = AgentTask {
        task_id: INSTRUCTION_TASK_ID.to_owned(),
        instruction: instruction.clone(),
        endpoint: plane.endpoint().clone(),
    };
    // Eval has no transient admission (no stop limits, no issuance gate), so a
    // `NotStarted` is the impossible refusal: a harness fault.
    let cancel = SessionCancel::eval();
    let abort = cancel.abort.clone();
    let session = runner.run(
        AgentSessionRequest {
            trajectory_metadata: None,
            spec,
            task: &task,
            tools: Some(Rc::new(
                aiperf_workloads::agent::presets::EchoToolDispatcher::new(
                    bytes::Bytes::from_static(b"{}"),
                ),
            )),
            cancel,
            allowance: None,
        },
        &trial_dir,
    );
    tokio::pin!(session);
    let outcome = tokio::select! {
        biased;
        _ = cancellation.cancelled() => {
            abort.fire(CancelSource::Operator);
            session.await
        },
        outcome = &mut session => outcome,
    }
    .into_outcome_without_admission();

    let finished = plane
        .finish("eval")
        .await
        .context("finalizing the trial request plane")?;
    write_trial_records(&trial_dir, &finished.records, &finished.metrics_config)?;
    let mut fields = serde_json::Map::new();
    if raw_capture {
        // Publication and reconciliation are off the score path.
        let label = crate::capture::raw_capture::ClientCaptureLabel::from_raw(
            crate::capture::raw_capture::write_trial_raw_records(&trial_dir, &finished.records),
        )
        .reconcile(
            &finished.records,
            Some(&outcome),
            &trial_dir,
            crate::capture::raw_capture::InContainerModelCalls::Impossible,
        );
        fields.insert(
            "client_capture".to_owned(),
            serde_json::to_value(label).context("serializing the client_capture label")?,
        );
    }
    fields.insert(
        "token_source".to_owned(),
        Value::from(TrialRequestPlane::TOKEN_SOURCE),
    );
    // The unscored instruction route never runs a verifier, so it records no
    // verification terminal; the explicit command disposition is its positive
    // completion marker (and the interruption fact when cancelled). The same
    // record rides the run summary, so the stdout document cannot disagree
    // with `trial.json` by sampling the live flag a second time.
    let completion = TerminalCompletionRecord::new(TerminalCommandDisposition::from_original(
        cancellation.is_cancelled(),
        &crate::model::wire::trial::record::VerifyRecord::NotRun {},
    ));
    fields.insert("completion".into(), serde_json::to_value(&completion)?);
    write_trial_json(
        &trial_dir,
        INSTRUCTION_TASK_ID,
        Some(&outcome),
        &trial_clock,
        fields,
    )?;
    assemble_profile_records(
        &run_dir,
        profile_id,
        INSTRUCTION_TASK_ID,
        &finished.records,
        &finished.metrics_config,
    )?;

    Ok(EvalRunSummary {
        run_dir,
        stop: Some(outcome.stop),
        counters: Some(outcome.counters),
        ledger: Some(outcome.ledger),
        external_wall_time_ns: None,
        records_written: finished.records.len(),
        session_retire_errors: finished.report.session_retire_errors,
        reward: None,
        verification: None,
        external: None,
        external_terminal: None,
        external_capture: None,
        completion: Some(completion),
    })
}

/// The direct driver's custody binding decision: only the default Docker
/// composition binds the trial's already-owned root (created by
/// [`trial_directory`]), so each environment open journals its
/// per-(generation, role) resource custody below it — a recreated container's
/// superseded generations are then deleted by ID at close instead of leaking
/// under an unlabelled recreate. The task-ledger provider records custody
/// through its mechanism source; the ephemeral fake provider binds no
/// journal.
fn bind_direct_trial_custody(
    services: &mut crate::runs::trial::TrialServices<'_>,
    provider: &LocalProvider,
    trial_dir: &Path,
) {
    if provider.binds_trial_custody_directory() {
        services.custody_directory = Some(trial_dir.to_path_buf());
    }
}

/// Exercise the original direct-provider custody binding without duplicating its selector.
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub fn bind_direct_trial_custody_for_probe(
    services: &mut crate::runs::trial::TrialServices<'_>,
    provider: &LocalProvider,
    trial_dir: &Path,
) {
    bind_direct_trial_custody(services, provider, trial_dir);
}

/// Settle a direct trial without letting a stage or artifact error bypass the
/// worker's reaper drain and run-label sweep. The original result is propagated
/// only after resource cleanup has finished.
async fn settle_direct_trial<T>(
    worker: &HarborWorker,
    execution: impl std::future::Future<Output = Result<T>>,
) -> Result<T> {
    let result = execution.await;
    worker.close().await;
    result
}

/// Run one bound task through the trial lifecycle. The caller acquired and
/// verified its source and bound the task ([`BoundHarborTask::bind`]); it drives
/// this on a `tokio::task::LocalSet` with the local execution provider.
pub async fn run_task(
    config: &EvalRunConfig,
    task: &BoundHarborTask,
    output_dir: &Path,
    provider: &LocalProvider,
    cancellation: &RunCancellation,
) -> Result<EvalRunSummary> {
    config.validate()?;
    if matches!(config.dataset, DatasetConfig::Instruction { .. }) {
        return Err(anyhow!("the bound-task driver needs a task sandbox"));
    }
    if matches!(config.dataset, DatasetConfig::Openlab { .. }) {
        return Err(anyhow!(
            "dataset.kind: openlab runs through the eval scheduler, not the bound-task driver"
        ));
    }
    let sandbox = config
        .sandbox
        .as_ref()
        .ok_or_else(|| anyhow!("dataset.kind: harbor requires a sandbox section"))?;
    // The native driver: an external agent runs through
    // `crate::runs::external_agent::run::run_external_task` and never reaches the
    // endpoint profile's credential read below.
    config.agent.native()?;
    // Program admission precedes every side effect (run directory, plan
    // publication, cleanup binding, provider and listener provisioning).
    let program_step_count = task
        .imported()
        .filter(|imported| imported.package.execution_plan().is_multi_step())
        .map(|imported| imported.package.execution_plan().steps().len());

    let prepared_program = program_step_count
        .map(|_| step_program::prepare(config, task))
        .transpose()?;

    let task_id = task.manifest.name.as_str();
    // Bind prepared image identity before anything is written or provisioned.
    let image_ledger_sha256 = crate::runs::trial::images::attached_ledger_digest(&[task])?;
    let budgets = config.resolve_budgets(
        task.advisory_environment
            .startup_timeout
            .map(|time| time.as_secs_f64()),
    )?;
    let agent_budget =
        crate::execution::task::timing::agent_allowance(config, task.manifest.agent_timeout)?;
    let networks = attempt_networks(task, sandbox).map_err(|error| anyhow!(error))?;
    let (profile_id, profile) = config.endpoint_profile();
    let prepared = prepare_endpoint_profile(profile)?;
    let spec = resolve_agent_spec(config, &task.inputs.instruction, agent_budget)?;
    let run_dir = create_run_directory(output_dir, profile_id, task_id)?;
    write_task_plan(
        &run_dir,
        &config.schema,
        endpoint_profiles_metadata(profile_id, profile),
        task_plan_dataset(
            &config.dataset,
            task,
            sandbox,
            networks,
            spec.definition_digest.as_str(),
            image_ledger_sha256.as_deref(),
        ),
        native_agent_plan(config)?,
        config.capture.as_ref(),
        task_runtime_plan(config, &budgets),
    )?;

    let owner = crate::runs::run_plan::ownership::DirectRunOwner::acquire(&run_dir)?;
    owner.bind_cleanup(config)?;
    let clock: Rc<dyn Clock> = RealClock::new();
    if let Some(source) = provider.task_source() {
        source
            .initialize_run(owner.directory()?, owner.root_label(), &clock)
            .await
            .map_err(|error| anyhow!("task provider run initialization: {error}"))?;
    }
    let persistence_secrets = aiperf_core::model::exchange::redact::PersistenceSecrets::new(
        aiperf_core::model::exchange::redact::SecretValues::new(
            task.output_redactions(false)
                .iter()
                .chain(task.inputs.provider_control_secrets())
                .map(|value| value.exposed().to_owned()),
        ),
    );
    let trial_clock = capture_trial_clock(&clock);
    let step_scope_registry = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let raw_capture = config.capture_raw_enabled();
    let plane = TrialRequestPlane::open(
        &prepared,
        clock.clone(),
        raw_capture,
        None,
        direct_trial_identity_scope(config),
    )
    .context("opening the trial request plane")?;
    let trajectories =
        Rc::new(TrajectoryStore::new().with_persistence_secrets(persistence_secrets.clone()));
    let runner = plane.session_runner(trajectories);
    let agent_task = AgentTask {
        task_id: task_id.to_owned(),
        instruction: task.inputs.instruction.clone(),
        endpoint: plane.endpoint().clone(),
    };
    let trial_dir = trial_directory(&run_dir, profile_id, task_id)?;

    let execution = crate::model::wire::task::runtime::TrialExecutionContext {
        profile: profile_id.to_owned(),
        task: task_id.to_owned(),
        repetition_index: 0,
        trial: 0,
        generation: 0,
    };
    #[cfg(unix)]
    let trial_custody =
        owner.open_trial_directory(&crate::model::wire::trial::identity::TrialKey {
            repetition: crate::model::wire::trial::identity::RepetitionKey {
                endpoint_profile_id: execution.profile.clone(),
                task_id: execution.task.clone(),
                repetition_index: execution.repetition_index,
            },
            trial_index: execution.trial,
        })?;
    #[cfg(unix)]
    let runner = runner.with_output_custody(trial_custody.try_clone()?);
    let worker = HarborWorker::open_on(provider, &clock, Some(cancellation.clone()))?;
    let mut services = worker.services(&clock);
    services.execution = Some(&execution);
    // The default-Docker composition binds the trial root for per-open
    // resource custody; every stage of this run shares this one services
    // value, so each (generation, role) journal leaf is created exactly once
    // (the agent environment is retained across successor steps, intermediate
    // steps grade in place, and only the final step may open one
    // verifier-role environment).
    bind_direct_trial_custody(&mut services, provider, &trial_dir);
    services.native_task_prompt = true;
    services.persistence_secrets = Some(persistence_secrets.clone());
    services.budgets = Some(&budgets);
    let plan = TrialPlan {
        verify: sandbox.verify,
        agent_budget,
        networks,
    };
    let (cancel, shutdown) = task_session_cancellation();
    let abort = cancel.abort.clone();
    let has_agent_callback_begun = std::cell::Cell::new(false);
    let settled_agent = std::cell::RefCell::new(None);
    let settled = settle_direct_trial(&worker, async {
        let (
            record,
            artifact_capture,
            step_documents,
            step_scopes,
            program_completion,
            program_diagnostic,
        ) = if let Some(program) = prepared_program.as_ref() {
        let outcome = Box::pin(step_program::run(step_program::Request {
            config,
            prepared: program,
            owner: &owner,
            services: &services,
            execution: &execution,
            clock: &trial_clock,
            plane: &plane,
            runner,
            cancel,
            shutdown: &shutdown,
            cancellation,
            has_callback_begun: &has_agent_callback_begun,
            settled_agent: &settled_agent,
            scope_registry: step_scope_registry.as_ref(),
            initial_scope: &persistence_secrets,
        }))
        .await?;
        (
            outcome.record,
            outcome.capture,
            outcome.steps,
            outcome.scopes,
            outcome.completion,
            outcome.diagnostic,
        )
    } else {
        #[cfg(unix)]
        let agent_custody = Some(&trial_custody);
        #[cfg(not(unix))]
        let agent_custody = None;
        let stage = {
            let mut session_state = ();
            let execution = crate::runs::trial::run_agent_stage(
                task,
                plan,
                &services,
                agent_custody,
                Some(&shutdown),
                None,
                &mut session_state,
                async |dispatcher,
                       _wall_ns,
                       native_deadline,
                       prepared_instruction,
                       _terminal,
                       _runtime,
                       _state| {
                    // Callback entry transfers custody through post-Agent settlement,
                    // including an early prepared-instruction failure.
                    has_agent_callback_begun.set(true);
                    crate::runs::trial::AgentPhaseOutcome::Session(Box::new({
                        let mut spec = spec.clone();
                        let mut agent_task = agent_task;
                        if let Some(instruction) = prepared_instruction {
                            spec = match crate::runs::run_plan::with_prepared_instruction(
                                &spec,
                                Some(&instruction),
                            ) {
                                Ok(spec) => spec,
                                Err(_) => {
                                    return crate::runs::trial::AgentPhaseOutcome::Session(Box::new(aiperf_core::model::agent::trajectory::AgentOutcome {
                                    stop: aiperf_core::model::agent::stop::AgentStopReason::HarnessFault {
                                        code:
                                            aiperf_core::model::agent::stop::HarnessFaultCode::UnexpectedRefusal,
                                    },
                                    counters: Default::default(),
                                    ledger: Default::default(),
                                    trajectory: None,
                                    submit_call: None,
                                    child_fault: None,
                                                                }),);
                                }
                            };
                            agent_task.instruction = instruction;
                        }
                        let outcome = runner
                            .run(
                                AgentSessionRequest {
                                    trajectory_metadata: None,
                                    spec,
                                    task: &agent_task,
                                    tools: Some(dispatcher),
                                    cancel,
                                    allowance: Some(match native_deadline {
                                        Some(deadline) => {
                                            aiperf_workloads::agent::allowance::SessionAllowance::under(
                                                deadline,
                                            )
                                        }
                                        None => aiperf_workloads::agent::allowance::SessionAllowance::start(
                                            services.allowance_clock.clone(),
                                        ),
                                    }),
                                },
                                &trial_dir,
                            )
                            .await
                            .into_outcome_without_admission();
                        *settled_agent.borrow_mut() = Some(outcome.clone());
                        outcome
                    }))
                },
                async |_state, _quiesced| Ok(()),
                crate::runs::trial::StepVerificationSelection::Enabled,
            );
            tokio::pin!(execution);
            tokio::select! {
                biased;
                _ = cancellation.cancelled() => {
                    shutdown.fire(CancelSource::Operator);
                    abort.fire(CancelSource::Operator);
                    if has_agent_callback_begun.get() {
                        // The original execution still owns post-Session settlement.
                        Some(execution.await)
                    } else {
                        // Before callback entry, pending opens and guards remain
                        // under the existing worker reaper.
                        None
                    }
                },
                stage = &mut execution => Some(stage),
            }
        };
        // Seal original capture bytes before Verify can release or replace runtime
        // artifacts. A valid empty captured set still has an expected integrity binding.
        let artifact_capture = stage
            .as_ref()
            .map(|stage| {
                let record = match stage {
                    crate::runs::trial::AgentStage::Terminal(record) => record.as_ref(),
                    crate::runs::trial::AgentStage::Frozen(frozen) => frozen.record(),
                };
                #[cfg(unix)]
                {
                    crate::runs::trial::persist_raw_artifacts_at(&trial_custody, &record.artifacts)
                }
                #[cfg(not(unix))]
                {
                    crate::runs::trial::persist_raw_artifacts(&trial_dir, &record.artifacts)
                }
            })
            .transpose()
            .context("sealing original agent artifact capture")?;
        if let Some(stage) = &stage {
            let record = match stage {
                crate::runs::trial::AgentStage::Terminal(record) => record.as_ref(),
                crate::runs::trial::AgentStage::Frozen(frozen) => frozen.record(),
            };
            let expected = artifact_capture
                .as_ref()
                .ok_or_else(|| anyhow!("the original artifact capture seal is missing"))?;
            // This original private binding is immutable and durable before the
            // grader opens. Final trial metadata only mirrors its expected seal.
            let original = crate::model::wire::agent_stage::AgentStageRecord::new(
                execution.clone(),
                crate::model::wire::agent_stage::AgentStageTask {
                    name: task.manifest.name.clone(),
                    ordinal: task.manifest.ordinal,
                    source_digest: task.manifest.source_digest.as_str().to_owned(),
                    normalized_package_digest: task
                        .manifest
                        .normalized_package_digest
                        .as_str()
                        .to_owned(),
                    harbor_sha256: task.manifest.harbor_sha256.clone(),
                    lock_sha256: task.manifest.lock_sha256.clone(),
                    selection_sha256: task.manifest.selection_sha256.clone(),
                },
                record.image_id.clone(),
                record.selected_verifier_image_id.clone(),
                expected.clone(),
            );
            let bytes = serde_json::to_vec_pretty(&original)?;
            #[cfg(unix)]
            {
                aiperf_core::fsio::artifact_file::write_create_new_at(
                    &trial_custody,
                    "agent-stage.json",
                    &bytes,
                )
                .context("persisting original agent-stage binding")?;
                trial_custody
                    .sync_all()
                    .context("syncing original agent-stage binding directory")?;
            }
            #[cfg(not(unix))]
            {
                aiperf_core::fsio::artifact_file::write_create_new(
                    &trial_dir.join("agent-stage.json"),
                    &bytes,
                )
                .context("persisting original agent-stage binding")?;
                std::fs::File::open(&trial_dir)
                    .and_then(|directory| directory.sync_all())
                    .context("syncing original agent-stage binding directory")?;
            }
        }
        let record = match stage {
            Some(crate::runs::trial::AgentStage::Terminal(record)) => Some(*record),
            Some(crate::runs::trial::AgentStage::Frozen(mut frozen)) => {
                let expected = artifact_capture
                    .as_ref()
                    .ok_or_else(|| anyhow!("the original artifact capture seal is missing"))?;
                #[cfg(unix)]
                frozen
                    .bind_captured_artifacts_at(&trial_custody, expected)
                    .context("binding original captured artifacts")?;
                #[cfg(not(unix))]
                frozen
                    .bind_captured_artifacts(&trial_dir, expected)
                    .context("binding original captured artifacts")?;
                let interrupted = frozen.record().clone();
                tokio::select! {
                    biased;
                    _ = cancellation.cancelled() => Some(interrupted),
                    record = crate::runs::trial::run_verify_stage(task, plan, &services, Some(&shutdown), *frozen, async |_| Ok(())) => Some(record),
                }
            }
            None => None,
        };
            (record, artifact_capture, Vec::new(), Vec::new(), None, None)
        };
        #[cfg(any(test, feature = "test-util"))]
        if CANCEL_TRIAL_BEFORE_WORKER_DRAIN.with(|armed| armed.replace(false)) {
            cancellation.cancel();
        }
        #[cfg(any(test, feature = "test-util"))]
        hold_before_worker_drain_for_test(&clock, cancellation).await?;
        Ok((
            record,
            artifact_capture,
            step_documents,
            step_scopes,
            program_completion,
            program_diagnostic,
        ))
    })
    .await;
    let (
        record,
        artifact_capture,
        step_documents,
        step_scopes,
        program_completion,
        program_diagnostic,
    ) = settled?;
    let mut record = record.unwrap_or_else(|| {
        let mut record = crate::runs::trial::TrialRecord::failed(
            crate::model::wire::trial::stage::TrialStage::Agent,
            "interrupted by operator",
        );
        record.agent = settled_agent.into_inner();
        record.verification = crate::model::wire::trial::record::VerifyRecord::NotRun {};
        record
    });
    record.teardown_errors.extend(worker.cleanup_errors());
    let has_singleton_completion = program_step_count.is_none_or(|count| count <= 1);
    if cancellation.is_cancelled() && has_singleton_completion {
        // A singleton or explicit one-step interruption never retains a terminal
        // grade, even when its original verified witness remains as diagnostics.
        record.verification = crate::model::wire::trial::record::VerifyRecord::NotRun {};
    }

    let mut finished = plane
        .finish("eval")
        .await
        .context("finalizing the trial request plane")?;
    // The producer's actual UUID/session/call associations, registered at
    // queueing and at issuance (before settlement). A scope fault degrades to
    // no map: the scope's generation read then fails closed and every
    // unproven row is withheld.
    // Every step's registrations protect its own rows; an unregistered row
    // is withheld whenever any scope recorded a privacy cut.
    let raw_scopes = std::iter::once(&persistence_secrets)
        .chain(step_scopes.iter())
        .collect::<Vec<_>>();
    let native_calls = raw_scopes
        .iter()
        .filter_map(|scope| scope.model_records().ok())
        .reduce(|mut all, records| {
            all.extend(records);
            all
        });
    crate::capture::raw_capture::protect_native_persistence_scoped(
        &mut finished.records,
        &raw_scopes,
        native_calls.as_ref(),
    );
    write_trial_records(&trial_dir, &finished.records, &finished.metrics_config)?;
    let artifacts = write_harbor_trial_artifacts(
        &trial_dir,
        &record,
        crate::runs::trial::HarborArtifactLayout::Trial,
    )?;
    let mut fields = harbor_trial_fields(sandbox, networks, &record, worker.leaked_environments())?;
    if !artifacts.is_empty() {
        fields.insert("artifacts".to_owned(), Value::Array(artifacts));
    }
    if let Some(seal) = artifact_capture {
        fields.insert("artifact_capture".to_owned(), serde_json::to_value(seal)?);
    }
    if raw_capture {
        // `raw.jsonl` beside `records.jsonl` before `trial.json`, so the
        // trial document's `client_capture` label binds the artifact's
        // digest. A writer fault never voids the trial (the label says
        // `partial`); see `crate::capture::raw_capture`.
        let label = crate::capture::raw_capture::ClientCaptureLabel::from_raw(
            crate::capture::raw_capture::write_trial_raw_records(&trial_dir, &finished.records),
        )
        .reconcile(
            &finished.records,
            record.agent.as_ref(),
            &trial_dir,
            networks.agent.into(),
        );
        fields.insert(
            "client_capture".to_owned(),
            serde_json::to_value(label).context("serializing the client_capture label")?,
        );
    }
    fields.insert(
        "token_source".to_owned(),
        Value::from(TrialRequestPlane::TOKEN_SOURCE),
    );
    if !step_documents.is_empty() {
        fields.insert("steps".to_owned(), Value::Array(step_documents));
    }
    if let Some(diagnostic) = &program_diagnostic {
        fields.insert("program_failure".into(), diagnostic.as_value());
    }
    if let Some(program) = &program_completion {
        fields.insert(
            "program_reference".into(),
            serde_json::to_value(&program.reference)?,
        );
        fields.insert("reward".into(), serde_json::json!(program.reward));
    }
    if prepared_program.is_some() && cancellation.is_cancelled() {
        // Preserve the original verifier as diagnostics, without a new parent
        // seal or a fallback score from a previously verified constituent.
        fields.insert("program_interrupted".into(), Value::Bool(true));
        fields.insert("reward".into(), Value::Null);
    }
    if cancellation.is_cancelled() && has_singleton_completion {
        record.verification = crate::model::wire::trial::record::VerifyRecord::NotRun {};
        fields.insert(
            "verification".into(),
            serde_json::to_value(&record.verification)?,
        );
        fields.insert("reward".into(), Value::Null);
    }
    // The singleton route's explicit command disposition. A cancellation
    // during verification retains the earlier agent stop (`submitted`), so
    // the retained stop cannot express the interruption and the
    // verification terminal alone cannot distinguish it from a finished
    // but unverifiable trial (`verify: none` or an expired allowance).
    // Recording the disposition at the cancellation site is what lets the
    // report reader tell those apart without a heuristic; the same record
    // is the positive completion marker an ordinary finished run carries.
    // The identical record rides the run summary, so the stdout document
    // never samples the live flag a second time. An explicit one-step program
    // retains this singleton marker alongside its authored-program interruption
    // fact; only a true multi-step program omits the marker and relies on
    // `program_interrupted` instead.
    let completion = if has_singleton_completion {
        Some(TerminalCompletionRecord::new(
            TerminalCommandDisposition::from_original(
                cancellation.is_cancelled(),
                &record.verification,
            ),
        ))
    } else {
        None
    };
    if let Some(completion) = &completion {
        fields.insert("completion".into(), serde_json::to_value(completion)?);
    }
    #[cfg(unix)]
    crate::runs::run_plan::write_trial_json_at(
        &trial_custody,
        task_id,
        record.agent.as_ref(),
        &trial_clock,
        fields,
    )?;
    #[cfg(not(unix))]
    write_trial_json(
        &trial_dir,
        task_id,
        record.agent.as_ref(),
        &trial_clock,
        fields,
    )?;
    assemble_profile_records(
        &run_dir,
        profile_id,
        task_id,
        &finished.records,
        &finished.metrics_config,
    )?;

    let reward = if prepared_program.is_some() {
        program_completion
            .as_ref()
            .filter(|_| !cancellation.is_cancelled())
            .and_then(|program| program.reward)
    } else {
        record.reward()
    };
    if let Some(program) = program_completion {
        program.finish(
            finished.report.session_retire_errors,
            !cancellation.is_cancelled() && record.teardown_errors.is_empty(),
            cancellation,
        )?;
    }

    let (counters, ledger) = record
        .agent
        .as_ref()
        .map(|outcome| (Some(outcome.counters), Some(outcome.ledger)))
        .unwrap_or_default();
    Ok(EvalRunSummary {
        run_dir,
        stop: record.agent.as_ref().map(|outcome| outcome.stop),
        counters,
        ledger,
        external_wall_time_ns: None,
        records_written: finished.records.len(),
        session_retire_errors: finished.report.session_retire_errors,
        reward,
        verification: Some(record.verification.clone()),
        external: None,
        external_terminal: record.external_terminal.clone(),
        external_capture: None,
        completion,
    })
}

/// The plan's `agent` block for a native agent: the preset, its limits and
/// its sampling.
fn native_agent_plan(config: &EvalRunConfig) -> Result<Value> {
    let agent = config.agent.native()?;
    Ok(serde_json::json!({
        "kind": "native",
        "token_source": TrialRequestPlane::TOKEN_SOURCE,
        "preset": agent.preset.name(),
        "limits": {
            "model_calls": agent.model_calls,
            "wall_time_seconds": agent.limits.wall_time_seconds,
            "command_timeout_seconds": agent.limits.command_timeout_seconds,
            "context_tokens": agent.limits.context_tokens,
            "response_allocation_bytes": resolve_agent_spec(config, "", None)?.limits.max_response_bytes.get(),
        },
        "sampling": {
            "temperature": agent.sampling.temperature,
            "max_output_tokens": agent.sampling.max_output_tokens,
        },
    }))
}

/// Session budget stops remain verifiable; only operator shutdown fences the
/// trial's freeze and verification stages.
fn task_session_cancellation() -> (SessionCancel, CancelLatch) {
    (SessionCancel::eval(), CancelLatch::new())
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_workloads::agent::presets;
    fn config(context_tokens: Option<u32>) -> EvalRunConfig {
        let mut limits = serde_json::json!({ "model_calls": 4 });
        if let Some(context_tokens) = context_tokens {
            limits["context_tokens"] = serde_json::json!(context_tokens);
        }
        serde_json::from_value(serde_json::json!({
            "schema": "aiperf.eval/1",
            "dataset": { "kind": "instruction", "instruction": "Call echo twice, then submit." },
            "endpoint_profiles": {
                "echo": { "urls": ["http://127.0.0.1:8000/v1"], "model": "m", "streaming": true }
            },
            "agent": {
                "kind": "native",
                "preset": "echo",
                "limits": limits,
                "sampling": { "temperature": 0.0, "max_output_tokens": 128 }
            }
        }))
        .expect("the document parses")
    }

    #[test]
    fn task_shutdown_fence_is_independent_of_session_wall_time() {
        let (session, shutdown) = task_session_cancellation();
        assert!(session.abort.fire(CancelSource::WallTime));
        assert_eq!(session.abort.source(), Some(CancelSource::WallTime));
        assert_eq!(shutdown.source(), None);

        // A later operator stop must still fence grading, even though the
        // session's first-fire-wins abort already records the wall limit.
        assert!(shutdown.fire(CancelSource::Operator));
        assert!(!session.abort.fire(CancelSource::Operator));
        assert_eq!(session.abort.source(), Some(CancelSource::WallTime));
        assert_eq!(shutdown.source(), Some(CancelSource::Operator));
    }

    #[test]
    fn swe_default_calls_match_harbor_and_task_wall_is_the_practical_stop() {
        for preset in [
            crate::capture::run_config::AgentPreset::AiperfShellV1,
            crate::capture::run_config::AgentPreset::AiperfShellEditorV1,
        ] {
            let mut configured = config(None);
            configured.agent.preset = Some(preset);
            configured.agent.limits.model_calls = None;
            let budget = std::time::Duration::from_secs(3000);
            let spec = resolve_agent_spec(&configured, "task", Some(budget)).unwrap();
            assert_eq!(spec.limits.model_calls.get(), 1_000_000);
            assert_eq!(spec.limits.wall_time_ns.unwrap().get(), 3_000_000_000_000);
            let plan = native_agent_plan(&configured).unwrap();
            assert_eq!(plan["limits"]["model_calls"], 1_000_000);
            // Preserve an explicit as-run cap, rather than silently rewriting
            // an older family into Harbor-default comparability.
            configured.agent.limits.model_calls = Some(100);
            let limited = resolve_agent_spec(&configured, "task", Some(budget)).unwrap();
            assert_eq!(limited.limits.model_calls.get(), 100);
            assert_eq!(
                native_agent_plan(&configured).unwrap()["limits"]["model_calls"],
                100
            );
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn direct_trial_error_still_drains_provisioned_environment() {
        use crate::model::wire::task::runtime::TaskRole;
        use crate::runs::trial::fake::{FakeContainerState, FakeScript};
        use crate::runs::trial::open_task;
        use aiperf_workloads::agent::api::environment::ResolvedEnvironmentSpec;

        tokio::task::LocalSet::new()
            .run_until(async {
                let state = FakeContainerState::new(FakeScript::default());
                // The scripted mechanism recreates only images its store holds;
                // an unregistered image fails admission before any container
                // exists, which would make the drain assertion vacuous.
                state.seed_resident_image("fixture", 0);
                let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let services = worker.services(&clock);
                let spec = ResolvedEnvironmentSpec {
                    image_platform: None,
                    accelerators: Default::default(),
                    image: "fixture".into(),
                    workdir: "/work".into(),
                    environment: Default::default(),
                    secret_environment: Default::default(),
                    network_lease: "none".into(),
                    user: Some("0".into()),
                    cpus: None,
                    memory_bytes: None,
                    workspace: None,
                };
                let result = settle_direct_trial(&worker, async {
                    let _opened = open_task(&services, &spec, TaskRole::Agent, None, None)
                        .await
                        .unwrap();
                    Err::<(), _>(anyhow!("injected artifact publication failure"))
                })
                .await;
                assert_eq!(
                    result.unwrap_err().to_string(),
                    "injected artifact publication failure"
                );
                assert_eq!(state.live_containers(), 0);
            })
            .await;
    }

    #[test]
    fn context_configuration_never_silently_narrows_history_and_allocation_is_separate() {
        let echo_budget = resolve_agent_spec(&config(None), "task", None)
            .unwrap()
            .limits
            .history_bytes;
        for context in [1000, u32::MAX] {
            let configured = config(Some(context));
            let echo = resolve_agent_spec(&configured, "task", None).unwrap();
            assert_eq!(echo.limits.history_bytes, echo_budget);
            let mut swe = configured;
            swe.agent.preset = Some(crate::capture::run_config::AgentPreset::AiperfShellV1);
            let full = resolve_agent_spec(&swe, "task", None).unwrap();
            assert!(full.limits.history_bytes.is_none());
            assert!(full.limits.max_tool_calls_per_turn.is_none());
            assert_eq!(full.limits.context_tokens.unwrap().get(), context);
            assert_eq!(
                full.limits.max_response_bytes.get(),
                presets::AIPERF_SHELL_RESPONSE_ALLOCATION_BYTES
            );
            swe.agent.limits.response_allocation_bytes = Some(64 * 1024 * 1024);
            let larger = resolve_agent_spec(&swe, "task", None).unwrap();
            assert_eq!(larger.limits.max_response_bytes.get(), 64 * 1024 * 1024);
            assert!(larger.limits.history_bytes.is_none());
        }
    }
}
