// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `aiperf eval run` driver for one Harbor member under an external
//! agent.
//!
//! It runs the same trial lifecycle as the native driver
//! ([`crate::runs::trial::run_trial`]): the task image (built from
//! `environment/` and pinned, or the prepared `sandbox.image_ledger` image
//! re-verified, behind the same prepared-image identity gate as the native
//! driver), the Agent budget started before the
//! environment opens, the freeze, and fresh verification in a new container
//! on the task's authored verifier network ([`crate::execution::task::policy::attempt_networks`];
//! the bound URL never reaches it). Only the Agent stage differs: the configured
//! command runs once in the agent container
//! ([`crate::execution::environment::external_command::run_external_command`]), which the caller has bound to
//! its keyless endpoint
//! ([`crate::execution::task::harbor::BoundHarborTask::bind_keyless_endpoint`]).
//!
//! There is no request plane: the agent's model calls go straight to the keyless
//! endpoint, the trial writes an empty `records.jsonl` and no trajectory,
//! `trial.json` states `capture: missing` and `model_metrics: absent` with
//! null counters (never zeros), and the endpoint profile's credential reader
//! is never reached (a keyed profile was refused at validation). There is no
//! phase-boundary evidence to classify, so a trial that cannot be admitted
//! keeps its provision-stage failure and exit 3 from the verification-kind
//! mapping.
//!
//! The task's declared artifacts retain private sealed payloads and their
//! route-materialized tree as the agent's **untrusted** evidence (Sensitive, like
//! the rest of the trial directory); only the separate verifier authors
//! the reward.

use std::cell::RefCell;
use std::collections::BTreeMap;
#[cfg(all(test, unix))]
use std::fs;
#[cfg(all(test, unix))]
use std::io::{Read, Write};
use std::path::Path;
use std::rc::Rc;

use anyhow::{Context, Result, anyhow};
use serde_json::Value;
use sha2::{Digest as _, Sha256};

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_workloads::agent::api::environment::SecretValue;

use crate::capture::endpoint_profile::EndpointSecretProvider;
use crate::capture::run_config::ExternalAgentProvider;
use crate::execution::contracts::terminal_result::{
    TerminalCommandDisposition, TerminalCompletionRecord,
};
use crate::execution::environment::external_command::run_external_command;
use crate::execution::task::harbor::{AgentEndpoint, BoundHarborTask};
use crate::execution::task::policy::attempt_networks;
use crate::model::wire::artifact_capture::ArtifactCaptureSeal;
use crate::model::wire::external_agent::ExternalTermination;
#[cfg(all(test, unix))]
use crate::model::wire::policy::{PhaseNetwork, VerifyMode};
#[cfg(all(test, unix))]
use crate::model::wire::task::protocol::{MemberKind, TransferMember};
use crate::runs::external_agent::run_config::{DatasetConfig, EvalRunConfig, ExternalAgent};
use crate::runs::run_plan::{
    capture_trial_clock, create_run_directory, endpoint_profiles_metadata, trial_directory,
    write_task_plan, write_trial_json,
};
use crate::runs::trial::{
    AgentStage, StepVerificationSelection, run_agent_stage, run_verify_stage,
};
#[cfg(all(test, unix))]
use crate::runs::trial::{ArtifactOutcome, CollectedArtifact, write_declared_artifacts};
use crate::runs::trial::{
    EvalRunSummary, ExternalCapture, HarborWorker, LocalProvider, TrialPlan, TrialRecord,
    harbor_trial_fields, task_plan_dataset, task_runtime_plan, write_harbor_trial_artifacts,
};
use aiperf_core::fsio::artifact_file::write_create_new;

/// Domain separation for an external agent's definition digest.
const DEFINITION_DIGEST_DOMAIN: &[u8] = b"aiperf:eval-external-agent-definition-v1\0";

#[cfg(all(test, unix))]
#[expect(
    clippy::unwrap_used,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
#[path = "run/native_capture_tests.rs"]
mod native_capture_tests;

#[derive(Clone)]
struct ExternalTerminalOutput {
    termination: ExternalTermination,
    received_bytes: u64,
    output: bytes::Bytes,
    loss: Option<crate::model::wire::task::protocol::CommandOutputLoss>,
    settlement: Option<crate::model::wire::task::runtime::CommandState>,
}

// The Agent and post-quiescence callbacks share these original live owners.
// Diagnostic outcomes and projected artifacts never reconstruct their authority.
struct ExternalAgentState {
    template: Option<crate::runs::external_agent::provider::invocation::InvocationTemplate>,
    invocation: Option<crate::runs::external_agent::provider::invocation::ProviderInvocation>,
    runtime: Option<Rc<crate::execution::task_runtime::TaskRuntime>>,
    settlement: Option<
        std::result::Result<
            crate::runs::external_agent::provider::invocation::archive::ProviderArchiveObservations,
            crate::runs::external_agent::provider::invocation::archive::ProviderArchiveFailure,
        >,
    >,
}

impl ExternalAgentState {
    fn accepts_unbound_capture(&self, record: &TrialRecord) -> bool {
        self.runtime.is_none()
            && self.invocation.is_none()
            && self.settlement.is_none()
            && record.agent.is_none()
            && record.external_terminal.is_none()
    }

    async fn capture_quiesced(
        &mut self,
        capture: crate::runs::trial::QuiescedAgentCapture<'_>,
        destination: &std::fs::File,
        clock: &Rc<dyn Clock>,
    ) -> std::result::Result<(), crate::model::wire::trial::record::StageFailure> {
        use crate::model::wire::task::runtime::TaskRuntimeError;
        use crate::model::wire::trial::record::StageFailure;
        use crate::model::wire::trial::stage::TrialStage;
        use crate::runs::external_agent::provider::invocation::archive::{
            ProviderArchiveError, ProviderArchiveFailure,
        };
        let failure = || StageFailure {
            stage: TrialStage::Freeze,
            reason: "original provider capture or credential-root retirement failed".into(),
            admission: None,
        };
        let Some(runtime) = self.runtime.as_ref() else {
            // Genuine lower quiescence can precede the application callback on
            // early cancellation/preparation failure. No owner was bound here:
            // accept absence, not fabricated capture or retirement success.
            return if self.accepts_unbound_capture(capture.record()) {
                Ok(())
            } else {
                Err(failure())
            };
        };
        let readiness = if &runtime.identity() != capture.identity() || runtime.has_live_command() {
            Err(ProviderArchiveError::Source(TaskRuntimeError::Identity))
        } else {
            // Snapshot only this original Agent scope after quiescence and before
            // verifier/successor scope extension. No ambient credential lookup.
            runtime
                .capture_redactions()
                .map(|secrets| (destination, secrets))
                .map_err(ProviderArchiveError::Source)
        };
        let Some(invocation) = self.invocation.as_mut() else {
            return if self.template.is_none() && readiness.is_ok() {
                Ok(())
            } else {
                Err(failure())
            };
        };
        let initialization_error = readiness.as_ref().err().copied();
        let mut sink =
            crate::runs::external_agent::provider::archive_sink::ProviderArtifactArchive::from_readiness(
                readiness,
            );
        #[cfg(all(test, unix))]
        if native_capture_tests::fails_sink() {
            sink.fail_publication_for_test();
        }
        let result = invocation.settle_quiesced_resources(&mut sink, clock).await;
        let result = match (result, initialization_error) {
            (Ok(observations), Some(capture)) => Err(ProviderArchiveFailure {
                capture: Some(capture),
                retirement: None,
                observations: Box::new(observations),
            }),
            (Err(mut error), Some(capture)) => {
                if error
                    .capture
                    .is_none_or(ProviderArchiveError::is_optional_public_loss)
                {
                    error.capture = Some(capture);
                }
                Err(error)
            }
            (result, _) => result,
        };
        // Retain the actual result even if its public observation cannot persist.
        let result = self.settlement.insert(result);
        let (observations, capture_error, retirement_error) = match &*result {
            Ok(observations) => (observations, None, None),
            Err(error) => (
                &*error.observations,
                error.capture.map(|error| error.to_string()),
                error.retirement.map(|error| error.to_string()),
            ),
        };
        let publication = (|| -> std::result::Result<(), ProviderArchiveError> {
            let payload = serde_json::to_vec(&serde_json::json!({
            "schema": "aiperf.eval.provider-native-settlement/1",
            "agent_outcome_observed": capture.record().agent.is_some(),
            "settlement_succeeded": result.is_ok(),
            "capture_error": capture_error,
            "retirement_error": retirement_error,
            "observed_selections": observations.selections.len(),
            "original_output_observed": observations.output.is_some(),
            "original_output_incomplete": observations.incomplete_output.as_ref().map(|output| serde_json::json!({
                "received_bytes": output.bytes, "stdout_incomplete": output.loss.stdout, "stderr_incomplete": output.loss.stderr,
            })),
            "unavailable_sources": observations.unavailable_sources,
            "public_artifact_failures": observations.public_artifact_failures,
            "continuation_authority": false,
            }))
            .map_err(|_| ProviderArchiveError::PublicArtifact)?;
            #[cfg(all(test, unix))]
            if native_capture_tests::fails_observation() {
                return Err(
                    crate::runs::external_agent::provider::archive_sink::classify_publication(
                        &std::io::Error::from(std::io::ErrorKind::PermissionDenied).into(),
                    ),
                );
            }
            #[cfg(unix)]
            {
                aiperf_core::fsio::artifact_file::write_create_new_at(
                    destination,
                    "provider-native-settlement.json",
                    &payload,
                )
                .map_err(|error| {
                    crate::runs::external_agent::provider::archive_sink::classify_publication(
                        &error,
                    )
                })?;
                destination.sync_all().map_err(|error| {
                    crate::runs::external_agent::provider::archive_sink::classify_publication(
                        &error.into(),
                    )
                })?;
                Ok(())
            }
            #[cfg(not(unix))]
            {
                let _ = payload;
                Err(
                    crate::runs::external_agent::provider::archive_sink::classify_publication(
                        &std::io::Error::from(std::io::ErrorKind::Unsupported).into(),
                    ),
                )
            }
        })();
        if let Err(error) = publication {
            if !error.is_optional_public_loss() {
                return Err(failure());
            }
            // Withhold known public-only loss without replacing the native
            // result. Unknown identity/path/collision failures remain hard;
            // neither overwrite nor diagnostic paths become a fallback.
            tracing::debug!("optional provider settlement observation unavailable");
        }
        match result {
            Ok(_) => Ok(()),
            Err(error) if error.is_optional_public_loss() => Ok(()),
            Err(_) => Err(failure()),
        }
    }
}

/// Runs one bound Harbor member under the configured external agent. `task`
/// must already be bound to the agent's keyless endpoint. The caller drives
/// this on a `tokio::task::LocalSet`.
pub async fn run_external_task(
    config: &EvalRunConfig,
    task: &mut BoundHarborTask,
    output_dir: &Path,
    provider: &LocalProvider,
    cancellation: &aiperf_core::clock::cancellation::RunCancellation,
) -> Result<EvalRunSummary> {
    config.validate()?;
    if task.image_workdir_pending {
        return Err(anyhow!(
            "resolve the task image WORKDIR before external execution"
        ));
    }
    if matches!(config.dataset, DatasetConfig::Instruction { .. }) {
        return Err(anyhow!("agent.kind: external needs a task sandbox"));
    }
    if matches!(config.dataset, DatasetConfig::Openlab { .. }) {
        return Err(anyhow!(
            "dataset.kind: openlab runs the native aiperf-shell-v1 ToolLoop only"
        ));
    }
    let mut resolved_agent = config.agent.clone();
    // A provider builds its own command from the endpoint profile; only the
    // authored-command form falls back to the package's installed argv.
    if resolved_agent.command.is_none() && resolved_agent.provider.is_none() {
        resolved_agent.command = Some(task.inputs.installed_command().to_vec());
    }
    let agent = resolved_agent.external()?;
    // Harbor's capability gate (`c3cc0d2`):
    // an authored command registers neither MCP servers nor skills, and Pi's
    // adapter arm pins a supported Pi version range.
    crate::execution::environment::provider_registration::check_task_registration_support(
        agent.provider,
        agent.version,
        task.inputs.mcp_servers(),
        task.inputs.skills_dir(),
    )
    .map_err(anyhow::Error::msg)?;
    // A provider builds the installed CLI's command and environment from the
    // endpoint profile; an authored command (or the package's installed argv)
    // runs exactly as before.
    let (command, invocation, provider_base_url) = match agent.provider {
        Some(_) => {
            let spec = build_provider_spec(config)?;
            let base_url = config.endpoint_profile().1.urls[0].clone();
            (Vec::new(), Some(spec.invocation), Some(base_url))
        }
        None => (
            agent
                .command
                .ok_or_else(|| anyhow!("the task declares no installed agent command"))?
                .to_vec(),
            None,
            None,
        ),
    };
    let mut agent_state = ExternalAgentState {
        template: invocation,
        invocation: None,
        runtime: None,
        settlement: None,
    };
    let sandbox = config
        .sandbox
        .as_ref()
        .ok_or_else(|| anyhow!("dataset.kind: harbor requires a sandbox section"))?;
    let base_url = match (agent.model_binding, task.inputs.endpoint(), agent.provider) {
        (Some(_), AgentEndpoint::KeylessUrl { base_url }, _) => Some(base_url.clone()),
        (None, AgentEndpoint::CommandOnly, _) => None,
        // A provider agent's endpoint is its own profile url, not a keyless
        // binding: its base URL reaches the container through the provider
        // environment, not `OPENAI_BASE_URL`.
        (None, AgentEndpoint::RequestPlane, Some(_)) => provider_base_url.clone(),
        _ => {
            return Err(anyhow!(
                "external agent binding disagrees with the bound task"
            ));
        }
    };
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
    let profile_id = if base_url.is_some() {
        config.endpoint_profile().0
    } else {
        super::COMMAND_PROFILE_ID
    };
    let definition_digest = if agent.provider.is_some() {
        provider_definition_digest(config)?
    } else {
        definition_digest(&command)
    };
    // Thread the provider's public and secret environment into the agent
    // container before the trial provisions it. The task instruction rides
    // the fixed provider variable (public task content, not a credential).
    if agent.provider.is_some() {
        match task.inputs.provider_setup() {
            Some((provider, version, _))
                if Some(provider) == agent.provider && version == agent.version => {}
            Some(_) => {
                return Err(anyhow!(
                    "prepared provider binding disagrees with selected agent"
                ));
            }
            None => apply_provider_environment(config, task, &agent)?,
        }
    }
    let task_id = task.manifest.name.as_str();
    let run_dir = create_run_directory(output_dir, profile_id, task_id)?;
    let dataset = task_plan_dataset(
        &config.dataset,
        task,
        sandbox,
        networks,
        &definition_digest,
        image_ledger_sha256.as_deref(),
    );
    let agent_plan = external_agent_plan(&agent, base_url.as_deref());
    if base_url.is_some() {
        write_task_plan(
            &run_dir,
            &config.schema,
            endpoint_profiles_metadata(profile_id, config.endpoint_profile().1),
            dataset,
            agent_plan,
            config.capture.as_ref(),
            task_runtime_plan(config, &budgets),
        )?;
    } else {
        write_task_plan(
            &run_dir,
            &config.schema,
            serde_json::json!({}),
            dataset,
            agent_plan,
            config.capture.as_ref(),
            task_runtime_plan(config, &budgets),
        )?;
    }
    let trial_dir = trial_directory(&run_dir, profile_id, task_id)?;
    let trial_custody = aiperf_core::fsio::artifact_file::open_directory_no_follow(&trial_dir)?;

    let owner = crate::runs::run_plan::ownership::DirectRunOwner::acquire(&run_dir)?;
    owner.bind_cleanup(config)?;
    let clock: Rc<dyn Clock> = RealClock::new();
    if let Some(source) = provider.task_source() {
        source
            .initialize_run(owner.directory()?, owner.root_label(), &clock)
            .await
            .map_err(|error| anyhow!("task provider run initialization: {error}"))?;
    }
    let trial_clock = capture_trial_clock(&clock);
    let worker = HarborWorker::open_on(provider, &clock, Some(cancellation.clone()))?;
    let mut services = worker.services(&clock);
    let execution_identity = crate::model::wire::task::runtime::TrialExecutionContext {
        profile: profile_id.to_owned(),
        task: task_id.to_owned(),
        repetition_index: 0,
        trial: 0,
        generation: 0,
    };
    services.execution = Some(&execution_identity);
    services.budgets = Some(&budgets);
    let abort = aiperf_workloads::agent::api::cancel::CancelLatch::new();
    let has_agent_callback = std::cell::Cell::new(false);
    let settled_agent = RefCell::new(None);
    let sealed_agent = RefCell::new(None);
    let terminal: RefCell<Option<ExternalTerminalOutput>> = RefCell::new(None);
    let agent_session = async |dispatcher: Rc<
        dyn aiperf_workloads::agent::api::tool::ToolDispatcher,
    >,
                               wall_ns: Option<u64>,
                               _native_deadline: Option<aiperf_core::clock::ClockDeadline>,
                               _prepared_instruction: Option<String>,
                               _terminal: Option<
        crate::execution::task_runtime::PreparedExternalDriverCommand,
    >,
                               runtime: Rc<crate::execution::task_runtime::TaskRuntime>,
                               state: &mut ExternalAgentState| {
        has_agent_callback.set(true);
        state.runtime = Some(runtime.clone());
        let ran = if agent.provider.is_some() {
            match state.template.take() {
                Some(template) => {
                    // Retain the actual owner before bootstrap can await/fail.
                    let invocation = state.invocation.insert(template.bind(runtime));
                    invocation.run(&clock, &abort).await
                }
                None => Err(
                    crate::runs::external_agent::provider::invocation::ProviderRunFailure::Runtime(
                        crate::model::wire::task::runtime::TaskRuntimeError::Admission,
                    ),
                ),
            }
        } else {
            Ok(run_external_command(dispatcher, wall_ns, &command, &clock, &abort).await)
        };
        match ran {
            Ok(ran) => {
                let failure = ran.ordinary_failure();
                terminal.replace(Some(ExternalTerminalOutput {
                    termination: ran.termination,
                    received_bytes: ran.output_bytes,
                    output: ran.output,
                    loss: ran.output_loss,
                    settlement: state
                        .invocation
                        .as_ref()
                        .and_then(|invocation| invocation.cli_observation())
                        .map(|observation| observation.diagnostic.state),
                }));
                *settled_agent.borrow_mut() = Some(ran.outcome.clone());
                match failure {
                    Some(failure) => crate::runs::trial::AgentPhaseOutcome::OrdinaryFailure {
                        failure,
                        outcome: Some(Box::new(ran.outcome)),
                    },
                    None => crate::runs::trial::AgentPhaseOutcome::Session(Box::new(ran.outcome)),
                }
            }
            Err(failure) => {
                if let crate::runs::external_agent::provider::invocation::ProviderRunFailure::Cancelled(
                    source,
                ) = failure
                    && let Some(observation) = state
                        .invocation
                        .as_ref()
                        .and_then(|invocation| invocation.cli_observation())
                {
                    let mut output = observation.diagnostic.stdout.clone();
                    output.extend_from_slice(&observation.diagnostic.stderr);
                    terminal.replace(Some(ExternalTerminalOutput {
                        termination: ExternalTermination::Cancelled { source },
                        received_bytes: observation.diagnostic.raw_output_bytes,
                        output: output.into(),
                        loss: Some(observation.loss),
                        settlement: Some(observation.diagnostic.state),
                    }));
                }
                failure.into_agent_phase()
            }
        }
    };
    let plan = TrialPlan {
        verify: sandbox.verify,
        agent_budget,
        networks,
    };
    let execution = async {
        let (record, seal) = run_uncaptured(
            task,
            plan,
            &services,
            &trial_custody,
            &sealed_agent,
            Some(&abort),
            None,
            &mut agent_state,
            agent_session,
            async |state, capture| {
                state
                    .capture_quiesced(capture, &trial_custody, &clock)
                    .await
            },
            async |_, _, _| Ok(()),
            // The ordinary external route has no live observation arm
            // (its `--web` is refused at the CLI).
            None,
        )
        .await?;
        Ok::<_, anyhow::Error>((record, Some(seal)))
    };
    let result = {
        tokio::pin!(execution);
        tokio::select! {
            biased;
            () = cancellation.cancelled() => {
                abort.fire(aiperf_core::model::agent::cancel::CancelSource::Operator);
                if has_agent_callback.get() {
                    // Callback completion is not resource retirement. Keep its
                    // original post-quiescence/capture owner alive through cleanup.
                    Some(execution.await)
                } else {
                    None
                }
            },
            result = &mut execution => Some(result),
        }
    };
    worker.close().await;
    let (mut record, artifact_capture) = result.transpose()?.unwrap_or_else(|| {
        if let Some((seal, record)) = sealed_agent.into_inner() {
            return (record, Some(seal));
        }
        let mut record = TrialRecord::failed(
            crate::model::wire::trial::stage::TrialStage::Agent,
            "interrupted by operator",
        );
        record.agent = settled_agent.borrow().clone();
        (record, None)
    });
    record.teardown_errors.extend(worker.cleanup_errors());
    if cancellation.is_cancelled() {
        record.verification = crate::model::wire::trial::record::VerifyRecord::NotRun {};
    }

    let artifacts = write_harbor_trial_artifacts(
        &trial_dir,
        &record,
        crate::runs::trial::HarborArtifactLayout::Trial,
    )?;
    let mut fields = harbor_trial_fields(sandbox, networks, &record, worker.leaked_environments())?;
    if let Some(seal) = artifact_capture {
        fields.insert("artifact_capture".to_owned(), serde_json::to_value(seal)?);
    }
    let capture = ExternalCapture::default();
    fields.extend(external_trial_fields(
        &trial_dir,
        &record,
        terminal.borrow().clone(),
        &definition_digest,
        artifacts,
        capture,
    )?);
    // The seed route's explicit command disposition: the positive completion
    // marker an ordinary finished run carries, and the operator-interruption
    // fact a cancelled run records beside `verification: not_run`. The
    // external route records no agent stop on cancellation, so without this
    // the report reader cannot tell a cancelled run from a finished one. The
    // identical record rides the run summary, so the stdout document never
    // samples the live flag a second time.
    let completion = TerminalCompletionRecord::new(TerminalCommandDisposition::from_original(
        cancellation.is_cancelled(),
        &record.verification,
    ));
    fields.insert("completion".to_owned(), serde_json::to_value(&completion)?);
    write_trial_json(&trial_dir, task_id, None, &trial_clock, fields)?;

    Ok(EvalRunSummary {
        run_dir,
        stop: record.agent.as_ref().map(|outcome| outcome.stop),
        counters: None,
        ledger: None,
        external_wall_time_ns: settled_agent
            .borrow()
            .as_ref()
            .map(|outcome| outcome.ledger.wall_time_ns),
        records_written: 0,
        session_retire_errors: 0,
        reward: record.reward(),
        verification: Some(record.verification.clone()),
        external: terminal
            .borrow()
            .as_ref()
            .map(|terminal| terminal.termination),
        external_terminal: record.external_terminal.clone(),
        external_capture: Some(capture),
        completion: Some(completion),
    })
}

/// The external agent's comparability identity: its argv (the endpoint is
/// the A/B variable and stays out), domain-separated SHA-256 as 64 lowercase
/// hex characters, the native definition digest's format. The argv is hashed
/// as its count and each argument length-prefixed (u64 little-endian), an
/// infallible, unambiguous encoding: `["a", "b"]` and `["a b"]` differ.
pub fn definition_digest(command: &[String]) -> String {
    let mut hash = Sha256::new();
    hash.update(DEFINITION_DIGEST_DOMAIN);
    hash.update((command.len() as u64).to_le_bytes());
    for argument in command {
        hash.update((argument.len() as u64).to_le_bytes());
        hash.update(argument.as_bytes());
    }
    format!("{:x}", hash.finalize())
}

/// Builds the provider's [`super::provider::ProviderSpec`] from the run's one
/// endpoint profile, returning an error when the config carries no provider.
fn build_provider_spec(config: &EvalRunConfig) -> Result<super::provider::ProviderSpec> {
    // The provider check precedes the profile read: a command-only external
    // run validates with no endpoint profile and must get this error.
    let agent = config.agent.external()?;
    let provider = agent
        .provider
        .ok_or_else(|| anyhow!("the suite drives agent.provider, not an authored command"))?;
    let (_, profile) = config.endpoint_profile();
    let base_url = profile
        .urls
        .first()
        .ok_or_else(|| anyhow!("agent.provider needs one endpoint profile url"))?
        .clone();
    super::provider::build(
        provider,
        &base_url,
        &profile.model,
        profile.api_key_env.as_deref(),
        profile.bearer_token_env.as_deref(),
        &profile.endpoint_id,
    )
}

/// The suite worker's structurally separate provider bootstrap/CLI template.
/// Returns an error when the config carries no installed provider. Instruction
/// and selected provider values come from the original task/runtime environment,
/// never another ambient credential lookup during invocation.
pub fn resolve_provider_invocation(
    config: &EvalRunConfig,
) -> Result<crate::runs::external_agent::provider::invocation::InvocationTemplate> {
    Ok(build_provider_spec(config)?.invocation)
}

/// Provider identity binds invocation, install commands and authored version.
/// The observed version remains trial-local because installation has not run
/// when the suite plan is sealed.
pub fn provider_definition_digest(config: &EvalRunConfig) -> Result<String> {
    let agent = config.agent.external()?;
    let provider = agent
        .provider
        .ok_or_else(|| anyhow!("provider identity needs agent.provider"))?;
    let mut identity = resolve_provider_invocation(config)?.definition();
    identity.push(agent.version.unwrap_or("").to_owned());
    identity.extend(
        crate::execution::environment::provider_setup::definition_scripts(provider, agent.version),
    );
    Ok(definition_digest(&identity))
}

/// The provider's public and secret environment additions for one task,
/// resolved from the endpoint profile (the credential read from the host
/// environment). The instruction is added by the caller (it is task-local).
pub fn resolve_provider_environment(
    config: &EvalRunConfig,
) -> Result<(BTreeMap<String, String>, BTreeMap<String, SecretValue>)> {
    let spec = build_provider_spec(config)?;
    let mut secret = spec
        .credential_env
        .iter()
        .map(|(container, host)| {
            // The provider path bypasses prepare_endpoint_profile, so the
            // credential-name validation that path performs is repeated here:
            // a malformed or non-Unicode host variable yields a clear
            // InvalidName/NotUnicode diagnostic, not a misleading "not set".
            crate::capture::endpoint_profile::check_api_key_env(Some(host))
                .map_err(|error| anyhow!("{error}"))?;
            let value = std::env::var(host).map_err(|_| {
                anyhow!(
                    "agent.provider credential environment variable {host:?} is not set; \
                     export it and retry"
                )
            })?;
            Ok((container.clone(), SecretValue::new(value)))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    add_codex_auth_json(config, &mut secret);
    Ok((spec.environment, secret))
}

/// [`resolve_provider_environment`] for a detached controller, which has no
/// host process environment carrying the model credential. Every mapped
/// credential name resolves through the admitted controller authority for the
/// endpoint's **complete** destination set, so the value is bound to exactly
/// the URLs the endpoint profile declares and to nothing else. The direct
/// (Harbor-shaped) provider is the only shape here: the installed CLI dials
/// the real endpoint, so the credential reaches it exactly as the endpoint's
/// own key variable/env file — never narrowed to a controller-local route.
pub fn resolve_provider_environment_from_authority(
    config: &EvalRunConfig,
    secrets: &dyn EndpointSecretProvider,
) -> Result<(BTreeMap<String, String>, BTreeMap<String, SecretValue>)> {
    let spec = build_provider_spec(config)?;
    let (_, profile) = config.endpoint_profile();
    let mut secret = spec
        .credential_env
        .iter()
        .map(|(container, host)| {
            // The reference is still name-checked here: the provider path
            // bypasses prepare_endpoint_profile, and the validation it performs
            // is a name check, never an environment read — the value comes from
            // the controller authority below.
            crate::capture::endpoint_profile::validate_credential_name(host)
                .map_err(|error| anyhow!("{error}"))?;
            let value = secrets
                .resolve_for_endpoints(&host.clone(), &profile.urls)
                .map_err(|_| {
                    anyhow!(
                        "agent.provider credential {host:?} is not admitted for the \
                         endpoint's destinations"
                    )
                })?;
            if value.exposed().trim().is_empty() {
                return Err(anyhow!(
                    "agent.provider credential {host:?} resolved to an empty value"
                ));
            }
            Ok((container.clone(), value))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    add_codex_auth_json(config, &mut secret);
    Ok((spec.environment, secret))
}

/// Codex reads its credential from a private `auth.json`; the direct
/// provider's setup writes it from the `AIPERF_CODEX_AUTH_JSON` carrier, so an
/// API-key-shaped credential is projected into that carrier here (the
/// bearer/OAuth shape already arrives under it).
fn add_codex_auth_json(config: &EvalRunConfig, secret: &mut BTreeMap<String, SecretValue>) {
    if config.agent.provider == Some(ExternalAgentProvider::Codex)
        && let Some(key) = secret.get("OPENAI_API_KEY")
    {
        let auth = super::provider::codex_auth_json(key.exposed());
        secret.insert("AIPERF_CODEX_AUTH_JSON".to_owned(), SecretValue::new(auth));
    }
}

/// The authorized MCP header lookup: the run's admitted task environment
/// first (a detached run receives the controller-projected values through it,
/// never the controller process environment), then the trusted host's process
/// environment — the layering `BoundHarborTask::resolve_task_environment`
/// applies to authored task variables.
fn authorized_header_lookup(config: &EvalRunConfig) -> impl Fn(&str) -> Option<String> + '_ {
    move |name| {
        config
            .task_environment
            .get(name)
            .map(|value| value.exposed().to_owned())
            .or_else(|| std::env::var(name).ok())
    }
}

/// Threads the provider's public and secret environment into the task's
/// agent container. The task instruction rides the fixed provider variable
/// (public task content, not a credential). The endpoint's credential
/// enters the container through the secret-environment seam.
fn apply_provider_environment(
    config: &EvalRunConfig,
    task: &mut BoundHarborTask,
    agent: &crate::runs::external_agent::run_config::ExternalAgent,
) -> Result<()> {
    let Some(provider) = agent.provider else {
        return Ok(());
    };
    let (environment, secret) = resolve_provider_environment(config)?;
    // The task's authored MCP servers and skills directory register through
    // the public environment; header credentials resolve from the host now —
    // before provisioning, as Harbor resolves `mcp_header_env` before
    // environment setup (`c3cc0d2`) — and enter the container
    // only through the secret seam.
    let registration = crate::execution::environment::provider_registration::task_registration(
        provider,
        task.inputs.mcp_servers(),
        task.inputs.skills_dir(),
    );
    let mut environment = environment;
    environment.extend(registration.environment);
    environment.insert(
        super::provider::INSTRUCTION_VARIABLE.to_owned(),
        task.inputs.instruction.clone(),
    );
    let mut secret = secret;
    let resolution =
        crate::execution::environment::provider_registration::resolve_mcp_header_templates(
            &registration.header_templates,
            authorized_header_lookup(config),
        )
        .map_err(anyhow::Error::msg)?;
    secret.extend(resolution.carriers);
    task.inputs.set_provider_environment(
        provider,
        agent.version.map(str::to_owned),
        environment,
        secret,
        resolution.secrets,
    );
    Ok(())
}

/// The plan's `agent` block for an external agent (`plan.json` is
/// Protected: the keyless URL is an endpoint URL, never a credential). The
/// agent's model calls never pass through AIPerf, so `capture` is always
/// `missing` and `model_metrics` always `absent`, never zero.
/// A provider's endpoint is its own profile URL (already recorded in the
/// endpoint profile section), so its `model_binding` stays null.
fn external_agent_plan(agent: &ExternalAgent<'_>, base_url: Option<&str>) -> Value {
    serde_json::json!({
        "kind": "external",
        "provider": agent.provider.map(|provider| provider.name()),
        "version": agent.version,
        "command": agent.command,
        "model_binding": match (agent.model_binding, base_url) {
            (Some(path), Some(base_url)) => serde_json::json!({
                "kind": "keyless_url",
                "path": path,
                "base_url": base_url,
            }),
            _ => serde_json::Value::Null,
        },
        "limits": { "wall_time_seconds": agent.wall_time_seconds },
        "capture": "missing",
        "model_metrics": "absent",
    })
}

struct SealedAgentStage {
    capture: ArtifactCaptureSeal,
    stage_sha256: [u8; 32],
}

/// Live, presentation-only observation of one terminal run's actual
/// lifecycle — the single-trial live `--web` arm's producer seam (the eval
/// web dashboard design's live single-trial attach). The terminal driver
/// reports the transitions IT owns at their actual boundaries: provisioning
/// at execution admission, the agent stage when the externally driven
/// session opens (with the session's delivered wall budget), the freeze when
/// the settled terminal exchange proceeds to the patch capture, and
/// verification when the fresh verifier pass begins. The route has no model
/// observation plane — the externally driven agent's model calls never pass
/// through AIPerf — so no model-call fact is ever reported here (the
/// observation surface's capability map says so), never a zero-filled one.
///
/// Observation is a side-channel: it never changes admission, scheduling,
/// scoring, cleanup or the exit status, and it carries no durable authority —
/// the route's committed record is the published terminal closure. Callbacks
/// arrive from the driver's execution task, so implementations are
/// `Send + Sync` and must return promptly without blocking (a bounded,
/// drop-on-backlog queue is the expected shape).
pub trait TerminalRunObserver: Send + Sync {
    /// The trial entered `stage` at one of the driver's own boundaries.
    fn stage(&self, stage: crate::model::wire::trial::stage::TrialStage);

    /// The agent session opened; `wall_time` is the trial's configured
    /// agent wall budget (provisioning counts against it), when configured —
    /// the same fact the suite's budget observation reports. The terminal
    /// route has no model-call ceiling; that axis stays absent, never zero.
    fn agent_session_opened(&self, wall_time: Option<std::time::Duration>);
}

fn seal_agent_stage_at(
    task: &BoundHarborTask,
    services: &crate::runs::trial::TrialServices<'_>,
    trial_dir: &std::fs::File,
    record: &TrialRecord,
    sealed_agent: &RefCell<Option<(ArtifactCaptureSeal, TrialRecord)>>,
) -> Result<SealedAgentStage> {
    #[cfg(not(unix))]
    {
        let _ = (task, services, trial_dir, record, sealed_agent);
        Err(anyhow!(
            "descriptor-relative Agent-stage custody is unavailable"
        ))
    }
    #[cfg(unix)]
    {
        let execution = services
            .execution
            .ok_or_else(|| anyhow!("the original agent stage has no execution identity"))?;
        let seal = crate::runs::trial::persist_raw_artifacts_at(trial_dir, &record.artifacts)
            .context("sealing original agent artifact capture")?;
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
            seal.clone(),
        );
        let bytes = serde_json::to_vec_pretty(&original)?;
        let stage_sha256 = Sha256::digest(&bytes).into();
        aiperf_core::fsio::artifact_file::write_create_new_at(
            trial_dir,
            "agent-stage.json",
            &bytes,
        )
        .context("persisting original agent-stage binding")?;
        trial_dir
            .sync_all()
            .context("syncing original agent-stage binding directory")?;
        sealed_agent.replace(Some((seal.clone(), record.clone())));
        Ok(SealedAgentStage {
            capture: seal,
            stage_sha256,
        })
    }
}

/// Shares the original seal-before-verify handoff across command and terminal agents.
///
/// `live` is the terminal product's optional presentation observer (see
/// [`TerminalRunObserver`]): the ordinary external driver passes `None`; the
/// terminal driver's [`crate::runs::external_agent::product`] execution passes its observer, which
/// this handoff tells when the fresh verifier pass begins.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_uncaptured<S>(
    task: &BoundHarborTask,
    plan: TrialPlan,
    services: &crate::runs::trial::TrialServices<'_>,
    trial_dir: &std::fs::File,
    sealed_agent: &RefCell<Option<(ArtifactCaptureSeal, TrialRecord)>>,
    cancellation: Option<&aiperf_workloads::agent::api::cancel::CancelLatch>,
    external: Option<crate::runs::trial::ExternalDriverRequest>,
    state: &mut S,
    agent: impl AsyncFnOnce(
        Rc<dyn aiperf_workloads::agent::api::tool::ToolDispatcher>,
        Option<u64>,
        Option<aiperf_core::clock::ClockDeadline>,
        Option<String>,
        Option<crate::execution::task_runtime::PreparedExternalDriverCommand>,
        Rc<crate::execution::task_runtime::TaskRuntime>,
        &mut S,
    ) -> crate::runs::trial::AgentPhaseOutcome,
    capture: impl AsyncFnOnce(
        &mut S,
        crate::runs::trial::QuiescedAgentCapture<'_>,
    ) -> std::result::Result<
        (),
        crate::model::wire::trial::record::StageFailure,
    >,
    on_agent_closed: impl for<'a> AsyncFnOnce(
        crate::runs::trial::ClosedAgentForFreshVerify<'a>,
        &'a ArtifactCaptureSeal,
        [u8; 32],
    ) -> std::result::Result<
        (),
        crate::runs::trial::FreshVerifyPublicationError,
    >,
    live: Option<&dyn TerminalRunObserver>,
) -> Result<(TrialRecord, ArtifactCaptureSeal)> {
    match run_agent_stage(
        task,
        plan,
        services,
        Some(trial_dir),
        cancellation,
        external,
        state,
        agent,
        capture,
        StepVerificationSelection::Enabled,
    )
    .await
    {
        AgentStage::Terminal(record) => {
            let sealed = seal_agent_stage_at(task, services, trial_dir, &record, sealed_agent)?;
            Ok((*record, sealed.capture))
        }
        AgentStage::Frozen(mut frozen) => {
            let sealed =
                seal_agent_stage_at(task, services, trial_dir, frozen.record(), sealed_agent)?;
            frozen
                .bind_captured_artifacts_at(trial_dir, &sealed.capture)
                .context("binding original captured artifacts")?;
            if let Some(live) = live {
                live.stage(crate::model::wire::trial::stage::TrialStage::Verify);
            }
            let record = run_verify_stage(
                task,
                plan,
                services,
                cancellation,
                *frozen,
                async |closed| on_agent_closed(closed, &sealed.capture, sealed.stage_sha256).await,
            )
            .await;
            Ok((record, sealed.capture))
        }
    }
}

/// The external trial's `trial.json` fields beside the Harbor lifecycle
/// fields: the stop and ledger (counters stay null), the command terminal,
/// the retained capture labels and optional verdict (both always absent now
/// that no capture plane runs), and
/// the untrusted artifacts. The agent's retained (bounded, redacted) output
/// is written to `agent/stdout.txt` beside the trial and referenced by
/// path, never inlined into `trial.json`.
fn external_trial_fields(
    trial_dir: &Path,
    record: &TrialRecord,
    terminal: Option<ExternalTerminalOutput>,
    definition_digest: &str,
    artifacts: Vec<Value>,
    capture: ExternalCapture,
) -> Result<serde_json::Map<String, Value>> {
    let mut fields = serde_json::Map::new();
    fields.insert("agent_kind".to_owned(), Value::from("external"));
    fields.insert(
        "agent_definition_digest".to_owned(),
        Value::from(definition_digest),
    );
    if let Some(outcome) = &record.agent {
        fields.insert("stop".to_owned(), serde_json::to_value(outcome.stop)?);
        fields.insert(
            "ledger".to_owned(),
            serde_json::json!({ "wall_time_ns": outcome.ledger.wall_time_ns }),
        );
    }
    fields.insert(
        "external_agent".to_owned(),
        match terminal {
            Some(ExternalTerminalOutput { termination, received_bytes, output, loss, settlement }) => {
                // Retain bounded, redacted received diagnostics (Sensitive,
                // create-new, no-follow), not a complete native CLI transcript.
                // Counts describe received bytes; protected loss leaves an unknown
                // tail, even when no bytes arrived. Dispatcher-only paths without
                // protected observations cannot assert stream completeness.
                let is_incomplete = loss.is_some_and(|loss| !loss.is_empty());
                if !output.is_empty() {
                    let agent_dir = trial_dir.join("agent");
                    std::fs::create_dir(&agent_dir)
                        .map_err(|error| anyhow!("creating {}: {error}", agent_dir.display()))?;
                    write_create_new(&agent_dir.join("stdout.txt"), &output)?;
                }
                serde_json::json!({
                    "termination": termination,
                    "command_settlement": settlement.map(|state| {
                        use crate::model::wire::task::runtime::{CommandState, SettlementCause};
                        match state {
                            CommandState::Exited { exit_code } => serde_json::json!({ "kind": "exited", "exit_code": exit_code }),
                            CommandState::Settled { exit_code, cause } => serde_json::json!({ "kind": "settled", "exit_code": exit_code, "cause": match cause { SettlementCause::Cancelled => "cancelled", SettlementCause::Deadline => "deadline", SettlementCause::Quiescence => "quiescence" } }),
                            CommandState::Running => Value::Null,
                        }
                    }),
                    "output_bytes": received_bytes,
                    "output": if output.is_empty() { if is_incomplete { "incomplete" } else { "empty" } } else { "agent/stdout.txt" },
                    "output_observation": {
                        "received_bytes": received_bytes,
                        "retained_bytes": output.len(),
                        "complete": loss.map(|loss| loss.is_empty()),
                        "tail": match loss { Some(_) if is_incomplete => "unknown", Some(_) => "drained", None => "unqualified" },
                        "stdout_incomplete": loss.map(|loss| loss.stdout),
                        "stderr_incomplete": loss.map(|loss| loss.stderr),
                        "retention": "bounded_redacted_diagnostics",
                    },
                })
            }
            None => Value::Null,
        },
    );
    fields.insert("capture".to_owned(), Value::from(capture.capture));
    fields.insert(
        "model_metrics".to_owned(),
        Value::from(capture.model_metrics),
    );
    fields.insert("artifacts".to_owned(), Value::Array(artifacts));
    Ok(fields)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn never_bound_provider_capture_accepts_early_terminal_absence_not_contradictions() {
        use crate::model::wire::trial::stage::TrialStage;
        let mut state = ExternalAgentState {
            template: Some(
                crate::runs::external_agent::provider::build(
                    ExternalAgentProvider::ClaudeCode,
                    "http://model.example/v1",
                    "model",
                    None,
                    None,
                    "chat",
                )
                .unwrap()
                .invocation,
            ),
            invocation: None,
            runtime: None,
            settlement: None,
        };
        for reason in [
            "Agent execution cancelled before preparation",
            "native preparation failed",
        ] {
            let mut record = TrialRecord::failed(TrialStage::Agent, reason);
            assert!(state.accepts_unbound_capture(&record));
            state.settlement = Some(Ok(Default::default()));
            assert!(!state.accepts_unbound_capture(&record));
            state.settlement = None;
            record.agent = Some(aiperf_core::model::agent::trajectory::AgentOutcome {
                stop: aiperf_core::model::agent::stop::AgentStopReason::Submitted,
                counters: Default::default(),
                ledger: Default::default(),
                trajectory: None,
                submit_call: None,
                child_fault: None,
            });
            assert!(!state.accepts_unbound_capture(&record));
        }
        assert!(state.template.is_some());
        assert!(state.invocation.is_none());
        assert!(state.settlement.is_none());
    }

    #[cfg(unix)]
    #[test]
    fn the_definition_digest_is_command_bound_hex() {
        let digest = definition_digest(&["a".to_owned(), "b".to_owned()]);
        assert!(
            aiperf_core::model::agent::trajectory::AgentDefinitionDigest::new(digest.clone())
                .is_ok()
        );
        assert_ne!(digest, definition_digest(&["a b".to_owned()]));
        assert_ne!(digest, definition_digest(&["ab".to_owned()]));
        assert_eq!(digest, definition_digest(&["a".to_owned(), "b".to_owned()]));
    }

    #[cfg(unix)]
    fn collected_artifact(
        declaration: crate::model::wire::plan::ArtifactSpec,
        entries: &[(&str, MemberKind, &[u8])],
    ) -> CollectedArtifact {
        let mut spool = tempfile::NamedTempFile::new().unwrap();
        let mut members = Vec::new();
        for (path, kind, bytes) in entries {
            if *kind != MemberKind::Dir {
                spool.write_all(bytes).unwrap();
            }
            members.push(TransferMember {
                path: (*path).into(),
                kind: *kind,
                mode: 0o755,
                length: bytes.len() as u64,
                sha256: if *kind == MemberKind::Dir {
                    [0; 32]
                } else {
                    Sha256::digest(bytes).into()
                },
            });
        }
        CollectedArtifact {
            declaration,
            collection_kind: Some(
                if entries
                    .first()
                    .is_some_and(|(_, kind, _)| *kind == MemberKind::Dir)
                {
                    crate::runs::trial::ArtifactKind::Directory
                } else {
                    crate::runs::trial::ArtifactKind::File
                },
            ),
            outcome: ArtifactOutcome::Collected {
                payload: std::sync::Arc::new(crate::runs::trial::ArtifactPayload::fixture(
                    Rc::new(spool),
                    members,
                )),
            },
        }
    }

    #[cfg(unix)]
    fn artifact_spec(
        source: &str,
        destination: Option<&str>,
        exclude: &[&str],
    ) -> crate::model::wire::plan::ArtifactSpec {
        crate::model::wire::plan::ArtifactSpec::collected_for_service(
            source.into(),
            destination.map(str::to_owned),
            exclude.iter().map(|value| (*value).into()).collect(),
            crate::model::wire::plan::ComposeServiceName::main(),
        )
    }

    #[cfg(unix)]
    #[test]
    fn private_artifact_tree_persists_preselected_layout_empty_directories_and_real_links() {
        let trial = tempfile::tempdir().unwrap();
        let declaration = artifact_spec("/work/tree", Some("chosen/path"), &["cache", "*.tmp"]);
        let collected = collected_artifact(
            declaration,
            &[
                ("", MemberKind::Dir, b""),
                ("data", MemberKind::File, b"data"),
                ("empty", MemberKind::Dir, b""),
                ("link", MemberKind::Symlink, b"missing-\xff"),
            ],
        );
        let entries = write_declared_artifacts(trial.path(), &[collected]).unwrap();
        let root = trial.path().join("artifacts/chosen/path");
        assert_eq!(fs::read(root.join("data")).unwrap(), b"data");
        assert!(root.join("empty").is_dir());
        assert!(!root.join("cache").exists());
        assert!(!root.join("report.tmp").exists());
        use std::os::unix::ffi::OsStrExt;
        assert_eq!(
            fs::read_link(root.join("link"))
                .unwrap()
                .as_os_str()
                .as_bytes(),
            b"missing-\xff"
        );
        assert!(
            fs::symlink_metadata(root.join("link"))
                .unwrap()
                .is_symlink()
        );
        assert_eq!(entries[0]["status"], "ok");
        assert_eq!(entries[0]["trust"], "untrusted");
        let manifest: Value = serde_json::from_slice(
            &fs::read(trial.path().join("artifacts/manifest.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            manifest[0],
            serde_json::json!({ "source": "/work/tree", "destination": "artifacts/chosen/path",
            "type": "directory", "status": "ok", "service": "main", "exclude": ["cache", "*.tmp"] })
        );
        let inventory: Value = serde_json::from_slice(
            &fs::read(trial.path().join("artifact-inventory/000000.json")).unwrap(),
        )
        .unwrap();
        let members = inventory["members"].as_array().unwrap();
        assert_eq!(members.len(), 4);
        assert_eq!(members[3]["kind"], "symlink");
        assert_eq!(members[3]["storage"], "filesystem");
        assert_eq!(members[3]["path"], "link");
        assert_eq!(members[3]["length"], b"missing-\xff".len());
    }

    #[cfg(unix)]
    #[test]
    fn default_artifact_paths_mirror_full_source_and_same_source_can_recollect() {
        let trial = tempfile::tempdir().unwrap();
        let spec = artifact_spec("/work/log.eval", None, &[]);
        let first = collected_artifact(spec.clone(), &[("", MemberKind::File, b"old")]);
        let second = collected_artifact(spec, &[("", MemberKind::File, b"new")]);
        let missing = CollectedArtifact {
            declaration: artifact_spec("/work/missing", None, &[]),
            collection_kind: Some(crate::runs::trial::ArtifactKind::File),
            outcome: ArtifactOutcome::Unavailable,
        };
        let entries = write_declared_artifacts(trial.path(), &[first, second, missing]).unwrap();
        assert_eq!(
            fs::read(trial.path().join("artifacts/work/log.eval")).unwrap(),
            b"new"
        );
        assert_eq!(entries[0]["destination"], "artifacts/work/log.eval");
        assert_eq!(entries[0]["status"], "ok");
        assert_eq!(entries[1]["status"], "ok");
        assert_eq!(entries[2]["status"], "failed");
        assert!(!trial.path().join("artifacts/work/missing").exists());
    }

    #[cfg(unix)]
    #[test]
    fn private_artifact_spools_stream_and_check_length_hash_and_no_follow() {
        let trial = tempfile::tempdir().unwrap();
        let mut spool = tempfile::NamedTempFile::new().unwrap();
        let block = [0xabu8; 64 * 1024];
        let mut hash = Sha256::new();
        for _ in 0..33 {
            spool.write_all(&block).unwrap();
            hash.update(block);
        }
        let spool = Rc::new(spool);
        let length = block.len() as u64 * 33;
        let member = TransferMember {
            path: "".into(),
            kind: MemberKind::File,
            mode: 0o600,
            length,
            sha256: hash.finalize().into(),
        };
        let artifact = CollectedArtifact {
            declaration: artifact_spec("/source", Some("streamed"), &[]),
            collection_kind: Some(crate::runs::trial::ArtifactKind::File),
            outcome: ArtifactOutcome::Collected {
                payload: std::sync::Arc::new(crate::runs::trial::ArtifactPayload::fixture(
                    spool.clone(),
                    vec![member.clone()],
                )),
            },
        };
        let mut artifacts = vec![artifact];
        for (index, (length, sha256)) in [
            (length - 1, member.sha256),
            (length + 1, member.sha256),
            (length, [0; 32]),
        ]
        .into_iter()
        .enumerate()
        {
            artifacts.push(CollectedArtifact {
                declaration: artifact_spec("/source", Some(&format!("bad-{index}")), &[]),
                collection_kind: Some(crate::runs::trial::ArtifactKind::File),
                outcome: ArtifactOutcome::Collected {
                    payload: std::sync::Arc::new(crate::runs::trial::ArtifactPayload::fixture(
                        spool.clone(),
                        vec![TransferMember {
                            length,
                            sha256,
                            ..member.clone()
                        }],
                    )),
                },
            });
        }
        let entries = write_declared_artifacts(trial.path(), &artifacts).unwrap();
        assert_eq!(entries[0]["status"], "ok");
        assert!(entries[1..].iter().all(|entry| entry["status"] == "failed"));
        let mut actual = fs::File::open(trial.path().join("artifacts/streamed")).unwrap();
        let mut buffer = [0; 64 * 1024];
        for _ in 0..33 {
            actual.read_exact(&mut buffer).unwrap();
            assert_eq!(buffer, block);
        }
        for index in 0..3 {
            assert!(!trial.path().join(format!("artifacts/bad-{index}")).exists());
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let trial = tempfile::tempdir().unwrap();
            let outside = tempfile::tempdir().unwrap();
            let canary = outside.path().join("canary");
            fs::write(&canary, b"unchanged").unwrap();
            let alias = collected_artifact(
                artifact_spec("/source", Some("alias"), &[]),
                &[(
                    "",
                    MemberKind::Symlink,
                    outside.path().as_os_str().as_bytes(),
                )],
            );
            let child = collected_artifact(
                artifact_spec("/source", Some("alias/canary"), &[]),
                &[("", MemberKind::File, b"must not write")],
            );
            let entries = write_declared_artifacts(trial.path(), &[alias, child]).unwrap();
            assert_eq!(entries[0]["status"], "ok");
            assert_eq!(entries[1]["status"], "failed");
            assert_eq!(fs::read(canary).unwrap(), b"unchanged");
        }
    }

    #[cfg(unix)]
    #[test]
    fn private_writer_does_not_reinterpret_task_locale_exclusions() {
        let trial = tempfile::tempdir().unwrap();
        let artifact = collected_artifact(
            artifact_spec("/tree", Some("tree"), &["[[:alpha:]]"]),
            &[
                ("", MemberKind::Dir, b""),
                ("λ", MemberKind::File, b"selected by task tar"),
            ],
        );
        write_declared_artifacts(trial.path(), &[artifact]).unwrap();
        assert_eq!(
            fs::read(trial.path().join("artifacts/tree/λ")).unwrap(),
            b"selected by task tar"
        );
    }

    #[test]
    fn external_fields_report_missing_capture_and_null_counters() {
        let record = TrialRecord::failed_for_tests();
        let trial = tempfile::tempdir().unwrap();
        let fields = external_trial_fields(
            trial.path(),
            &record,
            Some(ExternalTerminalOutput {
                termination: ExternalTermination::Exited { code: 3 },
                received_bytes: 9,
                output: bytes::Bytes::from_static(b"out"),
                loss: None,
                settlement: None,
            }),
            "d",
            Vec::new(),
            ExternalCapture::default(),
        )
        .unwrap();
        assert_eq!(fields["capture"], "missing");
        assert_eq!(fields["model_metrics"], "absent");
        assert!(
            !fields.contains_key("counters"),
            "counters stay the null seed"
        );
        assert_eq!(
            fields["external_agent"]["termination"],
            serde_json::json!({ "kind": "exited", "code": 3 })
        );
        assert_eq!(fields["external_agent"]["output"], "agent/stdout.txt");
        assert!(fields["external_agent"]["output_observation"]["complete"].is_null());
        assert_eq!(
            fields["external_agent"]["output_observation"]["tail"],
            "unqualified"
        );
        assert_eq!(
            std::fs::read(trial.path().join("agent/stdout.txt")).unwrap(),
            b"out"
        );
    }

    /// The credential-reverse-ingress seam: a provider-bound bearer token is
    /// read from the host environment and delivered as a `SecretValue` under
    /// the provider's own container variable, never inlined into the public
    /// environment.
    #[test]
    fn the_provider_bearer_token_reaches_the_container_as_a_secret() {
        /// Serializes `set_var`/`remove_var` against other tests that mutate
        /// the process environment (the environment is process-global, so an
        /// unguarded write races the parallel test harness).
        static ENV_LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
        let _lock = ENV_LOCK
            .get_or_init(|| std::sync::Mutex::new(()))
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let config: EvalRunConfig = serde_json::from_value(serde_json::json!({
            "schema": "aiperf.eval/1",
            "dataset": {
                "kind": "harbor", "lock": "l.json",
                "repositories": { "https://e.invalid/t.git": "/srv/t" },
                "max_source_bytes": 1048576, "max_source_entries": 100,
                "tasks": ["t"]
            },
            "endpoint_profiles": {
                "p": { "urls": ["https://model.example/v1"], "model": "org/model", "streaming": true,
                       "bearer_token_env": "RixProviderUnitToken" }
            },
            "agent": { "kind": "external", "provider": "claude-code",
                       "limits": { "wall_time_seconds": 240.0 } },
            "sandbox": { "verifier_egress": "none" }
        }))
        .unwrap();
        config.validate().unwrap();
        // The host variable must be set for the secret to resolve. The write
        // is serialized by ENV_LOCK and the variable name is unique to this
        // test, so no concurrent test can observe it.
        // SAFETY: ENV_LOCK is held for the whole test, so no other test reads
        // the environment while this variable is set.
        unsafe { std::env::set_var("RixProviderUnitToken", "sk-ant-oat01-unit") };
        let (environment, secret) = resolve_provider_environment(&config).unwrap();
        assert!(
            !environment
                .values()
                .any(|value| value.contains("sk-ant-oat01-unit")),
            "the token never enters the public environment"
        );
        assert_eq!(
            secret.get("ANTHROPIC_AUTH_TOKEN").map(SecretValue::exposed),
            Some("sk-ant-oat01-unit"),
            "the bearer token reaches the container under ANTHROPIC_AUTH_TOKEN"
        );
        let mut codex = config;
        codex.agent.provider = Some(ExternalAgentProvider::Codex);
        let profile = codex.endpoint_profiles.get_mut("p").unwrap();
        profile.api_key_env = profile.bearer_token_env.take();
        let (environment, secret) = resolve_provider_environment(&codex).unwrap();
        assert!(!environment.contains_key("AIPERF_CODEX_AUTH_JSON"));
        assert!(!secret.contains_key("CODEX_API_KEY"));
        let auth: Value = serde_json::from_str(secret["AIPERF_CODEX_AUTH_JSON"].exposed()).unwrap();
        assert_eq!(auth["OPENAI_API_KEY"], secret["OPENAI_API_KEY"].exposed());
    }
    /// A command-only external agent validates with no endpoint profile; the
    /// provider resolvers refuse it with an error instead of reaching
    /// `EvalRunConfig::endpoint_profile`'s missing-profile invariant.
    #[test]
    fn provider_resolution_refuses_a_command_only_run_without_a_profile() {
        struct NoAuthority;
        impl EndpointSecretProvider for NoAuthority {
            fn resolve_for_endpoints(
                &self,
                _: &aiperf_workloads::agent::api::environment::EnvName,
                _: &[String],
            ) -> std::result::Result<
                SecretValue,
                crate::model::wire::execution_error::EvalExecutionError,
            > {
                Ok(SecretValue::new("unused-command-only-credential"))
            }
        }
        let config: EvalRunConfig = serde_json::from_value(serde_json::json!({
            "schema": "aiperf.eval/1",
            "dataset": {
                "kind": "harbor", "lock": "l.json",
                "repositories": { "https://e.invalid/t.git": "/srv/t" },
                "max_source_bytes": 1048576, "max_source_entries": 100,
                "tasks": ["t"]
            },
            "agent": { "kind": "external", "command": ["python3", "/environment/run.py"],
                       "limits": { "wall_time_seconds": 90.0 } },
            "sandbox": { "verifier_egress": "none", "verify": "in_place" }
        }))
        .unwrap();
        config.validate().unwrap();
        assert!(config.endpoint_profiles.is_empty());
        assert!(resolve_provider_invocation(&config).is_err());
        assert!(resolve_provider_environment(&config).is_err());
        assert!(resolve_provider_environment_from_authority(&config, &NoAuthority).is_err());
        assert!(provider_definition_digest(&config).is_err());
    }

    /// The detached-controller seam: the installed provider's real credential
    /// comes from the admitted controller authority, under the provider's own
    /// container variable, and the authority sees the endpoint's complete
    /// destination set. Nothing lands in the public environment.
    #[test]
    fn controller_authority_delivers_the_real_provider_credential() {
        struct RecordingAuthority(std::sync::Mutex<Vec<(String, Vec<String>)>>);
        impl EndpointSecretProvider for RecordingAuthority {
            fn resolve_for_endpoints(
                &self,
                name: &aiperf_workloads::agent::api::environment::EnvName,
                destinations: &[String],
            ) -> std::result::Result<
                SecretValue,
                crate::model::wire::execution_error::EvalExecutionError,
            > {
                self.0
                    .lock()
                    .unwrap()
                    .push((name.clone(), destinations.to_vec()));
                Ok(SecretValue::new(format!("real-{name}")))
            }
        }
        let mut config: EvalRunConfig = serde_json::from_value(serde_json::json!({
            "schema": "aiperf.eval/1",
            "dataset": {
                "kind": "harbor", "lock": "l.json",
                "repositories": { "https://e.invalid/t.git": "/srv/t" },
                "max_source_bytes": 1048576, "max_source_entries": 100,
                "tasks": ["t"]
            },
            "endpoint_profiles": {
                "p": { "type": "messages",
                       "urls": ["https://model.example/v1"],
                       "model": "org/model", "streaming": true,
                       "api_key_env": "RixAuthorityUnitKey" }
            },
            "agent": { "kind": "external", "provider": "claude-code",
                       "limits": { "wall_time_seconds": 240.0 } },
            "sandbox": { "verifier_egress": "none" }
        }))
        .unwrap();
        config.validate().unwrap();
        // An installed provider takes exactly one base URL, so the profile's
        // declared destination set is that one URL: the authority must be
        // asked for exactly it, never a narrowed or rewritten route.
        let expected = config.endpoint_profile().1.urls.clone();
        let authority = RecordingAuthority(Default::default());
        let (environment, secret) =
            resolve_provider_environment_from_authority(&config, &authority).unwrap();
        assert_eq!(
            secret.get("ANTHROPIC_API_KEY").map(SecretValue::exposed),
            Some("real-RixAuthorityUnitKey"),
            "the real credential reaches the provider's own container variable"
        );
        assert!(
            !environment
                .values()
                .any(|value| value.contains("real-RixAuthorityUnitKey")),
            "the credential never enters the public environment"
        );
        assert!(!environment.contains_key("ANTHROPIC_API_KEY"));
        let observed = authority.0.lock().unwrap();
        assert_eq!(observed.len(), 1);
        assert_eq!(observed[0].0, "RixAuthorityUnitKey");
        assert_eq!(
            observed[0].1, expected,
            "one resolution covers every configured destination"
        );
        drop(observed);

        // A resolved-but-empty credential is refused rather than delivered as
        // an empty variable the CLI would treat as keyless.
        struct EmptyAuthority;
        impl EndpointSecretProvider for EmptyAuthority {
            fn resolve_for_endpoints(
                &self,
                _: &aiperf_workloads::agent::api::environment::EnvName,
                _: &[String],
            ) -> std::result::Result<
                SecretValue,
                crate::model::wire::execution_error::EvalExecutionError,
            > {
                Ok(SecretValue::new("   "))
            }
        }
        assert!(resolve_provider_environment_from_authority(&config, &EmptyAuthority).is_err());

        // Codex's direct provider writes `auth.json` from the carrier, so the
        // same resolved value is projected into the JSON shape it reads.
        config.agent.provider = Some(ExternalAgentProvider::Codex);
        config.endpoint_profiles.get_mut("p").unwrap().endpoint_id = "responses".into();
        let authority = RecordingAuthority(Default::default());
        let (environment, secret) =
            resolve_provider_environment_from_authority(&config, &authority).unwrap();
        assert!(!environment.contains_key("AIPERF_CODEX_AUTH_JSON"));
        let auth: Value = serde_json::from_str(secret["AIPERF_CODEX_AUTH_JSON"].exposed()).unwrap();
        assert_eq!(
            auth["OPENAI_API_KEY"],
            serde_json::json!("real-RixAuthorityUnitKey")
        );
    }

    #[cfg(unix)]
    #[test]
    fn derived_attempt_directory_refuses_final_alias() {
        let root = tempfile::tempdir().unwrap();
        let foreign = tempfile::tempdir().unwrap();
        let trial_dir = root.path().join("trial");
        std::os::unix::fs::symlink(foreign.path(), &trial_dir).unwrap();
        assert!(aiperf_core::fsio::artifact_file::open_directory_no_follow(&trial_dir).is_err());
        assert_eq!(std::fs::read_dir(foreign.path()).unwrap().count(), 0);
    }
}
