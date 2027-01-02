// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Installed-provider preparation and invocation on the original activated runtime.

use std::{
    rc::Rc,
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};

use crate::execution::environment::external_command::ExternalCommandOutcome;
use crate::execution::{
    Deadline,
    task_runtime::{
        CommandOutputSpool, PreparedPrivateRoot, PrivateRootArchive, TaskCaptureError,
        TaskCommandSession, TaskRuntime,
    },
};
use crate::model::wire::task::protocol::{CommandOutputLoss, CommandPurpose, InstallRequest};
use crate::model::wire::task::runtime::{
    CommandObservation, CommandState, SettlementCause, TaskRuntimeError,
};
use aiperf_core::clock::Clock;
use aiperf_core::clock::ClockDeadline;
use aiperf_core::model::agent::cancel::CancelSource;
use aiperf_core::model::agent::limits::AgentCounters;
use aiperf_core::model::agent::limits::AgentLimitKind;
use aiperf_core::model::agent::limits::AgentTimeLedger;
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::agent::trajectory::AgentOutcome;
use aiperf_workloads::agent::api::cancel::CancelLatch;

use super::public_output::PublicOutputKind;
use archive::{
    ProviderArchiveError, ProviderArchiveFailure, ProviderArchiveObservations,
    ProviderArchiveSelection, ProviderArchiveSelectionObservation, ProviderArchiveSink,
    ProviderOutputObservation,
};

/// Native archive selection, observation and original publication-sink contracts.
pub mod archive;

#[cfg(test)]
mod tests;

static NEXT_ROOT: AtomicU64 = AtomicU64::new(0);
const OPERATION_WAIT: Duration = Duration::from_secs(30);
const CLEAR_CARRIERS: &str = "unset AIPERF_CODEX_CONFIG AIPERF_CODEX_AUTH_JSON AIPERF_CLAUDE_MCP_CONFIG AIPERF_CODEX_MCP_CONFIG AIPERF_PI_MODELS_JSON AIPERF_PI_MCP_CONFIG AIPERF_SKILLS_DIR; ";

/// Structurally separate preparation and CLI scripts, never split from rendered argv.
/// This template contains no runtime authority or resolved credential values.
#[derive(Debug, PartialEq, Eq)]
pub struct InvocationTemplate {
    pub(super) bootstrap: String,
    pub(super) argv: Vec<String>,
    pub(super) assignments: String,
    pub(super) archive_selections: Vec<ProviderArchiveSelection>,
    pub(super) output_name: &'static str,
    pub(super) output_kind: PublicOutputKind,
}

/// An actual pre-CLI failure, separate from any genuinely returned CLI outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProviderRunFailure {
    /// Original runtime/admission/transport/integrity or uncertain settlement fault.
    Runtime(TaskRuntimeError),
    /// The trusted preparation command actually exited unsuccessfully.
    Setup,
    /// Only the original Agent allowance expired with proven no-start/settlement.
    AgentTimeout,
    /// Actual caller cancellation, after settling any admitted command.
    Cancelled(CancelSource),
}
impl std::fmt::Display for ProviderRunFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Runtime(error) => write!(f, "installed provider runtime: {error}"),
            Self::Setup => {
                f.write_str("installed provider preparation failed before CLI invocation")
            }
            Self::AgentTimeout => {
                f.write_str("original Agent allowance expired during provider preparation")
            }
            Self::Cancelled(_) => f.write_str("installed provider invocation cancelled"),
        }
    }
}
impl std::error::Error for ProviderRunFailure {}
impl From<TaskRuntimeError> for ProviderRunFailure {
    fn from(error: TaskRuntimeError) -> Self {
        Self::Runtime(error)
    }
}
impl ProviderRunFailure {
    /// Preserve absent native outcome and original failure provenance at the lifecycle seam.
    pub fn into_agent_phase(self) -> crate::runs::trial::AgentPhaseOutcome {
        match self {
            Self::Runtime(error) => crate::runs::trial::AgentPhaseOutcome::RuntimeFailure(error),
            Self::AgentTimeout => crate::runs::trial::AgentPhaseOutcome::OrdinaryFailure {
                failure: crate::model::wire::trial::record::OrdinaryAgentFailure {
                    kind: crate::model::wire::trial::record::OrdinaryAgentFailureKind::Timeout,
                    failure: crate::model::wire::trial::record::StageFailure {
                        stage: crate::model::wire::trial::stage::TrialStage::Agent,
                        reason: self.to_string(),
                        admission: None,
                    },
                },
                outcome: None,
            },
            Self::Setup => crate::runs::trial::AgentPhaseOutcome::ExecutionFailure(Box::new(
                crate::model::wire::execution_error::EvalExecutionError::ProcessFailure(
                    self.to_string(),
                ),
            )),
            Self::Cancelled(_) => crate::runs::trial::AgentPhaseOutcome::ExecutionFailure(
                Box::new(crate::model::wire::execution_error::EvalExecutionError::Cancelled),
            ),
        }
    }
}

// Move-only, private and bound to the actual original runtime. Neither path nor
// receipt data can construct it, select another runtime or replay its invocation.
struct PreparedInvocation {
    runtime: Rc<TaskRuntime>,
    argv: Vec<String>,
}

impl InvocationTemplate {
    /// Public definition data for stable agent identity, not prepared execution authority.
    pub fn definition(&self) -> Vec<String> {
        let mut definition = vec![self.bootstrap.clone(), self.assignments.clone()];
        definition.extend(self.argv.iter().cloned());
        definition.push(format!("output:{}", self.output_name));
        definition.extend(
            self.archive_selections
                .iter()
                .map(|selection| format!("{}:{}", selection.source, selection.destination)),
        );
        definition
    }

    /// Shell-only rendering controls. This deliberately supplies no runtime,
    /// freshness receipt, deadline or startup authority and is never a product path.
    #[cfg(all(test, unix))]
    pub(crate) fn shell_fixture(&self) -> String {
        format!(
            "if [ -n \"${{AIPERF_PROVIDER_FIXTURE_ROOT:-}}\" ]; then AIPERF_PROVIDER_ROOT=\"$AIPERF_PROVIDER_FIXTURE_ROOT\"; else AIPERF_PROVIDER_ROOT=\"$(mktemp -d /tmp/aiperf-provider-fixture.XXXXXX)\" || exit $?; fi; export AIPERF_PROVIDER_ROOT; {}{}\nstatus=$?; [ \"$status\" = 0 ] || exit \"$status\"; {CLEAR_CARRIERS}{}",
            self.assignments, self.bootstrap, self.argv[2]
        )
    }

    /// Bind only the actual original runtime passed to the trusted Agent callback.
    /// The caller retains this owner across run failure and post-quiescence archival.
    pub fn bind(self, runtime: Rc<TaskRuntime>) -> ProviderInvocation {
        ProviderInvocation {
            archive_selections: self.archive_selections.clone(),
            output_name: self.output_name,
            output_kind: self.output_kind,
            cli_output: None,
            cli_observation: None,
            retained_archives: Vec::new(),
            template: Some(self),
            runtime,
            root: None,
            has_settled_resources: false,
            resources_retired: false,
        }
    }
}

/// Original mutable invocation/root owner retained in the same application Session
/// through Agent completion, native archival and qualified full-root retirement.
pub struct ProviderInvocation {
    runtime: Rc<TaskRuntime>,
    template: Option<InvocationTemplate>,
    root: Option<PreparedPrivateRoot>,
    archive_selections: Vec<ProviderArchiveSelection>,
    output_name: &'static str,
    output_kind: PublicOutputKind,
    cli_output: Option<Result<CommandOutputSpool, TaskCaptureError>>,
    cli_observation: Option<ProviderCliObservation>,
    // Original RAW history and private source provenance stay with this Session,
    // never with the public-projection sink. A later original destination still
    // has to authorize restoration and select the actual provider mode.
    retained_archives: Vec<(ProviderArchiveSelection, PrivateRootArchive)>,
    has_settled_resources: bool,
    resources_retired: bool,
}

/// Descriptive original CLI facts only, never an AgentOutcome or runtime authority.
/// Constructed solely after original terminal/status/identity qualification.
pub(crate) struct ProviderCliObservation {
    /// Already protected received diagnostics and authentic command state.
    pub(crate) diagnostic: CommandObservation,
    /// Protected stream loss, independent of optional private spool availability.
    pub(crate) loss: CommandOutputLoss,
}

impl ProviderInvocation {
    /// Qualified original CLI facts retained even when cancellation returns no outcome.
    pub(crate) fn cli_observation(&self) -> Option<&ProviderCliObservation> {
        self.cli_observation.as_ref()
    }

    /// Move original RAW captures only after genuine original-root retirement.
    /// Private source provenance creates no destination runtime, prepared root,
    /// selected continuation mode or credential delivery authority.
    #[cfg(any(test, feature = "test-util"))]
    pub fn take_native_archives(
        &mut self,
    ) -> Result<Vec<(ProviderArchiveSelection, PrivateRootArchive)>, TaskRuntimeError> {
        if !self.resources_retired {
            return Err(TaskRuntimeError::Phase);
        }
        Ok(std::mem::take(&mut self.retained_archives))
    }

    /// Prepare and execute once under the original Agent identity, network,
    /// capture lease, cancellation and absolute allowance. Untimed stays untimed.
    pub async fn run(
        &mut self,
        clock: &Rc<dyn Clock>,
        cancellation: &CancelLatch,
    ) -> Result<ExternalCommandOutcome, ProviderRunFailure> {
        if self.has_settled_resources {
            return Err(TaskRuntimeError::Phase.into());
        }
        let template = self.template.take().ok_or(TaskRuntimeError::Phase)?;
        let runtime = self.runtime.clone();
        let started = clock.now_ns();
        let cli = template.argv.get(2).ok_or(TaskRuntimeError::Admission)?;
        let allowance = runtime.agent_allowance()?;
        check_before_start(&runtime, allowance.as_ref(), cancellation)?;
        let owner = runtime.command_context()?;
        // The name is only destination data. Exclusive helper publication, not
        // PID/counter uniqueness, establishes a create-new private root.
        let root = format!(
            "/tmp/aiperf-provider-{}-{}",
            std::process::id(),
            NEXT_ROOT.fetch_add(1, Ordering::Relaxed)
        );
        let install = InstallRequest {
            root: root.clone(),
            uid: owner.uid,
            gid: owner.gid,
            members: Vec::new(),
            replace_directories: Vec::new(),
        };
        let admission = transfer_deadline(clock, allowance.as_ref());
        let prepared_root = tokio::select! {
            biased;
            () = cancellation.cancelled() => return Err(cancelled(cancellation)),
            result = runtime.prepare_private_root(install, Box::new(tokio::io::empty()), &admission) => result?,
        };
        let matches_original =
            prepared_root.identity() == &runtime.identity() && prepared_root.path() == root;
        // Retain the actual live owner before any further await or failure return.
        self.root = Some(prepared_root);
        if !matches_original {
            return Err(TaskRuntimeError::Identity.into());
        }
        let prefix = format!(
            "export AIPERF_PROVIDER_ROOT={}; {}",
            crate::capture::shell::shell_quote(&root),
            template.assignments
        );
        let bootstrap = vec![
            "sh".into(),
            "-c".into(),
            format!("{prefix}{}", template.bootstrap),
        ];
        let original_root = self.root.as_ref().ok_or(TaskRuntimeError::Uncertain)?;
        let (bootstrap_observed, _) = execute(
            &runtime,
            original_root,
            bootstrap,
            clock,
            cancellation,
            None,
            None,
        )
        .await?;
        let prepared = match bootstrap_observed.state {
            CommandState::Exited { exit_code: 0 } => PreparedInvocation {
                runtime,
                argv: vec![
                    "sh".into(),
                    "-c".into(),
                    format!("{prefix}{CLEAR_CARRIERS}exec 2>&1; {cli}"),
                ],
            },
            CommandState::Exited { .. } => return Err(ProviderRunFailure::Setup),
            CommandState::Settled {
                cause: SettlementCause::Deadline,
                ..
            } => return Err(ProviderRunFailure::AgentTimeout),
            CommandState::Settled { .. } | CommandState::Running => {
                return Err(TaskRuntimeError::Uncertain.into());
            }
        };
        // No AgentOutcome exists until the actual CLI command starts and settles.
        let (observed, output_loss) = execute(
            &prepared.runtime,
            original_root,
            prepared.argv,
            clock,
            cancellation,
            Some(&mut self.cli_output),
            Some(&mut self.cli_observation),
        )
        .await?;
        let termination = match observed.state {
            CommandState::Exited { exit_code } => {
                crate::model::wire::external_agent::ExternalTermination::Exited { code: exit_code }
            }
            CommandState::Settled {
                cause: SettlementCause::Deadline,
                ..
            } => crate::model::wire::external_agent::ExternalTermination::WallTime,
            CommandState::Settled { .. } | CommandState::Running => {
                return Err(TaskRuntimeError::Uncertain.into());
            }
        };
        let stop = match termination {
            crate::model::wire::external_agent::ExternalTermination::Exited { .. } => {
                AgentStopReason::Submitted
            }
            _ => AgentStopReason::Limit {
                limit: AgentLimitKind::WallTime,
            },
        };
        let mut output = observed.stdout;
        output.extend(observed.stderr);
        Ok(ExternalCommandOutcome {
            outcome: AgentOutcome {
                stop,
                counters: AgentCounters::default(),
                ledger: AgentTimeLedger {
                    wall_time_ns: u64::try_from(clock.now_ns().saturating_sub(started))
                        .unwrap_or(0),
                    ..Default::default()
                },
                trajectory: None,
                submit_call: None,
                child_fault: None,
            },
            termination,
            output_bytes: observed.raw_output_bytes,
            output_loss: Some(output_loss),
            output: output.into(),
        })
    }

    /// Preserve native data through the original sink, then retire the entire
    /// credential root on its still-live original helper. These are collection
    /// and cleanup transfers, not another Agent command or restarted allowance.
    pub async fn settle_quiesced_resources(
        &mut self,
        sink: &mut impl ProviderArchiveSink,
        clock: &Rc<dyn Clock>,
    ) -> Result<ProviderArchiveObservations, ProviderArchiveFailure> {
        let mut observations = ProviderArchiveObservations::default();
        if self.has_settled_resources {
            return Err(ProviderArchiveFailure {
                capture: Some(ProviderArchiveError::Source(TaskRuntimeError::Phase)),
                retirement: None,
                observations: Box::new(observations),
            });
        }
        self.has_settled_resources = true;
        let Some(mut root) = self.root.take() else {
            return Ok(observations);
        };
        // Reuse the task archive transfer's existing collection bound, not an
        // Agent lifetime. All selections share this one collection deadline.
        let archive_deadline = Deadline::from_timeout(clock.clone(), Duration::from_secs(600));
        let mut capture: Option<ProviderArchiveError> = None;
        // Retain every required original RAW snapshot before optional public work.
        let first_archive = self.retained_archives.len();
        for selection in &self.archive_selections {
            if capture.is_some_and(|error| !error.is_optional_public_loss()) {
                break;
            }
            match self
                .runtime
                .archive_private_root(
                    &mut root,
                    vec![selection.source.to_owned()],
                    &archive_deadline,
                )
                .await
            {
                Ok(snapshot) => {
                    observations
                        .selections
                        .push(ProviderArchiveSelectionObservation {
                            selection: *selection,
                            members: snapshot.members.len() as u64,
                            bytes: snapshot.members.iter().map(|item| item.member.length).sum(),
                            raw_links: snapshot
                                .members
                                .iter()
                                .filter(|item| {
                                    item.member.kind
                                        == crate::model::wire::task::protocol::MemberKind::Symlink
                                })
                                .count() as u64,
                            missing_paths: snapshot.missing_paths.clone(),
                            omitted_paths: snapshot.omitted_paths.clone(),
                        });
                    self.retained_archives.push((*selection, snapshot));
                }
                Err(error) => {
                    let error = ProviderArchiveError::from(error);
                    if error == ProviderArchiveError::Unavailable {
                        observations.unavailable_sources.push(selection.source);
                    }
                    retain_archive_failure(&mut capture, error);
                }
            }
        }
        if let Some(output) = self.cli_output.as_ref() {
            let result = match output {
                Ok(output) if output.settlement().identity() == &self.runtime.identity() => {
                    let observation = ProviderOutputObservation {
                        name: self.output_name,
                        bytes: output.length(),
                        includes_stderr: output.includes_stderr(),
                        loss: output.output_loss(),
                    };
                    if output.is_complete() {
                        observations.output = Some(observation);
                        sink.preserve_output(self.output_kind, self.output_name, output)
                            .await
                    } else {
                        observations.incomplete_output = Some(observation);
                        Ok(())
                    }
                }
                Ok(_) => Err(ProviderArchiveError::Source(TaskRuntimeError::Identity)),
                Err(error) => Err((*error).into()),
            };
            if let Err(error) = result {
                if error == ProviderArchiveError::Unavailable {
                    observations.unavailable_sources.push(self.output_name);
                } else if error == ProviderArchiveError::PublicArtifact {
                    observations.public_artifact_failures.push(self.output_name);
                }
                retain_archive_failure(&mut capture, error);
            }
        }
        for (selection, snapshot) in &self.retained_archives[first_archive..] {
            if capture.is_some_and(|error| !error.is_optional_public_loss()) {
                break;
            }
            if let Err(error) = sink.preserve(selection, snapshot).await {
                if error == ProviderArchiveError::Unavailable {
                    observations.unavailable_sources.push(selection.source);
                } else if error == ProviderArchiveError::PublicArtifact {
                    observations.public_artifact_failures.push(selection.source);
                }
                retain_archive_failure(&mut capture, error);
            }
        }
        // Capture failure never silently skips original retirement. Its separate
        // bounded cleanup transfer remains available after Agent/collection expiry.
        let retirement_deadline = Deadline::from_timeout(clock.clone(), Duration::from_secs(60));
        let retirement = self
            .runtime
            .retire_private_root(root, &retirement_deadline)
            .await
            .err();
        self.resources_retired = retirement.is_none();
        if retirement.is_none()
            && capture.is_none_or(ProviderArchiveError::is_optional_public_loss)
            && let Err(error) = sink.finish(&observations).await
        {
            if error == ProviderArchiveError::PublicArtifact {
                observations.public_artifact_failures.push("publication");
            } else if error == ProviderArchiveError::Unavailable {
                observations.unavailable_sources.push("publication");
            }
            retain_archive_failure(&mut capture, error);
        }
        if capture.is_some() || retirement.is_some() {
            Err(ProviderArchiveFailure {
                capture,
                retirement,
                observations: Box::new(observations),
            })
        } else {
            Ok(observations)
        }
    }
}

fn retain_archive_failure(current: &mut Option<ProviderArchiveError>, error: ProviderArchiveError) {
    if current.is_none_or(ProviderArchiveError::is_optional_public_loss) {
        *current = Some(error);
    }
}

fn cancelled(cancellation: &CancelLatch) -> ProviderRunFailure {
    match cancellation.source() {
        Some(source) => ProviderRunFailure::Cancelled(source),
        None => ProviderRunFailure::Runtime(TaskRuntimeError::Uncertain),
    }
}

fn check_before_start(
    runtime: &TaskRuntime,
    allowance: Option<&ClockDeadline>,
    cancellation: &CancelLatch,
) -> Result<(), ProviderRunFailure> {
    if cancellation.source().is_some() {
        return Err(cancelled(cancellation));
    }
    runtime.agent_allowance()?;
    if allowance.is_some_and(|deadline| deadline.remaining_ns().is_none()) {
        return if runtime.has_live_command() {
            Err(TaskRuntimeError::Uncertain.into())
        } else {
            Err(ProviderRunFailure::AgentTimeout)
        };
    }
    Ok(())
}

fn transfer_deadline(clock: &Rc<dyn Clock>, allowance: Option<&ClockDeadline>) -> Deadline {
    match allowance {
        Some(allowance) => Deadline::from_started(
            allowance.clock().clone(),
            crate::model::wire::execution_error::EvalExecutionPhase::Agent,
            allowance.started_ns(),
            Duration::from_nanos(allowance.timeout_ns()),
        ),
        None => Deadline::from_timeout(clock.clone(), OPERATION_WAIT),
    }
}

async fn settle_cancelled_output(
    session: &mut TaskCommandSession,
    output: Option<&mut Option<Result<CommandOutputSpool, TaskCaptureError>>>,
    observation: Option<&mut Option<ProviderCliObservation>>,
) -> Result<(), TaskRuntimeError> {
    let settled = session.settle(OPERATION_WAIT).await;
    // Stop can race the protected Started handshake. Inspect the original record
    // after settlement, never infer invocation from admission or an exit code.
    let diagnostic = if session.has_started() && settled.is_ok() && observation.is_some() {
        Some(session.observe_diagnostic(Duration::ZERO).await)
    } else {
        None
    };
    if session.has_started()
        && let Some(slot) = output
    {
        *slot = Some(match &settled {
            Ok(_) => session.take_output_spool().await,
            Err(error) => Err((*error).into()),
        });
    }
    let settled = settled?;
    if let (Some(slot), Some(diagnostic)) = (observation, diagnostic) {
        *slot = Some(ProviderCliObservation {
            diagnostic: diagnostic?,
            loss: settled.output_loss(),
        });
    }
    Ok(())
}

async fn execute(
    runtime: &Rc<TaskRuntime>,
    root: &PreparedPrivateRoot,
    argv: Vec<String>,
    clock: &Rc<dyn Clock>,
    cancellation: &CancelLatch,
    mut output: Option<&mut Option<Result<CommandOutputSpool, TaskCaptureError>>>,
    mut observation: Option<&mut Option<ProviderCliObservation>>,
) -> Result<(CommandObservation, CommandOutputLoss), ProviderRunFailure> {
    let allowance = runtime.agent_allowance()?;
    check_before_start(runtime, allowance.as_ref(), cancellation)?;
    let command = runtime.command(CommandPurpose::Agent, argv)?;
    // No authored command lifetime: Deadline settlement can only be the
    // original Agent allowance, never an observation/admission timer.
    let admission = Deadline::from_timeout(clock.clone(), OPERATION_WAIT);
    let previous_command = runtime
        .active_session()
        .map(|session| session.command_id().to_owned());
    let start = if output.is_some() {
        runtime.start_agent_output_with_private_root(root, command, &admission)
    } else {
        runtime.start_with_private_root(root, command, &admission)
    };
    let started = tokio::select! {
        biased;
        () = cancellation.cancelled() => {
            if let Some(mut session) = runtime.active_session().filter(|session| {
                previous_command.as_deref() != Some(session.command_id())
            }) {
                settle_cancelled_output(&mut session, output.as_deref_mut(), observation.as_deref_mut()).await?;
            }
            return Err(cancelled(cancellation));
        },
        result = start => result,
    };
    let mut session = match started {
        Ok(session) => session,
        Err(TaskRuntimeError::NotStartedDeadline)
            if allowance
                .as_ref()
                .is_some_and(|deadline| deadline.remaining_ns().is_none())
                && !runtime.has_live_command() =>
        {
            return Err(ProviderRunFailure::AgentTimeout);
        }
        Err(error) => return Err(error.into()),
    };
    loop {
        let observed = tokio::select! {
            biased;
            () = cancellation.cancelled() => {
                settle_cancelled_output(&mut session, output.as_deref_mut(), observation.as_deref_mut()).await?;
                return Err(cancelled(cancellation));
            },
            observed = session.observe_diagnostic(OPERATION_WAIT) => observed?,
        };
        if observed.state != CommandState::Running {
            let settlement = session.wait_terminal(OPERATION_WAIT).await?;
            if let Some(slot) = observation.as_mut() {
                **slot = Some(ProviderCliObservation {
                    diagnostic: observed.clone(),
                    loss: settlement.output_loss(),
                });
            }
            if let Some(slot) = output.as_mut() {
                **slot = Some(session.take_output_spool().await);
            }
            return Ok((observed, settlement.output_loss()));
        }
    }
}
