// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The agent loop's tool dispatch into one sealed Docker task container.
//!
//! [`SandboxToolDispatcher`] implements the agent-api
//! [`ToolDispatcher`] by harvesting
//! the merged per-call command authority: every call
//! first stages its payload into the container by file handoff (`docker cp`
//! of a host-side temporary file to a generation-specific path for native
//! calls, or a fixed path for the terminal-only launcher), then issues
//! [`DockerRuntime::start_command_session_async`] with a
//! [`DockerExecRequest`] of exactly `["/bin/sh", "-lc", <bootstrap>]` in
//! [`EvalExecutionPhase::Agent`]. The bootstrap is a fixed string that reads
//! the staged payload: the payload never travels as
//! an argv word, so no kernel per-argument limit bounds a legitimate command
//! or edit (Harbor bf991e49 pastes through tmux buffers with no
//! keystroke ceiling), and no payload byte is ever shell-interpreted.
//!
//! Termination mapping:
//!
//! - Native command observation waits return `Running`, never kill the
//!   command, and retain its continuously-drained supervisor for `bash_poll`.
//!   The profile environment removes the container when it closes.
//! - The explicit, non-catalogued external-agent terminal launcher retains
//!   hard deadlines: only proven termination produces `TimedOut`/exit 124.
//!   Its callers (the external agent runner and the oracle) request the
//!   command window `COMMAND_TERMINATION_RESERVE` before the trial's
//!   wall/budget stop, so the bounded proven termination completes — the
//!   container kept — before the stop can interrupt the exec (an interrupted
//!   exec's cancellation cleanup removes the container and loses the
//!   trial's work). With less than `MIN_COMMAND_WINDOW` of window the
//!   command never starts and the trial records its wall limit intact.
//! - An authored exit 124/137 is `ToolTermination::Exited`, never `TimedOut`.
//! - Unproven termination, failed admission, or malformed private framing
//!   removes the exact container (`EvalExecutionError::TerminalUncertainty`)
//!   and maps to `ToolTermination::SandboxLost`, which eval classifies as
//!   `InfrastructureFailed{ContainerLost}`.
//! - On `ToolCallContext.stop` the dispatcher drops the exec future; the
//!   authority's `kill_on_drop` client and the retained cleanup fence reap
//!   it, and the call is `ToolTermination::Interrupted`.
//!
//! The runner validates tool arguments against the preset schema before
//! dispatch, so a malformed argument payload here is a harness protocol
//! violation; the dispatcher fails closed (`SandboxLost`, fixed content-free
//! message) rather than fabricate an observation for a command that never
//! ran.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, VecDeque};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use aiperf_core::clock::Clock;
use aiperf_core::model::agent::tool::ToolCall;
use aiperf_core::model::agent::tool::ToolOutcome;
use aiperf_core::model::agent::tool::ToolTermination;
use aiperf_workloads::agent::api::tool::ToolCallContext;
use aiperf_workloads::agent::api::tool::ToolDispatcher;
use async_trait::async_trait;
use bytes::Bytes;

use crate::execution::Deadline;
use crate::execution::contracts::execution::{
    DockerCommandCleanupFence, DockerCommandObservation, DockerCommandSession, DockerCopyRequest,
    DockerExecRequest, DockerRuntime,
};
use crate::execution::environment::observation_window::{
    command_observation_window, parse_bash_args,
};
use crate::execution::environment::sandbox_commands::{
    FIXED_COMMAND_ENVIRONMENT, MIN_COMMAND_WINDOW, STAGED_PAYLOAD_PATH, TERMINAL_BASH_TOOL,
    label_line, merge_streams_bounded, polled_body, polled_termination, staged_tool_command,
    staged_tool_command_at,
};
use crate::model::wire::execution_error::{EvalExecutionError, EvalExecutionPhase};
use aiperf_workloads::agent::api::environment::{EnvName, SecretValue};

use crate::docker::TERMINAL_DOCKER_CLEANUP_NS;
use crate::docker::environment_docker::agent_environment::LifecycleExec;

/// Construction inputs for [`SandboxToolDispatcher`].
pub(crate) struct SandboxToolDispatcherConfig {
    /// The exact task container every command executes in.
    pub container: String,
    /// The provider-managed network lease the container was created with.
    pub network_lease: String,
    /// The absolute in-container working directory for every command.
    pub workdir: String,
    /// The container user for every command, when the task declares one.
    pub user: Option<String>,
    /// Task-authored public environment, overridden by the fixed command
    /// environment on any key collision.
    pub environment: BTreeMap<EnvName, String>,
    /// Secret environment delivered to every command through the Docker
    /// secret seam and redacted from retained output (the external-agent
    /// provider's model credential).
    pub secret_environment: BTreeMap<EnvName, SecretValue>,
    /// The observation byte bound: merged output is kept as a head and tail
    /// within this budget, UTF-8 boundary respecting. The preset's renderer
    /// presents the truncation; the dispatcher only bounds and reports the
    /// pre-truncation size in `raw_output_bytes`.
    pub max_observation_bytes: usize,
    /// The trial's agent-budget deadline, started by the caller before the
    /// environment opened; `None` leaves a command's own timeout as the only
    /// deadline.
    pub agent_deadline: Option<Deadline>,
    /// Runs the staged-payload host write + `docker cp` off the worker's
    /// LocalSet on the CLI path, inline over the injected provider in tests.
    pub lifecycle: LifecycleExec,
}

struct ActiveCommand {
    id: u64,
    session: RefCell<Option<Box<dyn DockerCommandSession>>>,
    observation: RefCell<Option<DockerCommandObservation>>,
    available: tokio::sync::Notify,
    is_abandoned: Cell<bool>,
    /// Whether the model has already been shown this command's terminal
    /// result. A poll reports live commands plus settled-but-undelivered ones,
    /// so a settled sibling is delivered exactly once and never re-reported
    /// as current.
    is_delivered: Cell<bool>,
}

impl ActiveCommand {
    fn is_live(&self) -> bool {
        !matches!(
            *self.observation.borrow(),
            Some(DockerCommandObservation::Exited { .. })
        )
    }
}

/// Owns one generation's handle outside the RefCell across awaits. Its pool
/// reservation stays occupied; cancellation restores only that generation, so
/// concurrent interrupted calls never replace each other's supervision.
struct ActiveCommandGuard<'a> {
    slot: &'a RefCell<Vec<Rc<ActiveCommand>>>,
    command: Rc<ActiveCommand>,
    session: Option<Box<dyn DockerCommandSession>>,
}

impl<'a> ActiveCommandGuard<'a> {
    fn take(slot: &'a RefCell<Vec<Rc<ActiveCommand>>>, command: Rc<ActiveCommand>) -> Option<Self> {
        let session = command.session.borrow_mut().take()?;
        Some(Self {
            slot,
            command,
            session: Some(session),
        })
    }
}

impl Drop for ActiveCommandGuard<'_> {
    fn drop(&mut self) {
        if let Some(session) = self.session.take() {
            *self.command.session.borrow_mut() = Some(session);
        } else {
            // Admission never produced a session. Release only its own
            // reservation, including when staging was cancelled. Polls that
            // already captured it see interruption, not fabricated identity loss.
            self.command.is_abandoned.set(true);
            self.slot
                .borrow_mut()
                .retain(|command| command.id != self.command.id);
        }
        self.command.available.notify_waiters();
    }
}

/// Dispatches native tools with retained supervision and explicit terminal-only
/// external launch policy inside one sealed task container.
///
/// One dispatcher serves one environment. Shared native calls use a bounded
/// pool with a reservation spanning staging, admission and observation. Each
/// generation retains its own supervisor, and the cleanup fence list ensures
/// concurrent interrupted calls never replace each other's unsettled remote
/// cleanup.
pub struct SandboxToolDispatcher {
    runtime: Rc<dyn DockerRuntime>,
    clock: Rc<dyn Clock>,
    container: String,
    network_lease: String,
    workdir: String,
    user: Option<String>,
    public_environment: BTreeMap<EnvName, String>,
    secret_environment: BTreeMap<EnvName, SecretValue>,
    max_observation_bytes: usize,
    agent_deadline: Option<Deadline>,
    lifecycle: LifecycleExec,
    command_cleanup: RefCell<VecDeque<Arc<DockerCommandCleanupFence>>>,
    active_commands: RefCell<Vec<Rc<ActiveCommand>>>,
    command_generation: Cell<u64>,
}

impl SandboxToolDispatcher {
    pub(crate) fn new(
        runtime: Rc<dyn DockerRuntime>,
        clock: Rc<dyn Clock>,
        config: SandboxToolDispatcherConfig,
    ) -> Self {
        let mut public_environment = config.environment;
        for (name, value) in FIXED_COMMAND_ENVIRONMENT {
            public_environment.insert(name.to_owned(), value.to_owned());
        }
        Self {
            runtime,
            clock,
            container: config.container,
            network_lease: config.network_lease,
            workdir: config.workdir,
            user: config.user,
            public_environment,
            secret_environment: config.secret_environment,
            max_observation_bytes: config.max_observation_bytes,
            agent_deadline: config.agent_deadline,
            lifecycle: config.lifecycle,
            command_cleanup: RefCell::new(VecDeque::new()),
            active_commands: RefCell::new(Vec::new()),
            command_generation: Cell::new(0),
        }
    }

    /// The exact container this dispatcher executes in.
    pub fn container(&self) -> &str {
        &self.container
    }

    /// Stages one call's payload by file handoff, never as an argv word. The
    /// host temporary file is world-readable (0644) for the in-container agent
    /// user; the payload is model-authored text, never a harness secret. Native
    /// generations use distinct paths, so even a detached copy cannot overwrite
    /// another command's input. Container teardown owns the staged files.
    async fn stage_payload(&self, payload: Bytes, path: String) -> Result<(), EvalExecutionError> {
        let container = self.container.clone();
        self.lifecycle
            .call(move |runtime| {
                fn staging_io(error: std::io::Error) -> EvalExecutionError {
                    EvalExecutionError::ProcessFailure(format!(
                        "staged payload temporary file: {error}"
                    ))
                }
                let mut staging = tempfile::NamedTempFile::new().map_err(staging_io)?;
                // The docker CLI reads the staged file client-side as the
                // invoking user; the 0644 widening over NamedTempFile's
                // default 0600 is for the reader INSIDE the container (the
                // task's agent user, whose uid need not match the host's)
                // once the daemon has written the payload in. Widening the
                // mode is a Unix permissions concern; this crate also
                // compiles for Windows, where the mode call does not exist.
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let mut permissions = staging
                        .as_file()
                        .metadata()
                        .map_err(staging_io)?
                        .permissions();
                    permissions.set_mode(0o644);
                    staging
                        .as_file()
                        .set_permissions(permissions)
                        .map_err(staging_io)?;
                }
                std::io::Write::write_all(&mut staging, &payload).map_err(staging_io)?;
                std::io::Write::flush(&mut staging).map_err(staging_io)?;
                let request = DockerCopyRequest::new([
                    "cp".to_owned(),
                    staging.path().to_string_lossy().into_owned(),
                    format!("{container}:{path}"),
                ])
                .with_task_target(&container)
                .with_deadline(STAGED_PAYLOAD_COPY_DEADLINE);
                runtime.copy(&request)
            })
            .await
    }

    fn outcome(
        &self,
        call: &ToolCall,
        termination: ToolTermination,
        output: Bytes,
        raw_output_bytes: u64,
        started_ns: i64,
    ) -> ToolOutcome {
        ToolOutcome {
            call_id: call.call_id.clone(),
            termination,
            output,
            raw_output_bytes,
            duration_ns: self.clock.now_ns().saturating_sub(started_ns).max(0) as u64,
        }
    }

    fn sandbox_lost(&self, call: &ToolCall, reason: String, started_ns: i64) -> ToolOutcome {
        let output = Bytes::from(reason.into_bytes());
        let raw_output_bytes = output.len() as u64;
        self.outcome(
            call,
            ToolTermination::SandboxLost,
            output,
            raw_output_bytes,
            started_ns,
        )
    }

    async fn observe_command(
        &self,
        call: &ToolCall,
        cx: &ToolCallContext<'_>,
        started_ns: i64,
    ) -> ToolOutcome {
        let is_poll = call.name == "bash_poll";
        if is_poll
            && !serde_json::from_slice::<serde_json::Value>(&call.args)
                .is_ok_and(|value| value.as_object().is_some_and(|object| object.is_empty()))
        {
            return self.sandbox_lost(call, "invalid bash_poll arguments".to_owned(), started_ns);
        }
        let remaining = match self
            .agent_deadline
            .as_ref()
            .map(Deadline::remaining)
            .transpose()
        {
            Ok(remaining) => remaining,
            Err(error) => return self.sandbox_lost(call, error.to_string(), started_ns),
        };
        // Harbor bf991e49 terminus_2.py:1310,1337-1342: the window
        // is <=60 s and never determines the command's lifetime. `bash`
        // authors it; every other tool keeps the session's.
        // Gated to `bash`: only it authors a duration, and only `bash` and the
        // terminal launcher carry a `command`, so an editor or poll call is not
        // decoded as one.
        let bash = (call.name == "bash")
            .then(|| parse_bash_args(&call.args))
            .flatten();
        let wait = command_observation_window(call, cx.timeout_ns, bash.as_ref());
        let wait = remaining.map_or(wait, |remaining| wait.min(remaining));
        if is_poll {
            let commands = {
                let pool = self.active_commands.borrow();
                let mut commands: Vec<_> = pool
                    .iter()
                    .filter(|command| command.is_live())
                    .cloned()
                    .collect();
                // Live commands plus settled-but-undelivered ones, the same
                // disposition the task route takes: a settled sibling is
                // delivered exactly once, nothing is re-reported as current,
                // and an empty set genuinely means there is nothing to poll.
                commands.extend(
                    pool.iter()
                        .filter(|command| !command.is_live() && !command.is_delivered.get())
                        .cloned(),
                );
                commands
            };
            if commands.is_empty() {
                let output = Bytes::from_static(b"There is no running command to poll.");
                let raw = output.len() as u64;
                return self.outcome(
                    call,
                    ToolTermination::Exited { code: 2 },
                    output,
                    raw,
                    started_ns,
                );
            }
            // One poll spends one observation window, not a fresh window per
            // command. join_all preserves generation order in the output.
            let observed =
                futures::future::join_all(commands.into_iter().map(|command| async move {
                    self.observe_session(call, command, wait, cx, started_ns)
                        .await
                }))
                .await;
            return self.polled(call, observed, wait, started_ns);
        }
        let mut active = {
            let mut pool = self.active_commands.borrow_mut();
            // The session's policy bounds concurrency; the ceiling bounds what
            // is retained. At the serial default this refuses a new command
            // while any command is live, which is the reference harness's
            // `Denied{CommandActive}` semantics.
            let live = pool.iter().filter(|command| command.is_live()).count();
            if live >= cx.max_parallel_tool_calls.get() {
                let output = Bytes::from_static(b"The concurrent command limit is reached; the requested command was NOT launched. Use bash_poll to observe the running commands first.");
                let raw = output.len() as u64;
                return self.outcome(
                    call,
                    ToolTermination::Denied {
                        reason: aiperf_core::model::agent::tool::DenyReason::CommandActive,
                    },
                    output,
                    raw,
                    started_ns,
                );
            }
            // A settled record is retained so a later poll can still report it;
            // it is evicted only to keep the retained pool within its ceiling.
            //
            // This takes a record the model has already been shown, because a
            // settled record here is ALWAYS delivered: `is_live` is false only
            // once the cached observation is `Exited`, and the one production
            // write to that cache (`observe_session`, the `Ok(observation)` arm)
            // is immediately followed by `deliver` in the same synchronous
            // block. There is no window in which a record is settled and still
            // owed, so no owed result can be taken. A future path that settles
            // a record without delivering it would break that, and would need
            // the task route's `[dropped]` signal.
            if pool.len() >= aiperf_core::model::agent::spec::MAX_PARALLEL_TOOL_CALLS
                && let Some(index) = pool.iter().position(|command| !command.is_live())
            {
                pool.remove(index);
            }
            let Some(id) = self.command_generation.get().checked_add(1) else {
                return self.sandbox_lost(
                    call,
                    "command generation exhausted".to_owned(),
                    started_ns,
                );
            };
            self.command_generation.set(id);
            let command = Rc::new(ActiveCommand {
                id,
                session: RefCell::new(None),
                observation: RefCell::new(None),
                available: tokio::sync::Notify::new(),
                is_abandoned: Cell::new(false),
                is_delivered: Cell::new(false),
            });
            pool.push(command.clone());
            ActiveCommandGuard {
                slot: &self.active_commands,
                command,
                session: None,
            }
        };
        // A stop or a failed admission below still reports one block of a
        // multi-command session, so it takes the same label its siblings carry;
        // without it the head summary reads its raw text in place of a number.
        let label = (cx.max_parallel_tool_calls.get() > 1).then_some(active.command.id);
        {
            let path = format!("{STAGED_PAYLOAD_PATH}-{}", active.command.id);
            let Some((command, payload)) =
                staged_tool_command_at(&call.name, &call.args, &path, bash.as_ref())
            else {
                return self.deliver(
                    &active.command,
                    label,
                    self.sandbox_lost(
                        call,
                        "agent tool call arguments failed validation".to_owned(),
                        started_ns,
                    ),
                );
            };
            if let Err(error) = self.stage_payload(payload, path).await {
                return self.deliver(
                    &active.command,
                    label,
                    self.sandbox_lost(call, error.to_string(), started_ns),
                );
            }
            // The copy is not raced against the stop; re-check before
            // launching so a stop that fired during staging does not start
            // new work (which the freeze would only have to settle).
            if cx.stop.token().is_cancelled() {
                return self.deliver(
                    &active.command,
                    label,
                    self.outcome(
                        call,
                        ToolTermination::Interrupted,
                        Bytes::new(),
                        0,
                        started_ns,
                    ),
                );
            }
            let request = DockerExecRequest::new(
                &self.container,
                ["/bin/sh", "-lc", command.as_str()],
                self.public_environment.clone(),
                self.secret_environment.clone(),
            )
            .with_phase(
                EvalExecutionPhase::Agent,
                self.user.as_deref(),
                Some(self.workdir.as_str()),
                &self.network_lease,
                Some(wait),
            );
            let mut retention = FenceRetention {
                collection: &self.command_cleanup,
                pending: None,
            };
            // A stop landing mid-start waits the start out instead of
            // dropping a half-admitted session: admission is bounded (the
            // provider's admission budget, 3 s), and a dropped start's
            // cancellation cleanup removes the container and re-rolls the
            // trial as infrastructure. A started session is kept in the
            // active slot until polling completes or the profile environment
            // closes and removes the container; the call reports the stop.
            let (interrupted, started) = {
                let start = self
                    .runtime
                    .start_command_session_async(&request, &mut retention.pending);
                tokio::pin!(start);
                tokio::select! {
                    biased;
                    result = &mut start => (false, result),
                    () = cx.stop.token().cancelled() => (true, start.await),
                }
            };
            match started {
                Ok(session) => {
                    // The live supervisor owns its cleanup fence. Only failed
                    // admission transfers a fence into the dispatcher's queue.
                    drop(retention.pending.take());
                    active.session = Some(session);
                }
                Err(error) => {
                    return self.deliver(
                        &active.command,
                        label,
                        self.sandbox_lost(call, error.to_string(), started_ns),
                    );
                }
            }
            if interrupted {
                return self.deliver(
                    &active.command,
                    label,
                    self.outcome(
                        call,
                        ToolTermination::Interrupted,
                        Bytes::new(),
                        0,
                        started_ns,
                    ),
                );
            }
        }
        let command = active.command.clone();
        drop(active);
        self.observe_session(call, command, wait, cx, started_ns)
            .await
    }

    async fn observe_session(
        &self,
        call: &ToolCall,
        command: Rc<ActiveCommand>,
        wait: Duration,
        cx: &ToolCallContext<'_>,
        started_ns: i64,
    ) -> ToolOutcome {
        // Another launch/poll may own this generation's mutable session. Wait
        // for its guard, never steal another generation or mistake it for an
        // empty pool. Register before checking to avoid a missed restoration.
        let label = (cx.max_parallel_tool_calls.get() > 1).then_some(command.id);
        let observation_started = self.clock.now_ns();
        let wait_ns = wait.as_nanos().min(i64::MAX as u128) as i64;
        let deadline_ns = observation_started.saturating_add(wait_ns);
        let mut has_waited = false;
        let mut active = loop {
            let available = command.available.notified();
            tokio::pin!(available);
            available.as_mut().enable();
            if command.is_abandoned.get() {
                return self.deliver(
                    &command,
                    label,
                    self.outcome(
                        call,
                        ToolTermination::Interrupted,
                        Bytes::new(),
                        0,
                        started_ns,
                    ),
                );
            }
            if let Some(active) = ActiveCommandGuard::take(&self.active_commands, command.clone()) {
                break active;
            }
            if !self
                .active_commands
                .borrow()
                .iter()
                .any(|entry| entry.id == command.id)
            {
                return self.deliver(
                    &command,
                    label,
                    self.sandbox_lost(call, "command supervision was lost".to_owned(), started_ns),
                );
            }
            has_waited = true;
            tokio::select! {
                biased;
                () = cx.stop.token().cancelled() => {
                    return self.deliver(&command, label, self.outcome(call, ToolTermination::Interrupted, Bytes::new(), 0, started_ns));
                }
                () = available => {},
                () = self.clock.clone().sleep(deadline_ns.saturating_sub(self.clock.now_ns())) => {
                    if let Some(observation) = command.observation.borrow().clone() {
                        return self.deliver(&command, label, self.observed(call, observation, wait, started_ns, label));
                    }
                    // Running is the nonterminal lifecycle result, not proof
                    // of execution: admission itself may still be pending.
                    let output = Bytes::from_static(b"Command admission or observation is still in progress; no command observation is available yet.");
                    let raw = output.len() as u64;
                    return self.deliver(&command, label, self.outcome(call, ToolTermination::Running { after_ns: wait_ns as u64 }, output, raw, started_ns));
                }
            }
        };
        let Some(session) = active.session.as_mut() else {
            return self.deliver(
                &command,
                label,
                self.sandbox_lost(call, "command supervision was lost".to_owned(), started_ns),
            );
        };
        let cached = command.observation.borrow().clone();
        let observed = if let Some(observation @ DockerCommandObservation::Exited { .. }) = cached {
            Ok(observation)
        } else {
            let remaining = if has_waited {
                Duration::from_nanos(deadline_ns.saturating_sub(self.clock.now_ns()).max(0) as u64)
            } else {
                wait
            };
            let observe = session.observe(remaining);
            tokio::pin!(observe);
            tokio::select! {
                biased;
                result = &mut observe => result,
                () = cx.stop.token().cancelled() => {
                    return self.deliver(&command, label, self.outcome(call, ToolTermination::Interrupted, Bytes::new(), 0, started_ns));
                }
            }
        };
        match observed {
            Ok(observation) => {
                *command.observation.borrow_mut() = Some(observation.clone());
                self.deliver(
                    &command,
                    label,
                    self.observed(call, observation, wait, started_ns, label),
                )
            }
            Err(error) => self.deliver(
                &command,
                label,
                self.sandbox_lost(call, error.to_string(), started_ns),
            ),
        }
    }

    /// Hand one observed outcome back, marking its command delivered once the
    /// result is terminal: the model has now seen it, so no later poll
    /// re-reports it as current. A still-running observation stays pollable.
    ///
    /// An outcome that did not come from [`Self::observed`] — an interruption,
    /// an abandoned command, a lost sandbox — is still one block of a
    /// multi-command poll, so it takes the same label its siblings carry.
    /// Without it the head summary reads its raw text in place of a number and
    /// the block cannot be attributed to the call that started it.
    fn deliver(
        &self,
        command: &ActiveCommand,
        label: Option<u64>,
        outcome: ToolOutcome,
    ) -> ToolOutcome {
        if !matches!(outcome.termination, ToolTermination::Running { .. }) {
            command.is_delivered.set(true);
        }
        let Some(id) = label else {
            return outcome;
        };
        if outcome.output.starts_with(b"[command ") {
            return outcome;
        }
        let mut output = label_line(id, &outcome.termination).into_bytes();
        output.extend_from_slice(&outcome.output);
        ToolOutcome {
            output: Bytes::from(output),
            ..outcome
        }
    }

    fn observed(
        &self,
        call: &ToolCall,
        observation: DockerCommandObservation,
        wait: Duration,
        started_ns: i64,
        label: Option<u64>,
    ) -> ToolOutcome {
        let (termination, stdout, stderr) = match observation {
            DockerCommandObservation::Running { stdout, stderr } => (
                ToolTermination::Running {
                    after_ns: wait.as_nanos().min(u64::MAX as u128) as u64,
                },
                stdout,
                stderr,
            ),
            DockerCommandObservation::Exited {
                exit_code,
                stdout,
                stderr,
            } => (ToolTermination::Exited { code: exit_code }, stdout, stderr),
        };
        let raw = stdout
            .observed_bytes()
            .saturating_add(stderr.observed_bytes());
        let (merged, _, _) = merge_streams_bounded(
            &stdout.retained(),
            &stderr.retained(),
            self.max_observation_bytes,
        );
        // When more than one command can be live, every observation names its
        // generation, so the model can correlate a later `bash_poll` block with
        // the call that started it — and carries its own exit code, because a
        // poll's aggregate termination can only report one of several commands
        // and would otherwise lose a sibling's failure entirely. At the serial
        // default the bytes stay exactly as the reference-comparable protocol
        // produced them.
        let merged = match label {
            Some(id) => {
                let mut labelled = label_line(id, &termination).into_bytes();
                labelled.extend_from_slice(&merged);
                labelled
            }
            None => merged,
        };
        self.outcome(call, termination, Bytes::from(merged), raw, started_ns)
    }

    /// Keep single-command bytes verbatim; label a multi-command poll and
    /// aggregate its termination without letting one successful exit hide a
    /// running, interrupted, failed or lost command.
    fn polled(
        &self,
        call: &ToolCall,
        observed: Vec<ToolOutcome>,
        wait: Duration,
        started_ns: i64,
    ) -> ToolOutcome {
        let after_ns = wait.as_nanos().min(u64::MAX as u128) as u64;
        let termination = polled_termination(&observed, after_ns);
        let (output, raw_output_bytes) = polled_body(&observed);
        self.outcome(
            call,
            termination,
            Bytes::from(output),
            raw_output_bytes,
            started_ns,
        )
    }

    /// Waits out every retained remote-cleanup fence, oldest first, removing
    /// each only after its settlement succeeds. A failed wait (or a cancelled
    /// settle) leaves the fence queued: the next dispatch re-awaits it rather
    /// than executing with unresolved cleanup, and the caller surfaces
    /// `SandboxLost` instead of reusing the container.
    pub(crate) async fn settle_command_cleanup(&self) -> Result<(), EvalExecutionError> {
        loop {
            let front = self.command_cleanup.borrow().front().cloned();
            let Some(fence) = front else {
                return Ok(());
            };
            let waiting = fence.clone();
            let settled = tokio::task::spawn_blocking(move || {
                waiting.wait(Duration::from_nanos(TERMINAL_DOCKER_CLEANUP_NS as u64))
            })
            .await
            .map_err(|_| EvalExecutionError::TerminalUncertainty {
                phase: EvalExecutionPhase::Agent,
                container: self.container.clone(),
                reason: "cancelled Docker command cleanup waiter failed".to_owned(),
            })?;
            match settled {
                Ok(()) => {
                    // Remove the settled fence only when it is still the front
                    // entry; retention pushes append and nothing else removes.
                    let mut collection = self.command_cleanup.borrow_mut();
                    if collection
                        .front()
                        .is_some_and(|current| Arc::ptr_eq(current, &fence))
                    {
                        collection.pop_front();
                    }
                }
                // Unresolved cleanup stays queued: the next dispatch (or the
                // environment close) re-awaits it rather than executing past it.
                Err(error) => return Err(error),
            }
        }
    }
}

/// The host-side bound on one staged-payload copy. Payloads are the model's
/// own call text, arbitrary in size; the local Docker socket moves even
/// tens of MiB in well under this.
const STAGED_PAYLOAD_COPY_DEADLINE: Duration = Duration::from_secs(60);

/// Retains a transferred cleanup fence on every dispatch exit: the exec
/// future's destructor writes the fence into `pending`, and this guard's
/// `Drop` pushes it into the dispatcher's collection whether the call
/// succeeded, failed, or was interrupted.
struct FenceRetention<'a> {
    collection: &'a RefCell<VecDeque<Arc<DockerCommandCleanupFence>>>,
    pending: Option<Arc<DockerCommandCleanupFence>>,
}

impl Drop for FenceRetention<'_> {
    fn drop(&mut self) {
        if let Some(fence) = self.pending.take() {
            self.collection.borrow_mut().push_back(fence);
        }
    }
}

#[async_trait(?Send)]
impl ToolDispatcher for SandboxToolDispatcher {
    fn supports(&self, tool: &str) -> bool {
        // The environment executes shell commands (`bash`, and the editor as
        // a fixed program over the same authority); the preset's catalog
        // decides which tool names route here. `submit` and `delegate` are
        // runner built-ins and never reach dispatch.
        matches!(
            tool,
            "bash" | "bash_poll" | "str_replace_editor" | TERMINAL_BASH_TOOL
        )
    }

    async fn dispatch(&self, call: &ToolCall, cx: &ToolCallContext<'_>) -> ToolOutcome {
        let started_ns = self.clock.now_ns();
        // No new call starts once the stop latch has fired.
        if cx.stop.token().is_cancelled() {
            return self.outcome(
                call,
                ToolTermination::Interrupted,
                Bytes::new(),
                0,
                started_ns,
            );
        }
        // Never replace an unsettled remote fence: even a failed cleanup must
        // be awaited before this container runs another command.
        if let Err(error) = self.settle_command_cleanup().await {
            return self.sandbox_lost(call, error.to_string(), started_ns);
        }
        // Settlement can wait out a remote cleanup; the stop latch may have
        // fired during it. No new call starts once stop has fired.
        if cx.stop.token().is_cancelled() {
            return self.outcome(
                call,
                ToolTermination::Interrupted,
                Bytes::new(),
                0,
                started_ns,
            );
        }
        // Native SWE tools use nonfatal observation windows. The external
        // launcher explicitly selects the terminal-only tool, absent from
        // model catalogs, and retains its independent wall/kill contract.
        if call.name != TERMINAL_BASH_TOOL {
            return self.observe_command(call, cx, started_ns).await;
        }
        let Some((command, payload)) = staged_tool_command(&call.name, &call.args) else {
            return self.sandbox_lost(
                call,
                "agent tool call arguments failed validation".to_owned(),
                started_ns,
            );
        };
        if let Err(error) = self
            .stage_payload(payload, STAGED_PAYLOAD_PATH.to_owned())
            .await
        {
            return self.sandbox_lost(call, error.to_string(), started_ns);
        }
        // The copy is not raced against the stop; re-check before launching
        // so a stop that fired during staging does not start new work (which
        // the freeze would only have to settle).
        if cx.stop.token().is_cancelled() {
            return self.outcome(
                call,
                ToolTermination::Interrupted,
                Bytes::new(),
                0,
                started_ns,
            );
        }
        // The staged-payload copy (and any cleanup settlement above) ran
        // inside the caller's window before the command starts, while the
        // exec's own deadline counts from exec start: debit the elapsed
        // staging time from the requested window so the termination reserve
        // between the command's proven termination and the trial's
        // wall/budget stop keeps its meaning regardless of copy cost.
        let staged_ns = self.clock.now_ns().saturating_sub(started_ns).max(0) as u64;
        let remaining = match self
            .agent_deadline
            .as_ref()
            .map(Deadline::remaining)
            .transpose()
        {
            Ok(remaining) => remaining,
            // The enclosing Agent deadline is terminal, never an observation.
            Err(error) => return self.sandbox_lost(call, error.to_string(), started_ns),
        };
        let requested = cx
            .timeout_ns
            .map(Duration::from_nanos)
            .map(|requested| requested.saturating_sub(Duration::from_nanos(staged_ns)));
        // The debit can push the window below the minimum (the copy ate it).
        // The real executor spends its admission INSIDE the same deadline, so
        // starting with a sub-minimum window would fail admission as
        // TerminalUncertainty and lose the container; decline instead — no
        // exec starts and no fence installs — and the caller maps the
        // interruption to its wall limit (external agent) or Oracle-stage
        // failure with the container kept.
        if requested.is_some_and(|requested| requested < MIN_COMMAND_WINDOW) {
            return self.outcome(
                call,
                ToolTermination::Interrupted,
                Bytes::new(),
                0,
                started_ns,
            );
        }
        let deadline = match (remaining, requested) {
            (Some(remaining), Some(requested)) => Some(remaining.min(requested)),
            (Some(remaining), None) => Some(remaining),
            (None, Some(requested)) => Some(requested),
            // An untimed trial with no requested command deadline runs the
            // command without an exec deadline: admission stays bounded
            // inside the runtime and the caller's cancel latch still
            // interrupts (Harbor's untimed agent).
            (None, None) => None,
        };
        let is_command_deadline = requested
            .is_some_and(|requested| remaining.is_none_or(|remaining| requested < remaining));
        let request = DockerExecRequest::new(
            &self.container,
            ["/bin/sh", "-lc", command.as_str()],
            self.public_environment.clone(),
            self.secret_environment.clone(),
        )
        .with_phase(
            EvalExecutionPhase::Agent,
            self.user.as_deref(),
            Some(self.workdir.as_str()),
            &self.network_lease,
            deadline,
        );
        // The retention guard keeps any transferred cleanup fence (see its
        // doc). Keep the boxed future directly (no tokio::pin!): the
        // interrupt arm must drop the future itself — running its destructor,
        // which transfers remote cleanup into the retention slot — and a
        // pin-shadowed binding would run that destructor only at scope end.
        let mut retention = FenceRetention {
            collection: &self.command_cleanup,
            pending: None,
        };
        let mut exec = self.runtime.exec_live_command_async(
            &request,
            is_command_deadline,
            &mut retention.pending,
        );
        let stopped = cx.stop.token().cancelled();
        tokio::pin!(stopped);
        let result = tokio::select! {
            biased;
            result = exec.as_mut() => result,
            () = &mut stopped => {
                // Dropping the exec future transfers exact-container remote
                // cleanup to the fence; the retention guard's Drop retains it
                // so the next call settles it before the container is reused.
                drop(exec);
                return self.outcome(call, ToolTermination::Interrupted, Bytes::new(), 0, started_ns);
            }
        };
        match result {
            Ok(output) => {
                // The terminal (external-agent) launcher retains the full,
                // already-redacted transcript: the raw exec bounds each stream
                // at MAX_DOCKER_COMMAND_OUTPUT_BYTES and redacts the secret
                // environment, so the merged output is a verbatim concatenation
                // of the two capped streams (at most 2 MiB) — never a lossy
                // head+tail, and never a second cap. Full payload capture is
                // the product requirement.
                let stdout = output.stdout();
                let stderr = output.stderr();
                let mut merged = Vec::with_capacity(stdout.len() + stderr.len());
                merged.extend_from_slice(stdout);
                merged.extend_from_slice(stderr);
                let raw = (stdout.len() + stderr.len()) as u64;
                let termination = if output.is_timed_out() {
                    ToolTermination::TimedOut {
                        // A proven timeout implies a deadline existed.
                        after_ns: requested
                            .or(deadline)
                            .map(|limit| limit.as_nanos().min(u64::MAX as u128) as u64)
                            .unwrap_or(0),
                    }
                } else {
                    ToolTermination::Exited {
                        code: output.exit_code(),
                    }
                };
                self.outcome(call, termination, Bytes::from(merged), raw, started_ns)
            }
            Err(error) => self.sandbox_lost(call, error.to_string(), started_ns),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::pin::Pin;

    use crate::docker::frozen_clock::FrozenClock;
    use aiperf_workloads::agent::api::cancel::CancelLatch;

    use super::*;
    use crate::execution::contracts::execution::{
        DockerBuildRequest, DockerCopyRequest, DockerCreateRequest, DockerExecOutput,
        DockerRemoveRequest, DockerStartRequest,
    };
    use crate::model::wire::plan::ProviderCapabilities;

    struct ScriptedRuntime {
        responses:
            RefCell<std::collections::VecDeque<Result<DockerExecOutput, EvalExecutionError>>>,
        requests: RefCell<Vec<(Vec<String>, Option<Duration>)>>,
        removed: RefCell<Vec<String>>,
        observations: Rc<RefCell<VecDeque<DockerCommandObservation>>>,
        waits: Rc<RefCell<Vec<Duration>>>,
        is_settled: Rc<std::cell::Cell<bool>>,
        /// Each staged-payload copy: the copy argv plus the exact bytes the
        /// host-side temporary file held at copy time.
        copied: RefCell<Vec<(Vec<String>, Vec<u8>)>>,
        observation_gate: RefCell<Option<Rc<tokio::sync::Notify>>>,
    }

    struct ScriptedCommandSession {
        observations: Rc<RefCell<VecDeque<DockerCommandObservation>>>,
        waits: Rc<RefCell<Vec<Duration>>>,
        is_settled: Rc<std::cell::Cell<bool>>,
        observation_gate: Option<Rc<tokio::sync::Notify>>,
    }

    #[async_trait(?Send)]
    impl DockerCommandSession for ScriptedCommandSession {
        async fn observe(
            &mut self,
            wait: Duration,
        ) -> Result<DockerCommandObservation, EvalExecutionError> {
            self.waits.borrow_mut().push(wait);
            if let Some(gate) = self.observation_gate.take() {
                gate.notified().await;
            }
            self.observations.borrow_mut().pop_front().ok_or_else(|| {
                EvalExecutionError::UnsupportedEnforcement("fixture observation exhausted")
            })
        }
        async fn settle(&mut self) -> Result<(), EvalExecutionError> {
            self.is_settled.set(true);
            Ok(())
        }
    }

    impl ScriptedRuntime {
        fn with_responses(
            responses: impl IntoIterator<Item = Result<DockerExecOutput, EvalExecutionError>>,
        ) -> Self {
            Self {
                responses: RefCell::new(responses.into_iter().collect()),
                requests: RefCell::new(Vec::new()),
                removed: RefCell::new(Vec::new()),
                observations: Rc::new(RefCell::new(VecDeque::new())),
                waits: Rc::new(RefCell::new(Vec::new())),
                is_settled: Rc::new(std::cell::Cell::new(false)),
                copied: RefCell::new(Vec::new()),
                observation_gate: RefCell::new(None),
            }
        }
    }

    impl DockerRuntime for ScriptedRuntime {
        fn start_command_session_async<'a>(
            &'a self,
            request: &'a DockerExecRequest,
            _cleanup: &'a mut Option<Arc<DockerCommandCleanupFence>>,
        ) -> Pin<
            Box<
                dyn std::future::Future<
                        Output = Result<Box<dyn DockerCommandSession>, EvalExecutionError>,
                    > + 'a,
            >,
        > {
            self.requests
                .borrow_mut()
                .push((request.public_arguments().to_vec(), request.deadline()));
            let session = ScriptedCommandSession {
                observations: self.observations.clone(),
                waits: self.waits.clone(),
                is_settled: self.is_settled.clone(),
                observation_gate: self.observation_gate.borrow().clone(),
            };
            Box::pin(async move { Ok(Box::new(session) as Box<dyn DockerCommandSession>) })
        }

        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::none()
        }

        fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
            panic!("no build during sandbox dispatch")
        }

        fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
            panic!("no create during sandbox dispatch")
        }

        fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
            panic!("no start during sandbox dispatch")
        }

        fn exec(&self, _: &DockerExecRequest) -> Result<(), EvalExecutionError> {
            panic!("sandbox commands use captured live execution")
        }

        fn copy(&self, request: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
            let arguments = request.public_arguments().to_vec();
            // Read the staged host file the way the real `docker cp` would
            // stream it, so tests assert the exact payload bytes that cross.
            let staged = std::fs::read(&arguments[1]).map_err(|error| {
                EvalExecutionError::ProcessFailure(format!(
                    "scripted staging copy could not read the payload file: {error}"
                ))
            })?;
            self.copied.borrow_mut().push((arguments, staged));
            Ok(())
        }

        fn remove(&self, request: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
            self.removed
                .borrow_mut()
                .push(request.public_arguments().join(" "));
            Ok(())
        }

        fn exec_live_command_async<'a>(
            &'a self,
            request: &'a DockerExecRequest,
            _is_command_deadline: bool,
            _cleanup: &'a mut Option<Arc<DockerCommandCleanupFence>>,
        ) -> Pin<
            Box<
                dyn std::future::Future<Output = Result<DockerExecOutput, EvalExecutionError>> + 'a,
            >,
        > {
            self.requests
                .borrow_mut()
                .push((request.public_arguments().to_vec(), request.deadline()));
            let response = self.responses.borrow_mut().pop_front().unwrap_or_else(|| {
                Err(EvalExecutionError::TerminalUncertainty {
                    phase: request.phase(),
                    container: request.container().to_owned(),
                    reason: "scripted runtime ran out of responses".to_owned(),
                })
            });
            Box::pin(async move { response })
        }
    }

    fn dispatcher(runtime: Rc<ScriptedRuntime>) -> SandboxToolDispatcher {
        dispatcher_on(FrozenClock::new(), runtime, None)
    }

    fn dispatcher_on(
        clock: Rc<dyn Clock>,
        runtime: Rc<ScriptedRuntime>,
        agent_deadline: Option<Deadline>,
    ) -> SandboxToolDispatcher {
        SandboxToolDispatcher::new(
            runtime.clone(),
            clock,
            SandboxToolDispatcherConfig {
                container: "task-container".to_owned(),
                network_lease: "none".to_owned(),
                workdir: "/testbed".to_owned(),
                user: None,
                environment: BTreeMap::from([("TASK_AUTHORED".to_owned(), "1".to_owned())]),
                secret_environment: BTreeMap::new(),
                max_observation_bytes: 10_000,
                agent_deadline,
                lifecycle: LifecycleExec::inline(runtime),
            },
        )
    }

    // Existing authority/kill tests cover the explicit external terminal policy.
    fn call(command: &str) -> ToolCall {
        ToolCall {
            call_id: aiperf_core::model::exchange::wire::ToolCallId::new("call-1")
                .expect("valid call id"),
            name: TERMINAL_BASH_TOOL.to_owned(),
            args: Bytes::from(format!("{{\"command\":{}}}", serde_json::json!(command))),
        }
    }

    /// The context these cases were written against: the ceiling, so a case
    /// that exercises overlapping commands still overlaps. The serial default
    /// is authored explicitly where a case asserts it.
    fn context<'a>(stop: &'a CancelLatch, timeout_ns: Option<u64>) -> ToolCallContext<'a> {
        context_at(
            stop,
            timeout_ns,
            aiperf_core::model::agent::limits::ParallelToolCallLimit::MAX,
        )
    }

    /// The same context with an authored concurrency policy. Every case but the
    /// overlap proof exercises the serial default, which is the
    /// reference-comparable configuration.
    fn context_at<'a>(
        stop: &'a CancelLatch,
        timeout_ns: Option<u64>,
        max_parallel_tool_calls: aiperf_core::model::agent::limits::ParallelToolCallLimit,
    ) -> ToolCallContext<'a> {
        ToolCallContext {
            max_parallel_tool_calls,
            planned_seq: None,
            stop,
            timeout_ns,
        }
    }

    fn retained(bytes: &[u8]) -> crate::execution::contracts::execution::RetainedOutputStream {
        let mut stream = crate::execution::contracts::execution::RetainedOutputStream::default();
        stream.push(bytes);
        stream
    }

    fn poll_call() -> ToolCall {
        ToolCall {
            call_id: aiperf_core::model::exchange::wire::ToolCallId::new("poll-1").unwrap(),
            name: "bash_poll".into(),
            args: Bytes::from_static(b"{}"),
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn native_wait_returns_running_then_poll_observes_the_same_command_exit() {
        let runtime = Rc::new(ScriptedRuntime::with_responses([]));
        runtime.observations.borrow_mut().extend([
            DockerCommandObservation::Running {
                stdout: retained(b"partial"),
                stderr: retained(b""),
            },
            DockerCommandObservation::Exited {
                exit_code: 137,
                stdout: retained(b"partial-done"),
                stderr: retained(b""),
            },
        ]);
        let dispatcher = dispatcher(runtime.clone());
        let stop = CancelLatch::new();
        let mut launch = call("long-test");
        launch.name = "bash".into();
        let first = dispatcher
            .dispatch(&launch, &context(&stop, Some(600_000_000_000)))
            .await;
        // The session limit is a ceiling, not the default: a `bash` call that
        // authors no `duration` takes Harbor's parser default of one second
        // (pin bf991e49, terminus_xml_plain_parser.py:337), however large the
        // session's own bound is.
        assert_eq!(
            first.termination,
            ToolTermination::Running {
                after_ns: 1_000_000_000
            }
        );
        // Concurrency is enabled here, so every observation names its own
        // generation: a later poll's labelled blocks must be correlatable with
        // the call that started them.
        assert_eq!(
            first.output,
            Bytes::from_static(b"[command 1] running\npartial")
        );
        assert!(
            !runtime.is_settled.get(),
            "an observation must NOT terminate the command"
        );
        let last = dispatcher
            .dispatch(&poll_call(), &context(&stop, Some(60_000_000_000)))
            .await;
        assert_eq!(last.termination, ToolTermination::Exited { code: 137 });
        assert_eq!(
            last.output,
            Bytes::from_static(b"[command 1] exit 137\npartial-done")
        );
        assert_eq!(last.raw_output_bytes, 12);
        assert_eq!(
            runtime.requests.borrow().len(),
            1,
            "poll reuses the same command"
        );
        // The launch took Harbor's one-second default; the poll kept the
        // session window, because a poll authors no duration.
        assert_eq!(
            *runtime.waits.borrow(),
            [Duration::from_secs(1), Duration::from_secs(60)]
        );
        dispatcher.settle_command_cleanup().await.unwrap();
        assert!(
            !runtime.is_settled.get(),
            "authenticated completion needs no terminal kill"
        );
        assert!(runtime.removed.borrow().is_empty());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn an_authored_duration_sets_the_observation_window() {
        // Harbor bf991e49 terminus_2.py:1310: the model authors the wait, the
        // session limit bounds it, and 60 s is the ceiling on both.
        for (authored, session, expected) in [
            (Some(30), 600_000_000_000, Duration::from_secs(30)),
            (Some(600), 600_000_000_000, Duration::from_secs(60)),
            (Some(30), 2_000_000_000, Duration::from_secs(2)),
            (None, 600_000_000_000, Duration::from_secs(1)),
        ] {
            let runtime = Rc::new(ScriptedRuntime::with_responses([]));
            runtime
                .observations
                .borrow_mut()
                .push_back(DockerCommandObservation::Running {
                    stdout: retained(b"partial"),
                    stderr: retained(b""),
                });
            let dispatcher = dispatcher(runtime.clone());
            let stop = CancelLatch::new();
            let args = match authored {
                Some(duration) => format!(r#"{{"command":"sleep 600","duration":{duration}}}"#),
                None => r#"{"command":"sleep 600"}"#.to_owned(),
            };
            let mut launch = call("sleep 600");
            launch.name = "bash".into();
            launch.args = Bytes::from(args);
            let outcome = dispatcher
                .dispatch(&launch, &context(&stop, Some(session)))
                .await;
            assert_eq!(
                outcome.termination,
                ToolTermination::Running {
                    after_ns: expected.as_nanos() as u64
                },
                "authored {authored:?} under a session limit of {session} ns"
            );
            assert_eq!(
                *runtime.waits.borrow(),
                [expected],
                "the window the runtime observed"
            );
            dispatcher.settle_command_cleanup().await.unwrap();
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn concurrent_native_calls_reserve_capacity_and_restore_their_own_sessions() {
        let capacity = aiperf_core::model::agent::spec::MAX_PARALLEL_TOOL_CALLS;
        let runtime = Rc::new(ScriptedRuntime::with_responses([]));
        *runtime.observation_gate.borrow_mut() = Some(Rc::new(tokio::sync::Notify::new()));
        let dispatcher = dispatcher(runtime.clone());
        let stop = CancelLatch::new();
        let cx = context_at(
            &stop,
            Some(1),
            aiperf_core::model::agent::limits::ParallelToolCallLimit::MAX,
        );
        let calls: Vec<_> = (0..capacity)
            .map(|index| {
                let mut launch = call(&format!("echo {index}"));
                launch.name = "bash".into();
                launch
            })
            .collect();
        let mut batch = Box::pin(futures::future::join_all(
            calls.iter().map(|call| dispatcher.dispatch(call, &cx)),
        ));
        assert!(futures::poll!(&mut batch).is_pending());
        assert_eq!(
            runtime.requests.borrow().len(),
            capacity,
            "independent commands overlap"
        );
        assert_eq!(dispatcher.active_commands.borrow().len(), capacity);
        assert!(
            dispatcher
                .active_commands
                .borrow()
                .iter()
                .all(|command| command.session.borrow().is_none())
        );
        let blocked = dispatcher.dispatch(&calls[0], &cx).await;
        assert_eq!(
            blocked.termination,
            ToolTermination::Denied {
                reason: aiperf_core::model::agent::tool::DenyReason::CommandActive,
            }
        );
        assert_eq!(blocked.output, Bytes::from_static(b"The concurrent command limit is reached; the requested command was NOT launched. Use bash_poll to observe the running commands first."));
        assert_eq!(
            runtime.requests.borrow().len(),
            capacity,
            "no command starts at saturation"
        );
        assert_eq!(
            runtime.copied.borrow().len(),
            capacity,
            "denial must not stage a payload"
        );
        for (index, (arguments, bytes)) in runtime.copied.borrow().iter().enumerate() {
            let path = format!("{STAGED_PAYLOAD_PATH}-{}", index + 1);
            assert_eq!(arguments[2], format!("task-container:{path}"));
            assert_eq!(bytes, format!("echo {index}").as_bytes());
            assert!(runtime.requests.borrow()[index].0[2].ends_with(&path));
        }
        // Dropping every in-flight call restores every distinct supervisor,
        // rather than letting the last guard overwrite the others.
        drop(batch);
        assert!(
            dispatcher
                .active_commands
                .borrow()
                .iter()
                .all(|command| command.session.borrow().is_some())
        );
        runtime
            .observations
            .borrow_mut()
            .extend((0..capacity).map(|index| DockerCommandObservation::Exited {
                exit_code: if index == 1 { 7 } else { 0 },
                stdout: retained(format!("done-{index}").as_bytes()),
                stderr: retained(b""),
            }));
        let polled = dispatcher.dispatch(&poll_call(), &cx).await;
        assert_eq!(polled.termination, ToolTermination::Exited { code: 7 });
        // The head summary repeats each block's disposition where truncation
        // cannot reach it.
        let summary: String = (0..capacity)
            .map(|index| format!(" {}: exit {}", index + 1, if index == 1 { 7 } else { 0 }))
            .collect();
        let expected: String = format!("[commands]{summary}\n")
            + &(0..capacity)
                .map(|index| {
                    format!(
                        "[command {}] exit {}\ndone-{index}\n",
                        index + 1,
                        if index == 1 { 7 } else { 0 }
                    )
                })
                .collect::<String>();
        assert_eq!(polled.output.as_ref(), expected.as_bytes());
        assert_eq!(polled.raw_output_bytes, (capacity * 6) as u64);
        assert!(!runtime.is_settled.get());
        assert!(runtime.removed.borrow().is_empty());
        // A settled generation is evicted before refusing a full retained pool.
        *runtime.observation_gate.borrow_mut() = None;
        runtime
            .observations
            .borrow_mut()
            .push_back(DockerCommandObservation::Running {
                stdout: retained(b"next"),
                stderr: retained(b""),
            });
        assert!(matches!(
            dispatcher.dispatch(&calls[0], &cx).await.termination,
            ToolTermination::Running { .. }
        ));
        assert_eq!(runtime.requests.borrow().len(), capacity + 1);
        assert_eq!(dispatcher.active_commands.borrow().len(), capacity);
    }

    // The poll's observation window sleeps on the dispatcher clock, so this
    // runs on the paused fixture clock rather than the sleep-refusing one.
    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn poll_waits_for_the_specific_in_flight_command_guard() {
        let runtime = Rc::new(ScriptedRuntime::with_responses([]));
        *runtime.observation_gate.borrow_mut() = Some(Rc::new(tokio::sync::Notify::new()));
        runtime
            .observations
            .borrow_mut()
            .push_back(DockerCommandObservation::Exited {
                exit_code: 3,
                stdout: retained(b"same command"),
                stderr: retained(b""),
            });
        let dispatcher = dispatcher_on(
            crate::docker::test_clock::FixtureClock::new(),
            runtime.clone(),
            None,
        );
        let stop = CancelLatch::new();
        let cx = context_at(
            &stop,
            Some(60_000_000_000),
            aiperf_core::model::agent::limits::ParallelToolCallLimit::MAX,
        );
        let mut launch = call("long-test");
        launch.name = "bash".into();
        let mut starting = Box::pin(dispatcher.dispatch(&launch, &cx));
        assert!(futures::poll!(&mut starting).is_pending());
        let poll = poll_call();
        let mut polling = Box::pin(dispatcher.dispatch(&poll, &cx));
        assert!(futures::poll!(&mut polling).is_pending());
        drop(starting);
        let outcome = polling.await;
        assert_eq!(outcome.termination, ToolTermination::Exited { code: 3 });
        assert_eq!(
            outcome.output,
            Bytes::from_static(b"[command 1] exit 3\nsame command")
        );
        assert_eq!(runtime.requests.borrow().len(), 1);
        // A repeat poll has nothing to report: the model has already been shown
        // this command's terminal result, so it is not re-reported as current.
        let repeated = dispatcher.dispatch(&poll, &cx).await;
        assert_eq!(
            repeated.output,
            Bytes::from_static(b"There is no running command to poll.")
        );
        assert_eq!(repeated.termination, ToolTermination::Exited { code: 2 });
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_poll_observes_all_sessions_in_the_same_window() {
        let runtime = Rc::new(ScriptedRuntime::with_responses([]));
        let dispatcher = dispatcher(runtime.clone());
        let gate = Rc::new(tokio::sync::Notify::new());
        for id in 1..=2 {
            dispatcher
                .active_commands
                .borrow_mut()
                .push(Rc::new(ActiveCommand {
                    id,
                    session: RefCell::new(Some(Box::new(ScriptedCommandSession {
                        observations: runtime.observations.clone(),
                        waits: runtime.waits.clone(),
                        is_settled: runtime.is_settled.clone(),
                        observation_gate: Some(gate.clone()),
                    }))),
                    observation: RefCell::new(None),
                    available: tokio::sync::Notify::new(),
                    is_abandoned: Cell::new(false),
                    is_delivered: Cell::new(false),
                }));
            runtime
                .observations
                .borrow_mut()
                .push_back(DockerCommandObservation::Running {
                    stdout: retained(b"live"),
                    stderr: retained(b""),
                });
        }
        let stop = CancelLatch::new();
        let cx = context(&stop, Some(60_000_000_000));
        let call = poll_call();
        let mut polling = Box::pin(dispatcher.dispatch(&call, &cx));
        assert!(futures::poll!(&mut polling).is_pending());
        assert_eq!(
            runtime.waits.borrow().len(),
            2,
            "both observation windows must start before either completes"
        );
        gate.notify_waiters();
        let outcome = polling.await;
        assert_eq!(
            outcome.termination,
            ToolTermination::Running {
                after_ns: 60_000_000_000
            }
        );
        assert_eq!(
            outcome.output,
            Bytes::from_static(b"[commands] 1: running 2: running\n[command 1] running\nlive\n[command 2] running\nlive\n")
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_poll_bounds_guard_waiting_and_handles_abandoned_staging() {
        let runtime = Rc::new(ScriptedRuntime::with_responses([]));
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let dispatcher = dispatcher_on(clock.clone(), runtime.clone(), None);
        let command = Rc::new(ActiveCommand {
            id: 1,
            session: RefCell::new(None),
            observation: RefCell::new(None),
            available: tokio::sync::Notify::new(),
            is_abandoned: Cell::new(false),
            is_delivered: Cell::new(false),
        });
        dispatcher
            .active_commands
            .borrow_mut()
            .push(command.clone());
        let staging = ActiveCommandGuard {
            slot: &dispatcher.active_commands,
            command: command.clone(),
            session: None,
        };
        let stop = CancelLatch::new();
        let cx = context(&stop, Some(60_000_000_000));
        let call = poll_call();
        let mut polling = Box::pin(dispatcher.dispatch(&call, &cx));
        assert!(futures::poll!(&mut polling).is_pending());
        clock.advance_to(60_000_000_000);
        let outcome = polling.await;
        assert_eq!(
            outcome.termination,
            ToolTermination::Running {
                after_ns: 60_000_000_000
            }
        );
        // The context is the ceiling, so this block is one of several and takes
        // its label like any other — including the still-in-progress answer,
        // whose raw text would otherwise stand in for a number in the head
        // summary.
        assert_eq!(
            outcome.output,
            Bytes::from_static(b"[command 1] running\nCommand admission or observation is still in progress; no command observation is available yet.")
        );
        assert_eq!(
            outcome.raw_output_bytes,
            outcome.output.len() as u64 - "[command 1] running\n".len() as u64
        );
        assert!(
            command.session.borrow().is_none(),
            "the poll did not steal admission"
        );
        let mut polling = Box::pin(dispatcher.dispatch(&call, &cx));
        assert!(futures::poll!(&mut polling).is_pending());
        drop(staging);
        assert_eq!(polling.await.termination, ToolTermination::Interrupted);
        assert!(dispatcher.active_commands.borrow().is_empty());
        assert!(runtime.requests.borrow().is_empty());
        assert!(runtime.removed.borrow().is_empty());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn multi_command_poll_reports_running_and_then_only_the_remaining_command() {
        let runtime = Rc::new(ScriptedRuntime::with_responses([]));
        for _ in 0..2 {
            runtime
                .observations
                .borrow_mut()
                .push_back(DockerCommandObservation::Running {
                    stdout: retained(b""),
                    stderr: retained(b""),
                });
        }
        let dispatcher = dispatcher(runtime.clone());
        let stop = CancelLatch::new();
        let cx = context_at(
            &stop,
            Some(1),
            aiperf_core::model::agent::limits::ParallelToolCallLimit::MAX,
        );
        let mut launch = call("long-test");
        launch.name = "bash".into();
        for _ in 0..2 {
            assert!(matches!(
                dispatcher.dispatch(&launch, &cx).await.termination,
                ToolTermination::Running { .. }
            ));
        }
        runtime.observations.borrow_mut().extend([
            DockerCommandObservation::Exited {
                exit_code: 9,
                stdout: retained(b"failed"),
                stderr: retained(b""),
            },
            DockerCommandObservation::Running {
                stdout: retained(b"still"),
                stderr: retained(b"running"),
            },
            DockerCommandObservation::Exited {
                exit_code: 0,
                stdout: retained(b"done"),
                stderr: retained(b""),
            },
        ]);
        let poll = dispatcher.dispatch(&poll_call(), &cx).await;
        assert_eq!(poll.termination, ToolTermination::Running { after_ns: 1 });
        assert_eq!(
            poll.output,
            Bytes::from_static(b"[commands] 1: exit 9 2: running\n[command 1] exit 9\nfailed\n[command 2] running\nstillrunning\n")
        );
        assert_eq!(poll.raw_output_bytes, 18);
        let last = dispatcher.dispatch(&poll_call(), &cx).await;
        assert_eq!(last.termination, ToolTermination::Exited { code: 0 });
        assert_eq!(last.output, Bytes::from_static(b"[command 2] exit 0\ndone"));
        assert_eq!(runtime.requests.borrow().len(), 2);
    }

    #[test]
    fn polled_termination_prioritizes_unfinished_or_lost_commands() {
        let dispatcher = dispatcher(Rc::new(ScriptedRuntime::with_responses([])));
        let call = poll_call();
        let aggregate = |terms: Vec<ToolTermination>| {
            let observed = terms
                .into_iter()
                .map(|termination| dispatcher.outcome(&call, termination, Bytes::new(), 0, 0))
                .collect();
            dispatcher
                .polled(&call, observed, Duration::from_nanos(1), 0)
                .termination
        };
        let running = ToolTermination::Running { after_ns: 1 };
        let timed_out = ToolTermination::TimedOut { after_ns: 1 };
        let failed = ToolTermination::Exited { code: 7 };
        assert_eq!(
            aggregate(vec![failed, ToolTermination::Exited { code: 0 }]),
            failed
        );
        assert_eq!(
            aggregate(vec![ToolTermination::Exited { code: 0 }; 2]),
            ToolTermination::Exited { code: 0 }
        );
        assert_eq!(
            aggregate(vec![failed, ToolTermination::Interrupted]),
            ToolTermination::Interrupted
        );
        assert_eq!(
            aggregate(vec![ToolTermination::Interrupted, timed_out]),
            timed_out
        );
        assert_eq!(aggregate(vec![timed_out, running]), running);
        assert_eq!(
            aggregate(vec![running, ToolTermination::SandboxLost]),
            ToolTermination::SandboxLost
        );
    }

    #[test]
    fn an_outcome_that_bypassed_observed_still_takes_its_label() {
        let dispatcher = dispatcher(Rc::new(ScriptedRuntime::with_responses([])));
        let call = poll_call();
        let command = Rc::new(ActiveCommand {
            id: 7,
            session: RefCell::new(None),
            observation: RefCell::new(None),
            available: tokio::sync::Notify::new(),
            is_abandoned: Cell::new(false),
            is_delivered: Cell::new(false),
        });
        // A multi-command poll labels every block, including one whose outcome
        // came from the error side of the observation rather than `observed`.
        let lost = dispatcher.deliver(
            &command,
            Some(7),
            dispatcher.sandbox_lost(&call, "command supervision was lost".to_owned(), 0),
        );
        assert_eq!(lost.termination, ToolTermination::SandboxLost);
        assert_eq!(
            lost.output,
            Bytes::from_static(b"[command 7] sandbox lost\ncommand supervision was lost")
        );
        assert!(
            command.is_delivered.get(),
            "the model has now seen it, so no later poll re-reports it as current"
        );

        // At the serial default there is one block per call, so the bytes stay
        // exactly as the reference protocol produced them.
        let interrupted = dispatcher.deliver(
            &command,
            None,
            dispatcher.outcome(&call, ToolTermination::Interrupted, Bytes::new(), 0, 0),
        );
        assert!(interrupted.output.is_empty());
    }

    /// A settled sandbox command is always one the model has already seen.
    ///
    /// The retained pool's eviction takes the first settled record, which is
    /// safe only because settling and delivery are atomic here: `is_live` goes
    /// false when the cached observation becomes `Exited`, and `observe_session`
    /// writes that cache and calls `deliver` in the same synchronous block. If a
    /// future path ever settles a record without delivering it, the eviction
    /// starts discarding results the model is still owed, and this test says so.
    #[tokio::test(flavor = "current_thread")]
    async fn a_settled_sandbox_command_is_already_delivered() {
        let runtime = Rc::new(ScriptedRuntime::with_responses([]));
        runtime
            .observations
            .borrow_mut()
            .push_back(DockerCommandObservation::Exited {
                exit_code: 0,
                stdout: retained(b"done"),
                stderr: retained(b""),
            });
        let dispatcher = dispatcher(runtime.clone());
        let stop = CancelLatch::new();
        let cx = context_at(
            &stop,
            Some(60_000_000_000),
            aiperf_core::model::agent::limits::ParallelToolCallLimit::MAX,
        );
        let mut launch = call("true");
        launch.name = "bash".into();
        let outcome = dispatcher.dispatch(&launch, &cx).await;
        assert_eq!(outcome.termination, ToolTermination::Exited { code: 0 });
        let pool = dispatcher.active_commands.borrow();
        assert_eq!(pool.len(), 1, "the command is retained for a later poll");
        let command = &pool[0];
        assert!(
            !command.is_live(),
            "the cached observation is terminal, so the record is evictable"
        );
        assert!(
            command.is_delivered.get(),
            "and it is delivered — the eviction can never take a result the model is owed"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn wall_stop_preserves_the_active_session() {
        let runtime = Rc::new(ScriptedRuntime::with_responses([]));
        runtime
            .observations
            .borrow_mut()
            .push_back(DockerCommandObservation::Running {
                stdout: retained(b"modified source"),
                stderr: retained(b""),
            });
        let dispatcher = dispatcher(runtime.clone());
        let stop = CancelLatch::new();
        let mut launch = call("long-test");
        launch.name = "bash".into();
        assert!(matches!(
            dispatcher
                .dispatch(&launch, &context(&stop, Some(1)))
                .await
                .termination,
            ToolTermination::Running { .. }
        ));
        stop.fire(aiperf_core::model::agent::cancel::CancelSource::WallTime);
        assert_eq!(
            dispatcher
                .dispatch(&poll_call(), &context(&stop, Some(1)))
                .await
                .termination,
            ToolTermination::Interrupted
        );
        assert!(!runtime.is_settled.get());
        assert!(
            dispatcher
                .active_commands
                .borrow()
                .iter()
                .any(|command| command.is_live() && command.session.borrow().is_some()),
            "the stop must not abandon the supervised session"
        );
        assert!(
            runtime.removed.borrow().is_empty(),
            "the stopped observation must not remove the profile container"
        );
    }

    /// A wall stop landing inside the bounded session admission waits the
    /// start out and keeps the started handle: the call reports the
    /// interruption without abandoning the session or removing the profile
    /// container. Abandoning the half-admitted start instead would run its
    /// cancellation cleanup.
    #[tokio::test(flavor = "current_thread")]
    async fn a_stop_during_session_start_keeps_the_started_command() {
        struct GatedStartRuntime {
            release: Rc<tokio::sync::Notify>,
            is_settled: Rc<std::cell::Cell<bool>>,
            removed: RefCell<Vec<String>>,
        }

        impl DockerRuntime for GatedStartRuntime {
            fn capabilities(&self) -> ProviderCapabilities {
                ProviderCapabilities::none()
            }

            fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
                panic!("no build during sandbox dispatch")
            }

            fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
                panic!("no create during sandbox dispatch")
            }

            fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
                panic!("no start during sandbox dispatch")
            }

            fn exec(&self, _: &DockerExecRequest) -> Result<(), EvalExecutionError> {
                panic!("sandbox commands use captured live execution")
            }

            fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
                // The staged-payload copy is transport; this fixture
                // exercises the admission race, not payload bytes.
                Ok(())
            }

            fn remove(&self, request: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
                self.removed
                    .borrow_mut()
                    .push(request.public_arguments().join(" "));
                Ok(())
            }

            fn start_command_session_async<'a>(
                &'a self,
                _request: &'a DockerExecRequest,
                _cleanup: &'a mut Option<Arc<DockerCommandCleanupFence>>,
            ) -> Pin<
                Box<
                    dyn std::future::Future<
                            Output = Result<Box<dyn DockerCommandSession>, EvalExecutionError>,
                        > + 'a,
                >,
            > {
                Box::pin(async move {
                    // Admission pends until the test releases it, so the stop
                    // lands deterministically inside the admission window.
                    self.release.notified().await;
                    Ok(Box::new(ScriptedCommandSession {
                        observations: Rc::new(RefCell::new(VecDeque::new())),
                        waits: Rc::new(RefCell::new(Vec::new())),
                        is_settled: self.is_settled.clone(),
                        observation_gate: None,
                    }) as Box<dyn DockerCommandSession>)
                })
            }

            fn exec_live_command_async<'a>(
                &'a self,
                _: &'a DockerExecRequest,
                _: bool,
                _: &'a mut Option<Arc<DockerCommandCleanupFence>>,
            ) -> Pin<
                Box<
                    dyn std::future::Future<Output = Result<DockerExecOutput, EvalExecutionError>>
                        + 'a,
                >,
            > {
                panic!("native calls start continuing sessions")
            }
        }

        let release = Rc::new(tokio::sync::Notify::new());
        let runtime = Rc::new(GatedStartRuntime {
            release: release.clone(),
            is_settled: Rc::new(std::cell::Cell::new(false)),
            removed: RefCell::new(Vec::new()),
        });
        let dispatcher = SandboxToolDispatcher::new(
            runtime.clone(),
            FrozenClock::new(),
            SandboxToolDispatcherConfig {
                container: "task-container".to_owned(),
                network_lease: "none".to_owned(),
                workdir: "/testbed".to_owned(),
                user: None,
                environment: BTreeMap::new(),
                secret_environment: BTreeMap::new(),
                max_observation_bytes: 10_000,
                agent_deadline: None,
                lifecycle: LifecycleExec::inline(runtime.clone()),
            },
        );
        let stop = CancelLatch::new();
        let mut launch = call("sleep 600");
        launch.name = "bash".into();
        let call_context = context(&stop, Some(60_000_000_000));
        let mut dispatch = Box::pin(dispatcher.dispatch(&launch, &call_context));
        // The first poll stages the payload and issues the session start,
        // which pends inside the admission window.
        assert!(futures::poll!(&mut dispatch).is_pending());
        assert!(stop.fire(aiperf_core::model::agent::cancel::CancelSource::WallTime));
        // The stop branch waits the bounded admission out rather than
        // dropping the half-admitted start.
        assert!(futures::poll!(&mut dispatch).is_pending());
        release.notify_one();
        let outcome = dispatch.await;
        assert_eq!(outcome.termination, ToolTermination::Interrupted);
        assert!(
            dispatcher
                .active_commands
                .borrow()
                .iter()
                .any(|command| command.is_live() && command.session.borrow().is_some()),
            "the admitted session survives the stop"
        );
        assert!(!runtime.is_settled.get());
        assert!(runtime.removed.borrow().is_empty());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn exited_and_timed_out_map_distinctly() {
        let runtime = Rc::new(ScriptedRuntime::with_responses([
            Ok(DockerExecOutput::new(0, b"ok\n".to_vec(), Vec::new())),
            Ok(DockerExecOutput::new(124, b"".to_vec(), Vec::new())),
            Ok(DockerExecOutput::command_timeout(
                b"partial".to_vec(),
                Vec::new(),
            )),
        ]));
        // SimClock: the scripted staging copy does not advance virtual time,
        // so the requested terminal window reaches the exec exactly (a
        // RealClock would see the window debited by the real copy's
        // microseconds — the terminal arm debits elapsed staging time).
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        let dispatcher = dispatcher_on(sim, runtime.clone(), None);
        let stop = CancelLatch::new();

        let exited = dispatcher
            .dispatch(&call("echo ok"), &context(&stop, Some(1_000_000_000)))
            .await;
        assert_eq!(exited.termination, ToolTermination::Exited { code: 0 });
        assert_eq!(exited.output.as_ref(), b"ok\n");
        assert_eq!(exited.raw_output_bytes, 3);

        // An authored exit 124 is Exited, never TimedOut.
        let authored = dispatcher
            .dispatch(&call("exit 124"), &context(&stop, Some(1_000_000_000)))
            .await;
        assert_eq!(authored.termination, ToolTermination::Exited { code: 124 });

        let timed_out = dispatcher
            .dispatch(&call("sleep 600"), &context(&stop, Some(1_000_000_000)))
            .await;
        assert_eq!(
            timed_out.termination,
            ToolTermination::TimedOut {
                after_ns: 1_000_000_000
            }
        );
        assert_eq!(timed_out.output.as_ref(), b"partial");

        // Every call ran the exact guarded shell argv in the same container.
        for (arguments, deadline) in runtime.requests.borrow().iter() {
            assert_eq!(arguments[0], "/bin/sh");
            assert_eq!(arguments[1], "-lc");
            assert_eq!(*deadline, Some(Duration::from_secs(1)));
        }
        assert_eq!(runtime.requests.borrow()[2].1, Some(Duration::from_secs(1)));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn agent_budget_tighter_than_command_timeout_wins_and_is_terminal() {
        let runtime = Rc::new(ScriptedRuntime::with_responses([
            Ok(DockerExecOutput::new(0, Vec::new(), Vec::new())),
            Ok(DockerExecOutput::new(0, Vec::new(), Vec::new())),
        ]));
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        let stop = CancelLatch::new();

        // Command timeout strictly earlier than the remaining budget: the
        // command deadline is recoverable and bounds the call exactly.
        let budget = Deadline::from_phase_timeout(
            sim.clone(),
            EvalExecutionPhase::Agent,
            Duration::from_secs(600),
        );
        let dispatcher = dispatcher_on(sim.clone(), runtime.clone(), Some(budget));
        dispatcher
            .dispatch(&call("echo ok"), &context(&stop, Some(1_000_000_000)))
            .await;
        assert_eq!(
            runtime.requests.borrow()[0].1,
            Some(Duration::from_secs(1)),
            "the strictly earlier command deadline bounds the call"
        );

        // A budget strictly tighter than the command timeout bounds the call
        // to exactly the remaining budget, and is the terminal deadline.
        sim.advance_to(599_000_000_000);
        dispatcher
            .dispatch(&call("echo tight"), &context(&stop, Some(60_000_000_000)))
            .await;
        assert_eq!(
            runtime.requests.borrow()[1].1,
            Some(Duration::from_secs(1)),
            "the remaining budget (1 s) bounds the call exactly"
        );

        // An exhausted agent budget is terminal: the error maps to SandboxLost
        // and no command is issued.
        sim.advance_to(600_000_000_000);
        let outcome = dispatcher
            .dispatch(&call("echo never"), &context(&stop, Some(1_000_000_000)))
            .await;
        assert_eq!(outcome.termination, ToolTermination::SandboxLost);
        assert_eq!(runtime.requests.borrow().len(), 2, "no third command ran");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn provider_uncertainty_maps_to_sandbox_lost() {
        let runtime = Rc::new(ScriptedRuntime::with_responses([Err(
            EvalExecutionError::TerminalUncertainty {
                phase: EvalExecutionPhase::Agent,
                container: "task-container".to_owned(),
                reason: "guarded command process group termination could not be proven".to_owned(),
            },
        )]));
        let dispatcher = dispatcher(runtime);
        let stop = CancelLatch::new();
        // The 2 s window keeps the staged copy's real-time debit above the
        // terminal arm's minimum window (a sub-minimum window is declined
        // before the exec).
        let outcome = dispatcher
            .dispatch(&call("sleep 600"), &context(&stop, Some(2_000_000_000)))
            .await;
        assert_eq!(outcome.termination, ToolTermination::SandboxLost);
        assert!(
            String::from_utf8_lossy(&outcome.output).contains("termination could not be proven")
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn malformed_arguments_fail_closed_without_execution() {
        let runtime = Rc::new(ScriptedRuntime::with_responses([]));
        let dispatcher = dispatcher(runtime.clone());
        let stop = CancelLatch::new();
        for args in [
            Bytes::from_static(b"not json"),
            Bytes::from_static(b"{}"),
            Bytes::from_static(b"{\"command\":42}"),
            Bytes::from_static(b"{\"command\":\"\"}"),
        ] {
            let malformed = ToolCall {
                call_id: aiperf_core::model::exchange::wire::ToolCallId::new("call-x")
                    .expect("valid call id"),
                name: "bash".to_owned(),
                args,
            };
            let outcome = dispatcher
                .dispatch(&malformed, &context(&stop, Some(1_000_000_000)))
                .await;
            assert_eq!(
                outcome.termination,
                ToolTermination::SandboxLost,
                "{malformed:?}"
            );
        }
        assert!(
            runtime.requests.borrow().is_empty(),
            "a malformed call never reaches the container"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn stop_latch_interrupts_without_a_command() {
        let runtime = Rc::new(ScriptedRuntime::with_responses([]));
        let dispatcher = dispatcher(runtime.clone());
        let stop = CancelLatch::new();
        assert!(stop.fire(aiperf_core::model::agent::cancel::CancelSource::PhaseEnd));
        let outcome = dispatcher
            .dispatch(&call("echo ok"), &context(&stop, Some(1_000_000_000)))
            .await;
        assert_eq!(outcome.termination, ToolTermination::Interrupted);
        assert!(runtime.requests.borrow().is_empty());
    }

    /// Fires the stop latch from inside the staged-payload copy: the copy is not raced against the stop, so a
    /// stop that lands mid-copy must be re-checked before any launch.
    struct StopOnCopyRuntime {
        stop: CancelLatch,
        started: Rc<std::cell::Cell<bool>>,
        execed: Rc<std::cell::Cell<bool>>,
    }

    impl StopOnCopyRuntime {
        fn new(
            stop: &CancelLatch,
        ) -> (
            Rc<Self>,
            Rc<std::cell::Cell<bool>>,
            Rc<std::cell::Cell<bool>>,
        ) {
            let started = Rc::new(std::cell::Cell::new(false));
            let execed = Rc::new(std::cell::Cell::new(false));
            let runtime = Rc::new(Self {
                stop: stop.clone(),
                started: started.clone(),
                execed: execed.clone(),
            });
            (runtime, started, execed)
        }

        fn dispatcher_on(self: &Rc<Self>) -> SandboxToolDispatcher {
            SandboxToolDispatcher::new(
                self.clone(),
                FrozenClock::new(),
                SandboxToolDispatcherConfig {
                    container: "task-container".to_owned(),
                    network_lease: "none".to_owned(),
                    workdir: "/testbed".to_owned(),
                    user: None,
                    environment: BTreeMap::new(),
                    secret_environment: BTreeMap::new(),
                    max_observation_bytes: 10_000,
                    agent_deadline: None,
                    lifecycle: LifecycleExec::inline(self.clone()),
                },
            )
        }
    }

    impl DockerRuntime for StopOnCopyRuntime {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::none()
        }

        fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
            panic!("no build during sandbox dispatch")
        }

        fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
            panic!("no create during sandbox dispatch")
        }

        fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
            panic!("no start during sandbox dispatch")
        }

        fn exec(&self, _: &DockerExecRequest) -> Result<(), EvalExecutionError> {
            panic!("sandbox commands use captured live execution")
        }

        fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
            self.stop
                .fire(aiperf_core::model::agent::cancel::CancelSource::WallTime);
            Ok(())
        }

        fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
            Ok(())
        }

        fn start_command_session_async<'a>(
            &'a self,
            _request: &'a DockerExecRequest,
            _cleanup: &'a mut Option<Arc<DockerCommandCleanupFence>>,
        ) -> Pin<
            Box<
                dyn std::future::Future<
                        Output = Result<Box<dyn DockerCommandSession>, EvalExecutionError>,
                    > + 'a,
            >,
        > {
            self.started.set(true);
            Box::pin(async move {
                Err(EvalExecutionError::InvalidRecipe(
                    "a stopped call must never start a session",
                ))
            })
        }

        fn exec_live_command_async<'a>(
            &'a self,
            _request: &'a DockerExecRequest,
            _is_command_deadline: bool,
            _cleanup: &'a mut Option<Arc<DockerCommandCleanupFence>>,
        ) -> Pin<
            Box<
                dyn std::future::Future<Output = Result<DockerExecOutput, EvalExecutionError>> + 'a,
            >,
        > {
            self.execed.set(true);
            Box::pin(async move {
                Err(EvalExecutionError::InvalidRecipe(
                    "a stopped call must never exec",
                ))
            })
        }
    }

    /// Native path (T1): a stop fired during the staged-payload copy is
    /// re-checked before the launch — the call is Interrupted, no command
    /// session starts, no cleanup fence installs. Without the re-check the
    /// biased start select polls the start first and launches after the stop
    /// (here: `started` flips and the fixture's error maps to SandboxLost).
    #[tokio::test(flavor = "current_thread")]
    async fn a_stop_during_staging_starts_no_native_command() {
        let stop = CancelLatch::new();
        let (runtime, started, _) = StopOnCopyRuntime::new(&stop);
        let dispatcher = runtime.dispatcher_on();
        let mut launch = call("sleep 600");
        launch.name = "bash".into();
        let outcome = dispatcher
            .dispatch(&launch, &context(&stop, Some(60_000_000_000)))
            .await;
        assert_eq!(outcome.termination, ToolTermination::Interrupted);
        assert!(!started.get(), "no session start after the stop");
        assert!(
            dispatcher.command_cleanup.borrow().is_empty(),
            "no fence installs"
        );
    }

    /// Terminal path (T1): the same re-check declines the launch — no exec
    /// starts, no fence installs, the call is Interrupted.
    #[tokio::test(flavor = "current_thread")]
    async fn a_stop_during_staging_starts_no_terminal_command() {
        let stop = CancelLatch::new();
        let (runtime, _, execed) = StopOnCopyRuntime::new(&stop);
        let dispatcher = runtime.dispatcher_on();
        let outcome = dispatcher
            .dispatch(&call("sleep 600"), &context(&stop, Some(60_000_000_000)))
            .await;
        assert_eq!(outcome.termination, ToolTermination::Interrupted);
        assert!(!execed.get(), "no exec after the stop");
        assert!(
            dispatcher.command_cleanup.borrow().is_empty(),
            "no fence installs"
        );
    }

    struct HangingRuntime {
        expects_untimed: bool,
    }

    impl DockerRuntime for HangingRuntime {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::none()
        }

        fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
            panic!("no build during sandbox dispatch")
        }

        fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
            panic!("no create during sandbox dispatch")
        }

        fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
            panic!("no start during sandbox dispatch")
        }

        fn exec(&self, _: &DockerExecRequest) -> Result<(), EvalExecutionError> {
            panic!("sandbox commands use captured live execution")
        }

        fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
            // The staged-payload copy is transport; this fixture exercises
            // interruption, not payload bytes.
            Ok(())
        }

        fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
            panic!("no remove during sandbox dispatch")
        }

        fn exec_live_command_async<'a>(
            &'a self,
            request: &'a DockerExecRequest,
            _is_command_deadline: bool,
            cleanup: &'a mut Option<Arc<DockerCommandCleanupFence>>,
        ) -> Pin<
            Box<
                dyn std::future::Future<Output = Result<DockerExecOutput, EvalExecutionError>> + 'a,
            >,
        > {
            if self.expects_untimed {
                assert_eq!(request.deadline(), None);
                assert!(!_is_command_deadline);
            }
            struct Hanging<'a> {
                request: &'a DockerExecRequest,
                cleanup: &'a mut Option<Arc<DockerCommandCleanupFence>>,
            }

            impl std::future::Future for Hanging<'_> {
                type Output = Result<DockerExecOutput, EvalExecutionError>;

                fn poll(
                    self: Pin<&mut Self>,
                    _: &mut std::task::Context<'_>,
                ) -> std::task::Poll<Self::Output> {
                    std::task::Poll::Pending
                }
            }

            impl Drop for Hanging<'_> {
                fn drop(&mut self) {
                    // Mirrors PendingCapturedDockerExec: a dropped exec
                    // installs its remote-cleanup fence for the owner.
                    let fence = Arc::new(DockerCommandCleanupFence::new(
                        self.request.container().to_owned(),
                        self.request.phase(),
                    ));
                    fence.complete(Ok(()));
                    *self.cleanup = Some(fence);
                }
            }

            Box::pin(Hanging { request, cleanup })
        }
    }

    /// A mid-flight stop drops the exec future; the dropped future transfers
    /// remote cleanup to a fence the dispatcher retains, and the next call
    /// settles it before the container is reused (the same discipline as
    /// `PendingCapturedDockerExec`'s cleanup-fence transfer).
    #[tokio::test(flavor = "current_thread")]
    async fn stop_mid_command_interrupts_and_retains_the_cleanup_fence() {
        let dispatcher = {
            let runtime = Rc::new(HangingRuntime {
                expects_untimed: true,
            });
            SandboxToolDispatcher::new(
                runtime.clone(),
                FrozenClock::new(),
                SandboxToolDispatcherConfig {
                    container: "task-container".to_owned(),
                    network_lease: "none".to_owned(),
                    workdir: "/testbed".to_owned(),
                    user: None,
                    environment: BTreeMap::new(),
                    secret_environment: BTreeMap::new(),
                    max_observation_bytes: 10_000,
                    agent_deadline: None,
                    lifecycle: LifecycleExec::inline(runtime),
                },
            )
        };
        let stop = CancelLatch::new();
        let tool_call = call("sleep 600");
        let call_context = context(&stop, None);
        let mut dispatch = Box::pin(dispatcher.dispatch(&tool_call, &call_context));
        // Drive the first poll so the exec is issued, then fire the stop latch.
        assert!(futures::poll!(&mut dispatch).is_pending());
        assert!(stop.fire(aiperf_core::model::agent::cancel::CancelSource::PhaseEnd));
        let outcome = dispatch.await;
        assert_eq!(outcome.termination, ToolTermination::Interrupted);
        // The retained fence settles cleanly before any further command.
        dispatcher
            .settle_command_cleanup()
            .await
            .expect("retained fence settles");
        assert!(dispatcher.command_cleanup.borrow().is_empty());
    }
    fn completed_fence(
        container: &str,
        result: Result<(), EvalExecutionError>,
    ) -> Arc<DockerCommandCleanupFence> {
        let fence = Arc::new(DockerCommandCleanupFence::new(
            container.to_owned(),
            EvalExecutionPhase::Agent,
        ));
        fence.complete(result);
        fence
    }

    /// A provider error that transferred a fence is retained by the
    /// dispatcher, and the next call settles that fence before running.
    #[tokio::test(flavor = "current_thread")]
    async fn provider_error_fence_is_retained_and_settled_before_the_next_call() {
        struct ErrorThenOk {
            calls: RefCell<usize>,
        }
        impl DockerRuntime for ErrorThenOk {
            fn capabilities(&self) -> ProviderCapabilities {
                ProviderCapabilities::none()
            }

            fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
                panic!("no build during sandbox dispatch")
            }

            fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
                panic!("no create during sandbox dispatch")
            }

            fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
                panic!("no start during sandbox dispatch")
            }

            fn exec(&self, _: &DockerExecRequest) -> Result<(), EvalExecutionError> {
                panic!("sandbox commands use captured live execution")
            }

            fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
                // The staged-payload copy is transport; this fixture
                // exercises fence retention across a provider error.
                Ok(())
            }

            fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
                panic!("no remove during sandbox dispatch")
            }

            fn exec_live_command_async<'a>(
                &'a self,
                request: &'a DockerExecRequest,
                _is_command_deadline: bool,
                cleanup: &'a mut Option<Arc<DockerCommandCleanupFence>>,
            ) -> Pin<
                Box<
                    dyn std::future::Future<Output = Result<DockerExecOutput, EvalExecutionError>>
                        + 'a,
                >,
            > {
                *self.calls.borrow_mut() += 1;
                if *self.calls.borrow() == 1 {
                    // First call: transfer a (completed) fence and fail, as
                    // the provider's uncertainty paths do.
                    *cleanup = Some(completed_fence(request.container(), Ok(())));
                    return Box::pin(async move {
                        Err(EvalExecutionError::TerminalUncertainty {
                            phase: request.phase(),
                            container: request.container().to_owned(),
                            reason: "guarded command process group termination could not be proven"
                                .to_owned(),
                        })
                    });
                }
                Box::pin(async move { Ok(DockerExecOutput::new(0, b"ok\n".to_vec(), Vec::new())) })
            }
        }

        let dispatcher = {
            let runtime = Rc::new(ErrorThenOk {
                calls: RefCell::new(0),
            });
            SandboxToolDispatcher::new(
                runtime.clone(),
                FrozenClock::new(),
                SandboxToolDispatcherConfig {
                    container: "task-container".to_owned(),
                    network_lease: "none".to_owned(),
                    workdir: "/testbed".to_owned(),
                    user: None,
                    environment: BTreeMap::new(),
                    secret_environment: BTreeMap::new(),
                    max_observation_bytes: 10_000,
                    agent_deadline: None,
                    lifecycle: LifecycleExec::inline(runtime),
                },
            )
        };
        let stop = CancelLatch::new();
        // The 2 s windows keep the staged copy's real-time debit above the
        // terminal arm's minimum window (a sub-minimum window is declined
        // before the exec).
        let first = dispatcher
            .dispatch(&call("echo one"), &context(&stop, Some(2_000_000_000)))
            .await;
        assert_eq!(first.termination, ToolTermination::SandboxLost);
        assert_eq!(
            dispatcher.command_cleanup.borrow().len(),
            1,
            "the errored call's fence is retained"
        );
        let second = dispatcher
            .dispatch(&call("echo two"), &context(&stop, Some(2_000_000_000)))
            .await;
        assert_eq!(second.termination, ToolTermination::Exited { code: 0 });
        assert_eq!(second.output.as_ref(), b"ok\n");
        assert!(
            dispatcher.command_cleanup.borrow().is_empty(),
            "the next call settled the retained fence before running"
        );
    }

    /// A caller that drops the dispatch future mid-flight still leaves the
    /// transferred fence in the dispatcher's collection (the retention
    /// guard's Drop), and the next settle clears it.
    #[tokio::test(flavor = "current_thread")]
    async fn dropped_dispatch_future_retains_the_fence() {
        let dispatcher = {
            let runtime = Rc::new(HangingRuntime {
                expects_untimed: false,
            });
            SandboxToolDispatcher::new(
                runtime.clone(),
                FrozenClock::new(),
                SandboxToolDispatcherConfig {
                    container: "task-container".to_owned(),
                    network_lease: "none".to_owned(),
                    workdir: "/testbed".to_owned(),
                    user: None,
                    environment: BTreeMap::new(),
                    secret_environment: BTreeMap::new(),
                    max_observation_bytes: 10_000,
                    agent_deadline: None,
                    lifecycle: LifecycleExec::inline(runtime),
                },
            )
        };
        let stop = CancelLatch::new();
        let call = call("sleep 600");
        let context = context(&stop, Some(60_000_000_000));
        let mut dispatch = Box::pin(dispatcher.dispatch(&call, &context));
        assert!(futures::poll!(&mut dispatch).is_pending());
        drop(dispatch);
        assert_eq!(
            dispatcher.command_cleanup.borrow().len(),
            1,
            "the dropped dispatch left its fence in the collection"
        );
        dispatcher
            .settle_command_cleanup()
            .await
            .expect("the retained fence settles");
        assert!(dispatcher.command_cleanup.borrow().is_empty());
    }

    /// A fence whose settlement failed stays queued: later calls never
    /// execute with unresolved cleanup (sticky failure until resolved).
    #[tokio::test(flavor = "current_thread")]
    async fn failed_settlement_is_sticky_until_resolved() {
        let runtime = Rc::new(ScriptedRuntime::with_responses([Ok(
            DockerExecOutput::new(0, Vec::new(), Vec::new()),
        )]));
        let dispatcher = dispatcher(runtime.clone());
        dispatcher
            .command_cleanup
            .borrow_mut()
            .push_back(completed_fence(
                "task-container",
                Err(EvalExecutionError::TerminalUncertainty {
                    phase: EvalExecutionPhase::Agent,
                    container: "task-container".to_owned(),
                    reason: "cancelled Docker command cleanup fence did not settle".to_owned(),
                }),
            ));
        let stop = CancelLatch::new();
        for _ in 0..2 {
            let outcome = dispatcher
                .dispatch(&call("echo ok"), &context(&stop, Some(1_000_000_000)))
                .await;
            assert_eq!(outcome.termination, ToolTermination::SandboxLost);
        }
        assert!(
            runtime.requests.borrow().is_empty(),
            "no command executed with unresolved cleanup"
        );
        assert_eq!(dispatcher.command_cleanup.borrow().len(), 1);
    }

    /// A stop fired while settlement waits out a fence still interrupts the
    /// call before any command is issued.
    #[tokio::test(flavor = "current_thread")]
    async fn stop_during_settlement_interrupts_before_issuing() {
        let runtime = Rc::new(ScriptedRuntime::with_responses([Ok(
            DockerExecOutput::new(0, Vec::new(), Vec::new()),
        )]));
        let dispatcher = dispatcher(runtime.clone());
        let fence = Arc::new(DockerCommandCleanupFence::new(
            "task-container".to_owned(),
            EvalExecutionPhase::Agent,
        ));
        dispatcher
            .command_cleanup
            .borrow_mut()
            .push_back(fence.clone());
        let stop = CancelLatch::new();
        let call = call("echo ok");
        let context = context(&stop, Some(1_000_000_000));
        let mut dispatch = Box::pin(dispatcher.dispatch(&call, &context));
        assert!(futures::poll!(&mut dispatch).is_pending());
        assert!(stop.fire(aiperf_core::model::agent::cancel::CancelSource::PhaseEnd));
        assert!(
            futures::poll!(&mut dispatch).is_pending(),
            "the stopped call still owes its original cleanup fence"
        );
        assert!(runtime.requests.borrow().is_empty());
        fence.complete(Ok(()));
        let outcome = dispatch.await;
        assert_eq!(outcome.termination, ToolTermination::Interrupted);
        assert!(
            runtime.requests.borrow().is_empty(),
            "no command issued after the stop"
        );
    }

    #[test]
    #[ignore = "requires Docker and AIPERF_TEST_TESTBED_IMAGE pinned SWE task image"]
    fn task_testbed_agent_shell_matches_verifier_on_pinned_image() {
        let image = std::env::var("AIPERF_TEST_TESTBED_IMAGE").expect("pinned task image");
        assert!(image.starts_with("sha256:") || image.contains("@sha256:"));
        let payload = tempfile::NamedTempFile::new().expect("staged command file");
        let args = br#"{"command":"which python; pytest --version"}"#;
        let (command, bytes) = staged_tool_command("bash", args).expect("agent bash call");
        std::fs::write(payload.path(), bytes).expect("stage agent command");
        let mount = format!(
            "type=bind,source={},target={STAGED_PAYLOAD_PATH},readonly",
            payload.path().display()
        );
        let run = |script: &str| {
            std::process::Command::new("docker")
                .args([
                    "run",
                    "--rm",
                    "--network",
                    "none",
                    "--mount",
                    &mount,
                    "--entrypoint",
                    "/bin/sh",
                    &image,
                    "-lc",
                    script,
                ])
                .output()
                .expect("Docker task shell")
        };
        let verifier = run(
            ". /opt/miniconda3/etc/profile.d/conda.sh && conda activate testbed && which python && pytest --version",
        );
        assert!(verifier.status.success(), "{verifier:?}");
        assert!(
            String::from_utf8_lossy(&verifier.stdout)
                .starts_with("/opt/miniconda3/envs/testbed/bin/python\n")
        );
        let agent = run(&command);
        assert!(agent.status.success(), "{agent:?}");
        assert_eq!(agent.stdout, verifier.stdout);
        assert_eq!(agent.stderr, verifier.stderr);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn every_native_command_stages_its_payload_into_its_own_container_path() {
        let runtime = Rc::new(ScriptedRuntime::with_responses([]));
        runtime.observations.borrow_mut().extend([
            DockerCommandObservation::Exited {
                exit_code: 0,
                stdout: retained(b""),
                stderr: retained(b""),
            },
            DockerCommandObservation::Exited {
                exit_code: 0,
                stdout: retained(b""),
                stderr: retained(b""),
            },
        ]);
        let dispatcher = dispatcher(runtime.clone());
        let stop = CancelLatch::new();
        let bash = ToolCall {
            call_id: aiperf_core::model::exchange::wire::ToolCallId::new("c1")
                .expect("valid call id"),
            name: "bash".to_owned(),
            args: Bytes::from_static(br#"{"command":"echo hi"}"#),
        };
        let editor = ToolCall {
            call_id: aiperf_core::model::exchange::wire::ToolCallId::new("c2")
                .expect("valid call id"),
            name: "str_replace_editor".to_owned(),
            args: Bytes::from_static(
                br#"{"command":"create","path":"/testbed/n.txt","file_text":"data"}"#,
            ),
        };
        let context = context(&stop, Some(1_000_000_000));
        dispatcher.dispatch(&bash, &context).await;
        dispatcher.dispatch(&editor, &context).await;
        let copied = runtime.copied.borrow();
        assert_eq!(copied.len(), 2, "one staging copy per started command");
        assert_eq!(copied[0].1, b"echo hi");
        assert_eq!(copied[1].1, editor.args.as_ref());
        for (index, (arguments, _)) in copied.iter().enumerate() {
            assert_eq!(arguments[0], "cp");
            let path = format!("{STAGED_PAYLOAD_PATH}-{}", index + 1);
            assert!(
                arguments[2].ends_with(&format!(":{path}")),
                "the per-generation container path: {arguments:?}"
            );
            assert!(runtime.requests.borrow()[index].0[2].ends_with(&path));
            assert!(
                arguments[2].starts_with("task-container:"),
                "the dispatcher's own container: {arguments:?}"
            );
        }
    }
}

/// Regression coverage for the terminal launcher's wall contract: the exec deadline counts from exec start — after the
/// staged-payload copy — so a caller that budgets the full wall would let the
/// wall stop interrupt the exec, and an interrupted exec's cancellation
/// cleanup removes the container (an infrastructure re-roll that can never be
/// verified, silently dropping wall-hitting tasks from the scored set). The
/// `COMMAND_TERMINATION_RESERVE` at the call sites makes the terminal
/// command's own deadline fire early enough for its proven termination (exit
/// 124, the container kept) to complete first. `DeadlineRuntime` models
/// `docker_command_timeout::execute`'s contract: a command deadline ends in
/// a proven exit-124 with the container kept, a terminal deadline answers
/// `Err(Timeout)`, and a dropped live exec installs exact-container-removal
/// cleanup, as `PendingCapturedDockerExec::drop` does through
/// `terminate_cancelled_captured_docker_exec`.
#[cfg(test)]
mod terminal_wall_regression {
    use std::cell::Cell;
    use std::pin::Pin;

    use aiperf_core::clock::SimClock;
    use aiperf_core::clock::drive_sim_body;
    use aiperf_workloads::agent::api::cancel::CancelLatch;

    use super::*;
    use crate::execution::contracts::execution::{
        DockerBuildRequest, DockerCreateRequest, DockerExecOutput, DockerRemoveRequest,
        DockerStartRequest,
    };
    use crate::execution::environment::sandbox_commands::terminal_command_window;
    use crate::model::wire::plan::ProviderCapabilities;

    struct DeadlineRuntime {
        clock: Rc<SimClock>,
        /// The staged-payload copy's cost, modeled as virtual time so the
        /// deadline-versus-latch race is deterministic.
        staging: Duration,
        is_command_deadline: Cell<Option<bool>>,
        deadline_seen: Cell<Option<Duration>>,
        dropped: Rc<Cell<bool>>,
        timed_out: Rc<Cell<bool>>,
    }

    impl DeadlineRuntime {
        fn new(clock: Rc<SimClock>, staging: Duration) -> Self {
            Self {
                clock,
                staging,
                is_command_deadline: Cell::new(None),
                deadline_seen: Cell::new(None),
                dropped: Rc::new(Cell::new(false)),
                timed_out: Rc::new(Cell::new(false)),
            }
        }
    }

    struct PendingExec<'a> {
        request: &'a DockerExecRequest,
        cleanup: &'a mut Option<Arc<DockerCommandCleanupFence>>,
        dropped: Rc<Cell<bool>>,
        is_live: bool,
    }

    impl Drop for PendingExec<'_> {
        fn drop(&mut self) {
            if self.is_live {
                self.dropped.set(true);
                let fence = Arc::new(DockerCommandCleanupFence::new(
                    self.request.container().to_owned(),
                    self.request.phase(),
                ));
                fence.complete(Ok(()));
                *self.cleanup = Some(fence);
            }
        }
    }

    impl DockerRuntime for DeadlineRuntime {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::none()
        }

        fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
            panic!("no build")
        }

        fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
            panic!("no create")
        }

        fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
            panic!("no start")
        }

        fn exec(&self, _: &DockerExecRequest) -> Result<(), EvalExecutionError> {
            panic!("terminal commands use live execution")
        }

        fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
            // The real staged-payload `docker cp` takes wall time before the
            // exec starts; here it advances the virtual clock.
            let at =
                self.clock.now_ns() + i64::try_from(self.staging.as_nanos()).unwrap_or(i64::MAX);
            self.clock.advance_to(at);
            Ok(())
        }

        fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
            Ok(())
        }

        fn exec_live_command_async<'a>(
            &'a self,
            request: &'a DockerExecRequest,
            is_command_deadline: bool,
            cleanup: &'a mut Option<Arc<DockerCommandCleanupFence>>,
        ) -> Pin<
            Box<
                dyn std::future::Future<Output = Result<DockerExecOutput, EvalExecutionError>> + 'a,
            >,
        > {
            self.is_command_deadline.set(Some(is_command_deadline));
            let deadline = request.deadline();
            self.deadline_seen.set(deadline);
            let dropped = self.dropped.clone();
            let timed_out = self.timed_out.clone();
            let clock = self.clock.clone();
            Box::pin(async move {
                let mut exec = PendingExec {
                    request,
                    cleanup,
                    dropped,
                    is_live: true,
                };
                let Some(deadline) = deadline else {
                    return Err(EvalExecutionError::InvalidRecipe(
                        "live Docker command deadline",
                    ));
                };
                // The command never exits on its own (a long external agent /
                // solve.sh).
                clock
                    .sleep(i64::try_from(deadline.as_nanos()).unwrap_or(i64::MAX))
                    .await;
                if is_command_deadline {
                    exec.is_live = false;
                    timed_out.set(true);
                    Ok(DockerExecOutput::command_timeout(Vec::new(), Vec::new()))
                } else {
                    Err(EvalExecutionError::Timeout {
                        phase: EvalExecutionPhase::Agent,
                        timeout: deadline,
                    })
                }
            })
        }
    }

    fn dispatcher_with(
        runtime: Rc<DeadlineRuntime>,
        clock: Rc<SimClock>,
        agent_deadline: Option<Deadline>,
    ) -> SandboxToolDispatcher {
        SandboxToolDispatcher::new(
            runtime.clone(),
            clock.clone(),
            SandboxToolDispatcherConfig {
                container: "task-container".to_owned(),
                network_lease: "none".to_owned(),
                workdir: "/testbed".to_owned(),
                user: None,
                environment: BTreeMap::new(),
                secret_environment: BTreeMap::new(),
                max_observation_bytes: 10_000,
                agent_deadline,
                lifecycle: LifecycleExec::inline(runtime),
            },
        )
    }

    /// An external agent whose command outlives its window, wired exactly as
    /// `run_agent_stage` wires it (the dispatcher's Agent deadline is the
    /// budget; the external wall is the budget less the 2 s wall-stop guard):
    /// the requested window is the wall less the termination reserve, the
    /// proven exit-124 completes with the container kept, and the wall latch
    /// never gets to drop the exec. Without the reserve the latch
    /// would fire while the exec is live — the drop removes the container, the
    /// freeze fails, and the trial becomes an unverifiable infrastructure
    /// re-roll.
    #[test]
    fn external_agent_at_its_wall_is_a_proven_timeout_with_the_container_kept() {
        let clock = Rc::new(SimClock::new());
        let runtime = Rc::new(DeadlineRuntime::new(
            clock.clone(),
            Duration::from_millis(500),
        ));
        let budget = Deadline::from_phase_timeout(
            clock.clone(),
            EvalExecutionPhase::Agent,
            Duration::from_secs(19),
        );
        let dispatcher = Rc::new(dispatcher_with(
            runtime.clone(),
            clock.clone(),
            Some(budget),
        ));
        let dyn_clock: Rc<dyn Clock> = clock.clone();
        let shared: Rc<dyn ToolDispatcher> = dispatcher.clone();
        let ran = drive_sim_body(clock.clone(), async move {
            crate::execution::environment::external_command::run_external_command(
                shared,
                Some(17_000_000_000),
                &["sleep".to_owned(), "600".to_owned()],
                &dyn_clock,
                &CancelLatch::new(),
            )
            .await
        });
        assert_eq!(
            ran.termination,
            crate::model::wire::external_agent::ExternalTermination::WallTime
        );
        assert!(ran.outcome.stop.needs_verification());
        assert_eq!(runtime.is_command_deadline.get(), Some(true));
        assert_eq!(
            runtime.deadline_seen.get(),
            Some(Duration::from_millis(1500)),
            "the request carried the 17 s wall less the 15 s reserve, less \
             the 500 ms staging copy (debited so the reserve is intact)"
        );
        assert!(
            runtime.timed_out.get(),
            "the exec's own proven-termination deadline fired"
        );
        assert!(
            !runtime.dropped.get(),
            "the exec was never dropped: the container is kept"
        );
        assert_eq!(
            ran.outcome.ledger.wall_time_ns, 2_000_000_000,
            "the proven timeout landed at copy + debited window, 15 s before \
             the wall"
        );
        assert!(
            dispatcher.command_cleanup.borrow().is_empty(),
            "no container-removal fence is retained"
        );
    }

    /// A slow staged-payload copy is debited from the requested window: the exec deadline counts from exec start, which follows
    /// the copy, so without the debit a slow copy would eat the termination
    /// reserve between the command's proven termination and the wall. Here
    /// the 2 s copy consumes most of the 3 s window; the exec gets the 1 s
    /// remainder and its proven timeout still lands the full 15 s reserve
    /// before the 18 s wall, with the container kept.
    #[test]
    fn a_slow_staging_copy_is_debited_from_the_requested_window() {
        let clock = Rc::new(SimClock::new());
        let runtime = Rc::new(DeadlineRuntime::new(clock.clone(), Duration::from_secs(2)));
        let budget = Deadline::from_phase_timeout(
            clock.clone(),
            EvalExecutionPhase::Agent,
            Duration::from_secs(20),
        );
        let dispatcher = Rc::new(dispatcher_with(
            runtime.clone(),
            clock.clone(),
            Some(budget),
        ));
        let dyn_clock: Rc<dyn Clock> = clock.clone();
        let shared: Rc<dyn ToolDispatcher> = dispatcher.clone();
        let ran = drive_sim_body(clock.clone(), async move {
            crate::execution::environment::external_command::run_external_command(
                shared,
                Some(18_000_000_000),
                &["sleep".to_owned(), "600".to_owned()],
                &dyn_clock,
                &CancelLatch::new(),
            )
            .await
        });
        assert_eq!(
            ran.termination,
            crate::model::wire::external_agent::ExternalTermination::WallTime
        );
        assert_eq!(
            runtime.deadline_seen.get(),
            Some(Duration::from_secs(1)),
            "the 3 s window less the 2 s staging copy"
        );
        assert_eq!(runtime.is_command_deadline.get(), Some(true));
        assert!(
            runtime.timed_out.get(),
            "the exec's own proven-termination deadline fired"
        );
        assert!(
            !runtime.dropped.get(),
            "the exec was never dropped: the container is kept"
        );
        assert_eq!(
            clock.now_ns(),
            3_000_000_000,
            "the proven termination landed at copy + debited window, the full \
             reserve before the 18 s wall"
        );
    }

    /// The debit can push the window below the minimum — the copy ate it.
    /// The real executor spends its admission
    /// INSIDE the same deadline, so starting with a sub-minimum window would
    /// fail admission as TerminalUncertainty and lose the container. The
    /// dispatcher declines instead: no exec starts, no fence installs, and
    /// the call is Interrupted — the external caller records the wall limit
    /// with the container kept, exactly as its pre-dispatch under-minimum
    /// path does.
    #[test]
    fn a_copy_longer_than_the_window_declines_the_exec_with_the_container_kept() {
        let clock = Rc::new(SimClock::new());
        let runtime = Rc::new(DeadlineRuntime::new(clock.clone(), Duration::from_secs(3)));
        let budget = Deadline::from_phase_timeout(
            clock.clone(),
            EvalExecutionPhase::Agent,
            Duration::from_secs(20),
        );
        let dispatcher = Rc::new(dispatcher_with(
            runtime.clone(),
            clock.clone(),
            Some(budget),
        ));
        let dyn_clock: Rc<dyn Clock> = clock.clone();
        let shared: Rc<dyn ToolDispatcher> = dispatcher.clone();
        let ran = drive_sim_body(clock.clone(), async move {
            crate::execution::environment::external_command::run_external_command(
                shared,
                // The 17.5 s wall leaves a 2.5 s window; the 3 s copy eats it.
                Some(17_500_000_000),
                &["sleep".to_owned(), "600".to_owned()],
                &dyn_clock,
                &CancelLatch::new(),
            )
            .await
        });
        assert_eq!(
            ran.termination,
            crate::model::wire::external_agent::ExternalTermination::WallTime,
            "the declined exec is the wall limit, never an infrastructure loss"
        );
        assert!(ran.outcome.stop.needs_verification());
        assert_eq!(runtime.is_command_deadline.get(), None, "no exec started");
        assert_eq!(runtime.deadline_seen.get(), None, "no exec started");
        assert!(!runtime.timed_out.get());
        assert!(!runtime.dropped.get());
        assert!(
            dispatcher.command_cleanup.borrow().is_empty(),
            "no container-removal fence is retained"
        );
        assert_eq!(
            clock.now_ns(),
            3_000_000_000,
            "the call returned right after the copy, the wall limit recorded"
        );
    }

    /// The oracle's `solve.sh` (`run_solution`) requests the remaining Agent
    /// budget less the termination reserve: its timeout is a proven exit-124
    /// with the container kept, never the full-budget terminal deadline whose
    /// drop would remove the container and fail the freeze.
    #[test]
    fn oracle_reserved_deadline_is_a_proven_exit_124_with_the_container_kept() {
        let clock = Rc::new(SimClock::new());
        let runtime = Rc::new(DeadlineRuntime::new(
            clock.clone(),
            Duration::from_millis(20),
        ));
        let budget = Deadline::from_phase_timeout(
            clock.clone(),
            EvalExecutionPhase::Agent,
            Duration::from_secs(20),
        );
        let dispatcher = dispatcher_with(runtime.clone(), clock.clone(), Some(budget));
        // What run_solution requests: the remaining budget through the shared
        // terminal window.
        let window = terminal_command_window(Duration::from_secs(20)).expect("ample budget");
        assert_eq!(window, Duration::from_secs(5));
        let outcome = drive_sim_body(clock.clone(), async {
            let stop = CancelLatch::new();
            let call = ToolCall {
                call_id: aiperf_core::model::exchange::wire::ToolCallId::new("oracle-solve")
                    .expect("valid call id"),
                name: TERMINAL_BASH_TOOL.to_owned(),
                args: Bytes::from_static(br#"{"command":"bash /solution/solve.sh"}"#),
            };
            dispatcher
                .dispatch(
                    &call,
                    &ToolCallContext {
                        max_parallel_tool_calls:
                            aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                        planned_seq: None,
                        stop: &stop,
                        timeout_ns: Some(u64::try_from(window.as_nanos()).unwrap_or(u64::MAX)),
                    },
                )
                .await
        });
        assert_eq!(runtime.is_command_deadline.get(), Some(true));
        assert!(runtime.timed_out.get(), "a proven exit-124");
        assert!(!runtime.dropped.get(), "the container is kept");
        assert_eq!(
            outcome.termination,
            ToolTermination::TimedOut {
                after_ns: 4_980_000_000
            },
            "the 5 s window less the 20 ms staging copy"
        );
    }

    /// Control: a command deadline strictly inside the budget is a proven
    /// timeout with the container kept, and the outcome echoes the requested
    /// window. The requested window must clear the terminal arm's minimum
    /// after the staging debit (a sub-minimum window is declined before the
    /// exec).
    #[test]
    fn a_reserved_command_deadline_is_a_proven_timeout() {
        let clock = Rc::new(SimClock::new());
        let runtime = Rc::new(DeadlineRuntime::new(
            clock.clone(),
            Duration::from_millis(20),
        ));
        let budget = Deadline::from_phase_timeout(
            clock.clone(),
            EvalExecutionPhase::Agent,
            Duration::from_secs(5),
        );
        let dispatcher = dispatcher_with(runtime.clone(), clock.clone(), Some(budget));
        let outcome = drive_sim_body(clock.clone(), async {
            let stop = CancelLatch::new();
            let call = ToolCall {
                call_id: aiperf_core::model::exchange::wire::ToolCallId::new("reserved")
                    .expect("valid call id"),
                name: TERMINAL_BASH_TOOL.to_owned(),
                args: Bytes::from_static(br#"{"command":"sleep 600"}"#),
            };
            dispatcher
                .dispatch(
                    &call,
                    &ToolCallContext {
                        max_parallel_tool_calls:
                            aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                        planned_seq: None,
                        stop: &stop,
                        timeout_ns: Some(1_500_000_000),
                    },
                )
                .await
        });
        assert_eq!(runtime.is_command_deadline.get(), Some(true));
        assert!(runtime.timed_out.get());
        assert!(!runtime.dropped.get(), "the container is kept");
        assert_eq!(
            outcome.termination,
            ToolTermination::TimedOut {
                after_ns: 1_480_000_000
            },
            "the requested 1.5 s less the 20 ms staging copy"
        );
    }
}
